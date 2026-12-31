# 079 Polynomial root residuals, conditioning and Newton methods

<!-- steps-layer: 2026-12-08 -->

This lesson has a step-by-step layer added on 2026-12-08. The original text is unchanged. Each numbered section is followed by a "Step by step" part that slows it down: how to say each formula, how to think about it, the arithmetic by hand with no step skipped, the same thing in Python line by line, and a picture. Run every snippet yourself. Each snippet is a complete program: paste it into a new file, run it, and compare your output with the output printed under it.

One note on scope. The original text says that it delivers no computed basin image and no root-finding function. The added layer does compute things: it runs Newton's method, draws which start reaches which root, and calls library root finders. Every such result is labelled as a finite computed observation, with capped and refused starts counted, as section 10 of the original requires. The proofs remain those of the original text.

## Prerequisites

[066 complex roots and factorization](066_complex_roots_factorization_and_eigenvalues.md) proves that a nonconstant complex polynomial has a unique root multiset including multiplicities. We use that theorem; we do not repeat the fundamental theorem of algebra. [018 complex arithmetic](../02_algebra/018_complex_numbers_and_rotations.md), [039 derivatives](../05_calculus/039_derivatives_as_local_linear_maps.md) and [040 derivative rules](../05_calculus/040_product_quotient_and_chain_rules.md) supply finite algebra and local linearization. The complex polynomial derivative below is derived directly from finite expansions.

[075 complex norms and eigenpair residuals](075_complex_inner_products_normal_spectra_and_eigenpair_residuals.md) supplies conjugated Cauchy–Schwarz and matrix backward error. [065 determinants](065_determinants_from_multilinearity.md) supplies cofactor and triangular determinant formulas. The proof-cleared [077 Schur source](077_complex_householder_qr_and_schur_factorization.md) and complete [078 QR convergence source](078_qr_eigenvalue_iteration_convergence_deflation_and_limits.md) explain the exact companion-matrix connection. The QR chapter states the hypotheses for exact flag convergence and separates them from numerical stopping policies; no numerical QR/Schur engine is invoked here. [063 rounding](../07_scientific_python/063_floating_point_rounding_and_error.md) and [064 numerical contracts](../07_scientific_python/064_numpy_dtypes_ownership_and_numerical_contracts.md) supply the stored-data distinctions at the end.

This chapter proves exact finite coefficient error formulas and local iteration theorems. Its examples and desktop explorations are fixed analytical teaching cases. No general root-finding engine, numerical project, computed basin image or accepted root study is delivered by this source.

## Learning goals

- Classify zero polynomials, nonzero constants and true degree before using Horner, Newton or a companion matrix; retain ascending coefficient order and the constant power at z=0.
- Derive and interpret componentwise and Euclidean coefficient backward errors with the permitted field, support and degree constraints. Explain which errors change under coefficient scaling.
- Use a simple-root forward or sensitivity statement only with its local neighborhood and root-family premises; distinguish coefficient-relative error from root-relative error at a zero root.
- State the invariant disk and nonzero-derivative hypotheses for exact local Newton convergence, and explain the changed rate at a multiple root, the known-multiplicity modification and explicit global failures.
- Connect polynomial roots to the companion spectrum while keeping unstructured matrix error separate from coefficient error and a finite stored stopping observation separate from an exact root certificate.

## Mental model

At a proposed root z, the residual p(z) measures how far the **output** is from zero. It does not directly measure how far z is from a root. Scaling every coefficient changes that output distance without moving any root. A repeated or clustered root can turn a tiny output residual into a much larger input error.

There are three separate questions. How much must we change the coefficients to make this exact z a root? If an actual root is simple and nearby, how does a residual or coefficient change affect the root? Does a chosen iteration reach such a root from the proposed start? We will answer the first exactly, the second locally with explicit domains, and the third only under stated local hypotheses. Existence of roots does not grant global convergence of Newton's method.

## Speaking the language

| Notation | Spoken reading | Meaning |
| --- | --- | --- |
| p(z)=Σ_{j=0}^n a_j z^j | “p of z is the sum of a sub j times z to j” | Polynomial in ascending coefficient order, with a_n≠0 for true degree n |
| a=(a_0,...,a_n) | “coefficient vector a” | Column of complex coefficients; its norm includes every stored slot |
| p'(z) | “p prime of z” | Σ_{j=1}^n j a_j z^{j−1}, the complex polynomial derivative |
| v(z)=(1,z,...,z^n) | “v of z” | Power column including the constant one, even at z=0 |
| d(z) | “d of z” | Sum of coefficient moduli times power moduli, including j=0 |
| delta a, eta | “delta a”, “eta” | Coefficient change and nonnegative componentwise relative allowance |
| beta_abs, beta_rel | “beta absolute”, “beta relative” | Euclidean coefficient backward minima, absolute and relative to a |
| alpha, e=z−alpha | “alpha”, “root error e” | Actual root and complex input displacement |
| b_j | “b sub j” | Coefficient in the translated polynomial p(alpha+e) |
| B, E, C | “capital B”, “capital E”, “capital C” | Finite nonnegative remainder/derivative/Newton-numerator sums, defined locally |
| R_f, R_N, R_m, K | “R forward”, “R Newton”, “R multiplicity”, “K” | Local proof radii and the simple-root quadratic constant |
| tau, q, alpha_tau | “tau”, “q”, “alpha sub tau” | Perturbation scale, perturbation polynomial and a chosen nearby-root family |
| N(z) | “Newton map at z” | z−p(z)/p'(z), defined for a nonzero derivative |
| m, g(z) | “multiplicity m”, “g of z” | p(z)=(z−alpha)^m g(z), with g(alpha)≠0 |
| h_l, G, J, t | “h sub l”, “capital G”, “capital J”, “t” | Translated g coefficients, two coefficient-modulus sums and the local ratio e g'/g |
| kappa_abs, kappa_rel | “kappa absolute”, “kappa relative” | Local linearized root amplification for absolute/relative Euclidean coefficient changes |
| c_j=a_j/a_n | “c sub j” | Monic lower coefficients, only when a_n≠0 |
| m_p(t) | “m sub p of t” | Monic polynomial p(t)/a_n; t here is a scalar polynomial variable |
| C_p | “companion matrix of p” | Square matrix with negative reversed monic coefficients in its first row and unit subdiagonal |
| w(z) | “w of z” | Companion power column (z^{n−1},...,z,1), not v(z) |

Absolute error has units of the coefficient vector and depends on coefficient scaling. A relative coefficient error divides by a nonzero reference coefficient magnitude or norm. A relative **root** error divides by |alpha| and is undefined at alpha=0. These are different denominators.

Our perturbation minima allow complex delta a_j even if the original coefficients are real. Zero coefficients are held fixed in the componentwise problem, but may change in the Euclidean problem. Unless explicitly stated, neither problem imposes a fixed-degree constraint. A real-coefficient-preserving perturbation at a nonreal proposed root is a different constrained problem.

## 1. Degree and exceptional inputs come first

For a nonzero polynomial, its degree n is the largest index with a_n≠0. Higher zero slots in a supplied list are representation, not leading terms. One may trim those slots exactly to identify degree, while recording what was supplied. A policy that trims a merely small nonzero coefficient changes the polynomial and must be labelled a perturbation.

A nonzero constant has degree 0 and has no roots. The identically zero polynomial has every complex point as a root and no degree under our convention. It must not be returned as an ordinary finite root list, including an empty list. Those classifications precede companion construction or a Newton call. For a genuine degree-n polynomial with n≥1, the accepted factorization theorem gives exactly n roots with multiplicities; finding one root numerically does not recover that multiset.

Use z^0=1, including z=0. Thus v(z) is always nonzero and its two norm is at least 1. We never derive a constant term by evaluating an ambiguous zero-to-zero expression in a programming language.

### Step by step: what a polynomial is, what a root is, and the three cases to sort first

This part assumes nothing. It fixes the words, then sorts every list of coefficients into one of three cases before any method is used.

**The words.** A *polynomial* is a sum of numbers times whole-number powers of one variable, such as `2 − 3z + z²`. The numbers `2, −3, 1` are its *coefficients*. This lesson stores them in *ascending order*: the list `[2, −3, 1]` means `a_0 = 2` (the constant), `a_1 = −3` (multiplies `z`), `a_2 = 1` (multiplies `z²`). A *root* is a number that makes the polynomial equal to zero when you put it in for `z`. For `2 − 3z + z²`, put in `z = 1`: `2 − 3 + 1 = 0`, so 1 is a root. Put in `z = 2`: `2 − 6 + 4 = 0`, so 2 is a root. Put in `z = 3`: `2 − 9 + 9 = 2`, so 3 is not a root. The *degree* is the largest power whose coefficient is not zero; here it is 2. A root has *multiplicity* `m` when the factor `(z − root)` appears `m` times: `(z − 1)²(z + 1)` has the root 1 with multiplicity 2 and the root −1 with multiplicity 1.

**Say it aloud.** Read `p(z) = Σ_{j=0}^n a_j z^j` as "p of z equals the sum, for j from zero to n, of a sub j times z to the power j". By meaning: "take each coefficient, multiply it by the matching power of z, and add them all". Read `a_n ≠ 0` as "a sub n is not zero"; by meaning, "the list really does reach the power n".

**How to think about it.** Ask four questions of any coefficient list before computing anything.

1. *Is every entry zero?* Then the polynomial is the zero polynomial. Every number is a root. There is no degree and no finite list of roots. Returning an empty list would say "no roots", which is the opposite of the truth.
2. *Is only the constant nonzero?* Then it is a nonzero constant such as `5`. It never equals zero. It has degree 0 and no roots.
3. *Otherwise, where is the last nonzero entry?* Its index is the degree `n`. Zeros stored after it are padding. The list `[0, 0, 2, 0]` is `2z²`, degree 2, not degree 3.
4. *Is the leading coefficient tiny but not zero?* Then the degree is still `n`. `2 − 3z + 10^{-20} z²` has degree 2 and two roots. Dropping the tiny coefficient changes the polynomial into one with a single root. That is a change you must name, not a tidy-up.

**By hand, every step.** Classify `[0, 0, 2, 0]`.

1. Entry 3 is `0`. Not the leading coefficient.
2. Entry 2 is `2`. Not zero. So `n = 2` and `a_2 = 2`.
3. The polynomial is `0 + 0·z + 2z²`. Its roots solve `2z² = 0`, so `z = 0`, and the factor `z` appears twice: the root 0 has multiplicity 2. The count "exactly `n` roots with multiplicity" gives 2. Correct.

Why `z^0 = 1` even at `z = 0`: the constant term `a_0 z^0` must equal `a_0` for every `z`, including zero. If `0^0` were taken as 0, the polynomial `5` would evaluate to 0 at `z = 0`, which is wrong.

**In Python, line by line.**

<!-- run:079-01 -->
```python
from fractions import Fraction


def classify(coefficients):
    """Coefficients in ascending order: a_0, a_1, ..., as supplied. Returns a description."""
    trimmed = list(coefficients)
    while trimmed and trimmed[-1] == 0:          # remove exact zeros from the top only
        trimmed.pop()
    if not trimmed:
        return "zero polynomial: every number is a root; no degree; no finite root list"
    degree = len(trimmed) - 1
    if degree == 0:
        return f"nonzero constant {trimmed[0]}: degree 0; no roots"
    return f"degree {degree}; leading coefficient {trimmed[-1]}; exactly {degree} roots counted with multiplicity"


for supplied in [(0, 0, 0), (5, 0, 0), (0, 0, 2, 0), (2, -3, 1), (2, -3, Fraction(1, 10**20))]:
    print([str(c) for c in supplied], "->", classify(supplied))

print("0 ** 0 in Python:", 0 ** 0, "  Fraction(0) ** 0:", Fraction(0) ** 0, "  0.0 ** 0:", 0.0 ** 0)
```
<!-- out:079-01 -->
```text
['0', '0', '0'] -> zero polynomial: every number is a root; no degree; no finite root list
['5', '0', '0'] -> nonzero constant 5: degree 0; no roots
['0', '0', '2', '0'] -> degree 2; leading coefficient 2; exactly 2 roots counted with multiplicity
['2', '-3', '1'] -> degree 2; leading coefficient 1; exactly 2 roots counted with multiplicity
['2', '-3', '1/100000000000000000000'] -> degree 2; leading coefficient 1/100000000000000000000; exactly 2 roots counted with multiplicity
0 ** 0 in Python: 1   Fraction(0) ** 0: 1   0.0 ** 0: 1.0
```

- `Fraction` is Python's exact fraction type; `Fraction(1, 10**20)` is exactly `1/100000000000000000000`, not a rounded float.
- The classifier walks from the end of the list toward the start and stops at the first nonzero entry. That index is the degree.
- The fifth line of output is the tiny leading coefficient: still degree 2.
- The last line shows what Python does with zero to the power zero: it returns 1 for integers, fractions and floats. That agrees with the convention here. The lesson still avoids relying on it; Horner's rule in the next section never forms a power at all.

**Common mistake.** Handing an ascending list to a function that expects descending order. `numpy.roots` reads its list from the highest power down. The same three numbers then mean a different polynomial.

<!-- run:079-02 -->
```python
import numpy as np

ascending = [2, -3, 1]            # p(z) = 2 - 3z + z^2 = (z - 1)(z - 2), in this lesson's order

print("numpy.roots, list given in ascending order (wrong for this function):", np.roots(ascending).tolist())
print("numpy.roots, list reversed to descending order:                    ", np.roots(ascending[::-1]).tolist())
print("numpy.polynomial.polynomial.polyroots, ascending order:            ",
      np.polynomial.polynomial.polyroots(ascending).tolist())
print("roots of the reversed polynomial 2z^2 - 3z + 1 are 1/1 and 1/2:", [1 / 1, 1 / 2])
```
<!-- out:079-02 -->
```text
numpy.roots, list given in ascending order (wrong for this function): [1.0, 0.5]
numpy.roots, list reversed to descending order:                     [2.0, 1.0]
numpy.polynomial.polynomial.polyroots, ascending order:             [1.0, 2.0]
roots of the reversed polynomial 2z^2 - 3z + 1 are 1/1 and 1/2: [1.0, 0.5]
```

Reading the output: the list `[2, −3, 1]` given to `numpy.roots` is read as `2z² − 3z + 1`, whose roots are `1` and `1/2`. Those are the *reciprocals* of the true roots 1 and 2 (for a degree-`n` polynomial with nonzero constant term, reversing the coefficients replaces each root `r` by `1/r`). The identity is `p_rev(z) = z^n p(1/z)` for `z ≠ 0`. If the constant term is zero, reversal can lower the degree and remove zero roots: `[0, 1]` represents `z`, but its reversal `[1, 0]` represents the constant 1, which has no roots. One root, 1, is its own reciprocal, so half of the answer looks right, which is why this error survives a quick look. The repair is to reverse the list, or to use `numpy.polynomial.polynomial.polyroots`, which takes ascending order.

**Why a researcher cares.** Every later formula divides by something built from the coefficients. A wrong degree or a wrong order makes all of them describe a different polynomial, and nothing in the arithmetic will warn you. The first line of any experiment log about roots should state the order and the degree.

## 2. Horner evaluation and its derivative

Start V=a_n. For j=n−1,n−2,...,0, replace

`V_new=z V_old+a_j`.

After processing down to j, V=a_n z^{n−j}+...+a_j. This invariant is true initially for j=n; multiplication by z raises every existing power once, and adding a_j appends the next constant. At j=0, V=p(z). The recurrence uses n multiplications and n additions in exact scalar arithmetic, without separately forming all powers.

The complex derivative follows directly from finite binomial expansions. For each j≥1,

`(z+h)^j=z^j+j z^{j−1}h+Σ_{l=2}^j binom(j,l)z^{j−l}h^l`.

For fixed z and |h|≤1, the finite higher sum is bounded by a constant times |h|². Summing with coefficients gives p(z+h)=p(z)+p'(z)h+O(|h|²), where p'(z)=Σ j a_j z^{j−1}. Dividing by h≠0 shows the complex limit is this same p'(z), independently of the direction of h. Here O(|h|²) means a fixed finite upper bound times |h|² in this neighborhood, not a numerical measurement.

We can evaluate p and p' together. Initialize V=a_n and D=0. At each descending j use the old V:

`D_new=z D_old+V_old`,

`V_new=z V_old+a_j`.

The invariant is that D is the derivative of the current tail polynomial V as a function of z. If a tail T changes to zT+a_j, its derivative changes to T+zT'. This proves the pair recurrence. Overwriting V first and then inserting V_new into the derivative line evaluates a different expression.

For p(z)=z³−2z+2 at z=1/2, the successive exact (V,D) pairs are

`(1,0) → (1/2,1) → (−7/4,1) → (9/8,−5/4)`.

Thus p(1/2)=9/8 and p'(1/2)=−5/4. For n=0, initialization already gives the constant and derivative 0. These exact recurrences do not prove all-range accuracy for rounded Horner evaluation. Products or partial sums may overflow/underflow, cancellation may erase a small value, and a complex multiplication has its own real operation count. Any rounding theorem must state the actual operation model and range premises.

### Step by step: Horner's rule, the derivative, and why the order of two lines matters

**The words.** *Evaluating* a polynomial means computing its value at a given number. The *derivative* `p'(z)` is the slope of the graph of `p` at `z`: near `z`, moving the input by a small `h` moves the output by about `p'(z)·h` (lesson [039](../05_calculus/039_derivatives_as_local_linear_maps.md)). For a power, the derivative of `z^j` is `j z^{j−1}`.

**Say it aloud.** Read `V_new = z V_old + a_j` as "V new equals z times V old, plus a sub j". By meaning: "shift everything collected so far up by one power, then bring in the next coefficient". Read `D_new = z D_old + V_old` as "D new equals z times D old, plus V old". By meaning: "the slope of the new tail is the old tail plus z times the old slope". Read `p(z+h) = p(z) + p'(z)h + O(|h|²)` as "p at z plus h equals p at z, plus p prime of z times h, plus a remainder whose absolute value is bounded by a constant times the square of the absolute value of h".

**The binomial coefficients in the proof above.** For integers `0 ≤ l ≤ j`, `binom(j,l) = j!/[l!(j−l)!]`, read "j choose l". Here `j! = 1·2···j` and `0! = 1`. In the product of `j` copies of `(z+h)`, it counts the ways to choose which `l` factors supply `h`. For `j = 3`, choosing two of the three factors gives `binom(3,2) = 6/(2·1) = 3`. Expanding gives `(z+h)³ = z³ + 3z²h + 3zh² + h³`. For complex `h`, the bound uses `|h|²`, not `h²`: at `h = i`, these are 1 and −1.

**How to think about it.**

1. *What is Horner's rule doing?* It rewrites `z³ − 2z + 2` as `((1·z + 0)·z − 2)·z + 2`. Work from the inside out and you never compute `z²` or `z³` separately.
2. *Why does the derivative come along?* Each Horner step is `T → zT + a_j`. The product rule gives the slope of `zT` as `T + zT'`. So if `D` holds the slope of `T`, the slope of the new tail is `T + zD`. The old `T` is needed. That is the whole reason for the ordering.
3. *What would break it?* Updating `V` first. Then the `D` line receives the new `V`, which already contains `a_j`. The result is a different number.
4. *What is the answer's type?* For a fraction input, an exact fraction. For a float input, a rounded float; the exact recurrences do not promise accuracy there.

**By hand, every step.** `p(z) = z³ − 2z + 2` at `z = 1/2`. Ascending list: `a_0 = 2, a_1 = −2, a_2 = 0, a_3 = 1`.

1. Start: `V = a_3 = 1`, `D = 0`.
2. `j = 2`: `D = z·D + V = (1/2)(0) + 1 = 1`. Then `V = z·V + a_2 = (1/2)(1) + 0 = 1/2`. Pair `(1/2, 1)`.
3. `j = 1`: `D = (1/2)(1) + 1/2 = 1`. Then `V = (1/2)(1/2) + (−2) = 1/4 − 8/4 = −7/4`. Pair `(−7/4, 1)`.
4. `j = 0`: `D = (1/2)(1) + (−7/4) = 2/4 − 7/4 = −5/4`. Then `V = (1/2)(−7/4) + 2 = −7/8 + 16/8 = 9/8`. Pair `(9/8, −5/4)`.

Check against the definitions. Value: `(1/2)³ − 2(1/2) + 2 = 1/8 − 1 + 2 = 9/8`. Slope: `p'(z) = 3z² − 2`, so `3(1/4) − 2 = 3/4 − 8/4 = −5/4`. Both agree.

**In Python, line by line.**

<!-- run:079-03 -->
```python
from fractions import Fraction


def horner_pair(ascending, z):
    """Value and derivative of the polynomial at z. Prints every (V, D) pair."""
    n = len(ascending) - 1
    V, D = ascending[n], Fraction(0)
    print(f"start        V = {V}   D = {D}")
    for j in range(n - 1, -1, -1):
        D = z * D + V              # uses the OLD V
        V = z * V + ascending[j]
        print(f"after a_{j} = {str(ascending[j]):>2}  V = {V}   D = {D}")
    return V, D


a = [Fraction(2), Fraction(-2), Fraction(0), Fraction(1)]       # 2 - 2z + 0z^2 + z^3
z = Fraction(1, 2)
value, slope = horner_pair(a, z)
print("p(1/2) =", value, "  p'(1/2) =", slope)

direct_value = sum(a[j] * z**j for j in range(4))
direct_slope = sum(j * a[j] * z**(j - 1) for j in range(1, 4))
print("by the defining sums:", direct_value, direct_slope)

# The same loop with the two updates in the wrong order.
V, D = a[3], Fraction(0)
for j in range(2, -1, -1):
    V = z * V + a[j]
    D = z * D + V                  # uses the NEW V: a different expression
print("wrong order: value", V, " 'derivative'", D)
```
<!-- out:079-03 -->
```text
start        V = 1   D = 0
after a_2 =  0  V = 1/2   D = 1
after a_1 = -2  V = -7/4   D = 1
after a_0 =  2  V = 9/8   D = -5/4
p(1/2) = 9/8   p'(1/2) = -5/4
by the defining sums: 9/8 -5/4
wrong order: value 9/8  'derivative' 3/8
```

- `V, D = ascending[n], Fraction(0)` is step 1 above.
- `for j in range(n - 1, -1, -1)` counts `j` down from `n − 1` to `0`.
- `D = z * D + V` comes first and uses the `V` from the previous round. `V = z * V + ascending[j]` comes second.
- The two `sum(...)` lines compute value and slope from the defining sums, with every power formed. They agree with Horner.
- The last block swaps the two lines. The value is still `9/8`, because `V` does not depend on `D`. The "derivative" becomes `3/8` instead of `−5/4`.

**Common mistake.** The swapped order above. It is hard to spot because the value stays right and only the slope is wrong; a Newton step built on it then moves to the wrong place while the residual printout still looks sensible. Test a derivative routine against the defining sum on one small case before trusting it.

**Picture.** Section 6 uses the same value-and-derivative construction for a different polynomial, `p(x) = x² − 2`. Each dashed tangent comes from one `(V, D)` pair: its point is `(x, V)` and its slope is `D`. The first plotted tangent has point `(1, −1)` and slope `2`. The cubic calculation here instead gives slope `−5/4` at `1/2`.

**Why a researcher cares.** This pair recurrence is a small instance of forward-mode automatic differentiation: carry a value and its derivative through the same sequence of operations. The update rule "new derivative uses old value" is the product rule applied step by step, and the same ordering care applies to any hand-written derivative code.

## 3. Componentwise relative coefficient backward error

Fix the exact coefficients and an exact proposed z. Define

`d(z)=Σ_{j=0}^n |a_j||z|^j`.

The componentwise question is: what is the smallest eta≥0 such that some complex delta a satisfies

`|delta a_j|≤eta |a_j|` for every j, and `(p+delta p)(z)=0`,

where delta p(z)=Σ delta a_j z^j? If a_j=0, the constraint forces delta a_j=0.

For d(z)>0, the exact answer is

`eta_min(z)=|p(z)|/d(z)`.

First, any admissible change must satisfy

`|p(z)|=|Σ delta a_j z^j|≤Σ |delta a_j||z|^j≤eta d(z)`.

This proves the lower bound. To attain it, for each contributing term with a_j≠0 and z^j≠0 choose

`delta a_j=−[p(z)/d(z)] |a_j| conjugate(z^j)/|z^j|`.

For other terms choose delta a_j=0. Its modulus is eta_min|a_j| on contributing terms and no larger on the rest. Since conjugate(z^j)z^j/|z^j|=|z^j|,

`Σ delta a_j z^j=−[p(z)/d(z)]Σ |a_j||z|^j=−p(z)`.

The proposed z is exactly a root of the changed polynomial, completing both minimality and attainment. The coefficient changes are not required to follow the original coefficient phases; their output contributions are aligned to cancel p(z).

If d(z)=0, each nonnegative term vanishes, so p(z)=0. Zero perturbation suffices and the minimum is 0; do not evaluate 0/0. This includes the zero polynomial and, for a nonzero polynomial with zero constant term, the root z=0. Root-set classification remains separate.

For d>0, triangle inequality also gives 0≤eta_min≤1. If a_n≠0 and eta<1, every feasible change of that allowance preserves degree: |a_n+delta a_n|≥(1−eta)|a_n|>0. At eta=1 degree change is allowed but not compulsory. For p(z)=z at z=1, attaining eta_min=1 deletes its sole coefficient and produces the zero polynomial. For p(z)=1+z at z=0, eta_min=1 is attained by deleting only the constant, retaining degree 1. A minimum without a fixed-degree constraint must not be advertised as a minimum with that extra constraint.

### Step by step: the componentwise backward error, or "how wrong would the coefficients have to be?"

**The words.** Take a number `z` that is supposed to be a root. The *residual* is `p(z)`: what the polynomial gives at `z`. If `z` were an exact root, the residual would be 0. The *backward error* turns the question around. Instead of "how far is `z` from a true root?" (the *forward error*), it asks "how little must I change the polynomial so that `z` is exactly a root of the changed polynomial?". *Componentwise relative* means every coefficient may change by at most the same fraction `eta` of its own size: a coefficient `−3` with `eta = 1/35` may move by at most `3/35`. A coefficient equal to 0 may not move at all.

**Say it aloud.** Read `d(z) = Σ |a_j| |z|^j` as "d of z equals the sum of the absolute value of a sub j times the absolute value of z to the j". By meaning: "the value the polynomial would have if every term were made positive, so nothing cancels". Read `eta_min(z) = |p(z)| / d(z)` as "eta min of z equals the absolute value of p of z, over d of z". By meaning: "the residual as a fraction of the largest value the terms could add up to".

**How to think about it.**

1. *What kind of number is `eta_min`?* A fraction between 0 and 1, with no units. `0` means `z` is an exact root. `1` means the only way to make `z` a root within this rule may be to wipe out coefficients.
2. *Why is `d(z)` the right denominator?* If each coefficient moves by at most `eta |a_j|`, the value at `z` moves by at most `eta |a_j| |z|^j` per term, so by at most `eta · d(z)` in total. To cancel a residual of size `|p(z)|` you need `eta · d(z) ≥ |p(z)|`. That is the lower bound.
3. *Why can the bound be reached?* Choose every change so that its contribution points exactly against the residual. Then the contributions add with no waste.
4. *What does it not say?* It says nothing direct about the distance from `z` to a root. Section 5 handles that, and only near a simple root.

**By hand, every step.** `p(z) = 2 − 3z + z²` (roots 1 and 2), proposed root `z = 3/2`.

1. Residual: `p(3/2) = 2 − 3(3/2) + (3/2)² = 2 − 9/2 + 9/4 = 8/4 − 18/4 + 9/4 = −1/4`.
2. Denominator: `d(3/2) = |2| + |−3|(3/2) + |1|(9/4) = 8/4 + 18/4 + 9/4 = 35/4`.
3. `eta_min = (1/4) / (35/4) = 1/35`. About 2.9 percent.
4. The changes. Here `z` is real and positive, so `conjugate(z^j)/|z^j| = 1`, and the formula is `delta a_j = −[p(z)/d(z)] |a_j| = −(−1/35)|a_j| = +|a_j|/35`. So `delta a = (2/35, 3/35, 1/35)`.
5. Each change relative to its coefficient: `(2/35)/2 = 1/35`, `(3/35)/3 = 1/35`, `(1/35)/1 = 1/35`. All equal `eta_min`.
6. Changed coefficients: `2 + 2/35 = 72/35`; `−3 + 3/35 = −102/35`; `1 + 1/35 = 36/35`.
7. Check that `3/2` is now an exact root: `72/35 − (102/35)(3/2) + (36/35)(9/4) = 72/35 − 153/35 + 81/35 = 0`.
8. Could a smaller allowance work? Try `eta = 1/36`. The most the value can move is `eta · d = (1/36)(35/4) = 35/144`. The residual is `1/4 = 36/144`. `35/144 < 36/144`, so no.

**In Python, line by line.**

<!-- run:079-04 -->
```python
from fractions import Fraction

a = [Fraction(2), Fraction(-3), Fraction(1)]       # p(z) = 2 - 3z + z^2, roots 1 and 2
z = Fraction(3, 2)                                 # proposed root, halfway between the true roots

p = sum(a[j] * z**j for j in range(3))
d = sum(abs(a[j]) * abs(z)**j for j in range(3))
eta = abs(p) / d
print("p(z) =", p, "  d(z) =", d, "  eta_min =", eta)

# The attaining change. z is real and positive here, so conjugate(z^j)/|z^j| = 1.
delta = [-(p / d) * abs(a[j]) for j in range(3)]
changed = [a[j] + delta[j] for j in range(3)]
print("delta a =", [str(x) for x in delta])
print("relative sizes |delta a_j| / |a_j| =", [str(abs(delta[j]) / abs(a[j])) for j in range(3)])
print("changed coefficients =", [str(x) for x in changed])
print("changed polynomial at z:", sum(changed[j] * z**j for j in range(3)))

# A smaller allowance cannot work: the largest possible cancellation is eta * d.
smaller = Fraction(1, 36)
print("with allowance 1/36 the most that can be cancelled is", smaller * d, "but |p(z)| is", abs(p))
```
<!-- out:079-04 -->
```text
p(z) = -1/4   d(z) = 35/4   eta_min = 1/35
delta a = ['2/35', '3/35', '1/35']
relative sizes |delta a_j| / |a_j| = ['1/35', '1/35', '1/35']
changed coefficients = ['72/35', '-102/35', '36/35']
changed polynomial at z: 0
with allowance 1/36 the most that can be cancelled is 35/144 but |p(z)| is 1/4
```

- The first line of output is steps 1 to 3.
- `delta a` is step 4; the next line is step 5; `changed coefficients` is step 6.
- `changed polynomial at z: 0` is step 7, an exact zero because the arithmetic uses fractions.
- The last line is step 8.

**Common mistake.** Reading `eta_min = 1/35` as "the root is accurate to 3 percent". The true roots are 1 and 2; `3/2` is at distance `1/2` from both, an error of 50 percent of the smaller root. Backward error is about the coefficients, not about the root. They are linked only through conditioning (section 5).

**Why a researcher cares.** Measured or learned coefficients are never exact. If your coefficients are known to 1 part in 1000 and a candidate root has `eta_min` of 1 part in a million, the candidate is an exact root of a polynomial you cannot tell apart from yours. No further iteration can be justified by the data. That is the honest stopping rule, and the same idea is used for linear systems and eigenvalue problems (lesson [075](075_complex_inner_products_normal_spectra_and_eigenpair_residuals.md)).

## 4. Euclidean absolute and relative coefficient backward error

Now allow every complex coefficient to change, including a formerly zero coefficient. Minimize ||delta a||₂ subject to

`Σ delta a_j z^j=−p(z)`.

Cauchy–Schwarz gives |p(z)|≤||delta a||₂||v(z)||₂. Although evaluation is the bilinear expression a^T v, the absolute-value inequality uses conjugated Cauchy–Schwarz with conjugate(delta a). It does not replace polynomial evaluation by a* v.

Equality is attained by

`delta a=−p(z) conjugate(v(z))/||v(z)||₂²`.

Its bilinear evaluation is −p(z), and its Euclidean norm is |p(z)|/||v(z)||₂. Therefore

`beta_abs(z)=|p(z)|/||v(z)||₂`,

and, for a≠0,

`beta_rel(z)=|p(z)|/(||a||₂||v(z)||₂)`.

Beta_abs is defined even for a=0 and is then 0. Beta_rel is undefined for a=0; this zero-polynomial branch precedes any normalization. For a≠0, Cauchy–Schwarz also gives beta_rel≤1. These are minima under unrestricted complex coefficient changes, with no fixed support or fixed degree constraint. If beta_abs<|a_n|, every change of that norm or smaller preserves the leading coefficient and degree. This is a sufficient condition, not a necessary condition for degree preservation.

### Scaling and the coefficient field really matter

Replace p by c p for a nonzero complex c. Roots do not change. The raw |p(z)| and beta_abs scale by |c|. Both eta_min and beta_rel remain unchanged: their denominators scale by the same factor. Calling beta_abs scale invariant would confuse absolute and relative errors.

For p(z)=1+z at z=i,

`p(i)=1+i`, `d(i)=2`, `||v(i)||₂=sqrt(2)`, `||a||₂=sqrt(2)`.

Thus eta_min=1/sqrt(2), beta_abs=1 and beta_rel=1/sqrt(2). Both constructive complex minimizers here are

`delta a_0=−(1+i)/2`, and `delta a_1=(−1+i)/2`.

The changed leading coefficient (1+i)/2 is nonzero. For 2p, the minima are eta_min=1/sqrt(2), beta_abs=2 and beta_rel=1/sqrt(2).

If delta a_0 and delta a_1 are instead required to be real, evaluation at i gives the two real equations 1+delta a_0=0 and 1+delta a_1=0. The only solution deletes both coefficients. Its componentwise minimum is 1 and absolute Euclidean minimum sqrt(2); no degree-one real-preserving solution exists. The complex-field theorem cannot be applied to that restricted problem. For real coefficients and **real** z, our aligned formulas are real and the same minima apply. The general real-preserving problem at a nonreal z needs a separate two-real-constraint analysis, which we do not claim here.

### Step by step: the Euclidean backward error, and what happens when the whole polynomial is rescaled

**The words.** The *Euclidean norm* (or *two norm*) of a list of numbers is the square root of the sum of their squared sizes: `||(3, 4)||₂ = sqrt(9 + 16) = 5`. It is the ordinary length of the list seen as an arrow. Section 3 limited each coefficient's change separately. This section limits the total length of the change instead, and lets every coefficient move, including one that was zero. `v(z) = (1, z, z², ..., z^n)` is the list of powers, so that `p(z)` is "coefficients times powers, added up".

**Say it aloud.** Read `beta_abs(z) = |p(z)| / ||v(z)||₂` as "beta absolute of z equals the absolute value of p of z over the two norm of v of z". By meaning: "the shortest coefficient change that makes z a root". Read `beta_rel(z) = |p(z)| / (||a||₂ ||v(z)||₂)` as "beta relative equals the residual over the product of the two norms of a and v". By meaning: "that shortest change, as a fraction of the length of the coefficient list".

**How to think about it.**

1. *Where does the formula come from?* A change `delta a` moves the value at `z` by `Σ delta a_j z^j`. To use the conjugated Cauchy–Schwarz inequality from lesson 075, set `u = conjugate(delta a)`. Then `u* v = Σ conjugate(u_j)v_j = Σ delta a_j z^j`, and conjugation leaves the norm unchanged: `||u||₂ = ||delta a||₂`. Applying `|u* v| ≤ ||u||₂ ||v||₂` gives `|Σ delta a_j z^j| ≤ ||delta a||₂ ||v(z)||₂`. To cancel `p(z)` you therefore need `||delta a||₂ ≥ |p(z)| / ||v(z)||₂`.
2. *Which change reaches it?* The one that points along the powers themselves: `delta a` proportional to `v(z)` (conjugated when `z` is complex). Spending change on a coefficient is most effective where its power is largest.
3. *What units does each number have?* `beta_abs` has the units of the coefficients: multiply the polynomial by 1000 and it grows by 1000. `beta_rel` and `eta_min` are pure fractions and do not change.
4. *Which one should be compared with a tolerance?* A fraction can be compared with a fixed tolerance such as `1e-12`. An absolute number cannot, unless the scale of the coefficients is fixed and stated.

**By hand, every step.** Same polynomial and point: `p(z) = 2 − 3z + z²`, `z = 3/2`, `p(z) = −1/4`.

1. Powers: `v = (1, 3/2, 9/4)`.
2. `||v||₂² = 1 + 9/4 + 81/16 = 16/16 + 36/16 + 81/16 = 133/16`.
3. `delta a = −p(z) · v / ||v||₂² = (1/4)(16/133) · v = (4/133) · (1, 3/2, 9/4) = (4/133, 6/133, 9/133)`.
4. Check that it cancels the residual: `(4/133)(1) + (6/133)(3/2) + (9/133)(9/4) = 4/133 + 9/133 + (81/4)/133 = (16 + 36 + 81)/(4·133) = 133/532 = 1/4 = −p(z)`.
5. Its squared length: `(16 + 36 + 81)/133² = 133/133² = 1/133`. So `beta_abs = 1/sqrt(133) ≈ 0.0867`.
6. `||a||₂² = 4 + 9 + 1 = 14`. So `beta_rel = 1/sqrt(133 · 14) = 1/sqrt(1862) ≈ 0.0232`.
7. Compare with section 3: there the largest change went to the coefficient `−3` (change `3/35`), because the rule was "proportional to the coefficient". Here the largest change goes to the coefficient of `z²` (change `9/133`), because the rule is "proportional to the power".

**In Python, line by line.**

<!-- run:079-05 -->
```python
import math
from fractions import Fraction

a = [Fraction(2), Fraction(-3), Fraction(1)]       # p(z) = 2 - 3z + z^2
z = Fraction(3, 2)

p = sum(a[j] * z**j for j in range(3))
v = [z**j for j in range(3)]                       # (1, z, z^2)
v_norm2 = sum(x * x for x in v)                    # squared two norm (z is real)
a_norm2 = sum(x * x for x in a)
delta = [-p * x / v_norm2 for x in v]
print("v(z) =", [str(x) for x in v], "  ||v||^2 =", v_norm2, "  ||a||^2 =", a_norm2)
print("delta a =", [str(x) for x in delta])
print("check: sum of delta a_j z^j =", sum(delta[j] * v[j] for j in range(3)), "  and -p(z) =", -p)
delta_norm2 = sum(x * x for x in delta)
print("||delta a||^2 =", delta_norm2, "  |p|^2 / ||v||^2 =", p * p / v_norm2)
print(f"beta_abs = {math.sqrt(delta_norm2):.6f}   beta_rel = {math.sqrt(delta_norm2 / a_norm2):.6f}")
print(f"componentwise eta_min for comparison = {float(abs(p) / sum(abs(a[j]) * z**j for j in range(3))):.6f}")

print("scale c       |p(z)|        beta_abs      beta_rel      eta_min")
for c in (1, 1000, Fraction(1, 10**12)):
    ca = [c * x for x in a]
    cp = sum(ca[j] * z**j for j in range(3))
    beta_abs = abs(cp) / math.sqrt(v_norm2)
    beta_rel = beta_abs / math.sqrt(sum(x * x for x in ca))
    eta = abs(cp) / sum(abs(ca[j]) * z**j for j in range(3))
    print(f"{float(c):<9.0e}  {float(abs(cp)):.6e}  {beta_abs:.6e}  {beta_rel:.6e}  {float(eta):.6e}")
```
<!-- out:079-05 -->
```text
v(z) = ['1', '3/2', '9/4']   ||v||^2 = 133/16   ||a||^2 = 14
delta a = ['4/133', '6/133', '9/133']
check: sum of delta a_j z^j = 1/4   and -p(z) = 1/4
||delta a||^2 = 1/133   |p|^2 / ||v||^2 = 1/133
beta_abs = 0.086711   beta_rel = 0.023174
componentwise eta_min for comparison = 0.028571
scale c       |p(z)|        beta_abs      beta_rel      eta_min
1e+00      2.500000e-01  8.671100e-02  2.317449e-02  2.857143e-02
1e+03      2.500000e+02  8.671100e+01  2.317449e-02  2.857143e-02
1e-12      2.500000e-13  8.671100e-14  2.317449e-02  2.857143e-02
```

- `v = [z**j for j in range(3)]` builds the powers; `v_norm2` is step 2; `delta` is step 3.
- The `check:` line is step 4, and the next line confirms step 5 two ways.
- The table multiplies every coefficient by `c`. Read down each column. `|p(z)|` and `beta_abs` follow `c` exactly: `2.5e-01`, `2.5e+02`, `2.5e-13`. `beta_rel` and `eta_min` do not move in any printed digit.

**Common mistake.** Testing `abs(p(z)) < 1e-10` and calling the answer converged. In the third row of the table the residual is `2.5e-13`, far below that tolerance, at a point that is at distance `1/2` from every root. The repair is to test a relative quantity, `eta_min` or `beta_rel`, both `0.02` or more here. Problem 3 at the end of the lesson works this through in code.

**Why a researcher cares.** Loss values and residuals in machine learning have the same weakness: their size depends on units and scaling choices. A gradient norm of `1e-6` means little until it is compared with the scale of the parameters or of the loss. When you write a stopping rule, ask whether it would change if the whole problem were multiplied by 1000. If it would, the rule is absolute and needs its scale stated.

## 5. A simple root gives a local forward statement

Let alpha be an actual root with p'(alpha)≠0. Finite translation gives

`p(alpha+e)=b_1 e+Σ_{j=2}^n b_j e^j`, with `b_1=p'(alpha)`.

The coefficient b_j is Σ_{l=j}^n binom(l,j)a_l alpha^{l−j}. This follows by grouping equal powers of e in the finite binomial expansion. Put B=Σ_{j=2}^n |b_j|. For |e|≤1,

`|Σ_{j=2}^n b_j e^j|≤B|e|²`.

If B>0 choose R_f=min(1,|b_1|/(2B)). Then for |e|≤R_f,

`|p(alpha+e)|≥|b_1||e|−B|e|²≥(|b_1|/2)|e|`.

Thus

`|z−alpha|≤2|p(z)|/|p'(alpha)|` whenever `|z−alpha|≤R_f`.

When B=0 the polynomial is linear about the root and the exact identity is |e|=|p(alpha+e)|/|b_1| for all e; the empty higher sums require no division by B.

The displayed inequality presupposes a particular simple root and a proved local neighborhood. A small residual at an arbitrary point does not certify membership in that neighborhood. Multiplying p by a small constant makes a raw residual tiny everywhere without moving any root. At a multiple root, p'(alpha)=0 and this simple-root theorem is unavailable. For p(z)=(z−alpha)^m, |p(z)|=|e|^m exactly: a residual 10^{-12} corresponds to error 10^{-6} when m=2 and 10^{-4} when m=3.

### Local coefficient sensitivity without an unproved branch theorem

Let q be a fixed perturbation polynomial and p_tau=p+tau q. Suppose a chosen family of roots alpha_tau of p_tau actually satisfies alpha_tau→alpha as tau→0, with tau≠0. This is an explicit premise; we do not deduce the existence of that labelled nearby branch from the next calculation.

Write e_tau=alpha_tau−alpha. In a small disk where the previous bound applies, |q(alpha_tau)| is bounded by a finite constant Q, for example a coefficient-modulus sum evaluated at |alpha|+R_f. The root equation implies |p(alpha_tau)|≤|tau|Q, hence |e_tau|≤2Q|tau|/|b_1|. Expanding p and q around alpha and dividing the root equation by tau gives

`b_1 e_tau/tau+q(alpha)+O(|e_tau|)+O(|e_tau|²/|tau|)=0`.

The error terms tend to zero because e_tau=O(|tau|). Consequently

`e_tau/tau → −q(alpha)/p'(alpha)`.

This is the linearized coefficient-to-root map under the stated nearby-root premise. For an unrestricted complex coefficient direction h, q(alpha)=Σ h_j alpha^j has largest modulus ||v(alpha)||₂ when ||h||₂≤1, attained by a conjugated power direction. Therefore define the absolute linearized amplification

`kappa_abs=||v(alpha)||₂/|p'(alpha)|`.

For relative Euclidean coefficient directions ||h||₂≤||a||₂, the corresponding **absolute root** amplification is

`kappa_rel=||a||₂||v(alpha)||₂/|p'(alpha)|`.

For componentwise directions |h_j|≤|a_j| it is d(alpha)/|p'(alpha)|, by the same alignment as the backward proof. If alpha≠0, dividing these root-length amplifications by |alpha| gives a relative-root version; for alpha=0 that normalization is undefined. In the componentwise support-fixed problem d(0)=0 at a zero root, and keeping a_0=0 indeed keeps that root at 0. Euclidean directions can change a_0 and move it.

Scaling p by c scales kappa_abs by 1/|c|, since a unit absolute coefficient change is now measured in different scaled coordinates. Kappa_rel and the componentwise amplification are invariant. Their domains remain simple roots; they are not certificates for arbitrary proposed z or repeated roots.

### Step by step: residual against error, and conditioning (how far roots move when coefficients move)

This part has three separate facts. A small residual means a small error only near a simple root. At a repeated root the same residual hides a much larger error. And some polynomials have roots that move enormously when one coefficient moves a little; this property is called *conditioning*.

**The words.** The *error* of a proposed root `z` is its distance `|z − alpha|` from the true root `alpha`. A root is *simple* when its multiplicity is 1, which is the same as `p'(alpha) ≠ 0`: the graph crosses zero with a nonzero slope. A problem is *ill-conditioned* when a small change in the data produces a large change in the answer, whatever method is used. The *condition number* `kappa` is the largest first-order root movement per unit permitted coefficient change. A particular direction can produce less movement, even zero. For `p(z) = z²−1` at `alpha = 1`, `kappa_abs = sqrt(3)/2`; yet adding `tau(z−1)` gives `(z−1)(z+1+tau)`, so the root 1 stays fixed despite a coefficient change of norm `sqrt(2)|tau|`.

**Say it aloud.** Read `|z − alpha| ≤ 2|p(z)|/|p'(alpha)|` as "the distance from z to alpha is at most two times the residual over the slope at the root". By meaning: "near a simple root, error is about residual divided by slope". Read `e_tau/tau → −q(alpha)/p'(alpha)` as "e sub tau over tau tends to minus q of alpha over p prime of alpha". By meaning: "the root moves at a rate equal to the size of the perturbation at the root, divided by the slope there, with the opposite sign".

**How to think about it.**

1. *Why residual over slope?* Near a simple root the graph is close to a straight line through `(alpha, 0)` with slope `p'(alpha)`. On a line, `p(z) = slope × (z − alpha)`, so `z − alpha = p(z)/slope`. The factor 2 in the bound pays for the graph not being exactly straight.
2. *Why does a repeated root break this?* At a double root the graph touches zero without crossing: the slope is 0 and the graph is like `e²`. For `p(z) = (z−alpha)²`, a residual magnitude of `1e-12` means `|e| = 1e-6`; the signed or complex error need not be positive. Dividing by a slope of 0 is not available.
3. *Why do roots move at rate `−q(alpha)/p'(alpha)`?* Add `tau·q(z)` to the polynomial. At the old root the value is now `tau·q(alpha)` instead of 0. To get back to 0 along a line of slope `p'(alpha)`, move by `−tau·q(alpha)/p'(alpha)`.
4. *What makes a root sensitive?* A small slope at the root (nearby roots flatten the graph) or a large `q(alpha)` (a high power at a root far from zero).

**The limit step in the proof above.** Put `A = 2Q/|b_1|`, a fixed nonnegative number. Once `alpha_tau` is in the stated disk, the root equation gives `|e_tau| ≤ A|tau|`. Thus the first remainder is bounded by a fixed constant times `A|tau|`, which tends to zero. For the second, square the bound and divide by `|tau| > 0`: `|e_tau|²/|tau| ≤ A²|tau| → 0`. Both remainders vanish; dividing the remaining equation by `b_1 ≠ 0` gives the stated limit.

**By hand, every step.** First the forward bound for `p(z) = z² − 2`, `alpha = sqrt(2)`, `z = 3/2`.

1. `b_1 = p'(alpha) = 2 sqrt(2) ≈ 2.8284`. `b_2 = 1`, so `B = 1` and `R_f = min(1, sqrt(2)) = 1`.
2. `|z − alpha| = 3/2 − sqrt(2) ≈ 0.08579` (five decimal places), which is at most 1, so the bound applies.
3. `|p(z)| = 9/4 − 2 = 1/4`. Bound: `2(1/4)/(2 sqrt(2)) ≈ 0.1768` (four decimal places). The computed error `0.0857864…` is below the bound `0.1767766…`.

Now conditioning, on the *Wilkinson polynomial* `w(x) = (x − 1)(x − 2)···(x − 20)`. Its roots are the whole numbers 1 to 20. Multiplied out, its coefficient of `x^19` is `−(1 + 2 + ... + 20) = −210`. Change that one coefficient by `tau`, so `q(x) = x^19`.

4. Rate of movement of the root `k`: `−k^19 / w'(k)`, and `w'(k)` is the product of `(k − j)` over all `j ≠ k`.
5. For `k = 20`: `w'(20) = 19·18···1 = 19!` `≈ 1.216 × 10^17`. `20^19 ≈ 5.243 × 10^24`. Rate `≈ −4.31 × 10^7`.
6. With `tau = −2^{−23} ≈ −1.19 × 10^{−7}`: predicted move `= 2^{−23}·20^19/19! ≈ +5.14` (two decimal places). A change in the tenth significant digit of one coefficient is predicted to move the root 20 by about 5.
7. A predicted move of 5, when the neighbouring roots are 1 apart, means the straight-line prediction is no longer valid. It still tells you the truth that matters: the roots cannot be trusted. The computation below shows what really happens.

**In Python, line by line.**

<!-- run:079-06 -->
```python
import math

print("p(z) = (z - 1)^m: how far from the root can z be with |p(z)| = 1e-12 ?")
for m in (1, 2, 3, 4):
    error = (1e-12) ** (1 / m)
    print(f"   m = {m}: |z - 1| = {error:.1e}   check |p| = {error ** m:.1e}")

print("p(z) = c (z - 1) at z = 2: the root error is 1 for every c")
for c in (1.0, 1e-6, 1e-12):
    residual = abs(c * (2 - 1))
    d = abs(c) * 1 + abs(c) * 2                      # |a_0| + |a_1| |z|
    print(f"   c = {c:.0e}: |p(2)| = {residual:.0e}   eta_min = {residual / d:.4f}")

print("p(z) = z^2 - 2 near alpha = sqrt(2): the bound |z - alpha| <= 2 |p(z)| / |p'(alpha)|")
alpha = math.sqrt(2)
slope = 2 * alpha
radius = min(1.0, slope / 2)                         # B = |b_2| = 1, so R_f = min(1, |b_1| / 2)
print(f"   R_f = {radius:.4f}")
for z in (1.5, 1.42, 1.4143, 1.41421357):
    error = abs(z - alpha)
    bound = 2 * abs(z * z - 2) / slope
    print(f"   z = {z:<10}  error = {error:.3e}  bound = {bound:.3e}  ratio bound/error = {bound / error:.4f}")
```
<!-- out:079-06 -->
```text
p(z) = (z - 1)^m: how far from the root can z be with |p(z)| = 1e-12 ?
   m = 1: |z - 1| = 1.0e-12   check |p| = 1.0e-12
   m = 2: |z - 1| = 1.0e-06   check |p| = 1.0e-12
   m = 3: |z - 1| = 1.0e-04   check |p| = 1.0e-12
   m = 4: |z - 1| = 1.0e-03   check |p| = 1.0e-12
p(z) = c (z - 1) at z = 2: the root error is 1 for every c
   c = 1e+00: |p(2)| = 1e+00   eta_min = 0.3333
   c = 1e-06: |p(2)| = 1e-06   eta_min = 0.3333
   c = 1e-12: |p(2)| = 1e-12   eta_min = 0.3333
p(z) = z^2 - 2 near alpha = sqrt(2): the bound |z - alpha| <= 2 |p(z)| / |p'(alpha)|
   R_f = 1.0000
   z = 1.5         error = 8.579e-02  bound = 1.768e-01  ratio bound/error = 2.0607
   z = 1.42        error = 5.786e-03  bound = 1.160e-02  ratio bound/error = 2.0041
   z = 1.4143      error = 8.644e-05  bound = 1.729e-04  ratio bound/error = 2.0001
   z = 1.41421357  error = 7.627e-09  bound = 1.525e-08  ratio bound/error = 2.0000
```

- Block 1: for `(z − 1)^m` the residual is the error to the power `m`. A residual of `1e-12` goes with errors of `1e-12`, `1e-6`, `1e-4`, `1e-3`.
- Block 2: `c(z − 1)` at `z = 2`. The error is 1 for every `c`. The residual follows `c` down to `1e-12`. `eta_min` stays at `0.3333`.
- Block 3: the bound divided by the true error tends to `2.0000`: near the root, error is residual over slope almost exactly, and the bound is that times 2.

<!-- run:079-07 -->
```python
from fractions import Fraction

import sympy as sp

x = sp.symbols("x")
N = 20
p = sp.Poly(sp.prod([x - k for k in range(1, N + 1)]), x)          # roots 1, 2, ..., 20, exact integers
coefficients = p.all_coeffs()                                       # descending order, exact integers
a19 = coefficients[1]
print("coefficient of x^19:", a19, "   coefficient of x^0:", coefficients[-1])

tau = Fraction(-1, 2**23)                                           # change of the x^19 coefficient
print("change:", tau, "=", float(tau), "  relative to the coefficient:", float(abs(tau) / abs(a19)))

# First-order prediction for each root k:  -tau * k^19 / p'(k), with p'(k) = product of (k - j), j != k.
predicted = {}
for k in range(1, N + 1):
    slope = 1
    for j in range(1, N + 1):
        if j != k:
            slope *= (k - j)
    predicted[k] = -tau * Fraction(k**19, slope)

q = sp.Poly(p.as_expr() + sp.Rational(tau.numerator, tau.denominator) * x**19, x)
roots = sorted(q.nroots(n=30, maxsteps=400), key=lambda r: (sp.re(r), sp.im(r)))
print(" k   predicted move    perturbed roots, sorted (not matched)")
for k, r in zip(range(1, N + 1), roots):
    re, im = float(sp.re(r)), float(sp.im(r))
    actual = f"{re:.6f}" if abs(im) < 1e-20 else f"{re:.6f} {'+' if im > 0 else '-'} {abs(im):.6f}i"
    print(f"{k:2d}   {float(predicted[k]):+.3e}      {actual}")
print("number of roots that are no longer real:", sum(1 for r in roots if abs(sp.im(r)) > 1e-20))

small = Fraction(-1, 10**15)                                        # a much smaller change, same coefficient
q2 = sp.Poly(p.as_expr() + sp.Rational(small.numerator, small.denominator) * x**19, x)
roots2 = sorted(q2.nroots(n=40, maxsteps=400), key=lambda r: sp.re(r))
print("with the change -1e-15 instead:")
for k in (10, 15, 20):
    slope = 1
    for j in range(1, N + 1):
        if j != k:
            slope *= (k - j)
    first_order = float(-small * Fraction(k**19, slope))
    actual = float(sp.re(roots2[k - 1]) - k)
    print(f"   root {k}: predicted move {first_order:+.4e}   actual move {actual:+.4e}")
```
<!-- out:079-07 -->
```text
coefficient of x^19: -210    coefficient of x^0: 2432902008176640000
change: -1/8388608 = -1.1920928955078125e-07   relative to the coefficient: 5.676632835751489e-10
 k   predicted move    perturbed roots, sorted (not matched)
 1   -9.800e-25      1.000000
 2   +9.762e-18      2.000000
 3   -1.948e-13      3.000000
 4   +2.610e-10      4.000000
 5   -7.245e-08      5.000000
 6   +6.944e-06      6.000007
 7   -3.031e-04      6.999697
 8   +7.116e-03      8.007268
 9   -1.001e-01      8.917250
10   +9.053e-01      10.095266 - 0.643501i
11   -5.537e+00      10.095266 + 0.643501i
12   +2.366e+01      11.793634 - 1.652330i
13   -7.219e+01      11.793634 + 1.652330i
14   +1.589e+02      13.992358 - 2.518830i
15   -2.526e+02      13.992358 + 2.518830i
16   +2.870e+02      16.730737 - 2.812625i
17   -2.270e+02      16.730737 + 2.812625i
18   +1.187e+02      19.502439 - 1.940330i
19   -3.684e+01      19.502439 + 1.940330i
20   +5.138e+00      20.846908
number of roots that are no longer real: 10
with the change -1e-15 instead:
   root 10: predicted move +7.5941e-09   actual move +7.5941e-09
   root 15: predicted move -2.1191e-06   actual move -2.1191e-06
   root 20: predicted move +4.3100e-08   actual move +4.3100e-08

```

- The polynomial is built and solved with SymPy in exact rational arithmetic for the coefficients, and 30-digit arithmetic for the roots. Some expanded coefficients round in binary64, and the roots are highly sensitive to those changes. The constant `20! = 2432902008176640000` is exactly representable: it is `512·4751761734720000`, and the second factor is below `2^53`. In contrast, converting the coefficient of `x^7`, `−311333643161390640`, to binary64 changes it by `−16`. Decimal digit count alone does not decide exact representability.
- `change: −1/8388608` is `−2^{−23}`. Relative to `210` it is `5.7e-10`.
- Column 2 is the local first-order prediction for original root `k`. Column 3 independently lists the perturbed roots sorted by real part and then imaginary part. `zip` pairs the two lists for display; it does not track a labelled root through a collision.
- The sorted result contains seven real roots within `0.0004` of integers 1 to 7, then real roots near `8.007` and `8.917`. Ten entries form five complex pairs such as `16.730737 ± 2.812625i`. The last real root is near `20.847`. This describes the new multiset without a branch correspondence.
- The prediction for root 20 was `+5.1`; the largest real root in the new list is only about `0.85` above 20. The prediction for root 16 was `+287`. These are far outside the range where a straight-line prediction holds, as step 7 said.
- The last block uses a change of `−1e-15` instead. Now predicted and actual moves agree to all five printed digits. This checks the first-order approximation at that change size for those three roots; it does not establish a universal cutoff for all roots or perturbation directions.

**Picture.**

![Left: the complex plane with twenty circles on the real line at 1 to 20 and twenty crosses for the roots after the change; the crosses for roots 10 to 19 have left the real line in five pairs, up to about 2.8 above and below it. Right: a bar chart on a log scale of the sensitivity of each root, rising from 1e-17 at root 1 to above 1e9 near root 16.](../../figures/079_wilkinson.png)

How to read it. Left panel: each circle is an original root, each cross a root after the change. Where a cross sits on a circle, the root did not visibly move (roots 1 to 7). Crosses above and below the line are complex roots; they come in mirror pairs because the coefficients are real. Right panel: the vertical axis is logarithmic, so each gridline is a factor of 1000. The bar for root 16 is about `2.4e9`: multiplying by `1e-9` gives a first-order extrapolation of about `2.4`, which is too large compared with the unit root spacing to trust without a nonlinear check. The bar for root 1 is about `1e-17`: that root is almost immune.

![Three lines on log-log axes showing residual against error for multiplicity 1, 2 and 3. A horizontal line at residual 1e-12 crosses them at errors 1e-12, 1e-6 and 1e-4, each marked.](../../figures/079_residual_vs_error.png)

How to read it. Both axes are logarithmic. On such axes `residual = error^m` is a straight line of slope `m`. Follow the horizontal grey line (residual `1e-12`) to the right: it meets the `m = 1` line at error `1e-12`, the `m = 2` line at `1e-6` and the `m = 3` line at `1e-4`. Same residual, three very different errors.

**Common mistake.** Blaming the root finder. Nothing in the Wilkinson experiment used a poor algorithm; the roots were computed to 30 digits. The roots of the *changed* polynomial really are where the crosses are. Ill-conditioning belongs to the problem. No better algorithm applied to the same rounded coefficients can recover the lost information. The repair is to change the representation: keep the polynomial as a product of factors, or as a matrix whose eigenvalues are wanted, and never multiply it out.

**Why a researcher cares.** This is the reason numerical libraries find eigenvalues by QR iteration on the matrix (lesson [078](078_qr_eigenvalue_iteration_convergence_deflation_and_limits.md)) and not by forming the characteristic polynomial and solving it. It is also a model for a general research habit: before trusting an output, ask how much it would move if the inputs moved by their own uncertainty.

## 6. Newton's exact local quadratic theorem

For p'(z)≠0 define N(z)=z−p(z)/p'(z). It is the root of the affine local model p(z)+p'(z)(w−z). Replacing the polynomial by this first-order model motivates the step; it does not prove global convergence.

At a simple root alpha, use the translated coefficients above. Direct subtraction gives the exact error identity

`N(alpha+e)−alpha = [Σ_{j=2}^n (j−1)b_j e^j] / [b_1+Σ_{j=2}^n j b_j e^{j−1}]`.

The numerator comes from e p'(alpha+e)−p(alpha+e); the b_1 e terms cancel. Let

`E=Σ_{j=2}^n j|b_j|`, and `C=Σ_{j=2}^n (j−1)|b_j|`.

If C=0, all higher coefficients vanish, E=0 and a linear polynomial reaches alpha in one exact Newton step. If C>0, E>0 too. Choose

`R_N=min(1, |b_1|/(2E), |b_1|/(4C))`.

For |e|≤R_N, the derivative denominator has modulus at least |b_1|−E|e|≥|b_1|/2, and the numerator has modulus at most C|e|². Therefore

`|e_new|≤K |e|²`, where `K=2C/|b_1|`, and `|e_new|≤|e|/2`.

The radius is positive. Its disk is invariant, every needed derivative is nonzero, and induction gives |e_k|≤|e_0|/2^k→0. The stronger K|e_k|² bound is quadratic convergence. The derivative premise and exact arithmetic are part of the theorem. An exact root may stop immediately; a finite computed residual gate is a separately declared observation.

For p(z)=z²−2, alpha=sqrt(2), b_1=2sqrt(2), b_2=1, E=2 and C=1. The radius R_N=sqrt(2)/2 works. A real start 3/2 lies in that disk because 1<sqrt(2)<3/2 implies 0<3/2−sqrt(2)<1/2. The exact Newton map is (z+2/z)/2 for z≠0. Its first two values are 17/12 and 577/408; the error identity is e_new=e²/(2z).

### Step by step: Newton's method by hand, four steps, with a tangent line for each

This is the centre of the lesson, so it goes slowly. The goal is a number `x` with `x² − 2 = 0`, that is, the square root of 2.

**The affine model in the proof above.** Hold the current point `z` fixed and let `w` be a candidate for the next point. The model is `L(w) = p(z) + p'(z)(w−z) = [p(z)−p'(z)z] + p'(z)w`. *Affine* means a constant plus a term linear in the new input `w`. For `p(x) = x²−2` at `z = 1`, it is `L(w) = −1 + 2(w−1) = 2w−3`. Solving `L(w) = 0` gives `w = 3/2`. Say: "hold z fixed, vary w, and solve the line model for its zero".

**The words.** An *iteration* is a rule that turns one guess into the next; you apply it again and again. The guesses are called *iterates* and written `x_0, x_1, x_2, ...`. The *tangent line* to a curve at a point is the straight line through that point with the same slope as the curve there. *Newton's method* is the iteration: stand at the current guess, draw the tangent line to the graph, and take as the next guess the place where that line crosses the horizontal axis.

**Say it aloud.** Read `N(z) = z − p(z)/p'(z)` as "N of z equals z minus p of z over p prime of z". By meaning: "from the current guess, subtract the value divided by the slope". Read `x_{k+1} = x_k − p(x_k)/p'(x_k)` as "x sub k plus one equals x sub k minus p at x sub k over p prime at x sub k". Read `|e_new| ≤ K|e|²` as "the size of the new error is at most K times the square of the old error". By meaning: "inside the stated disk, an old error of one thousandth gives a new-error bound of K times one millionth". The constant `K` depends on the polynomial and the root; it need not be near 1. For `p(z) = z+100z²` at `alpha = 0`, the theorem gives `E = 200`, `C = 100`, `R_N = 1/400` and `K = 200`. The error `e = 1/1000` is inside that disk. Its next error is `100e²/(1+200e) = 1/12000`, below `K e² = 1/5000` but much larger than `e² = 1/1000000`.

**How to think about it.**

1. *Where does the formula come from?* The tangent line at `x_k` is `y = p(x_k) + p'(x_k)(x − x_k)`. Set `y = 0` and solve for `x`: `p'(x_k)(x − x_k) = −p(x_k)`, so `x = x_k − p(x_k)/p'(x_k)`. That is all of Newton's method.
2. *Why should it work?* Near the root the curve is close to its tangent line, so the line's crossing is close to the curve's crossing. The closer you are, the better the line fits, so the improvement speeds up.
3. *What is needed?* A slope that is not zero, because you divide by it; and a start close enough to a simple root, which is what the theorem's radius `R_N` makes precise.
4. *What would break it?* A zero slope, a start far from the root, or a repeated root. Sections 7 and 8 produce each failure.

**By hand, every step.** `p(x) = x² − 2`, `p'(x) = 2x`, start `x_0 = 1`. Every number is an exact fraction.

*Step 1, from `x_0 = 1`.*

1. Value: `p(1) = 1 − 2 = −1`.
2. Slope: `p'(1) = 2`.
3. Tangent line: `y = −1 + 2(x − 1)`. Set `y = 0`: `2(x − 1) = 1`, `x − 1 = 1/2`.
4. `x_1 = 1 + 1/2 = 3/2`.

*Step 2, from `x_1 = 3/2`.*

1. Value: `(3/2)² − 2 = 9/4 − 8/4 = 1/4`.
2. Slope: `2 · 3/2 = 3`.
3. Step: `−(1/4)/3 = −1/12`.
4. `x_2 = 3/2 − 1/12 = 18/12 − 1/12 = 17/12`.

*Step 3, from `x_2 = 17/12`.*

1. Value: `289/144 − 2 = 289/144 − 288/144 = 1/144`.
2. Slope: `2 · 17/12 = 17/6`.
3. Step: `−(1/144)/(17/6) = −(1/144)(6/17) = −6/2448 = −1/408`.
4. `x_3 = 17/12 − 1/408`. Common denominator: `408 = 12 · 34`, so `17/12 = 578/408`. `x_3 = 577/408`.

*Step 4, from `x_3 = 577/408`.*

1. Value: `577² = 332929` and `408² = 166464`, and `2 · 166464 = 332928`. So the value is `(332929 − 332928)/166464 = 1/166464`.
2. Slope: `2 · 577/408 = 577/204`.
3. Step: `−(1/166464)(204/577)`. Since `166464 = 204 · 816`, this is `−1/(816 · 577) = −1/470832`.
4. `x_4 = 577/408 − 1/470832`. Since `470832 = 408 · 1154`, `577/408 = 665858/470832`. So `x_4 = 665857/470832`.

As decimals: `1`, `1.5`, `1.41666...`, `1.4142156...`, `1.4142135623746...`. The true value is `1.4142135623730...`. The number of correct digits after the decimal point is 0, 0, 2, 5, 11.

A pattern to notice in the values: `−1, 1/4, 1/144, 1/166464`. From step 2 on, each value is the square of the step that produced it: `1/4 = (1/2)²`, `1/144 = (1/12)²`, `1/166464 = (1/408)²`. Reason: `p(x + s) = (x + s)² − 2 = p(x) + 2xs + s²`, and the Newton step `s` is chosen so that `p(x) + 2xs = 0`. What is left is `s²`. The tangent line removes everything except the second-order term.

**In Python, line by line.**

<!-- run:079-08 -->
```python
from fractions import Fraction

x = Fraction(1)                       # start
print(" k   x_k                p(x_k) = x_k^2 - 2      p'(x_k) = 2 x_k   step -p/p'")
for k in range(5):
    value = x * x - 2
    slope = 2 * x
    step = -value / slope
    print(f"{k:2d}   {str(x):<18} {str(value):<23} {str(slope):<17} {step}")
    x = x + step

print("x_4 as a decimal:", f"{float(Fraction(665857, 470832)):.15f}")
print("sqrt(2) to 15 places: 1.414213562373095")
```
<!-- out:079-08 -->
```text
 k   x_k                p(x_k) = x_k^2 - 2      p'(x_k) = 2 x_k   step -p/p'
 0   1                  -1                      2                 1/2
 1   3/2                1/4                     3                 -1/12
 2   17/12              1/144                   17/6              -1/408
 3   577/408            1/166464                577/204           -1/470832
 4   665857/470832      1/221682772224          665857/235416     -1/627013566048
x_4 as a decimal: 1.414213562374690
sqrt(2) to 15 places: 1.414213562373095
```

- `x = Fraction(1)` is the start, kept as an exact fraction.
- Inside the loop, `value`, `slope` and `step` are sub-steps 1, 2, 3 above; `x = x + step` is sub-step 4.
- Rows 0 to 3 of the output are the four steps done by hand. Row 4 shows the value at `x_4`, `1/221682772224`, which is `(1/470832)²`.
- `x_4` as a decimal agrees with `sqrt(2)` in the first 11 places after the point.

**Picture.**

![Four panels. Each shows the curve y = x squared minus 2, a dashed tangent line at the current iterate, a square where the tangent crosses the horizontal axis, and a star at the root. Panel 1 covers 0.8 to 1.7 and the curve bends visibly away from the tangent. Panels 2 to 4 zoom in by large factors; in panels 3 and 4 the curve and the tangent cannot be told apart and the square sits on the star.](../../figures/079_tangent_steps.png)

**Moving picture.** [Newton’s tangents: four steps and two failures](../../viz/pages/079_newton_method.html) It follows the four tangents for p(x) = x² − 2 from x₀ = 1 to x₄ = 665857/470832. It also shows a long step from 0.05, the cubic cycle 0 → 1 → 0, and a zero derivative that prevents a step. Open the file in a browser (double-click it; it needs no server and no internet). It has 8 steps with a line to say aloud at each, sliders for the starting point and iteration count, a polynomial selector, 2 questions to answer before you look, and a Python program that prints the same numbers. First compute the tangent at x₀ = 1 and find its axis crossing by hand.

How to read it. In each panel find the round dot: the point on the curve above the current iterate (marked on the axis by a short vertical bar). The dashed line through it is the tangent. Follow the dashed line to the horizontal axis; the square there is the next iterate. The star is the true root. In panel 1 the square (at 1.5) is well to the right of the star: the curve bends upward away from its tangent, so the tangent crosses late. Look at the horizontal scales: panel 1 spans about 0.9, panel 4 spans about 0.0000035. Each panel is a zoom into the previous one, and at each zoom the curve looks straighter. That is why the method accelerates.

**Measuring the speed: correct digits roughly double.** Define the number of correct digits as `−log10(error)`: an error of `0.001` is 3 correct digits. *Bisection* is the comparison method (lessons [037](../05_calculus/037_real_numbers_sequences_and_completeness.md) and [038](../05_calculus/038_limits_and_continuity.md)): keep an interval that contains the root because `p` changes sign across it, and halve it at each step. Its error bound halves each time. That is called *linear convergence*: the error is multiplied by a fixed factor per step. *Quadratic convergence* means the new error is about a constant times the square of the old error.

<!-- run:079-09 -->
```python
from decimal import Decimal, getcontext
from fractions import Fraction

getcontext().prec = 120                            # work with 120 significant decimal digits
ROOT = Decimal(2).sqrt()                           # sqrt(2) correct to about 120 digits


def digits(error):
    """Correct decimal digits after the point for a given error: -log10(error)."""
    return float(-Decimal(error.numerator / Decimal(error.denominator)).log10())


def error_of(approx):
    return abs(Decimal(approx.numerator) / Decimal(approx.denominator) - ROOT)


newton = Fraction(1)
low, high = Fraction(1), Fraction(2)               # bisection bracket: p(1) < 0 < p(2)
print(" k   Newton x_k                 Newton digits  gain    bisection bracket half-width  digits  gain")
old_n = float(-error_of(newton).log10())
old_b = digits((high - low) / 2)
print(f"{0:2d}   {str(newton):<24} {old_n:11.2f}           {str((high - low) / 2):<28} {old_b:6.2f}")
for k in range(1, 8):
    newton = (newton + 2 / newton) / 2             # Newton step for x^2 - 2
    mid = (low + high) / 2
    if mid * mid - 2 < 0:                          # sign of p at the midpoint: the root is in the upper half
        low = mid
    else:
        high = mid
    now_n, now_b = float(-error_of(newton).log10()), digits((high - low) / 2)
    shown = str(newton) if k <= 4 else f"numerator has {len(str(newton.numerator))} digits"
    print(f"{k:2d}   {shown:<24} {now_n:11.2f}   x{now_n / old_n:4.2f}   {str((high - low) / 2):<28} {now_b:6.2f}  +{now_b - old_b:.3f}")
    old_n, old_b = now_n, now_b
print("bisection steps for 97 guaranteed digits at 0.301 digits per step:", round(97 / 0.30103))
```
<!-- out:079-09 -->
```text
 k   Newton x_k                 Newton digits  gain    bisection bracket half-width  digits  gain
 0   1                               0.38           1/2                            0.30
 1   3/2                             1.07   x2.79   1/4                            0.60  +0.301
 2   17/12                           2.61   x2.45   1/8                            0.90  +0.301
 3   577/408                         5.67   x2.17   1/16                           1.20  +0.301
 4   665857/470832                  11.80   x2.08   1/32                           1.51  +0.301
 5   numerator has 12 digits        24.05   x2.04   1/64                           1.81  +0.301
 6   numerator has 25 digits        48.54   x2.02   1/128                          2.11  +0.301
 7   numerator has 49 digits        97.54   x2.01   1/256                          2.41  +0.301
bisection steps for 97 guaranteed digits at 0.301 digits per step: 322
```

- The Newton iterates are exact fractions; the error is measured against `sqrt(2)` computed to 120 digits with the `decimal` module.
- Column "Newton digits": `0.38, 1.07, 2.61, 5.67, 11.80, 24.05, 48.54, 97.54`. Column "gain" is each entry divided by the one before: `×2.79, ×2.45, ×2.17, ×2.08, ×2.04, ×2.02, ×2.01`. It settles at 2. The digits double.
- The bisection column is the guaranteed half-width of the bracket: `1/2, 1/4, ...`. Its digit count grows by a fixed `+0.301` per step, which is `log10(2)`.
- The last line: to guarantee 97 digits, bisection needs 322 steps. Newton needed 7.

Why doubling? The theorem says `|e_new| ≤ K|e|²`. Take `−log10` of both sides: `digits_new ≥ 2 · digits_old − log10(K)`. For this polynomial the exact identity is `e_new = e²/(2x)`, so the exact ratio `e_new/e² = 1/(2x)` tends to `1/(2 sqrt(2)) ≈ 0.3536`. This limiting ratio adds `log10(2 sqrt(2)) ≈ 0.4515` to twice the old digit count. The theorem instead uses the uniform sufficient bound `K = 1/sqrt(2) ≈ 0.7071`, which guarantees an additive term `−log10(K) ≈ 0.1505`. The displayed decimals keep four places. Check on the table: `2 × 5.67 + 0.45 = 11.79`, against the measured `11.80`.

![Two panels plotting log10 of the error against the step number. Newton on a simple root and the modified step on a double root curve steeply downward, passing 1e-16 between steps 4 and 5. At step 7 their errors are about 2.89e-98 and 3.51e-94, respectively. Bisection and ordinary Newton on a double root are nearly flat straight lines reaching about 1e-2.5 at step 8.](../../figures/079_newton_vs_bisection.png)

How to read it. The vertical axis is the logarithm of the error, so going down by 1 is one more correct digit. A method that multiplies the error by a fixed factor draws a straight line: bisection (squares, dashed) goes down by `0.301` per step. Newton on `x² − 2` (circles, solid) bends downward: each drop is twice the last. The left panel shows the whole range; the right panel zooms on the first 16 digits, the range a float can hold. The other two curves belong to section 7.

**Common mistake.** Expecting the doubling from the first step. From `x_0 = 1` the first two gains were `×2.79` and `×2.45` on less than one digit; the promise `|e_new| ≤ K|e|²` is useful only once `K|e|` is below 1. Far from the root there is no promise at all (section 8). The repair in practice is to pair Newton with a safe method: use a bracket or a step-size limit until the iterates are close, then let Newton finish.

**Why a researcher cares: Newton's method as "minimise the second-order model".** In machine learning the task is usually to *minimise* a loss `f(w)`, not to find a root. At a minimum of a smooth function the slope is zero, so minimising `f` means finding a root of `f'`. Apply Newton's method to `f'`: `w_new = w − f'(w)/f''(w)`. There is a second way to see the same formula. The *second-order Taylor model* of `f` at `w` (lesson [042](../05_calculus/042_mean_value_and_taylor_theorems.md)) is the parabola `m(s) = f(w) + g·s + ½·h·s²` with `g = f'(w)` (slope) and `h = f''(w)` (curvature). If `h > 0` the parabola has a lowest point, where its own slope `g + h·s` is zero: `s = −g/h`. So one Newton step is "replace the function by the parabola that matches its value, slope and curvature, and jump to the bottom of the parabola". Root-finding Newton uses a first-order model (a line) of `p`; minimising Newton uses a second-order model (a parabola) of `f`; they are the same step because the line is the model of `f'`.

With many parameters, `g` becomes the *gradient* (the list of all partial slopes), `h` becomes the *Hessian* matrix `H` (all second partial derivatives, lesson [047](../05_calculus/047_hessians_extrema_and_the_spectral_theorem.md)), and the step solves the linear system `H s = −g`. *Gradient descent* is the *first-order* method: it uses only `g` and moves by `−(step size)·g` (lesson [048](../05_calculus/048_convexity_smoothness_and_gradient_descent.md)).

<!-- run:079-15 -->
```python
import math


def f(w):
    return math.exp(w) - 2 * w          # a loss in one variable; its minimum is at w = ln 2


def df(w):
    return math.exp(w) - 2


def d2f(w):
    return math.exp(w)


w = 2.0
g, h = df(w), d2f(w)
newton_step = -g / h
print(f"at w = {w}: slope g = {g:.6f}, curvature h = {h:.6f}, Newton step -g/h = {newton_step:.6f}")

# The quadratic model m(s) = f(w) + g s + (1/2) h s^2, searched on a fine grid of steps s.
best_s = min((k / 10000 for k in range(-20000, 20001)), key=lambda s: f(w) + g * s + 0.5 * h * s * s)
print(f"step that minimizes the quadratic model, by grid search: {best_s:.4f}")

target = math.log(2)
w_newton, w_gd = 2.0, 2.0
print(" k   Newton error   gradient descent error (step size 0.1)")
for k in range(1, 7):
    w_newton = w_newton - df(w_newton) / d2f(w_newton)
    w_gd = w_gd - 0.1 * df(w_gd)
    print(f"{k:2d}   {abs(w_newton - target):.3e}      {abs(w_gd - target):.3e}")

n = 1_000_000
hessian_entries = n * n
elimination = (n - 1) * n * (2 * n - 1) // 6        # sum of (n - k)^2 for k = 1 .. n-1
print(f"n = {n:,} parameters")
print(f"   gradient: {n:,} numbers = {4 * n / 1e6:.0f} MB in 32-bit floats")
print(f"   Hessian: {hessian_entries:,} numbers = {4 * hessian_entries / 1e12:.0f} TB in 32-bit floats")
print(f"   elimination to solve H s = -g: about {elimination:.3e} multiply-subtract operations")
print(f"   at an assumed 1e12 operations per second: {elimination / 1e12 / 86400:.1f} days for one Newton step")
print(f"   ratio of that count to the n numbers of one gradient: {elimination / n:.3e}")
```
<!-- out:079-15 -->
```text
at w = 2.0: slope g = 5.389056, curvature h = 7.389056, Newton step -g/h = -0.729329
step that minimizes the quadratic model, by grid search: -0.7293
 k   Newton error   gradient descent error (step size 0.1)
 1   5.775e-01      7.679e-01
 2   1.388e-01      5.369e-01
 3   9.203e-03      3.947e-01
 4   4.222e-05      2.979e-01
 5   8.913e-10      2.285e-01
 6   0.000e+00      1.772e-01
n = 1,000,000 parameters
   gradient: 1,000,000 numbers = 4 MB in 32-bit floats
   Hessian: 1,000,000,000,000 numbers = 4 TB in 32-bit floats
   elimination to solve H s = -g: about 3.333e+17 multiply-subtract operations
   at an assumed 1e12 operations per second: 3.9 days for one Newton step
   ratio of that count to the n numbers of one gradient: 3.333e+11
```

- `f(w) = e^w − 2w` has its minimum where `e^w = 2`, at `w = ln 2`.
- Line 1: at `w = 2` the slope is `5.389`, the curvature `7.389`, and `−g/h = −0.7293`.
- Line 2: a direct search over a fine grid of steps finds the lowest point of the parabola at `−0.7293`. The two descriptions of the Newton step agree.
- The table: Newton's error goes `5.8e-01, 1.4e-01, 9.2e-03, 4.2e-05, 8.9e-10, 0`: roughly a constant times the old error squared once it is small. The final printed zero is a floating-point observation. Gradient descent with step size `0.1` multiplies its error by a factor between `0.70` and `0.78` each step and is at `1.8e-01` after six steps.
- The cost block counts what a Newton step needs for a model with `n = 1,000,000` parameters. The gradient is `n` numbers: 4 megabytes in 32-bit floats. The Hessian is `n² = 10^12` numbers: 4 terabytes. Solving `H s = −g` by elimination takes about `n³/3 ≈ 3.3 × 10^17` multiply-subtract operations. At a rate of `10^12` operations per second, which is an assumption made for the arithmetic and not a measurement of any machine, that is `3.9` days for one step.

That count is why deep learning mostly uses first-order methods. A million parameters is small by current standards, and the cost grows with the square and the cube of `n`. Martens (2010) states the same reason: Newton's method "is impractical on large models due to the quadratic relationship between the size of the Hessian and the number of parameters". There are further reasons that the count does not show: the loss is not convex, so `H` can have negative curvature and the parabola may have no lowest point; and gradients come from small random batches, so `g` and `H` are noisy. The research response has been to keep the idea and cut the cost: products `H d` with one vector cost about as much as one more gradient (the basis of Hessian-free optimisation), and structured approximations of curvature such as K-FAC (Kronecker-factored Approximate Curvature). Adam's per-parameter step size can be read as a very cheap diagonal rescaling, though it is built from squared gradients and not from second derivatives.

**The Kronecker product.** For matrices `A` and `B`, `A ⊗ B` replaces each entry `A_ij` by the whole block `A_ij B`. Read it as "A Kronecker B"; by meaning, "make a grid of scaled copies of B". With `A = [[1, 2], [0, 3]]` and `B = [[4, 0], [0, 5]]`, the block rows are `[B, 2B]` and `[0B, 3B]`. Each block is 2 by 2, so the result is 4 by 4. The official NumPy definition calls these "blocks of the second array scaled by the first" (source 12).

<!-- run:079-22 -->
```python
import numpy as np

A = np.array([[1, 2], [0, 3]])
B = np.array([[4, 0], [0, 5]])
print(np.kron(A, B))
```
<!-- out:079-22 -->
```text
[[ 4  0  8  0]
 [ 0  5  0 10]
 [ 0  0 12  0]
 [ 0  0  0 15]]
```

`import numpy as np` loads NumPy. The assignments to `A` and `B` build the two matrices. `np.kron(A, B)` builds the block matrix, and `print` displays its rows. Locate `2B` in the upper-right block and `3B` in the lower-right block. K-FAC uses products of this form to approximate large curvature blocks using smaller factors; this example teaches the product, not how those factors are estimated.

In this course, [tutorial/18_optimization_deep_dive.md](../../../tutorial/18_optimization_deep_dive.md) does not present Newton's method. Its closest material is section 18.2, the toy loss with curvatures 1 and 100 where one step size cannot suit both directions, and section 18.3 (c) and (d), where Adagrad, RMSProp and Adam give each parameter its own step size. Read those two with this question in mind: "which part of the Newton step `−g/h` is this optimiser imitating, and what did it give up to stay cheap?". The second-order Taylor model with many parameters is in [tutorial/00_math_foundations_3_calculus_optimization.md](../../../tutorial/00_math_foundations_3_calculus_optimization.md), sections 21 and 22.

![The loss curve e to the w minus 2w, its tangent line at w = 2, and the parabola that matches value, slope and curvature there. A square marks the bottom of the parabola at w = 1.27; a star marks the true minimum at w = 0.693.](../../figures/079_quadratic_model.png)

How to read it. The black dot is the current point. The dotted straight line is the first-order model: it has no lowest point, so by itself it cannot say how far to move; gradient descent must be given a step size. The dashed parabola is the second-order model: it has a bottom (the square), and Newton jumps there. The square is not at the star: one step is not enough because the true curve is not a parabola. The next step builds a new parabola at `w = 1.27`.

## 7. Multiplicity changes the rate

Let p(z)=(z−alpha)^m g(z), where m≥2 and g(alpha)≠0. For e=z−alpha≠0,

`p'(z)=e^{m−1}[m g(z)+e g'(z)]`.

Where this derivative is nonzero, ordinary Newton gives

`e_new=e · [(m−1)g(z)+e g'(z)]/[m g(z)+e g'(z)]`.

As z→alpha through nonroot points, the bracket tends to (m−1)/m. Thus the local leading factor is linear rather than quadratic. At e=0, stop as an exact root before requesting the generally zero derivative.

Here is an explicit local invariant disk. Write g(alpha+e)=h_0+Σ_{l=1}^s h_l e^l with h_0≠0, and put

`G=Σ_{l=1}^s |h_l|`, `J=Σ_{l=1}^s l|h_l|`.

If G=J=0, g is constant and the recurrence is exactly e_new=(1−1/m)e everywhere except the terminal root. Otherwise choose

`R_m=min(1, |h_0|/(2G), |h_0|/(8J))`.

For |e|≤R_m, |g|≥|h_0|/2 and |g'|≤J. Therefore t=e g'/g satisfies |t|≤1/4. The shifted scalar m+t has modulus at least m−1/4>0; for e≠0 the derivative is nonzero. The exact error ratio satisfies

`|e_new/e|=|(m−1+t)/(m+t)|≤(m−3/4)/(m−1/4)=(4m−3)/(4m−1)<1`.

The last inequality used the triangle bound on the numerator and reverse triangle bound on the denominator. This proves an invariant convergent local disk and the limiting factor (m−1)/m, including complex errors. No global basin theorem follows.

If the multiplicity m is **known exactly**, the modified step N_m(z)=z−m p(z)/p'(z) has

`e_new=e² g'(z)/[m g(z)+e g'(z)]`.

In the same disk,

`|e_new|≤[2J/(|h_0|(m−1/4))]|e|²`.

Also |e_new/e|=|t/(m+t)|≤1/(4m−1)<1, proving invariance and quadratic convergence. For constant g, the modified step reaches alpha in one exact step. Guessing multiplicity from a rounded plot or derivative is not this premise.

### Step by step: a repeated root slows Newton's method to a crawl, and the repair

**The words.** A root of multiplicity `m ≥ 2` is called a *multiple* or *repeated* root. Write `p(z) = (z − alpha)^m g(z)` where `g(alpha) ≠ 0`: all the copies of the factor are pulled out in front, and `g` is what remains.

**Say it aloud.** Read `e_new = e · [(m−1)g + e g'] / [m g + e g']` as "e new equals e times the fraction: m minus one times g, plus e g prime, over m g plus e g prime". By meaning: "the new error is the old error times a factor close to m minus one over m". For a double root say: "near the root each step removes about half of the error".

**How to think about it.**

1. *Why linear and not quadratic?* At a repeated root the slope is zero at the root. Newton divides the value by the slope. Near the root both are tiny: value like `e^m`, slope like `m e^{m−1}`. The quotient is about `e/m`. The step removes `1/m` of the error and leaves `(m−1)/m` of it.
2. *What is the picture?* For a real polynomial at a real root, even multiplicity means touching without crossing; odd multiplicity means crossing with zero derivative when `m ≥ 3`. For example, `(x−1)³` has opposite signs at `1−h` and `1+h` for `h > 0`. For `m = 2`, a nearby tangent crosses approximately halfway to the root; the fraction tends to one half as the point approaches it.
3. *What repairs it?* If the step `e/m` is `m` times too short, multiply it by `m`. The modified step `z − m·p(z)/p'(z)` is quadratic again. It needs the true `m`.
4. *What would break the repair?* A wrong `m`. Using `m = 2` at a simple root doubles a step that was already right and overshoots.

**By hand, every step.** `p(z) = (z − 1)²(z + 1) = z³ − z² − z + 1`, so `p'(z) = 3z² − 2z − 1`. Double root at 1, so `m = 2` and `g(z) = z + 1`. Start `z = 2`, error `e = 1`.

1. `p(2) = 8 − 4 − 2 + 1 = 3`. Check with the factored form: `(1)²(3) = 3`.
2. `p'(2) = 12 − 4 − 1 = 7`.
3. Ordinary Newton: `2 − 3/7 = 11/7`. New error `11/7 − 1 = 4/7 ≈ 0.571`. Ratio to the old error: `0.571`.
4. The formula predicts the same: `[(m−1)g + e g']/[m g + e g'] = [(1)(3) + (1)(1)]/[(2)(3) + (1)(1)] = 4/7`.
5. Modified step: `2 − 2·(3/7) = 8/7`. New error `1/7 ≈ 0.143`.
6. Limits as the error shrinks: ordinary ratio `→ (m−1)/m = 1/2`. Modified: `e_new/e² → g'(1)/(m g(1)) = 1/(2·2) = 1/4`.

**In Python, line by line.**

<!-- run:079-10 -->
```python
from fractions import Fraction


def p(z):            # (z - 1)^2 (z + 1) = z^3 - z^2 - z + 1 : double root at 1, simple root at -1
    return z**3 - z**2 - z + 1


def dp(z):
    return 3 * z**2 - 2 * z - 1


print("ordinary Newton from 2            modified step (m = 2) from 2")
print(" k   error            ratio        error                    error / old error^2")
z_plain, z_mod = Fraction(2), Fraction(2)
for k in range(6):
    e_plain, e_mod = z_plain - 1, z_mod - 1
    new_plain = z_plain - p(z_plain) / dp(z_plain)
    line = f"{k:2d}   {float(e_plain):.6e}   {float((new_plain - 1) / e_plain):.6f}"
    if e_mod != 0:
        new_mod = z_mod - 2 * p(z_mod) / dp(z_mod)
        line += f"     {float(e_mod):.6e}             {float((new_mod - 1) / e_mod**2):.6f}"
        z_mod = new_mod
    else:
        line += "     0 (exact root: stop before 0/0)"
    print(line)
    z_plain = new_plain
print("limits predicted by the lesson: ratio (m-1)/m = 0.5;  g'(1)/(m g(1)) = 1/(2*2) = 0.25")
```
<!-- out:079-10 -->
```text
ordinary Newton from 2            modified step (m = 2) from 2
 k   error            ratio        error                    error / old error^2
 0   1.000000e+00   0.571429     1.000000e+00             0.142857
 1   5.714286e-01   0.550000     1.428571e-01             0.225806
 2   3.142857e-01   0.531792     4.608295e-03             0.249139
 3   1.671346e-01   0.518565     5.290809e-06             0.249999
 4   8.667011e-02   0.510173     6.998138e-12             0.250000
 5   4.421671e-02   0.505350     1.224348e-23             0.250000
limits predicted by the lesson: ratio (m-1)/m = 0.5;  g'(1)/(m g(1)) = 1/(2*2) = 0.25
```

- `p` and `dp` are the polynomial and its derivative, in exact fractions.
- Left half: the ordinary step. The ratio column goes `0.571, 0.550, 0.532, 0.519, 0.510, 0.505`: toward `0.5`, as step 6 says. After five steps the error is still `0.044`.
- Right half: the modified step with `m = 2`. The errors go `1, 1.4e-01, 4.6e-03, 5.3e-06, 7.0e-12, 1.2e-23`. The last column, new error over old error squared, settles at `0.250000`.
- The code tests `e_mod != 0` before taking a step: at the exact root both `p` and `p'` are zero and the quotient would be `0/0`.

**Picture.** Look again at the figure in section 6 with the four curves. The triangles (ordinary Newton on this double root) approach a straight line beside bisection: their error factor tends to `1/2`. Here the exact ratio is `(2+2e)/(4+3e)`, with `e = z−1`; at `e = 1` it is `4/7 ≈ 0.571429`, not `1/2`. The diamonds (modified step) curve down beside the Newton curve for a simple root.

**Common mistake.** Seeing slow, steady convergence of Newton's method and concluding that the code is wrong or that more steps are all that is needed. An error ratio tending to `1/2`, `2/3` or `3/4` is consistent with multiplicity 2, 3 or 4; it does not prove that multiplicity. Independent coefficient perturbations of size `u` can displace a double root by order `sqrt(u)`. That sensitivity is not an absolute precision limit when coefficients are exact or the factorization is retained. Section 10's eight-step cap on `(z−1)²` only shows insufficient iterations: the error is still `1/256`. With the factored update `z_new = 1 + (z−1)/2`, binary64 reaches exactly `1.0` from `2.0` after 53 updates in the check below.

<!-- run:079-21 -->
```python
z = 2.0
steps = 0
while z != 1.0 and steps < 100:
    z = 1.0 + (z - 1.0) / 2
    steps += 1
print("factored double-root update: steps", steps, "last point", z)
```
<!-- out:079-21 -->
```text
factored double-root update: steps 53 last point 1.0
```

`z−1` is the current error; the update halves it before adding 1. This special representation preserves information that expanded evaluation can lose. It does not remove sensitivity to independently perturbed coefficients.

**Why a researcher cares.** Flat directions in a loss behave like repeated roots of the gradient: the curvature vanishes where the slope vanishes, and both first- and second-order methods lose their usual rates. When you see a method converge at an unexpectedly slow but steady rate, measure the ratio of successive errors or steps. The value of that ratio is a diagnosis.

## 8. Global failure is compatible with root existence

For p(z)=z³−2z+2, p(0)=2, p'(0)=−2, p(1)=1 and p'(1)=1. Exact Newton sends 0→1→0 and repeats forever. Neither point is a root. A small step or stable-looking plot is not a root certificate.

For p(z)=z³−1 at z=0, p(0)=−1 but p'(0)=0. There is no Newton step. Dividing by zero, returning the old point as converged or substituting another method silently would change the contract. The accepted existence theorem still guarantees three complex roots with multiplicities. It says nothing about this start's Newton trajectory.

For p(z)=(z−1)^m, ordinary Newton satisfies z_new−1=(1−1/m)(z−1) exactly for z≠1. A tiny residual can coexist with a substantially larger root error; the iteration's rate and the residual-to-error interpretation both reflect multiplicity.

### Step by step: making Newton's method fail on purpose, and a map of which start reaches which root

The theorem of section 6 is local: it promises convergence only from inside a disk around a simple root. This part produces, for real, what can happen outside that disk.

**The words.** A *cycle* is a set of points that the iteration visits again and again in the same order, for ever. The *basin* of a root is the set of starts whose iterates converge to that root, including starts that terminate at an exact root. Convergence need not mean arrival after finitely many steps. For `x²−2` from `1`, every exact iterate is rational, so none equals the irrational `sqrt(2)`. Yet `|1−sqrt(2)| = sqrt(2)−1 < sqrt(2)/2 = R_N`, so section 6 proves convergence: this start is in the basin. The *complex plane* is the picture of complex numbers as points: the number `x + iy` is the point `(x, y)` (lesson [018](../02_algebra/018_complex_numbers_and_rotations.md)). Newton's formula works unchanged for complex numbers.

**Say it aloud.** Read `0 → 1 → 0` as "zero goes to one goes to zero". Read `p'(0) = 0` as "p prime at zero is zero"; by meaning, "the tangent line at zero is horizontal and never meets the axis".

**How to think about it.**

1. *What is the worst that a tangent line can do?* Be horizontal. Then it never crosses the axis and there is no next iterate. That is the zero-derivative failure.
2. *What is the next worst?* Cross the axis somewhere unhelpful, from which the next tangent sends you back. That is a cycle.
3. *What does "far start" mean?* Far enough that the tangent line is a poor model of the curve. The result depends on the function: for `x² − 2` a far start is slow but safe; for `arctan` it is fatal.
4. *What is the right response in code?* Name each outcome. Refuse a zero derivative. Cap the number of steps and call the capped run "unresolved", not "converged".

**By hand, every step.** The cycle, `p(z) = z³ − 2z + 2`, `p'(z) = 3z² − 2`, start `0`.

1. `p(0) = 2`, `p'(0) = −2`. Step: `−2/(−2) = +1`. New point `0 + 1 = 1`.
2. `p(1) = 1 − 2 + 2 = 1`, `p'(1) = 3 − 2 = 1`. Step: `−1/1 = −1`. New point `1 − 1 = 0`.
3. Back at the start. The same two steps repeat for ever. `p(0) = 2` and `p(1) = 1`: neither is a root. The real root is near `−1.769`.

The zero derivative, `p(z) = z³ − 1`, start `0`: `p(0) = −1`, `p'(0) = 3·0² = 0`. The step would be `1/0`. There is no step.

The far start, `p(x) = x² − 2` from `x = 1,000,000`: the Newton map is `(x + 2/x)/2`. When `x` is huge, `2/x` is negligible and the map is close to `x/2`. So the first steps halve: `500000, 250000, ...`. Halving from `10^6` down to about 1 takes about `log2(10^6) ≈ 20` steps. Only then does the fast phase start.

**In Python, line by line.**

<!-- run:079-11 -->
```python
import math
from fractions import Fraction


def newton(p, dp, x, steps):
    """Newton steps; test the value before the slope. Fractions give exact arithmetic, floats do not."""
    path = [x]
    for _ in range(steps):
        value = p(x)
        if value == 0:             # exact root with Fractions; computed zero with floats
            break
        slope = dp(x)
        if slope == 0:
            path.append("refused: derivative is zero")
            break
        x = x - value / slope
        path.append(x)
    return path


print("1. zero derivative: p = z^3 - 1 from 0")
print("  ", [str(v) for v in newton(lambda z: z**3 - 1, lambda z: 3 * z**2, Fraction(0), 5)])
try:
    Fraction(0) - (Fraction(0)**3 - 1) / (3 * Fraction(0)**2)
except ZeroDivisionError as e:
    print("   without the refusal:", type(e).__name__, "-", e)

print("1b. terminal multiple root: p = (z - 1)^2 from 1")
print("  ", [str(v) for v in newton(lambda z: (z - 1)**2, lambda z: 2 * (z - 1), Fraction(1), 5)])

print("2. a cycle: p = z^3 - 2z + 2 from 0")
cubic, dcubic = (lambda z: z**3 - 2 * z + 2), (lambda z: 3 * z**2 - 2)
print("  ", [str(v) for v in newton(cubic, dcubic, Fraction(0), 6)])
print("   p(0) =", cubic(0), " p(1) =", cubic(1), ": neither point is a root")
near = newton(cubic, dcubic, 0.01, 60)
print("   from 0.01 (floats), iterates 55 to 60:", [f"{v:.6f}" for v in near[55:]])

print("3. a far start: p = x^2 - 2 from 1,000,000")
x, k = 1e6, 0
while abs(x * x - 2) > 1e-12 and k < 100:
    x = x - (x * x - 2) / (2 * x)
    k += 1
    if k <= 3 or k >= 20:
        print(f"   step {k:2d}: x = {x:.10g}")
print("   steps used:", k)

print("4. a far start that diverges: f(x) = arctan(x), root at 0")
for start in (1.0, 1.5):
    x = start
    path = [x]
    for _ in range(5):
        x = x - math.atan(x) * (1 + x * x)           # f'(x) = 1/(1 + x^2)
        path.append(x)
    print(f"   from {start}:", [f"{v:.4g}" for v in path])
```
<!-- out:079-11 -->
```text
1. zero derivative: p = z^3 - 1 from 0
   ['0', 'refused: derivative is zero']
   without the refusal: ZeroDivisionError - Fraction(1, 0)
1b. terminal multiple root: p = (z - 1)^2 from 1
   ['1']
2. a cycle: p = z^3 - 2z + 2 from 0
   ['0', '1', '0', '1', '0', '1', '0']
   p(0) = 2  p(1) = 1 : neither point is a root
   from 0.01 (floats), iterates 55 to 60: ['1.000000', '0.000000', '1.000000', '0.000000', '1.000000', '0.000000']
3. a far start: p = x^2 - 2 from 1,000,000
   step  1: x = 500000
   step  2: x = 250000
   step  3: x = 125000
   step 20: x = 1.567843682
   step 21: x = 1.421740529
   step 22: x = 1.414233487
   step 23: x = 1.414213563
   step 24: x = 1.414213562
   steps used: 24
4. a far start that diverges: f(x) = arctan(x), root at 0
   from 1.0: ['1', '-0.5708', '0.1169', '-0.001061', '7.963e-10', '0']
   from 1.5: ['1.5', '-1.694', '2.321', '-5.114', '32.3', '-1575']
```

- Block 1: the function evaluates `value = p(x)` first and stops if it is zero. Only a nonzero value reaches the zero-slope refusal. Without that refusal, `Fraction` raises `ZeroDivisionError`. Block 1b starts at an exact multiple root: the path contains only `1`, and no derivative or quotient is requested. With floats, a zero value is only a computed zero residual, as section 10 explains.
- Block 2: exact fractions give `0, 1, 0, 1, ...`. The float run from `0.01` prints alternating `1.000000` and `0.000000` after 55 steps. This is one rounded trajectory. The argument below proves attraction for sufficiently close real starts.
- Block 3: 24 steps from a million. Steps 1 to 3 halve. Steps 20 to 24 show the fast phase: `1.5678, 1.4217, 1.414233, 1.414213563, 1.414213562`.
- Block 4: `arctan(x)` is not a polynomial; it is used because its graph flattens far from its root at 0. From `1.0` the iterates shrink quickly to 0. From `1.5` they alternate in sign and grow: `1.5, −1.694, 2.321, −5.114, 32.3, −1575`.

**Why nearby real starts approach the cycle.** Write `F = N ∘ N`, meaning two Newton steps. First differentiate `N(x) = x−p(x)/p'(x)` by the quotient rule: `N'(x) = p(x)p''(x)/[p'(x)]²`. For this cubic, `p''(x) = 6x`, so `N'(0) = 0` and `N'(1) = 6`. The chain rule gives `F'(0) = N'(N(0))N'(0) = 6·0 = 0`, and `F(0) = 0`. Both steps are defined near 0 because `p'(0) = −2` and `p'(1) = 1` are nonzero. By continuity of `F'`, choose a sufficiently small real interval around 0 where `|F'| ≤ 1/2`. The mean value theorem then gives `|F(x)| = |F(x)−F(0)| ≤ |x|/2`. Thus two steps keep this interval invariant and halve the distance to 0 or better. Repetition sends the even iterates to 0; continuity of `N` sends the odd iterates to `N(0) = 1`. Starts sufficiently close to 1 first map into that interval. This proves local attraction, without classifying the whole basin or assigning the plotted black points to it.

**Picture.**

![Left: the cubic x cubed minus 2x plus 2 with two tangent lines forming a closed loop between x = 0 and x = 1. Right: the arctan curve with three tangent lines from the start 1.5, each crossing the axis farther from zero than the one before.](../../figures/079_newton_failures.png)

How to read it. Left: start at the dot above `x = 0` (height 2). Its dashed tangent runs down to the axis at `x = 1`. Go up to the dot above `x = 1` (height 1). Its dash-dot tangent runs down to the axis at `x = 0`. The loop is closed. Right: the dot at `x = 1.5` has a tangent that crosses the axis at `−1.69`, on the other side of the root and farther from it. The curve is flatter there, so the next tangent overshoots even more, to `2.32`, then `−5.11`.

**Which start goes to which root.** Take every point of a grid in the complex plane as a start, run Newton's method, and record where it ends.

<!-- run:079-12 -->
```python
import numpy as np


def basins(coeffs_desc, roots, side=301, span=2.0, max_steps=60, tol=1e-8):
    """Newton's method from every point of a square grid in the complex plane.

    Returns an integer array: 0, 1, 2, ... = index of the root reached; -1 = step cap reached;
    -2 = refused because the derivative was exactly zero at a point that is not a root.
    """
    p = np.poly1d(coeffs_desc)
    dp = p.deriv()
    axis = np.linspace(-span, span, side)
    z = axis[None, :] + 1j * axis[:, None]
    label = np.full(z.shape, -1)
    active = np.ones(z.shape, dtype=bool)
    # Apply the declared distance gate at the start, before any derivative division.
    for index, root in enumerate(roots):
        hit = active & (np.abs(z - root) < tol)
        label[hit] = index
        active &= ~hit
    for _ in range(max_steps):
        slope = dp(z)
        refused = active & (slope == 0) & (p(z) != 0)
        label[refused] = -2
        active &= ~refused
        step = np.zeros_like(z)
        step[active] = p(z[active]) / slope[active]
        z = z - step
        for index, root in enumerate(roots):
            hit = active & (np.abs(z - root) < tol)
            label[hit] = index
            active &= ~hit
    return label


cube_roots = [1.0, -0.5 + 0.8660254037844386j, -0.5 - 0.8660254037844386j]
label = basins([1, 0, 0, -1], cube_roots)
total = label.size
print("p = z^3 - 1 on a 301 x 301 grid over [-2, 2] x [-2, 2]:")
for index, root in enumerate(cube_roots):
    print(f"   reached root {root:.3f}: {np.sum(label == index):6d} starts ({100 * np.sum(label == index) / total:.2f} percent)")
print(f"   derivative refused: {np.sum(label == -2)}   step cap reached: {np.sum(label == -1)}")

roots2 = np.roots([1, 0, -2, 2])
label2 = basins([1, 0, -2, 2], list(roots2))
print("p = z^3 - 2z + 2 on the same grid:")
for index, root in enumerate(roots2):
    print(f"   reached root {root:.3f}: {np.sum(label2 == index):6d} starts ({100 * np.sum(label2 == index) / total:.2f} percent)")
print(f"   derivative refused: {np.sum(label2 == -2)}   step cap reached: {np.sum(label2 == -1)} "
      f"({100 * np.sum(label2 == -1) / total:.2f} percent)")
```
<!-- out:079-12 -->
```text
p = z^3 - 1 on a 301 x 301 grid over [-2, 2] x [-2, 2]:
   reached root 1.000:  32004 starts (35.32 percent)
   reached root -0.500+0.866j:  29298 starts (32.34 percent)
   reached root -0.500-0.866j:  29298 starts (32.34 percent)
   derivative refused: 1   step cap reached: 0
p = z^3 - 2z + 2 on the same grid:
   reached root -1.769+0.000j:  17827 starts (19.68 percent)
   reached root 0.885+0.590j:  35881 starts (39.60 percent)
   reached root 0.885-0.590j:  35881 starts (39.60 percent)
   derivative refused: 0   step cap reached: 1012 (1.12 percent)
```

- The function runs the same Newton step on the whole grid at once with NumPy. It tests the distance gate at the initial point before dividing; a start already at a supplied multiple root must not attempt `0/0`. A start is labelled with a root's index when it comes within `1e-8` of that root, `−2` when its derivative is exactly zero at a non-root, and `−1` when 60 steps pass without entering any root's tolerance neighborhood. These are finite distance observations, not proofs of exact root arrival.
- `z³ − 1` has the three roots `1` and `−1/2 ± i sqrt(3)/2`, whose imaginary parts are approximately `±0.866` to three decimal places. On this square grid, 35.32 percent of starts reach the root 1 and 32.34 percent reach each of the others. One start is refused: the origin. None is capped.
- `z³ − 2z + 2`: 1012 starts (1.12 percent) are still unresolved after 60 steps. A cap alone does not distinguish attraction to the cycle `0 → 1 → 0` from delayed convergence to a root.
- The two complex roots get exactly equal counts in both cases (29298 and 29298; 35881 and 35881). That agrees with conjugation symmetry of the exact map. Equality of these computed counts is an observation; grid rounding and iteration rounding require their own checks.

![Two square maps of the complex plane from −2 to 2 in both directions. Each point is shaded by the root that Newton's method reaches from it; the three roots are marked with a circle, a square and a triangle and labelled root 1, 2, 3. Left, z cubed minus 1: three large regions meet along intricate chains of smaller lobes. Right, z cubed minus 2z plus 2: similar regions plus black blobs, the largest around 0, where no root is reached in 60 steps.](../../figures/079_newton_basins.png)

How to read it. Each small square of the picture is one start. Its shade says which root that start ends at; the legend links each shade to the marker shape of its root, and each root is labelled in place. Near each root there is a large solid region: starts close to a root reach that root, which is the local theorem. Between them the boundaries are not lines. Near the negative real axis of the left panel, nonreal starts can enter different basins after a small displacement. Exactly real starts remain real under each defined step: `N(x) = (2x³+1)/(3x²)` is real for real `x ≠ 0`. They cannot converge to roots 2 or 3, whose imaginary parts are nonzero. In the right panel the black regions are starts that reach no root in 60 steps; the blob around the origin contains the cycle points' neighbourhood. This is a finite computed picture: 601 by 601 starts, at most 60 steps each. It suggests the fine structure of the true basins and does not prove it.

**Common mistake.** Treating "the iterates stopped changing much" or "the loop ended" as "a root was found". On the cycle the iterates are perfectly regular and the loop ends at the step cap with a value of `p` equal to 1 or 2. The repair is to check the residual in relative form at the final point, and to return a named status for every way the loop can end. Section 10 builds exactly that.

**Why a researcher cares.** The same structure appears in training. Whether an optimiser reaches a good solution depends on the start (initialisation) and on the step rule, and the dependence can be sharp: a small change to the seed or the learning rate can change the outcome. A result reported for one start is one point of a map like this one. That is the reason careful papers report several seeds.

## 9. Companion matrices link roots to eigenvalues

Let p have true degree n≥1 and leading a_n≠0. Its monic version is

`m_p(t)=p(t)/a_n=t^n+c_{n−1}t^{n−1}+...+c_0`.

Define C_p by its first row (−c_{n−1},−c_{n−2},...,−c_0), its unit subdiagonal, and zero other entries. For n=1 this is the scalar [−c_0]. For n=3 it is

`C_p=[[-c_2,−c_1,−c_0],[1,0,0],[0,1,0]]`.

### Characteristic polynomial, including multiplicity

In tI−C_p, the first row is (t+c_{n−1},c_{n−2},...,c_0), and the remaining rows have −1 on the subdiagonal and t on the diagonal. Expand its determinant along the first row. The minor in column 1 has determinant t^{n−1}. For column j≥2, the minor splits into an upper triangular (j−1)-by-(j−1) block with diagonal −1, and a lower triangular (n−j)-by-(n−j) block with diagonal t. The entries connecting these blocks vanish after deleting column j. Its determinant is (−1)^{j−1}t^{n−j}. Multiplication by the cofactor sign (−1)^{1+j} cancels the sign. Thus

`det(tI−C_p)=(t+c_{n−1})t^{n−1}+Σ_{j=2}^n c_{n−j}t^{n−j}=m_p(t)`.

The same formula at n=1 has an empty minor with determinant 1 and gives t+c_0. Characteristic roots therefore equal the polynomial roots with algebraic multiplicities, by 066. Exact Schur existence for C_p supplies an exact triangular form with those diagonal roots. A numerical algorithm or accurate recovery of a clustered multiset is a different claim.

### The eigenvector and residual are explicit

For any z put w(z)=(z^{n−1},...,z,1). It is nonzero because its last coordinate is 1. Lower rows of C_p w(z) equal z times the corresponding coordinates of w(z). The first row satisfies

`C_p w(z)−z w(z)=(-m_p(z),0,...,0)`.

At an exact root lambda, this residual is zero and w(lambda) is an eigenvector, including lambda=0. For a normalized w(z), the exact eigenpair residual norm is

`|p(z)|/(|a_n| ||w(z)||₂)`.

By 075 this is the minimum absolute operator norm of an **unstructured complex matrix** change making that normalized vector an eigenvector at z. It is not the coefficient error formula: v(z) has n+1 entries, w(z) has n, and the permitted structures/supports differ.

For monic coefficient changes delta c, changing only C_p's first row realizes the polynomial change. Its operator and Frobenius norm both equal ||delta c||₂ because it is one row: Cauchy–Schwarz bounds the output length and a conjugated row direction attains it. A generic matrix change may alter the unit subdiagonal or other structural zeros, so a matrix backward certificate does not automatically grant a coefficient certificate under the chapter's support/field/degree constraints.

For p(z)=z², C_p=[[0,0],[1,0]]. At any nonzero z the componentwise coefficient error is 1: only the leading coefficient is allowed to change, and deleting it is required. Yet the companion eigenpair residual |z|²/sqrt(1+|z|²) can be arbitrarily small. This companion is nonnormal; the normal eigenvalue-distance bound cannot be imported. Its roots are both zero, and their distance from z is |z|, far larger than this residual for small z.

As another structural example, C=[[0,−M],[1,0]] has polynomial t²+M. Changing its subdiagonal from 1 to 1+epsilon has matrix operator error |epsilon|, but changes the polynomial constant by M epsilon. An absolute matrix-error number is not an equal-sized absolute coefficient-error number without an additional conversion analysis. The roots or monic coefficients may also be ill-conditioned under scaling; dividing by a tiny leading coefficient in stored arithmetic requires its own range policy.

### Step by step: the companion matrix, which turns "find the roots" into "find the eigenvalues"

**The words.** A polynomial is *monic* when its leading coefficient is 1; divide by `a_n` to make it so. An *eigenvalue* of a square matrix `C` is a number `lambda` for which some nonzero vector `w` satisfies `C w = lambda w`; `w` is the *eigenvector* (lesson [066](066_complex_roots_factorization_and_eigenvalues.md)). The *companion matrix* of a monic polynomial is a matrix built from its coefficients whose eigenvalues are exactly the polynomial's roots.

**Say it aloud.** Read `C_p w(z) − z w(z) = (−m_p(z), 0, ..., 0)` as "C p times w of z, minus z times w of z, equals the column with minus m p of z on top and zeros below". By meaning: "the power vector fails to be an eigenvector only in its first entry, and by exactly the monic polynomial's value".

**How to think about it.**

1. *Why would a matrix know about roots?* Take `w = (z², z, 1)`. Multiplying by `z` gives `(z³, z², z)`. The last two entries are copies of the first two entries of `w`, which is what the 1s under the diagonal do. The first entry, `z³`, can be rewritten with the polynomial: if `z³ − 6z² + 11z − 6 = 0` then `z³ = 6z² − 11z + 6`, which is the first row `(6, −11, 6)` times `w`. So at a root, `C w = z w`.
2. *What is it for?* Eigenvalue algorithms are mature and safe. `numpy.roots` builds this matrix and calls an eigenvalue routine. No starting guesses are needed and all roots come out together.
3. *What does it cost?* An `n`-by-`n` matrix and an eigenvalue iteration, against a handful of multiplications for one Newton step.
4. *What does it not fix?* Conditioning. If the roots are sensitive to the coefficients, they are sensitive whichever algorithm reads those coefficients.

**By hand, every step.** `p(z) = (z − 1)(z − 2)(z − 3) = z³ − 6z² + 11z − 6`. Monic already: `c_2 = −6, c_1 = 11, c_0 = −6`.

1. First row: `(−c_2, −c_1, −c_0) = (6, −11, 6)`. Below it, 1s on the subdiagonal: `C = [[6, −11, 6], [1, 0, 0], [0, 1, 0]]`.
2. Test the root `z = 2`: `w = (4, 2, 1)`.
3. `C w`: row 1: `6·4 − 11·2 + 6·1 = 24 − 22 + 6 = 8`. Row 2: `1·4 = 4`. Row 3: `1·2 = 2`. So `C w = (8, 4, 2) = 2·(4, 2, 1)`. An eigenvector with eigenvalue 2.
4. Test a non-root, `z = 5/2`: `w = (25/4, 5/2, 1)`. Row 1: `6(25/4) − 11(5/2) + 6 = 37.5 − 27.5 + 6 = 16`. `z·w` has first entry `(5/2)(25/4) = 125/8 = 15.625`. Difference: `16 − 15.625 = 0.375`. Rows 2 and 3 match exactly. And `p(5/2) = (3/2)(1/2)(−1/2) = −3/8 = −0.375`. The residual vector is `(−p(z), 0, 0)`, as the formula says.

**By hand, every step: the first-row cofactors.** For degree 3,

`tI−C_p = [[t+c_2, c_1, c_0], [−1, t, 0], [0, −1, t]]`.

1. Delete row 1 and column 2. The remaining matrix is `[[−1, 0], [0, t]]`: the two diagonal blocks are `[-1]` and `[t]`, and both connecting entries are zero.
2. Its determinant is `−t`. The cofactor sign is `(−1)^(1+2) = −1`, so the contribution of entry `c_1` is `c_1(−1)(−t) = c_1 t`.
3. Deleting column 1 gives `[[t, 0], [−1, t]]`, determinant `t²` and positive cofactor sign. Its contribution is `(t+c_2)t²`.
4. Deleting column 3 gives `[[−1, t], [0, −1]]`, determinant 1 and positive sign. The lower block is empty here and has determinant 1. Its contribution is `c_0`.
5. Add the three contributions: `(t+c_2)t² + c_1 t + c_0 = t³+c_2 t²+c_1 t+c_0`. This is the claimed monic polynomial. The sign cancellation in step 2 is the general proof's cancellation at `j = 2`.

**In Python, line by line.**

<!-- run:079-13 -->
```python
import numpy as np

# p(z) = z^3 - 6z^2 + 11z - 6 = (z - 1)(z - 2)(z - 3). Monic, so c_2 = -6, c_1 = 11, c_0 = -6.
c2, c1, c0 = -6.0, 11.0, -6.0
C = np.array([[-c2, -c1, -c0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
print("companion matrix:")
print(C)

for z in (1.0, 2.0, 3.0, 2.5):
    w = np.array([z * z, z, 1.0])
    residual = C @ w - z * w
    p = z**3 - 6 * z**2 + 11 * z - 6
    print(f"z = {z}: C w - z w = {(residual + 0.0).tolist()}   p(z) = {p + 0.0}   "
          f"normalized residual = {abs(p) / np.linalg.norm(w):.6f}")

print("eigenvalues of C (numpy.linalg.eigvals):", np.sort(np.linalg.eigvals(C).real).round(10).tolist())
print("numpy.roots([1, -6, 11, -6]):           ", np.sort(np.roots([1, -6, 11, -6]).real).round(10).tolist())

Ak = C.copy()                                    # unshifted QR steps from lesson 078
for k in range(60):
    Q, R = np.linalg.qr(Ak)
    Ak = R @ Q
print("diagonal after 60 unshifted QR steps:   ", np.diag(Ak).round(10).tolist())
print("largest entry below the diagonal:", f"{np.abs(np.tril(Ak, -1)).max():.1e}")
print("C is normal:", bool(np.allclose(C @ C.T, C.T @ C)))
```
<!-- out:079-13 -->
```text
companion matrix:
[[  6. -11.   6.]
 [  1.   0.   0.]
 [  0.   1.   0.]]
z = 1.0: C w - z w = [0.0, 0.0, 0.0]   p(z) = 0.0   normalized residual = 0.000000
z = 2.0: C w - z w = [0.0, 0.0, 0.0]   p(z) = 0.0   normalized residual = 0.000000
z = 3.0: C w - z w = [0.0, 0.0, 0.0]   p(z) = 0.0   normalized residual = 0.000000
z = 2.5: C w - z w = [0.375, 0.0, 0.0]   p(z) = -0.375   normalized residual = 0.055104
eigenvalues of C (numpy.linalg.eigvals): [1.0, 2.0, 3.0]
numpy.roots([1, -6, 11, -6]):            [1.0, 2.0, 3.0]
diagonal after 60 unshifted QR steps:    [3.0, 2.0, 1.0]
largest entry below the diagonal: 4.7e-12
C is normal: False
```

- The matrix printed is step 1.
- For `z = 1, 2, 3` the vector `C w − z w` is zero. For `z = 2.5` it is `(0.375, 0, 0)`, step 4. The "normalized residual" divides by the length of `w`.
- `numpy.linalg.eigvals(C)` and `numpy.roots([1, −6, 11, −6])` both return `1, 2, 3`. Note the descending order in the call to `numpy.roots`.
- The next two lines run 60 steps of the unshifted QR iteration of lesson [078](078_qr_eigenvalue_iteration_convergence_deflation_and_limits.md) on `C`: the diagonal becomes `3, 2, 1` and the entries below it fall to `4.7e-12`.
- `C is normal: False`. The convergence theorem of lesson 078 assumed a normal matrix, so that run is an observation on this matrix and not an instance of the theorem.

**Common mistake.** Reading a small eigenpair residual of the companion matrix as a small coefficient backward error. They measure different things: the matrix residual allows any change to any of the nine entries, including the structural 1s and 0s; the coefficient error allows changes to the coefficients only. The original text's example `p(z) = z²` shows the gap. The repair is to compute `eta_min` or `beta_rel` from the polynomial itself when the question is about coefficients.

**Why a researcher cares.** Two representations of the same object can have very different numerical behaviour. Roots from coefficients, eigenvalues from a matrix and factors of a product all describe one polynomial, and section 5 showed how much is lost by choosing the wrong one. The eigenvalue routines that this connects to are the ones used on real models, for instance `np.linalg.eigh` in [code/11_linear_algebra_lora.py](../../../code/11_linear_algebra_lora.py).

## 10. A finite workflow needs a declared contract

An eventual implementation must name coefficient order, true-degree handling, ownership, accepted dtype/shape/finite range, coefficient/input scaling and whether its perturbations preserve real coefficients, support or degree. Zero polynomial and nonzero constants have separate outputs. Exact zero leading coefficients can be trimmed; a small nonzero leading coefficient cannot silently become zero.

It must name Horner and derivative operation order, formation/normalization errors, derivative-threshold policy, exact-root versus observed-residual stops, maximum attempted steps and failure outcomes. A derivative threshold is an operational refusal, not a proof that an exact derivative is zero. A step cap is unresolved unless a separately declared stopping criterion was satisfied. Rejected attempted steps and partial histories must be retained. An exact root at a multiple root stops before its 0/0 Newton quotient; a nonroot with zero derivative has no valid Newton step.

The denominator d(z) or ||v(z)|| may overflow or underflow in stored evaluation, and a rounded p(z) may cancel to zero. A reported coefficient residual must state its evaluation, scaling, support convention and exceptional branches; the exact formulas above do not certify an all-range rounded result. Numerical companion/Schur reconstruction and unitarity diagnostics concern represented matrices and must be evaluated separately from coefficient error.

Finding n apparently converged Newton starts does not necessarily find n different roots or the correct multiplicities. A root-multiset comparison requires a declared assignment/matching policy, treatment of repeated and unresolved roots and a source-bound reference scope. Library roots can be comparison evidence; they are not exact oracles for ill-conditioned roots. A finite complex-plane basin image must label capped, derivative-refused, overflowed and unresolved points, and distinguish observed finite trajectories from a proved global classification.

The desktop explorations for this chapter use only bounded hand families. They expose scaling, support/field differences, simple versus repeated/clustered roots, local exact recurrence versus cycle/derivative failure and known companion geometry. No hidden root finder or QR implementation produces its teaching quantities.

### Step by step: a small Newton routine in which every way of ending has a name

**The words.** A *contract* for a routine is the written list of what it accepts, what it returns, and what it does in each exceptional case. A *status* is a short label returned with the answer that says how the routine ended. A *step cap* is the largest number of steps the routine will attempt.

**Say it aloud.** Read "a step cap is unresolved" as: "running out of steps says nothing about whether a root is near". Read "exact root versus observed-residual stop" as: "an exact rational zero certifies a root; a computed floating-point zero or a small-residual stop reports a numerical observation".

**How to think about it.** Go through the loop in the order the checks must happen.

1. *Sort the input first* (section 1): zero polynomial, nonzero constant, or true degree at least 1.
2. *At each point, test for a zero value before dividing.* Exact rational arithmetic can certify a root. Floating-point zero only reports a computed zero residual. At a repeated root the slope is zero too, so division must wait for this check.
3. *Then test the declared stopping rule.* The default is `eta_min ≤ 1e-12`; callers can change `eta_stop`. The exact ratio is scale invariant (section 3). With floats the routine tests its rounded estimate, which is not an all-range certificate.
4. *Then test the slope.* A zero slope at a non-root is a refusal with its own label.
5. *Only then take the step.* When the cap is reached, say "unresolved".

**By hand, every step.** Trace `(z − 1)²` from `z = 2`, cap 8. Coefficients ascending: `1, −2, 1`. The Newton map for this polynomial is `z − (z − 1)²/(2(z − 1)) = z − (z − 1)/2`: the error halves exactly.

1. Errors: `1, 1/2, 1/4, 1/8, 1/16, 1/32, 1/64, 1/128, 1/256` after 8 steps.
2. At the last point `z = 1 + 1/256`: `p(z) = (1/256)² = 1/65536`. `d(z) = 1 + 2z + z²  = (1 + z)² ≈ 4.016`. `eta_min ≈ 3.8e-6`. That is not below `1e-12`.
3. So the run ends at the cap with status "unresolved", at `1.00390625`. The answer is near a root, and the routine still must not call it converged: its declared rule was not met.

**In Python, line by line.**

<!-- run:079-14 -->
```python
from fractions import Fraction


def horner_pair(ascending, z):
    V, D = ascending[-1], 0
    for a_j in reversed(ascending[:-1]):
        D = z * D + V
        V = z * V + a_j
    return V, D


def newton_run(ascending, start, max_steps=8, eta_stop=Fraction(1, 10**12)):
    """Small teaching routine for int/Fraction or float data; returns status, point, steps, history.

    Float stops describe computed values; this is not an all-range numerical solver.
    """
    trimmed = list(ascending)
    while trimmed and trimmed[-1] == 0:
        trimmed.pop()
    if not trimmed:
        return "zero polynomial: every point is a root", start, 0, [start]
    if len(trimmed) == 1:
        return "nonzero constant: no roots", start, 0, [start]
    exact = isinstance(start, (int, Fraction)) and all(isinstance(c, (int, Fraction)) for c in trimmed)
    z = Fraction(start) if exact else start
    history = [z]
    for k in range(max_steps + 1):
        value, slope = horner_pair(trimmed, z)
        if value == 0:
            status = "exact root" if exact else "computed zero residual (floating point)"
            return status, z, k, history
        d = sum(abs(a_j) * abs(z)**j for j, a_j in enumerate(trimmed))
        if abs(value) / d <= eta_stop:
            quantity = "eta_min" if exact else "computed eta_min"
            return f"stopped by the declared rule {quantity} <= {eta_stop}", z, k, history
        if slope == 0:
            return "refused: zero derivative at a point that is not a root", z, k, history
        if k == max_steps:
            break
        z = z - value / slope
        history.append(z)
    return "step cap reached: unresolved", z, max_steps, history


cases = [
    ("z^2 - 2 from 3/2", [-2, 0, 1], Fraction(3, 2)),
    ("z^3 - 1 from 0", [-1, 0, 0, 1], Fraction(0)),
    ("z^3 - 2z + 2 from 0", [2, -2, 0, 1], Fraction(0)),
    ("(z - 1)^2 from 2", [1, -2, 1], Fraction(2)),
    ("(z - 1)^2 from 1", [1, -2, 1], Fraction(1)),
    ("the list (0, 0, 0)", [0, 0, 0], Fraction(1)),
    ("the list (5, 0, 0)", [5, 0, 0], Fraction(1)),
]
for name, coefficients, start in cases:
    status, z, steps, history = newton_run([Fraction(c) for c in coefficients], start)
    print(f"{name:22s} -> {status}; steps {steps}; last point {float(z):.12g}")

print("four starts for (z - 1)^2 (z + 1)(z + 2), degree 4, in floats with a cap of 60 steps:")
quartic = [2.0, -1.0, -3.0, 1.0, 1.0]                       # 2 - z - 3z^2 + z^3 + z^4
for start in (1.5, 2.0, 3.0, 5.0):
    status, z, steps, history = newton_run(quartic, start, max_steps=60)
    print(f"   from {start}: {status}; steps {steps}; last point {z:.9f}")
```
<!-- out:079-14 -->
```text
z^2 - 2 from 3/2       -> stopped by the declared rule eta_min <= 1/1000000000000; steps 4; last point 1.41421356237
z^3 - 1 from 0         -> refused: zero derivative at a point that is not a root; steps 0; last point 0
z^3 - 2z + 2 from 0    -> step cap reached: unresolved; steps 8; last point 0
(z - 1)^2 from 2       -> step cap reached: unresolved; steps 8; last point 1.00390625
(z - 1)^2 from 1       -> exact root; steps 0; last point 1
the list (0, 0, 0)     -> zero polynomial: every point is a root; steps 0; last point 1
the list (5, 0, 0)     -> nonzero constant: no roots; steps 0; last point 1
four starts for (z - 1)^2 (z + 1)(z + 2), degree 4, in floats with a cap of 60 steps:
   from 1.5: stopped by the declared rule computed eta_min <= 1/1000000000000; steps 20; last point 1.000000678
   from 2.0: stopped by the declared rule computed eta_min <= 1/1000000000000; steps 21; last point 1.000000888
   from 3.0: stopped by the declared rule computed eta_min <= 1/1000000000000; steps 23; last point 1.000000671
   from 5.0: stopped by the declared rule computed eta_min <= 1/1000000000000; steps 25; last point 1.000000593

```

- `horner_pair` is the recurrence of section 2, written for any coefficient list.
- `newton_run` first removes exact zeros from the top of the list and returns at once for the zero polynomial and for a nonzero constant.
- Inside the loop the order is: `value == 0` (exact root only for rational arithmetic, computed zero for floats), then the `eta_min` rule, then `slope == 0` (refusal), then the cap, then the step. `history` keeps every point visited.
- The seven rational cases give six different outcomes: four ways the loop can end, and the two input classes that never enter the loop. `z² − 2` from `3/2` stops by the declared rule after 4 steps. `z³ − 1` from 0 is refused. The cycle and the slow double root both end as "unresolved". `(z − 1)²` from 1 is an exact root at step 0, with no division attempted.
- The last four lines start a degree-4 polynomial, `(z − 1)²(z + 1)(z + 2)`, from four different starts, in floats. All four runs meet the computed residual rule. All four end near the same root, the double root 1. The roots `−1` and `−2` are not found by any of them.
- Look at the last points: `1.000000678`, `1.000000888`, and so on. The declared rule for the computed `eta_min` was met while the error is still about `7e-7`. That is section 5 again: at a double root, a relative residual of `1e-12` goes with an error near its square root, `1e-6`.

**Common mistake.** Counting successful runs as roots found. Four accepted candidates above are near one root, found four times, of a polynomial that has three different roots (four with multiplicity). The repair is a declared matching step: compare the end points with each other at a stated tolerance, report how many distinct values there are, and report which starts were unresolved. For all roots at once, use the companion-matrix route of section 9 and then judge each returned root by its backward error.

**Why a researcher cares.** Experiment code has the same obligation. A training run can end because it reached its target, because it hit its step budget, because a value became `nan`, or because it was interrupted. A table that mixes those outcomes without labels cannot be interpreted. Decide the labels and the stopping rule before the run, and keep the history.

## Two fixed hand checks

The first snippet evaluates two already derived exact Newton steps for the single quadratic z²−2 at the single start 3/2. It is fixed Fraction arithmetic, not a general root-finding function, numerical library or discovered root set.

```python-stage
from fractions import Fraction
z0 = Fraction(3, 2)
z1 = (z0 + 2 / z0) / 2
z2 = (z1 + 2 / z1) / 2
print("fixed quadratic steps:", str(z0), str(z1), str(z2))
print("residuals:", str(z1 * z1 - 2), str(z2 * z2 - 2))
```

Expected output:

```text
fixed quadratic steps: 3/2 17/12 577/408
residuals: 1/144 1/166464
```

The second snippet checks the fixed cluster example from the local analysis. The polynomial p(z)=(z−1)(z−1−delta), delta=1/8, has a residual −1/256 at z=17/16, which lies distance 1/16 from either original root. Adding the constant 1/256 merges the two roots exactly at that point. The snippet verifies the stated values without searching for roots.

```python-stage
from fractions import Fraction
delta = Fraction(1, 8)
e = delta / 2
residual = e * (e - delta)
edit = delta * delta / 4
print("cluster distance:", str(e))
print("original residual:", str(residual))
print("constant edit:", str(edit))
print("edited residual:", str(residual + edit))
```

Expected output:

```text
cluster distance: 1/16
original residual: -1/256
constant edit: 1/256
edited residual: 0
```

### Step by step: the two hand checks, and what a cluster of roots does to conditioning

**The words.** Roots are *clustered* when two or more of them are close together compared with their distance to the others. A cluster behaves almost like a repeated root.

**Say it aloud.** Read `p(z) = (z − 1)(z − 1 − delta)` as "p of z equals z minus one, times z minus one minus delta". By meaning: "two roots, at 1 and at 1 plus delta, a distance delta apart".

**How to think about it.**

1. *What does the first snippet check?* The two Newton steps `3/2 → 17/12 → 577/408` that section 6 did by hand as steps 2 and 3, with residuals `1/144` and `1/166464`.
2. *What does the second check?* That the midpoint between two close roots has a tiny residual, and that a tiny change to one coefficient moves both roots to that midpoint.
3. *Why is that alarming?* The midpoint is at distance `delta/2` from each root, but the residual there is only `delta²/4`. A small `delta` makes the residual far smaller than the error.
4. *What is the limiting case?* `delta = 0`, a true double root. Then changing the constant coefficient by `tau` moves the roots by `sqrt(tau)`, which is enormously more than `tau` when `tau` is small.

**By hand, every step.** `delta = 1/8`, roots at `1` and `9/8`, midpoint `z = 17/16`.

1. Distance to each root: `17/16 − 1 = 1/16` and `9/8 − 17/16 = 1/16`.
2. Residual: `p(17/16) = (1/16)(1/16 − 1/8) = (1/16)(−1/16) = −1/256`.
3. Add `1/256` to the constant coefficient. The new polynomial is `p(z) + 1/256`. Write `u = z − 17/16`; then `p = (u + 1/16)(u − 1/16) = u² − 1/256`, so the new polynomial is `u²`. It has a double root at `u = 0`, that is, at `17/16`.
4. So a coefficient change of `1/256 ≈ 0.0039` moved each root by `1/16 = 0.0625`: sixteen times the change.

Now the double root itself: `(z − 1)² − tau = 0` gives `z = 1 ± sqrt(tau)`. For `tau = 10^{−12}` the roots move by `10^{−6}`: a million times the change. For a simple root, `z² − 1 − tau = 0` gives `z = sqrt(1 + tau) ≈ 1 + tau/2`: half the change, as the formula `−q(alpha)/p'(alpha)` of section 5 predicts with `q = −1` and `p'(1) = 2`.

**In Python, line by line.**

<!-- run:079-16 -->
```python
import math
from fractions import Fraction

delta = Fraction(1, 8)
e = delta / 2
residual = e * (e - delta)
edit = delta * delta / 4
print("cluster distance:", e, "  original residual:", residual, "  constant edit:", edit,
      "  edited residual:", residual + edit)

print("p(z) = (z - 1)^2 - tau: a double root at 1 whose constant coefficient is changed by tau")
print("   tau        root movement sqrt(tau)   movement / tau")
for tau in (1e-2, 1e-4, 1e-8, 1e-12, 1e-16):
    move = math.sqrt(tau)
    print(f"   {tau:.0e}      {move:.0e}                     {move / tau:.0e}")

print("p(z) = z^2 - 1 - tau: a simple root at 1; first-order prediction: movement = tau / p'(1) = tau / 2")
for tau in (1e-2, 1e-4, 1e-8):
    move = math.sqrt(1 + tau) - 1
    print(f"   {tau:.0e}      {move:.6e}              {move / tau:.6f}")
```
<!-- out:079-16 -->
```text
cluster distance: 1/16   original residual: -1/256   constant edit: 1/256   edited residual: 0
p(z) = (z - 1)^2 - tau: a double root at 1 whose constant coefficient is changed by tau
   tau        root movement sqrt(tau)   movement / tau
   1e-02      1e-01                     1e+01
   1e-04      1e-02                     1e+02
   1e-08      1e-04                     1e+04
   1e-12      1e-06                     1e+06
   1e-16      1e-08                     1e+08
p(z) = z^2 - 1 - tau: a simple root at 1; first-order prediction: movement = tau / p'(1) = tau / 2
   1e-02      4.987562e-03              0.498756
   1e-04      4.999875e-05              0.499988
   1e-08      5.000000e-09              0.500000
```

- Line 1 repeats the original second snippet's four numbers.
- The first table: the movement of a double root is `sqrt(tau)`. The last column, movement divided by `tau`, grows without limit as `tau` shrinks: `1e+01, 1e+02, 1e+04, 1e+06, 1e+08`. There is no finite amplification factor; the condition number of a double root is infinite.
- The second table: for a simple root the same column settles at `0.500000`.
- Independent coefficient errors near `1e-16` can split this double root by about `1e-8`, as the last row shows. Exact coefficients or a retained factorization need not suffer that displacement; section 7 gives a binary64 counterexample to an absolute accuracy ceiling.

**Common mistake.** Reporting a root near a cluster to 15 digits because the residual is at round-off level. Generic independent coefficient errors can limit accuracy to roughly half the working precision at a double root, or a third at a triple root. State the coefficient uncertainty and representation before claiming such a limit. When individual roots cannot be resolved, report the cluster centre, size and root count with their uncertainty.

**Why a researcher cares.** Clustered or repeated eigenvalues appear constantly in practice: symmetric models, tied weights, and near-duplicate features all produce them. Individual eigenvectors in a cluster can be sensitive or nonunique. Hermitian eigenvalues remain stable under small Hermitian matrix perturbations; this differs from polynomial coefficient perturbations. For example, `I₂ + diag(epsilon,−epsilon)` has eigenvalues `1±epsilon`, each displaced by exactly the perturbation norm `|epsilon|`. Stability of a selected cluster's subspace also needs a gap from the rest of the spectrum (lesson [075](075_complex_inner_products_normal_spectra_and_eigenpair_residuals.md)). Name the perturbation model and that gap before claiming stability.

## Translation practice

For each informal claim, name the quantity being measured, its allowed changes and the missing premise. Compare with the complete answers before interpreting a slider, residual or finite trajectory.

1. “The residual is tiny, so this point is close to a root.” Use the scaling example to distinguish output error, coefficient backward error and a local forward statement.
2. “These coefficient error formulas give the same certificate.” Compare their permitted changes and explain why a real-preserving requirement at a nonreal point changes the problem.
3. “Newton exists and converges because this polynomial has roots.” State the local theorem's actual premises, then distinguish a cycle, a nonroot derivative-zero start and an exact multiple root.
4. “A small companion residual proves a small polynomial coefficient error.” Identify the permitted matrix change and explain the support and normality limits of the z² example.

**Full answers.**

1. For p=z−1 at z=2, the root distance is 1. Scaling p by 10^{-12} makes its raw residual 10^{-12} but leaves that root and point unchanged. The componentwise relative error remains 1/3 and the Euclidean relative error remains 1/sqrt(10); their denominators scale with the coefficients. The absolute coefficient error scales, since its unit is coefficient length. A forward statement near a specified simple root alpha instead requires p'(alpha)≠0 and |z−alpha|≤R_f, giving the chapter's bound 2|p(z)|/|p'(alpha)|. A small residual alone does not establish that neighborhood or simplicity. For (z−alpha)^m the residual is |z−alpha|^m, so multiplicity changes the residual-to-distance relation.

2. Componentwise relative changes satisfy |delta a_j|≤eta|a_j|, so an original zero coefficient stays zero; for d(z)>0 the minimum is |p(z)|/d(z), with a separate d=0 branch. Euclidean changes may fill zero coefficients: the absolute minimum is |p(z)|/||v(z)||₂, and its relative version also divides by ||a||₂ when a≠0. Both stated minima permit complex changes and do not impose a fixed-degree constraint. At p=1+z and z=i, the complex minimizers have componentwise error 1/sqrt(2) and absolute Euclidean error 1. Requiring both changes real instead forces both coefficients to be deleted, giving errors 1 and sqrt(2) and no degree-one feasible result. That restriction cannot be silently added to the complex certificate. The zero polynomial, zero denominator and degree-preservation conditions remain separate branches.

3. At a simple root the exact theorem requires a start in its stated disk |z−alpha|≤R_N. The derivative lower bound keeps every quotient defined and the inequality |e_new|≤K|e|²≤|e|/2 keeps the disk invariant, so induction gives convergence. Root existence alone supplies none of those start premises. For z³−2z+2, exact Newton has the nonroot cycle 0→1→0. For z³−1 at 0, the residual is −1 and the derivative is zero, so no Newton step exists. At an exact multiple root p=p'=0, the root is terminal before requesting a quotient. Near multiplicity m≥2, ordinary Newton has limiting linear factor (m−1)/m; the quadratic modified step requires m known exactly. A rounded derivative refusal or finite cap keeps its operational status and is not proof that no roots exist.

4. The companion identity uses w(z)=(z^{n−1},…,z,1), with C_p w(z)−z w(z)=(-p(z)/a_n,0,…,0). Its normalized norm minimizes an unrestricted complex matrix perturbation, not a support-fixed coefficient perturbation. For p=z² at nonzero z, the componentwise coefficient minimum is 1: only the leading nonzero coefficient may change, and it must be deleted. The companion residual |z|²/sqrt(1+|z|²) can nevertheless be small. This companion is nonnormal, so the normal eigenvalue-distance theorem supplies no forward conclusion; its root distance is |z|. A first-row structured monic change can be translated to coefficient changes, but an arbitrary matrix edit may alter the fixed unit subdiagonal or structural zeros. A conversion must establish the actual field, support, degree and scaling model before calling a matrix number a coefficient certificate.

## Exercises

1. Classify coefficient lists (0,0,0), (5,0,0) and (0,0,2,0) in ascending order. State the root-set type, actual degree and whether a companion construction applies. Does trimming a small nonzero top coefficient have the same meaning as trimming exact zero?

2. Reproduce the Horner/derivative pairs for z³−2z+2 at z=1/2. If V is overwritten first and D_new=zD_old+V_new is used, compute the wrong final derivative. Explain the invariant that is lost.

3. Prove the componentwise minimum and its attainment at a general exact z with d(z)>0. Include contributing, zero-coefficient and zero-power terms; what changes at d=0?

4. For p(z)=z³ at z=0 and z=1/10, compute d, eta_min and the qualitative Euclidean backward error. Explain why the two coefficient perturbation models disagree away from the root.

5. For p(z)=z²−1 at z=2, compute componentwise and Euclidean absolute/relative minima and an attaining change for each. Check the changed leading coefficients.

6. For p=1+z at z=i, compute all three minima and the complex minimizers. Repeat the errors for 2p and identify which quantities scale.

7. In exercise 6 require real coefficient changes. Derive both real constraints, the minima and the degree consequence. Explain why the general complex minimum cannot be used.

8. Give two exact eta_min=1 examples, one in which an attaining change deletes the degree and one in which it preserves degree. State a sufficient degree-preserving condition in the Euclidean model and explain why it is not necessary.

9. For p=z−1 at z=2, compare the raw residual, eta_min and beta_rel before and after multiplying by 10^{-12}. Is a tiny raw residual alone a root-distance statement?

10. Let p(z)=(z−1)(z−1−delta), delta=1/8. Compute b_1,B,R_f about alpha=1, verify the local forward inequality at z=17/16 and compute the constant edit that merges the roots. Does this contradict the local bound?

11. For p=(z−alpha)^m, interpret residual 10^{-12} at m=1,2,3. Which simple-root theorem is unavailable for m≥2, and why?

12. For p=z²−1 at alpha=1 compute kappa_abs, kappa_rel and the componentwise linearized amplification. For p_tau=z²−1+tau and the explicit real branch alpha_tau=sqrt(1−tau), verify the first-order root derivative independently.

13. For p=z at alpha=0 compute the absolute Euclidean and support-fixed componentwise amplifications. Explain the relative-root denominator and how an allowed constant change moves the root.

14. Derive the exact simple-root Newton error identity by subtracting e p'−p. Prove the stated radius R_N implies both a nonzero derivative and an invariant contraction. Include the linear branch.

15. For p=z²−2, verify R_N and K, the valid start 3/2, and the first two exact steps and residuals. Explain why these two small residuals do not independently prove a theorem for every start.

16. For p(z)=2i(z−(1+i)), prove Newton reaches the root in one exact step from any start. Identify which higher coefficient sums vanish and whether a derivative-zero failure can occur.

17. For p=(z−1)³ and start z_0=2, derive two ordinary Newton steps and the error ratio. Derive the known-multiplicity modified step and its terminal behavior.

18. For p=(z−1)²(z+1) near alpha=1, compute h_0,G,J,R_m, the sufficient ordinary contraction factor and the modified quadratic constant. Distinguish the sufficient factor from the limiting ordinary factor.

19. Verify the exact 0→1→0 cycle for z³−2z+2 and the derivative-zero refusal for z³−1 at 0. Why does neither conflict with root existence?

20. Construct the companion for p=2z³−6z²+4z−8. At z=2 compute w, the companion residual and its normalized norm. State what that norm minimizes, and what it does not minimize.

21. Prove the companion characteristic polynomial by the stated cofactors, including the j=n empty lower block and n=1 branch. Prove the eigenvector formula at a root lambda=0 without dividing by lambda.

22. For p=z² and z=1/100, compute the componentwise error and companion residual, and compare them with root distance. Is the normal forward residual theorem applicable to this companion?

23. For C=[[0,−M],[1,0]], change only the subdiagonal to 1+epsilon. Derive the new characteristic polynomial and compare absolute matrix and coefficient errors. What hypothesis would be needed to convert a general matrix error to the chapter's coefficient certificate?

24. A finite workflow reports a rounded zero derivative at a nonzero residual, trims a nonzero leading coefficient, reaches a step cap, and obtains four identical approximate roots from four starts of a degree-four polynomial. Describe each missing declaration or unsupported conclusion. Include zero polynomial, nonzero constants and multiplicity-aware matching branches.

## Worked solutions

1. (0,0,0) is the identically zero polynomial: every complex point is a root, degree is undefined and there is no ordinary finite root list or companion. (5,0,0) is the nonzero constant 5: degree 0, no roots, no positive-degree companion. (0,0,2,0) has true degree 2 and is 2z²: its finite root multiset is {0,0}, and monic companion construction applies after dividing by 2. Trimming exact trailing zero changes no polynomial. Trimming a nonzero coefficient, however small, is a perturbation and may change degree or root behavior; it requires a named policy and error accounting.

2. Correct pairs are (1,0),(1/2,1),(−7/4,1),(9/8,−5/4). With the wrong new-V derivative, V remains the correct Horner value, but D becomes 1/2 after the first stage, then (1/2)(1/2)−7/4=−3/2, then (1/2)(−3/2)+9/8=3/8. The correct derivative is −5/4. Differentiating zV_old+a_j requires V_old+zD_old, not V_new+zD_old. The tail-derivative invariant is lost despite correct p evaluation.

3. Any admissible change must cancel p(z), so |p(z)|≤Σ|delta a_j||z|^j≤eta d(z), giving eta≥|p|/d. For contributing terms choose delta a_j=−(p/d)|a_j|conjugate(z^j)/|z^j|. These obey the allowance and their evaluated contributions sum to −p, attaining the lower bound. A zero coefficient stays zero, and a term with z^j=0 contributes nothing and uses delta a_j=0. The constant term always has z^0=1. At d=0 all terms vanish and p=0; delta a=0 is feasible with minimum 0. The quotient 0/0 is not evaluated.

4. At z=0, d=0 and p=0, so eta_min=0; beta_abs=beta_rel=0 because a≠0 and v contains one. At z=1/10, d=|z|³=1/1000 and p=1/1000, so eta_min=1. Support-fixed changes can modify only a_3; the nonzero proposed z becomes a root only if that coefficient is deleted. Euclidean changes may introduce lower coefficients, yielding beta_abs=(1/1000)/sqrt(1+1/100+1/10000+1/1000000), which is positive and less than 1/1000, and beta_rel is the same because ||a||₂=1. The different admissible sets, not a contradiction, explain their different minima.

5. p(2)=3, d=1+4=5 and eta_min=3/5. An attaining componentwise change is delta a=(-3/5,0,-3/5), giving changed coefficients (-8/5,0,2/5) and evaluation -8/5+(2/5)4=0. In the Euclidean problem v=(1,2,4), ||v||₂=sqrt(21), ||a||₂=sqrt(2), so beta_abs=3/sqrt(21), beta_rel=3/sqrt(42). The minimizer is -(3/21)(1,2,4)=(-1/7,-2/7,-4/7); changed coefficients are (-8/7,-2/7,3/7) and evaluation (-8−4+12)/7=0. Both retain a nonzero leading coefficient. The Euclidean change may fill the original zero linear coefficient, whereas the componentwise change cannot.

6. |p(i)|=sqrt(2), d=2 and both coefficient and power norms are sqrt(2). The errors are eta_min=1/sqrt(2), beta_abs=1, beta_rel=1/sqrt(2). The attaining vector is (-(1+i)/2,(-1+i)/2); its evaluation at i is -(1+i), and its norm is 1. Its leading coefficient after change is (1+i)/2, not zero. Scaling coefficients by 2 doubles the raw residual, denominator d, coefficient norm and beta_abs, while eta_min and beta_rel stay 1/sqrt(2). The scaled minimizer is twice the original vector.

7. With real changes r_0,r_1, evaluation is (1+r_0)+i(1+r_1). It vanishes only when both real and imaginary parts vanish: r_0=r_1=−1. Hence the componentwise allowance is 1 and the Euclidean norm sqrt(2). The only feasible polynomial is zero, so no degree-one real-preserving solution exists. The earlier smaller complex minimizers use nonreal changes and are not feasible in this restricted problem. At a real z the same aligned construction would remain real; this witness concerns a nonreal point.

8. For p=z and z=1, eta_min=1 and cancellation requires delta a_1=−1, leaving the zero polynomial. For p=1+z at z=0, eta_min=1 with delta a_0=−1, delta a_1=0 gives the degree-one polynomial z. Thus allowance 1 permits but need not force degree change. In the Euclidean problem beta_abs<|a_n| guarantees |delta a_n|≤||delta a||₂<|a_n|, so the leading coefficient cannot cancel. It is sufficient rather than necessary: a much larger norm change concentrated in lower coefficients can still leave a_n unchanged.

9. Before scaling, p(2)=1, d=3 and eta_min=1/3. The power norm is sqrt(5) and coefficient norm sqrt(2), so beta_rel=1/sqrt(10). Scaling by 10^{-12} changes the raw residual to 10^{-12}, but eta_min remains 1/3 and beta_rel remains 1/sqrt(10). The exact root remains 1 and the proposed input remains distance 1 from it. Tiny raw output caused by coefficient scale is not a forward root-distance statement.

10. At alpha=1, p(1+e)=e(e−delta)=−delta e+e². Thus b_1=−1/8, B=1 and R_f=1/16. For e=1/16, p=−1/256; the bound 2|p|/|b_1| is 2·(1/256)·8=1/16, exactly the true error. Adding delta²/4=1/256 gives p_edit(1+e)=e²−delta e+delta²/4=(e−delta/2)², a double root at 17/16. The original simple-root local bound is satisfied with equality. It does not assert that the edited polynomial remains simple or grant a uniform condition number for that merged root.

11. |e|^m=10^{-12} gives errors 10^{-12},10^{-6},10^{-4} for m=1,2,3. For m≥2, p'(alpha)=0, so the denominator and premise in the simple-root residual bound fail. This is exact algebra, not a numerical anomaly. Multiple-root residuals require a different power-law interpretation and multiplicity-aware iteration analysis.

12. At alpha=1, p'=2, v=(1,1,1) has norm sqrt(3), a=(-1,0,1) has norm sqrt(2) and d(1)=2. Thus kappa_abs=sqrt(3)/2, kappa_rel=sqrt(6)/2 and the componentwise amplification is 1. Because |alpha|=1, relative-root normalization has the same numerical values here. For real tau sufficiently close to zero, the explicit branch sqrt(1−tau) exists and tends to 1. Its difference quotient is -1/(sqrt(1−tau)+1)→−1/2, agreeing with -q(1)/p'(1)=−1/2. This explicit branch verifies the premise rather than inferring a general root-branch existence theorem from a condition formula.

13. p'=1, v(0)=(1,0) and ||a||₂=1, so absolute Euclidean amplification is 1 and the relative-coefficient absolute-root amplification is also 1. The componentwise d(0) is 0 because a_0=0 and the other power vanishes, so its amplification is 0: support-fixed changes keep the constant zero and leave 0 a root. Unrestricted Euclidean change delta a_0 produces p_edit=z+delta a_0 and root −delta a_0. A relative-root normalization divides by |alpha|=0 and is undefined; it cannot be replaced by zero or infinity without declaring a different convention.

14. From the translated p, e p'−p=Σ_{j≥2}(j−1)b_j e^j; divide by p'=b_1+Σ j b_j e^{j−1}. For |e|≤R_N≤1, the denominator perturbation is at most E|e|≤|b_1|/2, so |p'|≥|b_1|/2>0. The numerator is at most C|e|², yielding |e_new|≤(2C/|b_1|)|e|². The condition R_N≤|b_1|/(4C) makes this at most |e|/2, proving invariance and convergence by induction. If C=0, all higher terms and E vanish; the derivative is the constant b_1≠0 and N sends every point directly to alpha. No zero higher-sum denominator is used.

15. About sqrt(2), b_1=2sqrt(2), b_2=1, E=2,C=1, so R_N=min(1,sqrt(2)/2,sqrt(2)/2)=sqrt(2)/2 and K=1/sqrt(2). Since 1<sqrt(2)<3/2, the start's positive error is less than 1/2<R_N. Newton gives (3/2+4/3)/2=17/12, then (17/12+24/17)/2=577/408. Residuals are (289−288)/144=1/144 and (332929−332928)/166464=1/166464. Their convergence is explained by the proved local premises. Two evaluated starts or residuals alone do not establish a global theorem; another start such as 0 has zero derivative for this same quadratic and no valid Newton quotient.

16. The derivative is the nonzero constant 2i, so N(z)=z−2i(z−(1+i))/(2i)=1+i for every z. About alpha=1+i all b_j with j≥2 vanish, so B=E=C=0. Newton is exact in one step everywhere, with the root already terminal if it was the initial point. There is no derivative-zero failure because 2i≠0; a finite represented evaluation could still need its own arithmetic contract.

17. For e=z−1≠0, p/p'=e³/(3e²)=e/3, so e_new=2e/3. Starting e_0=1 gives z_1=1+2/3=5/3 and z_2=1+4/9=13/9. The ratio is exactly 2/3, not quadratic. With known m=3, z−3p/p'=z−e=1 in one step. At that exact root, p=p'=0 and the legitimate branch stops before attempting 0/0. The modified method's use of the exact multiplicity is an explicit premise.

18. With alpha=1 and e=z−1, g=z+1=2+e, so h_0=2,G=J=1. R_m=min(1,1,1/4)=1/4. For m=2 the sufficient ordinary factor is (8−3)/(8−1)=5/7. The limiting factor is (m−1)/m=1/2; a sufficient invariant bound need not be sharp. The modified quadratic constant is 2J/(|h_0|(m−1/4))=2/(2·7/4)=4/7. Its exact denominator remains nonzero for nonroot points in the disk by the |t|≤1/4 proof. At the root stop first.

19. For the cubic cycle, N(0)=0−2/(−2)=1 and N(1)=1−1/1=0; p values are 2 and 1, so neither is a root. For z³−1 at 0, p=−1 and p'=0, so division is unavailable and no Newton step exists. Root existence asserts roots somewhere in C, not convergence from all starts. A cap or derivative refusal must remain a named operational outcome rather than a contradictory claim that the polynomial has no roots.

20. Dividing by 2 gives monic z³−3z²+2z−4, so C_p=[[3,−2,4],[1,0,0],[0,1,0]]. At z=2, w=(4,2,1) and C_p w=(12,4,2), whereas z w=(8,4,2). The residual is (4,0,0), with normalized norm 4/sqrt(21), since ||w||₂=sqrt(21). This is the least absolute operator norm of an unrestricted complex matrix perturbation making normalized w an eigenvector at z. It is not a support-fixed or real-preserving coefficient minimum; the normwise polynomial formula instead uses v=(1,2,4,8), a different vector and denominator.

21. First-row cofactor j=1 contributes (t+c_{n−1})t^{n−1}. For j≥2 the minor's two triangular blocks have determinants (−1)^{j−1} and t^{n−j}; multiplying by sign (−1)^{1+j} gives the positive t^{n−j} cofactor. Summing with c_{n−j} yields the monic polynomial. At j=n the lower block is empty with determinant 1; at n=1 the only minor is empty and gives t+c_0. For any root lambda, lower companion rows equal lambda times the corresponding w coordinates, and the first-row difference is −m_p(lambda)=0. At lambda=0, w has last coordinate 1 and every higher power zero, still nonzero; no division by lambda occurs.

22. At z=1/100, p=z²=1/10000 and d=1/10000, so eta_min=1. The companion w=(1/100,1) has norm sqrt(10001)/100, giving normalized residual 1/(100sqrt(10001)). The root distance is 1/100, much larger for this nonzero point. C=[[0,0],[1,0]] satisfies C C* =diag(0,1), C* C=diag(1,0); it is nonnormal, so the normal forward-distance theorem is unavailable. The residual remains an exact unstructured complex matrix backward minimum. The support-fixed polynomial change must delete the leading coefficient and does not provide a degree-two feasible minimizer.

23. Original det(tI−C)=t²+M. With lower entry 1+epsilon, the determinant is t²+M(1+epsilon), so the constant changes by M epsilon. The matrix edit has one entry epsilon and operator/Frobenius norm |epsilon|. Its corresponding absolute coefficient change has norm |M epsilon|. A general matrix backward number does not automatically equal a coefficient backward number. One needs a proved conversion for the actual allowed matrix structure and coefficient field/support/degree model; here the edit even changed the fixed unit subdiagonal. A structured first-row edit can be interpreted directly, but an unrestricted matrix result alone gives no such constraint.

24. A rounded zero derivative with nonzero residual needs a declared evaluated-derivative/refusal policy and retained failure; it is not an exact zero-derivative proof or root acceptance. Trimming a nonzero leading coefficient changes the input polynomial and degree and needs an explicit perturbation/status. A reached cap is unresolved unless a declared stop was actually satisfied; existence/local theorems cannot mark it success. Four identical approximate roots from four starts are not a verified degree-four multiset: starts may converge to the same root, and multiplicities or missed roots need separate evidence and a matching policy. Zero polynomial means all complex points, not an ordinary finite empty root list; a nonzero constant has no roots. Repeated/clustered roots and library comparisons require declared multiplicity/unresolved treatment and do not supply exact oracles by themselves.

## Checkpoint

You should be able to derive both coefficient backward minima with the correct allowed field and support, explain what scaling changes, and separate them from local simple-root forward error. You should be able to prove Newton's local radius and changed multiplicity rate, identify a cycle and derivative-zero start without contradicting existence, and derive the companion characteristic polynomial and residual while retaining its nonnormal and structure limits.

## Thinking like a researcher

### Questions to ask every time

Use this list, in this order, whenever a root, a residual or a Newton-type iteration appears in a paper, a library or your own code.

1. **What exactly is the input?** Coefficient order, true degree, and whether the list is the zero polynomial or a constant. Which representation is it: coefficients, factors, or a matrix?
2. **Which of the three questions is being asked?** Backward (how wrong must the data be?), forward (how far is the answer from the truth?), or convergence (does this iteration get there from this start?). A number that answers one does not answer the others.
3. **Is the reported quantity absolute or relative?** Multiply everything by 1000 in your head. Does the number change? Does the stopping rule change?
4. **How sensitive is the answer to the data?** Near a simple root, `|p(z)|/|p'(z)|` estimates the current root error. The amplification of absolute Euclidean coefficient changes is instead `kappa_abs = ||v(alpha)||₂/|p'(alpha)|`, under section 5's nearby-root premise. For `p(z) = z−1` at `alpha = 1`, the error estimate is `0/1 = 0`, while `kappa_abs = sqrt(2)/1 = sqrt(2)`. A small slope, a cluster or a repeat can amplify coefficient uncertainty; state that uncertainty and the representation before claiming lost digits.
5. **What does the convergence claim assume?** A simple root, a nonzero derivative, a start inside a stated disk. Which of those were checked for this run?
6. **What rate is observed?** Compute the ratio of successive errors or steps. Digits doubling means quadratic. A ratio tending to `(m − 1)/m` is consistent with multiplicity `m`; confirm the factorization separately.
7. **How can the loop end, and is each ending labelled?** Exact root, declared rule met, derivative refused, step cap, overflow.
8. **Which numbers are theorems, which are measurements, and which are choices?** A basin picture is a finite measurement. A tolerance is a choice. The local quadratic bound is a theorem with hypotheses.

### Where this lives in real systems

- **Library root finders.** The NumPy documentation for `numpy.roots` says the algorithm "relies on computing the eigenvalues of the companion matrix". The documentation for `numpy.polynomial.polynomial.polyroots` says the same and adds two warnings that match sections 5 and 7: roots "with multiplicity greater than 1 will also show larger errors", and "isolated roots near the origin can be improved by a few iterations of Newton's method". Both pages are in the sources.
- **Eigenvalues.** `numpy.linalg.eigvals` calls LAPACK's `_geev` routines, which work on the matrix by the QR iteration of lesson 078, not on a characteristic polynomial. In this repository `np.linalg.eigh` is called in [code/11_linear_algebra_lora.py](../../../code/11_linear_algebra_lora.py) at the line `vals, vecs = np.linalg.eigh(S2)`.
- **Optimisers.** The training code of this course uses first-order methods. [tutorial/18_optimization_deep_dive.md](../../../tutorial/18_optimization_deep_dive.md), section 18.3, derives SGD, momentum, Adagrad, RMSProp, Adam and AdamW; none of them forms a Hessian. Kingma and Ba describe Adam as "an algorithm for first-order gradient-based optimization of stochastic objective functions" that "has little memory requirements". Section 6 of this lesson counted why: for a million parameters the Hessian alone is `10^12` numbers.
- **Second-order research.** Martens (2010) trains deep autoencoders with a method that never stores the Hessian and uses only products of the Hessian with a vector. Martens and Grosse (2015) approximate a curvature matrix layer by layer as a Kronecker product of two much smaller matrices. Bottou, Curtis and Nocedal (2016) survey both the stochastic gradient method and "methods that make use of second-order derivative approximations".

### A small investigation

**Question.** In the basin picture of section 8, the three roots of `z³ − 1` received 35.32, 32.34 and 32.34 percent of the starts. Is the larger share of the root 1 a property of Newton's method on this polynomial, or of the square shape of the grid? And for `z³ − 2z + 2`, are the starts that reach no root really captured by the cycle `0 → 1 → 0`?

**Prediction, written before running.** Let `ω = −1/2 + i sqrt(3)/2 ≈ −1/2 + 0.8660254037844386i`, with the exact expression defining `ω`. Then `ω³ = 1`; multiplying by `ω` rotates the plane by 120 degrees. For `p(z) = z³ − 1` the Newton map satisfies `N(ωz) = ωz − (ω³z³ − 1)/(3ω²z²) = ω[z − (z³ − 1)/(3ω³z²)] = ωN(z)`. So rotating a start by 120 degrees rotates its whole path by 120 degrees, and the basins are rotated copies of one another. A square is not unchanged by a 120-degree rotation; a disk centred at 0 is. Prediction: on the disk `|z| ≤ 2` the three shares are equal, near 33.3 percent each. For the second cubic: nearly all capped starts end near 0 or 1.

**Method.** Use the grid points of a 401-by-401 grid on the square that lie in the disk `|z| ≤ 2`. Run at most 80 Newton steps from each and label each start as in section 8. For the second cubic, select the starts capped at 80 steps, restart them from their original points for 200 steps, and count those within `1e-6` of 0 or of 1.

**Criterion, decided before running.** The prediction is confirmed if (a) each share for `z³ − 1` is within 0.5 percentage points of 33.33; (b) the two complex roots receive exactly equal counts (an empirical prediction here, not a consequence guaranteed by the rounded grid); (c) at least 95 percent of the capped starts of the second cubic end within `1e-6` of a cycle point. One failure refutes it.

<!-- run:079-17 -->
```python
import numpy as np


def reached(coeffs_desc, roots, starts, max_steps=80, tol=1e-8):
    """Index of the root each start reaches under Newton's method; -1 for the step cap; -2 for a refusal."""
    p = np.poly1d(coeffs_desc)
    dp = p.deriv()
    z = starts.astype(complex).copy()
    label = np.full(z.shape, -1)
    active = np.ones(z.shape, dtype=bool)
    # Apply the declared distance gate at the start, before any derivative division.
    for index, root in enumerate(roots):
        hit = active & (np.abs(z - root) < tol)
        label[hit] = index
        active &= ~hit
    for _ in range(max_steps):
        slope = dp(z)
        refused = active & (slope == 0) & (p(z) != 0)
        label[refused] = -2
        active &= ~refused
        step = np.zeros_like(z)
        step[active] = p(z[active]) / slope[active]
        z = z - step
        for index, root in enumerate(roots):
            hit = active & (np.abs(z - root) < tol)
            label[hit] = index
            active &= ~hit
    return label


axis = np.linspace(-2, 2, 401)
grid = axis[None, :] + 1j * axis[:, None]
disk = grid[np.abs(grid) <= 2.0]

roots = [1.0, -0.5 + 0.8660254037844386j, -0.5 - 0.8660254037844386j]
label = reached([1, 0, 0, -1], roots, disk)
shares = [100 * np.mean(label == i) for i in range(3)]
print("z^3 - 1, starts in the disk |z| <= 2:", len(disk), "starts")
print("   shares in percent:", [round(float(s), 2) for s in shares])
print("   counts for the two complex roots:", int(np.sum(label == 1)), int(np.sum(label == 2)))
print("   refused:", int(np.sum(label == -2)), "  capped:", int(np.sum(label == -1)))

roots2 = list(np.roots([1, 0, -2, 2]))
label2 = reached([1, 0, -2, 2], roots2, disk)
capped = label2 == -1
print("z^3 - 2z + 2, same starts:")
print("   capped after 80 steps:", int(np.sum(capped)), f"({100 * np.mean(capped):.2f} percent)")
p = np.poly1d([1, 0, -2, 2])
z = disk[capped].copy()
for _ in range(200):
    z = z - p(z) / p.deriv()(z)
near_cycle = (np.abs(z) < 1e-6) | (np.abs(z - 1) < 1e-6)
print("   of those, within 1e-6 of the cycle points 0 or 1 after restarting for 200 steps:", int(np.sum(near_cycle)))
```
<!-- out:079-17 -->
```text
z^3 - 1, starts in the disk |z| <= 2: 125629 starts
   shares in percent: [33.36, 33.32, 33.32]
   counts for the two complex roots: 41862 41862
   refused: 1   capped: 0
z^3 - 2z + 2, same starts:
   capped after 80 steps: 1661 (1.32 percent)
   of those, within 1e-6 of the cycle points 0 or 1 after restarting for 200 steps: 1658
```

**Result.** (a) holds: 33.36, 33.32 and 33.32 percent of 125629 starts. (b) holds: 41862 and 41862. (c) holds: 1658 of 1661 capped starts, 99.8 percent, end within `1e-6` of a cycle point. The larger share in section 8 came from the corners of the square, not from the method. The remaining differences of 0.04 percentage points are what a square grid of points inside a disk leaves over, since the grid itself is not rotation symmetric. Three of those starts are not near the cycle after the restarted 200-step run; the two runs were separate, not 280 consecutive steps. This check does not classify those three trajectories.

**What would have changed my mind.** Shares on the disk still near 35, 32, 32 would have meant the rotation argument was wrong or the code did not implement the map. Unequal counts would refute the exact-count prediction for this computation and call for checks of grid and iteration rounding. The mathematical map is conjugation symmetric, but `np.linspace(-2, 2, 401)` has 172 entries unequal to the negative of their reversed partners. Capped starts scattered away from 0 and 1 would refute the near-cycle prediction; they could still be slow, divergent, or attracted elsewhere. What this does not show: anything about other polynomials, about what happens exactly on the boundaries between basins, or about steps beyond the cap.

### Say it in one minute

"A residual tells me how far the output is from zero, not how far my number is from a root. Dividing the residual by the right scale gives a backward error: the fraction by which the coefficients would have to change for my number to be an exact root. That is relative, so it survives rescaling. To turn it into an error in the root I need the conditioning: near a simple root, error is about residual over slope; at a repeated root the derivative vanishes; at clustered simple roots it remains nonzero but can be small relative to coefficient scale, so a tiny residual can hide a large error. Wilkinson's polynomial shows the extreme case: changing one coefficient in the tenth digit makes ten roots complex. Newton's method follows the tangent line to the axis. Close to a simple root the new error is bounded by a fixed constant times the old error squared, so correct digits roughly double; near a root of multiplicity m the error ratio tends to m minus one over m. Far from a root nothing is promised: the slope can be zero, the iterates can cycle, and which root a start reaches can change with a tiny move of the start. For minimisation the same step is 'jump to the bottom of the second-order Taylor model'. It needs the Hessian, which for a million parameters is a trillion numbers, and that is why deep learning uses first-order methods and cheap approximations of curvature."

## More practice, fully worked

### Problem 1 (routine, by hand)

Apply two Newton steps to `p(x) = x² − 3` from `x_0 = 2`, in exact fractions. Give the residual after each step.

**Solution.** `p'(x) = 2x`.

1. `p(2) = 4 − 3 = 1`. `p'(2) = 4`. Step `−1/4`. `x_1 = 2 − 1/4 = 7/4`.
2. `p(7/4) = 49/16 − 48/16 = 1/16`. `p'(7/4) = 7/2`. Step `−(1/16)(2/7) = −2/112 = −1/56`.
3. `x_2 = 7/4 − 1/56 = 98/56 − 1/56 = 97/56`.
4. Residual at `x_2`: by the pattern of section 6 it is the square of the last step, `(1/56)² = 1/3136`. Direct check: `97² = 9409`, `56² = 3136`, `3 · 3136 = 9408`, so `9409/3136 − 3 = 1/3136`.

As decimals: `2`, `1.75`, `1.732142...`; the square root of 3 is `1.732050...`. Correct digits after the point: 0, 1, 3.

### Problem 2 (by hand, backward errors)

For `p(z) = z² − 2` and the proposed root `z = 3/2`, compute `eta_min`, the componentwise changes, `beta_abs` and `beta_rel`. Which coefficient is not allowed to change in the componentwise problem?

**Solution.** Ascending coefficients: `a_0 = −2, a_1 = 0, a_2 = 1`.

1. `p(3/2) = 9/4 − 2 = 1/4`.
2. `d(3/2) = |−2| + 0·(3/2) + 1·(9/4) = 8/4 + 9/4 = 17/4`.
3. `eta_min = (1/4)/(17/4) = 1/17`.
4. Changes: `delta a_j = −[p/d]|a_j| = −(1/17)|a_j|`. So `delta a_0 = −2/17`, `delta a_1 = 0`, `delta a_2 = −1/17`. The coefficient `a_1 = 0` is held fixed: a relative change of a zero coefficient is zero.
5. Changed polynomial: `−36/17 + (16/17)z²`. At `3/2`: `−36/17 + (16/17)(9/4) = −36/17 + 36/17 = 0`.
6. `||v||₂² = 1 + 9/4 + 81/16 = 133/16`, so `beta_abs = (1/4)/(sqrt(133)/4) = 1/sqrt(133) ≈ 0.0867`.
7. `||a||₂² = 4 + 0 + 1 = 5`, so `beta_rel = 1/sqrt(665) ≈ 0.0388`.

The Euclidean minimiser, unlike the componentwise one, does change `a_1`: its middle entry is `−p · (3/2)/||v||² = −(1/4)(3/2)(16/133) = −6/133`.

### Problem 3 (find and repair the error)

A routine accepts a candidate root when `abs(p(x)) < 1e-8`. It is used on `p(x) = c(x − 1)` for two values of `c`. Find what goes wrong and repair it.

<!-- run:079-18 -->
```python
def p(x, c):
    return c * (x - 1.0)          # the root is 1 for every nonzero c


def accept_by_residual(x, c, tol=1e-8):
    return abs(p(x, c)) < tol


def accept_by_backward_error(x, c, tol=1e-8):
    d = abs(c) * 1.0 + abs(c) * abs(x)          # |a_0| + |a_1| |x| with a_0 = -c, a_1 = c
    return abs(p(x, c)) / d < tol


print("candidate x = 2.0, whose distance from the root is 1.0")
for c in (1.0, 1e-12):
    print(f"   c = {c:.0e}: |p(x)| = {abs(p(2.0, c)):.0e}   residual test accepts: {accept_by_residual(2.0, c)}"
          f"   backward-error test accepts: {accept_by_backward_error(2.0, c)}")
print("candidate x = 1.0 + 1e-10")
for c in (1.0, 1e-12):
    x = 1.0 + 1e-10
    print(f"   c = {c:.0e}: |p(x)| = {abs(p(x, c)):.1e}   residual test accepts: {accept_by_residual(x, c)}"
          f"   backward-error test accepts: {accept_by_backward_error(x, c)}")
```
<!-- out:079-18 -->
```text
candidate x = 2.0, whose distance from the root is 1.0
   c = 1e+00: |p(x)| = 1e+00   residual test accepts: False   backward-error test accepts: False
   c = 1e-12: |p(x)| = 1e-12   residual test accepts: True   backward-error test accepts: False
candidate x = 1.0 + 1e-10
   c = 1e+00: |p(x)| = 1.0e-10   residual test accepts: True   backward-error test accepts: True
   c = 1e-12: |p(x)| = 1.0e-22   residual test accepts: True   backward-error test accepts: True
```

**Solution.** With `c = 1e-12` the residual test accepts `x = 2.0`, whose distance from the only root is 1. The residual `1e-12` is small because every coefficient is small, not because `x` is near a root. The repair divides the residual by `d(x) = |a_0| + |a_1||x|`, which gives `eta_min` (section 3). For `x = 2`, `eta_min = 1/3` for every `c`, and the repaired test rejects it for both. For the good candidate `1 + 1e-10`, both tests accept for both values of `c`. The repaired test changes only the wrong decision.

### Problem 4 (explain aloud)

Without writing anything, explain to a colleague why "the residual is `1e-12`" does not mean "the root is right to 12 digits". Use one example for scaling and one for multiplicity.

**Model answer.** "The residual is the value of the polynomial at my candidate. Two things can make it small while the candidate is far from a root. First, scale. Take one times ten to the minus twelve, times x minus one. At x equals two the value is ten to the minus twelve, and the root is at one, a whole unit away. The cure is to divide by the size the terms could add up to, which gives a relative backward error; here it is one third, not small at all. Second, multiplicity. Take x minus one, squared. If the value is ten to the minus twelve, then the absolute value of x minus one is ten to the minus six: six digits, not twelve. The graph is flat where it touches zero, so a wide range of inputs gives nearly zero output. Only near a simple root, with the slope known, can I say error is about residual over slope."

### Problem 5 (coding)

Write Newton's method for the cube root of 2, as a root of `x³ − 2`, in exact fractions from `x_0 = 1`. Print the number of correct digits at each step and the ratio to the previous count. Predict the ratio before running.

**Solution.** Prediction: the digit-count ratio should tend to 2 once the iterate enters the local disk. Simplicity alone is not enough. Put `alpha = 2^(1/3)`. Expanding `(alpha+e)³−2` gives `b_1 = 3alpha²`, `b_2 = 3alpha`, `b_3 = 1`. Thus `E = 6alpha+3`, `C = 3alpha+2`, and `R_N = 3alpha²/[4(3alpha+2)] ≈ 0.205986` (six decimal places). The other denominator, `2E = 12alpha+6`, is smaller than `4C = 12alpha+8`, so this is the minimum in section 6. The initial error `alpha−1 ≈ 0.259921` is outside the disk. The first exact iterate is `4/3`; its error `4/3−alpha ≈ 0.073412` is inside. The theorem applies from that iterate onward.

<!-- run:079-19 -->
```python
from decimal import Decimal, getcontext
from fractions import Fraction

getcontext().prec = 200
TARGET = Decimal(2) ** (Decimal(1) / Decimal(3))          # the cube root of 2 to about 200 digits


def newton_cube_root(start, steps):
    """Newton's method for p(x) = x^3 - 2 in exact fractions. Returns the list of iterates."""
    x, out = Fraction(start), [Fraction(start)]
    for _ in range(steps):
        x = x - (x**3 - 2) / (3 * x**2)
        out.append(x)
    return out


print(" k   correct digits   ratio to previous")
previous = None
for k, x in enumerate(newton_cube_root(1, 7)):
    error = abs(Decimal(x.numerator) / Decimal(x.denominator) - TARGET)
    digits = float(-error.log10())
    ratio = "" if previous is None else f"{digits / previous:.2f}"
    print(f"{k:2d}   {digits:14.2f}   {ratio}")
    previous = digits
print("first three iterates:", [str(v) for v in newton_cube_root(1, 2)])
```
<!-- out:079-19 -->
```text
 k   correct digits   ratio to previous
 0             0.59   
 1             1.13   1.94
 2             2.40   2.12
 3             4.91   2.04
 4             9.91   2.02
 5            19.92   2.01
 6            39.94   2.01
 7            79.99   2.00
first three iterates: ['1', '4/3', '91/72']
```

The ratio settles at `2.00`: `1.13, 2.40, 4.91, 9.91, 19.92, 39.94, 79.99` digits. First iterates by hand: `x_1 = 1 − (1 − 2)/3 = 4/3`; then `p(4/3) = 64/27 − 54/27 = 10/27`, `p'(4/3) = 16/3`, step `−(10/27)(3/16) = −5/72`, `x_2 = 96/72 − 5/72 = 91/72`, as printed.

### Problem 6 (connects to machine learning)

A least-squares loss `f(w) = (1/2n) Σ (x_i · w − y_i)²` with three parameters is quadratic in `w`. Here `n` is the number of samples, `x_i` is row `i` of the real design matrix `X`, `w` is the parameter column, and `y_i` is the target for sample `i`. Compare one Newton step with gradient descent. Explain both results.

To derive the code, put `r_i = Σ_j X_ij w_j − y_i`. First, `∂r_i/∂w_j = X_ij`. Second, the chain rule gives `∂(r_i²/2)/∂w_j = r_i X_ij`. Sum and divide by `n`: `g_j = (1/n) Σ_i X_ij r_i`, or `g = Xᵀ(Xw−y)/n`. Finally, differentiate in `w_k`: `H_jk = (1/n) Σ_i X_ij X_ik`, or `H = XᵀX/n`. Full column rank makes `H` positive definite; then its inverse exists and the quadratic has a unique minimiser.

<!-- run:079-20 -->
```python
import numpy as np

rng = np.random.default_rng(1)
X = rng.standard_normal((50, 3)) * np.array([3.0, 1.0, 0.3])
y = X @ np.array([1.0, -2.0, 0.5])
n = len(X)


def loss(w):
    return float(np.sum((X @ w - y) ** 2) / (2 * n))


def gradient(w):
    return X.T @ (X @ w - y) / n


H = X.T @ X / n                                   # the Hessian; constant, because the loss is quadratic
eigenvalues = np.linalg.eigvalsh(H)
print("Hessian eigenvalues:", eigenvalues.round(4).tolist(), " condition number:", round(float(eigenvalues[-1] / eigenvalues[0]), 1))

w0 = np.zeros(3)
w_newton = w0 - np.linalg.solve(H, gradient(w0))  # one Newton step: solve H s = -g, then w + s
print(f"loss at the start {loss(w0):.6f};  after ONE Newton step {loss(w_newton):.3e};  w = {w_newton.round(6).tolist()}")

eta = 1.0 / eigenvalues[-1]                       # a safe fixed step size for gradient descent
w = w0.copy()
for k in range(1, 2001):
    w = w - eta * gradient(w)
    if k in (1, 10, 100, 1000, 2000):
        print(f"gradient descent, step {k:4d}: loss {loss(w):.3e}")
print(f"predicted factor per step for the slowest direction: 1 - eta * smallest = {1 - eta * eigenvalues[0]:.4f}")
```
<!-- out:079-20 -->
```text
Hessian eigenvalues: [0.0686, 0.7874, 6.8599]  condition number: 100.1
loss at the start 5.000131;  after ONE Newton step 4.925e-31;  w = [1.0, -2.0, 0.5]
gradient descent, step    1: loss 1.219e+00
gradient descent, step   10: loss 1.438e-01
gradient descent, step  100: loss 1.511e-03
gradient descent, step 1000: loss 2.125e-11
gradient descent, step 2000: loss 4.011e-20
predicted factor per step for the slowest direction: 1 - eta * smallest = 0.9900
```

**Solution.**

1. For this positive-definite quadratic loss the second-order Taylor model is not an approximation: it is the loss. Its Hessian `H = XᵀX/n` is the same at every point. The bottom of the model is the bottom of the loss, so one Newton step, `w − H⁻¹g`, lands on the minimiser in exact arithmetic. The floating-point output shows a loss of `4.9e-31` after one step and `w = (1, −2, 0.5)`, the values the data were generated with.
2. Let `w_*` be the minimiser and `e = w−w_*` the parameter error. The quadratic gradient is `g(w) = Hw−Xᵀy/n`, and `g(w_*) = 0`. Subtracting gives `g(w) = H(w−w_*) = He`. A gradient step therefore gives `e_new = w−eta g(w)−w_* = e−eta He = (I−eta H)e`, where `I` is the identity matrix. If `e = a v` lies along an eigenvector with `Hv = lambda v`, then `e_new = a(v−eta lambda v) = a(1−eta lambda)v`. This is the factor for the signed error component; its squared contribution to the quadratic loss gets the squared factor. Here `eta = 1/(largest eigenvalue)`. For the largest eigenvalue that factor is 0. For the smallest it is `1 − 0.0686/6.8599 ≈ 0.9900` (four decimal places, using rounded eigenvalues). So the slowest direction loses 1 percent per step, and the loss, which is squared error, about 2 percent per step. After 1000 steps the loss is `2.1e-11`; after 2000, `4.0e-20`.
3. The ratio of largest to smallest eigenvalue, `100.1`, is the condition number of `H`, the same idea as section 5 in a new place. It sets the speed of the first-order method. Exact Newton reaches the minimiser in one step for this quadratic regardless of that ratio. A floating-point solve can still amplify errors in `H` or `g`. For `H = diag(1, epsilon)`, a gradient error `(0, delta)` changes the step by `(0, −delta/epsilon)`; `epsilon = delta = 10^{−16}` gives a unit error in the second component.
4. The price: this `H` is 3 by 3. For `d` parameters it has `d²` entries and solving costs about `d³/3` operations (section 6). This is the same toy as section 18.2 of [tutorial/18_optimization_deep_dive.md](../../../tutorial/18_optimization_deep_dive.md), which uses curvatures 1 and 100.

### Problem 7 (by hand, a diagnosis)

A Newton run prints successive errors `0.667, 0.444, 0.296, 0.198`. What is the likely multiplicity of the root? Confirm with `p(z) = (z − 1)³` from `z = 2`.

**Solution.**

1. Ratios, rounded to three decimal places: `0.444/0.667 ≈ 0.666`, `0.296/0.444 ≈ 0.667`, `0.198/0.296 ≈ 0.669`. These suggest a limiting ratio near `2/3`.
2. Section 7: the ratio is `(m − 1)/m`. `(m − 1)/m = 2/3` gives `m = 3`.
3. Confirm: `p(2) = 1`, `p'(z) = 3(z − 1)²`, `p'(2) = 3`. New point `2 − 1/3 = 5/3`, error `2/3 ≈ 0.667`. Next: `p(5/3) = 8/27`, `p'(5/3) = 3 · 4/9 = 4/3`, step `−(8/27)(3/4) = −2/9`, new point `15/9 − 2/9 = 13/9`, error `4/9 ≈ 0.444`. The errors are `(2/3)^k`: `0.667, 0.444, 0.296, 0.198`.
4. The modified step with `m = 3`: `2 − 3 · (1/3) = 1`. The exact root in one step, because here `g` is constant.

## Notebook

The companion notebook is [pq079_polynomial_root_residuals_conditioning_and_newton_methods.ipynb](../../../notebooks/prereq_steps/pq079_polynomial_root_residuals_conditioning_and_newton_methods.ipynb). It follows this lesson in order. Each code cell is preceded by what it does, a "Say it aloud" line and a "Predict first" prompt, and is followed by "What to notice". Values you can change are marked `# <- edit me`: the polynomial and point for Horner's rule and the backward errors, the start of the Newton run, the multiplicity, the size of the coefficient change in the Wilkinson experiment, and the cubic and grid size of the basin map. The notebook draws this lesson's figures live, adds a tangent-line plot that follows your start, and ends with five "Try it" exercises with worked answer cells.

## Sources

Every URL below was opened on 2026-12-08, and the cited statement was read on the page.

**Primary sources**

1. NumPy Developers, "`numpy.roots`", NumPy v2.5 Manual, <https://numpy.org/doc/stable/reference/generated/numpy.roots.html>, accessed 2026-12-08. States that the polynomial is `p[0] * x**n + p[1] * x**(n-1) + ... + p[n-1]*x + p[n]` (descending order), that "the algorithm relies on computing the eigenvalues of the companion matrix", and that the function is part of the old polynomial API. Used in sections 1 and 9.
2. NumPy Developers, "`numpy.polynomial.polynomial.polyroots`", NumPy v2.5 Manual, <https://numpy.org/doc/stable/reference/generated/numpy.polynomial.polynomial.polyroots.html>, accessed 2026-12-08. States that the coefficients are in increasing order of power, that "the root estimates are obtained as the eigenvalues of the companion matrix", that roots "with multiplicity greater than 1 will also show larger errors", and that "isolated roots near the origin can be improved by a few iterations of Newton's method". Used in section 1 and in "Where this lives in real systems".
3. NumPy Developers, "`numpy.linalg.eigvals`", NumPy v2.5 Manual, <https://numpy.org/doc/stable/reference/generated/numpy.linalg.eigvals.html>, accessed 2026-12-08. States that it is implemented with the `_geev` LAPACK routines. Used in section 9.
4. Python Software Foundation, "Built-in Types", Python 3.13 documentation, <https://docs.python.org/3.13/library/stdtypes.html>, accessed 2026-12-08. Note 5 of the numeric operations table: "Python defines `pow(0, 0)` and `0 ** 0` to be `1`, as is common for programming languages." Used in section 1.
5. Python Software Foundation, "`fractions` — Rational numbers", Python 3.13 documentation, <https://docs.python.org/3.13/library/fractions.html>, accessed 2026-12-08. The `Fraction` type of every exact snippet, and the `ZeroDivisionError` for a zero denominator shown in snippet 079-11.
6. Python Software Foundation, "`decimal` — Decimal fixed-point and floating-point arithmetic", Python 3.13 documentation, <https://docs.python.org/3.13/library/decimal.html>, accessed 2026-12-08. States that "the decimal module has a user alterable precision (defaulting to 28 places)", that `Decimal.sqrt()` returns "the square root of the argument to full precision", and that `log10()` is correctly rounded. Used in snippets 079-09 and 079-19.
7. SymPy Development Team, "Polynomials Manipulation Module Reference", <https://docs.sympy.org/latest/modules/polys/reference.html>, accessed 2026-12-08. Documents `nroots(f, n=15, maxsteps=50, cleanup=True)`: "Compute numerical approximations of roots of `f`." Used in snippet 079-07.
8. J. Martens, "Deep learning via Hessian-free optimization", *Proceedings of the 27th International Conference on Machine Learning*, 2010, <https://www.cs.toronto.edu/~jmartens/docs/Deep_HessianFree.pdf>, accessed 2026-12-08. Section 2 states the quadratic model `f(θ + p) ≈ f(θ) + ∇f(θ)ᵀp + ½ pᵀBp`, that "finding a good search direction then reduces to minimizing this quadratic", and that Newton's method "is impractical on large models due to the quadratic relationship between the size of the Hessian and the number of parameters". The paper also states that the product `Hd` can be computed "at the cost of a single extra gradient evaluation". Used in section 6.
9. D. P. Kingma and J. Ba, "Adam: A Method for Stochastic Optimization", arXiv:1412.6980, <https://arxiv.org/abs/1412.6980>, accessed 2026-12-08. The abstract calls Adam "an algorithm for first-order gradient-based optimization of stochastic objective functions" and says it "has little memory requirements". Used in section 6 and in "Where this lives in real systems".
10. L. Bottou, F. E. Curtis and J. Nocedal, "Optimization Methods for Large-Scale Machine Learning", arXiv:1606.04838, <https://arxiv.org/abs/1606.04838>, accessed 2026-12-08. Only the abstract was read. It says that "the stochastic gradient (SG) method has traditionally played a central role" and that the paper discusses "methods that make use of second-order derivative approximations". Used in "Where this lives in real systems".
11. J. Martens and R. Grosse, "Optimizing Neural Networks with Kronecker-factored Approximate Curvature", arXiv:1503.05671, <https://arxiv.org/abs/1503.05671>, accessed 2026-12-08. Only the abstract was read. It describes approximating blocks of the Fisher information matrix "as being the Kronecker product of two much smaller matrices". Used in section 6 and in "Where this lives in real systems".

12. NumPy Developers, "`numpy.kron`", NumPy v2.5 Manual, <https://numpy.org/doc/stable/reference/generated/numpy.kron.html>, accessed 2026-12-08. Defines the product using "blocks of the second array scaled by the first" and displays the two-dimensional block layout. Used in section 6.

**Secondary sources to expand with**

- Wikipedia, "Newton's method", <https://en.wikipedia.org/wiki/Newton%27s_method>: names Isaac Newton and Learner Raphson, gives the iteration, states that for a simple root "the number of correct digits roughly doubles with each step", gives the cycle of `x³ − 2x + 2` between 0 and 1, the modified step for a known multiplicity, basins of attraction, and the use for minimisation, `x_{n+1} = x_n − f′(x_n)/f″(x_n)`.
- Wikipedia, "Wilkinson's polynomial", <https://en.wikipedia.org/wiki/Wilkinson%27s_polynomial>: states that James H. Wilkinson used the polynomial in 1963, describes the change of the `x^19` coefficient by `2^{−23}`, the root 20 moving to about 20.8 and a complex pair near `16.73 ± 2.81i`, and gives the derivative of a root with respect to a coefficient, `−c(α_j)/p′(α_j)`. Snippet 079-07 reproduces those numbers independently.

**Unverified**

- Wilkinson's own 1963 text was not opened. The attribution and the year rest on the Wikipedia article above; the numbers were recomputed here.
- B. Pearlmutter's 1994 paper on exact Hessian-vector products was not opened. It is known here only through Martens (2010), which cites it.
- The rate of `10^12` operations per second in snippet 079-15 is an assumption chosen for the arithmetic. It is not a measurement of any machine. The count of `n³/3` operations for elimination is the leading term for a dense system and ignores memory traffic.
- The statement in section 8 that careful papers report several seeds is a description of common practice. No survey was opened to quantify it.
- The basin pictures and shares are finite computations on grids with step caps. Nothing in this lesson proves the structure of the true basins.
