# Algebra assessment worked solutions

These solutions demonstrate the required reasoning. A program can check selected numeric cases; it does not replace the proofs or the domain analysis.

1. Denominator `(x−2)(x+2)` vanishes at ±2. Domain `ℝ\{−2,2}`, or `(-∞,−2)∪(−2,2)∪(2,∞)`. Negation: there exists an allowed x whose output is nonpositive. x=0 gives −1/4 and is a witness.
2. Write odd integers as 2a+1 and 2b+1 with integer a,b. Their sum is `2(a+b+1)`, even. The irrational product claim fails for √2 times √2, which equals the rational number two. Both factors meet the hypothesis.
3. At n=1, two equals 1×2. Assuming the sum through k equals k(k+1), add `2(k+1)` to get `(k+1)(k+2)`, the formula at k+1. The base and arbitrary-k step prove the positive-integer claim.
4. `(3x+2)(x+3)` expands to `3x²+11x+6`. Zeros are −2/3 and −3. Dividing the original polynomial by x+3 restricts the domain to x≠−3, even though cancellation gives 3x+2 there. The rational expression therefore has only the zero −2/3.
5. From x−y=−1, x=y−1. Substitute: `3y−3+2y=12`, so y=3 and x=2. Checks: 6+6=12 and 2−3=−1. In the second system, subtract twice the first from the second to obtain `0=1`; it is inconsistent.
6. `2(t−3)²+5`. Unrestricted minimum five at t=3. For t≥5, `t−3≥2`, so minimum 13 at t=5. The unrestricted minimizer is outside the restricted domain.
7. Both arguments must be positive, so x>1. Combine logs: `log_2(x²−1)=3`, hence x²=9. Of the candidates ±3 only three lies in the original domain. Check: log₂2+log₂4=1+2=3.
8. Need `3^k≥200/3`. At k=3 the count is 810; at k=4 it is 2430. Since the sequence strictly increases, four is the first nonnegative integer step.
9. Let S=5+15+...+5·3^(n−1), n≥1. Subtract S from 3S to get `2S=5(3^n−1)`. Thus `S=5(3^n−1)/2`; at n=4 it is 200. At n=0 the empty sum is zero. For ratio one, summing n copies of five gives 5n; dividing by r−1 would be invalid.
10. Fixed point solves u*=u*/3+2, yielding three. Terms are 0, 2, 8/3, 26/9. For n≥0, the deviation is `u_n−3=−3(1/3)^n`, nonzero at every finite n, but approaching zero. It converges to three without reaching it in a finite number of exact updates.
11. Displacement (8,6), distance ten, midpoint (1,2). The circle is `(x+3)²+(y+1)²=100`.
12. Angles `7π/6` and `11π/6`; add 2kπ to either for integer k to obtain all real solutions. Principal arcsine returns −π/6, one representative whose full-turn translates give the second family, and misses the other family by itself.
13. Multiply by 2+i: numerator `2+i+6i+3i²=−1+7i`, denominator five, giving `−1/5+(7/5)i`. The quadratic becomes `(z−2)²=−9`, so z=2±3i. Substituting either gives zero.
14. C(7,3)=35 unordered subsets; P(7,3)=210 ordered selections. All subsets: 2⁷=128. Nonempty proper subsets: 126, excluding the empty and full sets, which are distinct for n=7.
15. A→C and B→C permit A,B,C or B,A,C. A directed cycle would demand that a vertex occur before itself by following the cycle's required inequalities, which no linear order can satisfy.
16. For n≥1, `2n²≤2n²+5n+4≤11n²`. Choose lower constant two, upper constant eleven, threshold one. This bounds the specified count up to constants, if the polynomial models that count. It supplies neither seconds nor machine performance nor a guarantee that a different implementation has that count.
17. Trace `(total,term)`: `(0,2)`, `(2,6)`, `(8,18)`, `(26,54)`, `(80,162)`. The sum includes terms 2,6,18,54; 162 is the next unadded term. The geometric formula gives `2(3⁴−1)/(3−1)=80`.
18. An example establishes a particular case; a proof covers the stated claim from assumptions. A minimizer is an input attaining the smallest objective value; the minimum is that value. Residuals a,b give sum of squares a²+b² and square of sum a²+2ab+b², generally different. Python assignment binds a name to a value; comparison returns a Boolean for the compared values. A resource-count argument models work as a function of input; a benchmark observes one implementation under recorded conditions.

## Translating one step from each answer

These Python expressions illustrate a step after the named variables have been assigned. They do not replace the symbolic proofs or enumerate infinite solution sets. Import `math` where a mathematical function is used. For exact rational calculations use `Fraction` from `fractions` rather than a rounded decimal.

| Problem | A Python translation and its scope |
| --- | --- |
| 1 | `x not in (-2, 2)` checks the exclusions for a supplied real-valued x |
| 2 | `(2*a + 1) + (2*b + 1) == 2*(a + b + 1)` checks the derived identity at supplied integers a,b |
| 3 | `sum(2*k for k in range(1, n+1)) == n*(n+1)` checks a chosen positive integer n |
| 4 | `(3*x + 2)*(x + 3)` evaluates the factored polynomial; check `x != -3` before evaluating the quotient |
| 5 | `(3*x + 2*y == 12) and (x - y == -1)` verifies both constraints for a supplied pair |
| 6 | `2*(t - 3)**2 + 5` evaluates vertex form; `t >= 5` separately checks the restricted domain |
| 7 | `math.log2(x - 1) + math.log2(x + 1)` evaluates only after requiring x>1; at x=3 it is 3.0 |
| 8 | `30 * 3**k >= 2000` tests a supplied nonnegative integer step |
| 9 | `5*(3**n - 1)//2` computes the exact integer sum for n≥0; divisibility by two follows from odd 3^n |
| 10 | `u = u/3 + 2` expresses one recurrence update; use an initial Fraction to preserve exact rational values |
| 11 | `math.hypot(5 - (-3), 5 - (-1))` computes the approximate distance, 10.0 in this example |
| 12 | `math.isclose(math.sin(theta), -0.5, rel_tol=0, abs_tol=1e-12)` checks one candidate angle in radians |
| 13 | `(1 + 3j)/(2 - 1j)` computes the complex quotient; Python uses j for the imaginary unit |
| 14 | `math.comb(7, 3)` and `math.perm(7, 3)` distinguish subset and ordered-selection counts |
| 15 | `order.index("A") < order.index("C") and order.index("B") < order.index("C")` checks these edges for a list containing each vertex exactly once |
| 16 | `2*n**2 <= 2*n**2 + 5*n + 4 <= 11*n**2` checks one n; the proof covers all n≥1 |
| 17 | `total = total + term` followed by `term = 3 * term` performs the two distinct updates |
| 18 | `a**2 + b**2` versus `(a+b)**2` encodes the two loss expressions; `x = 3` binds a name while `x == 3` compares its value |

[Assessment](02_algebra_core.md) · [Course map](../COURSE_MAP.md)
