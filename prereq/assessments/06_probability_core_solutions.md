# Probability core assessment — worked solutions

These solutions answer the [24 assessment problems](06_probability_core.md). The finite and continuous models are stipulated mathematical examples, not measurements. Exact calculations check consequences of those models; they do not validate an application or establish a sampling mechanism.

## Models events and recorded values

### 1. Normalize before calculating

The weights sum to c(1+2+3+4)=10c, so c=1/10. All four weights are nonnegative and their sum is one. The events are A={0,2} and B={2,3}, giving

| Event | Probability |
| --- | ---: |
| A | 2/5 |
| B | 7/10 |
| A∩B={2} | 3/10 |
| A∪B={0,2,3} | 4/5 |
| (A∪B)ᶜ={1} | 1/5 |

The disjoint pieces A∖B, A∩B, and B∖A partition A∪B. Adding P(A) and P(B) counts the middle piece twice. Thus P(A∪B)=P(A)+P(B)−P(A∩B).

Adding outcome four with weight zero changes none of the old event sums. The events {0,4} and {1,4} are nondisjoint: their intersection is {4}, whose probability is zero. Empty intersection and zero-probability intersection are distinct statements.

### 2. Countable weights and finite truncation

The geometric series gives

\[
\sum_{n=1}^{\infty}\frac{3}{4^n}
=\frac{3/4}{1-1/4}=1.
\]

The even values have probability

\[
\sum_{k=1}^{\infty}\frac{3}{4^{2k}}
=\frac{3/16}{1-1/16}=\frac15.
\]

For integer m≥0,

\[
P(N>m)=\sum_{n=m+1}^{\infty}\frac3{4^n}=4^{-m}.
\]

For finite m≥1 the retained first m masses total 1−4⁻ᵐ, strictly below one. Dividing them by that total creates the conditional law given N≤m; it changes the weights. For m=0 the retained set is empty and cannot be normalized.

For a uniform law on the positive integers, let every singleton have probability q≥0. If q>0, choose an integer r with rq>1. Finite additivity would give P({1,…,r})=rq>1, impossible. If q=0, **countable** additivity gives P({1,2,…})=Σq=0, contradicting total probability one. Finite additivity suffices for the positive-q contradiction; countable additivity is essential to the zero-q argument.

### 3. Two alarms do not reverse their own condition

Write D for defective and A for alarm. Multiply each state probability by its conditional test probabilities:

| State | Alarm | No alarm | Total |
| --- | ---: | ---: | ---: |
| D | 8/200 | 2/200 | 10/200 |
| Dᶜ | 19/200 | 171/200 | 190/200 |
| Total | 27/200 | 173/200 | 1 |

Both conditioning events have positive mass. Therefore

\[
P(A)=\frac{27}{200},\qquad
P(D\mid A)=\frac8{27},\qquad
P(D\mid A^c)=\frac2{173}.
\]

Conditional independence of the two tests within each state gives

\[
P(A_1\cap A_2)
=\frac1{20}\left(\frac45\right)^2
 +\frac{19}{20}\left(\frac1{10}\right)^2
=\frac{83}{2000}.
\]

The defective part of this joint probability is 64/2000, so the posterior is 64/83. Each test separately has alarm probability 27/200. Their product is 729/40000, whereas their joint probability is 1660/40000. The alarms are therefore not unconditionally independent. Averaging over their shared defect state does not preserve the given conditional independence.

### 4. A ternary dependence trap

Use Ω={(x,y):x,y∈{0,1,2}}, with probability 1/9 for each of the nine ordered pairs. X and Y are the coordinate maps and Z=(X+Y) mod 3. For every fixed x,z, exactly one y satisfies this equation. Thus P(X=x,Z=z)=1/9; summing over x gives P(Z=z)=1/3. The joint mass 1/9 equals P(X=x)P(Z=z). The same unique-solution argument applies to (Y,Z). Independence of (X,Y) was stipulated, so all three pairs are independent.

However,

\[
P(X=0,Y=0,Z=0)=\frac19
\ne\frac1{27}=P(X=0)P(Y=0)P(Z=0).
\]

The triple is not mutually independent. Given Z=0, the only possible pairs are (0,0),(1,2),(2,1), each with conditional mass (1/9)/(1/3)=1/3. Both conditional marginals are uniform, but the conditional (0,0) cell has mass 1/3 rather than 1/9. X and Y are dependent under this conditional law. Pairwise independence referred to the original probability measure; conditioning replaces that law by a new one.

### 5. CDF endpoints and a many-to-one map

Since F(t)=P(X≤t), the complete CDF is

\[
F(t)=
\begin{cases}
0,&t<-2,\\
1/5,&-2\le t<0,\\
1/2,&0\le t<2,\\
9/10,&2\le t<5,\\
1,&t\ge5.
\end{cases}
\]

The requested probabilities are 2/5, 3/10, and 1/2 respectively. The jump at zero is F(0)−F(0⁻)=1/2−1/5=3/10. Squaring combines both outcomes −2 and 2:

| Value of X² | 0 | 4 | 25 |
| --- | ---: | ---: | ---: |
| Probability | 3/10 | 3/5 | 1/10 |

Mapping a new zero-weight outcome to seven enlarges the map's image by seven. It does not change the positive-mass discrete support or any CDF value.

For any t, the events E_n={X≤t+1/n} decrease to {X≤t}. Continuity of probability from above gives F(t+1/n)→F(t). Monotonicity then bounds F(t+h) between F(t) and F(t+1/n) whenever 0<h≤1/n, proving full right continuity. The ≤ convention includes the mass at t in the limiting event.

### 6. One joint table, several questions

Row and column sums give

\[
P(X=-1)=\frac13,\quad P(X=1)=\frac23;
\qquad P(Y=0)=\frac14,\quad P(Y=2)=\frac14,
\quad P(Y=4)=\frac12.
\]

Dividing the Y=2 column by 1/4 gives P(X=−1|Y=2)=2/3 and P(X=1|Y=2)=1/3. Dividing the X=1 row by 2/3 gives conditional Y masses 1/4,1/8,5/8 at 0,2,4.

Combining joint cells with the same sum gives

| X+Y | −1 | 1 | 3 | 5 |
| --- | ---: | ---: | ---: | ---: |
| Probability | 1/12 | 1/3 | 1/6 | 5/12 |

Cell (−1,0) happens to satisfy 1/12=(1/3)(1/4). Cell (−1,2) has probability 1/6, different from the same marginal product 1/12. Independence requires factorization at every cell, so the table does not factor. The event Y=9 has probability zero: ordinary conditional-PMF division is undefined, and an all-zero list would not be a conditional probability law.

### 7. Convolution depends on a coupling

Under independence the joint and sum masses are

| (X,Y) | (0,0) | (1,0) | (0,2) | (1,2) |
| --- | ---: | ---: | ---: | ---: |
| Joint probability | 2/5 | 4/15 | 1/5 | 2/15 |
| X+Y | 0 | 1 | 2 | 3 |

Here all four sums are different, so the second row also gives their complete sum law. For any coupling,

\[
P(X=1,Y=2)\le\min(P(X=1),P(Y=2))=\frac13
\]

by inclusion of the joint event in both marginal events. This upper bound is attained by the joint probabilities 3/5,1/15,0,1/3 in the same table order. Their X=1 mass is 1/15+1/3=2/5 and their Y=2 mass is 1/3, so the stipulated marginals are preserved. The resulting sum law assigns those four probabilities to 0,1,2,3. In particular, P(X+Y=2) changes from 1/5 to zero. Marginals alone do not determine a joint law or its sum distribution.

## Expectations information and dispersion

### 8. A dependent count with a simple mean

Fixing a particular position leaves 4! arrangements, so E[I_i]=4!/5!=1/5. Linearity gives E[C]=Σ_i E[I_i]=1 without assuming independence. Fixing two distinct positions leaves 3! arrangements, giving

\[
E[I_iI_j]=\frac{3!}{5!}=\frac1{20}\ne\frac1{25}.
\]

The indicators are dependent. Expand C(C−1)=Σ_{i≠j}I_iI_j; the twenty ordered pairs give E[C(C−1)]=20/20=1. Hence E[C²]=1+E[C]=2 and Var(C)=2−1²=1.

Exactly four fixed positions are impossible: the only value left for the fifth position is its own value. An expectation is a weighted average, not a list of possible values or a mode. To show this limitation numerically, a constant count equal to one and a count taking zero with probability 3/4 and four with probability 1/4 both have mean one but different supports and modes. Neither comparison law is being proposed as this permutation law.

### 9. Conditional means require probability-weighted groups

The cell probabilities are P(A)=3/10 and P(B)=7/10. Their conditional means are

\[
E[X\mid A]=\frac{-1/10+4/10}{3/10}=1,
\qquad
E[X\mid B]=\frac{12/10+28/10}{7/10}=\frac{40}{7}.
\]

Thus Z has values (1,1,40/7,40/7) on (a,b,c,d), and

\[
E[Z]=\frac3{10}\,1+\frac7{10}\frac{40}{7}
=\frac{43}{10}=E[X].
\]

The unweighted average of the two cell means is 47/14, which differs because the two information cells are not equally likely.

For the refined partition, the conditional variable has values (−1,2,40/7,40/7). Coarsening again gives (−1)(1/3)+2(2/3)=1 on A, using probabilities within A, and 40/7 on B. This reproduces Z and verifies the nested tower identity in this model.

Finally,

\[
E[HZ]=2\frac3{10}\,1-\frac7{10}\frac{40}{7}
=-\frac{17}{5}.
\]

Directly E[HX]=2(−1/10+4/10)−(12/10+28/10)=−17/5. Multipliers constant within each information cell can be taken outside its conditional average.

### 10. What the conditional mean removes

Within A the weights are 1/3,2/3 and the mean is one, so its conditional variance is (1/3)(−2)²+(2/3)(1)²=2. Within B the weights are 3/7,4/7; the deviations from 40/7 are −12/7 and 9/7. Hence

\[
\operatorname{Var}(X\mid B)
=\frac37\left(\frac{-12}{7}\right)^2
 +\frac47\left(\frac9{7}\right)^2=\frac{108}{49}.
\]

The weighted conditional variance is

\[
\frac3{10}\,2+\frac7{10}\frac{108}{49}=\frac{15}{7}.
\]

Since Z has two values, its variance is

\[
\operatorname{Var}(Z)=\frac3{10}\frac7{10}
\left(\frac{40}{7}-1\right)^2=\frac{3267}{700}.
\]

Direct calculation gives E[X²]=253/10 and Var(X)=253/10−(43/10)²=681/100. The sum 15/7+3267/700=681/100 verifies total variance.

For the proof, in each positive-probability partition cell C the conditional mean z_C obeys

\[
\sum_{\omega\in C}p(\omega)(X(\omega)-z_C)=0.
\]

Multiplying this zero by any cell-constant value h_C and summing cells proves E[(X−Z)H]=0 whenever H is constant on the partition cells. In particular H=Z−E[X] has this property. Expanding the square of X−E[X]=(X−Z)+(Z−E[X]) therefore gives

\[
\operatorname{Var}(X)
=E[\operatorname{Var}(X\mid\text{partition})]
 +\operatorname{Var}(Z).
\]

This orthogonality does not extend to every variable. For H=X, write X=Z+(X−Z); then E[(X−Z)X]=E[(X−Z)²]=15/7>0. On a zero-probability cell the conditional ratio is undefined. Any finite assigned version of the conditional mean there, and any finite nonnegative assigned conditional-variance value there, leaves all these expectation identities unchanged. Identities between versions are understood almost surely.

### 11. A covariance matrix encodes all linear combinations

E[U]=E[V]=0, Var(U)=1, Var(V)=4, and independence gives Cov(U,V)=0. Thus E[X]=E[Y]=0 and

\[
\operatorname{Var}(X)=5,\quad
\operatorname{Var}(Y)=8,\quad
\operatorname{Cov}(X,Y)=2-4=-2.
\]

Their covariance matrix and correlation are

\[
\Sigma=\begin{pmatrix}5&-2\\-2&8\end{pmatrix},
\qquad \rho_{X,Y}=\frac{-2}{\sqrt{40}}=-\frac1{\sqrt{10}}.
\]

The quadratic form gives Var(3X+Y)=9·5+8+6(−2)=41. Directly 3X+Y=5U+2V, whose variance is 25+16=41.

For arbitrary real a,b,

\[
\operatorname{Var}(aX+bY)
=(a+2b)^2+4(a-b)^2.
\]

This is nonnegative. It is zero only if a+2b=0 and a−b=0 simultaneously, forcing a=b=0. The covariance matrix is therefore positive definite, not just positive semidefinite. Replacing Y by −3Y+5 multiplies covariance by −3 and its standard deviation by three, reversing the correlation's sign to 1/√10. A constant replacement has zero standard deviation, so correlation is undefined.

### 12. A realized variance and a sampling theorem

The record's mean is 3/2 and its centered sum is

\[
(-3/2)^2+(-1/2)^2+(-1/2)^2+(5/2)^2=9.
\]

The empirical-distribution variance is 9/4. The statistic with divisor m−1 is 9/3=3. These are distinct, fully determined quantities for the same realized record.

For a random sample, expand each X_i−μ=(X_i−bar_X)+(bar_X−μ) and use Σ_i(X_i−bar_X)=0. This proves the samplewise identity

\[
\sum_i(X_i-\bar X)^2
=\sum_i(X_i-\mu)^2-m(\bar X-\mu)^2.
\]

Under the stated iid finite-variance assumptions, E[bar_X]=μ and Var(bar_X)=σ²/m. Taking expectations gives mσ²−m(σ²/m)=(m−1)σ². Division by m−1 proves unbiasedness. Independence is used to eliminate cross covariances when computing Var(bar_X), not to justify linearity of expectation. Finite second moments justify all these expectations.

If all X_i=W, then bar_X=W and every centered residual is zero. The statistic is identically zero, so its expectation is zero, not Var(W)>0. Identical marginal laws alone do not supply the independence used in the theorem.

### 13. Normalization is weaker than moment existence

For X=2ᴺ, all summands are nonnegative and

\[
E[X]=\sum_{n\ge1}\frac{3\,2^n}{4^n}
=3\sum_{n\ge1}2^{-n}=3,
\qquad
E[X^2]=\sum_{n\ge1}3=\infty.
\]

The centered second moment is also infinite. For n≥3, 2ⁿ−3≥2ⁿ⁻¹, so each corresponding summand in E[(X−3)²] is at least 3/4; the infinitely many such terms diverge. Thus X has no finite variance. If using an extended-value convention, its variance is +∞; it lies outside the finite-variance identities' hypotheses.

The signed model is normalized because summing its two sign weights at each n gives 3/4ⁿ, whose total is one. Each positive-sign contribution to E[W⁺] is 4ⁿ·3/(2·4ⁿ)=3/2, so E[W⁺]=∞. The negative signs similarly give E[W⁻]=∞. E[W] is undefined: it would require the invalid difference ∞−∞. Equal finite truncations of the two signs have sum zero, but selecting that pairing does not make either one-sided series finite or establish a well-defined expectation.

## Discrete families and their mechanisms

### 14. Three binary trials need more than an average rate

For independent trials, multiplying their success/failure probabilities gives the coefficient polynomial

\[
\left(\frac34+\frac14t\right)
\left(\frac12+\frac12t\right)
\left(\frac14+\frac34t\right)
=\frac{3+13t+13t^2+3t^3}{32}.
\]

The coefficient of tᵏ is the probability of k successes: it sums all the mutually exclusive patterns with k successes. Thus the count masses at 0,1,2,3 are 3/32,13/32,13/32,3/32. Its mean is 1/4+1/2+3/4=3/2, and independence gives variance 3/16+1/4+3/16=5/8.

Binomial(3,1/2) instead has masses 1/8,3/8,3/8,1/8, mean 3/2, and variance 3/4. Matching the mean rate has not matched the count law or variance. If all three trials are copies of one Bernoulli(1/2) variable B, their count is 3B: it has mass 1/2 at zero and three, no mass at one or two, mean 3/2, and variance 9/4.

Mutual independence permits multiplying probabilities for each complete pattern. A common success parameter makes every k-success pattern have the same product pᵏ(1−p)³⁻ᵏ, permitting the ordinary binomial coefficient formula. The first example lacks the common parameter; the shared-variable example lacks independence.

### 15. Name the geometric convention and conditioning event

This convention has support t=1,2,… and PMF P(T=t)=qᵗ⁻¹p, where p=2/5 and q=3/5. Consequently

\[
P(T=4)=\frac{54}{625},\quad
P(T>5)=\frac{243}{3125},\quad
P(T>8\mid T>3)=\frac{243}{3125}.
\]

To justify the tails, for integer s≥0 sum the PMF from s+1 onward:

\[
P(T>s)=\frac{pq^s}{1-q}=q^s.
\]

When q>0, for integers s,r≥0 the conditional ratio is qˢ⁺ʳ/qˢ=qʳ. The displayed conditional probability uses s=3 and r=5.

First justify finite moments. The ratio of consecutive terms of t²qᵗ⁻¹ is q(1+1/t)². Choose r with q<r<1; eventually this ratio is at most r. The second-moment series is therefore bounded by a finite initial sum plus a convergent geometric tail. Since 1≤t≤t² on this support, the first moment is finite as well.

Write m=E[T] and s=E[T²]. Splitting off t=1 and shifting the remaining index in the convergent nonnegative sums gives

\[
m=p+q(m+1)=1+qm,\qquad
s=p+q(s+2m+1)=1+2qm+qs.
\]

Solving yields m=1/p=5/2 and s=(1+2qm)/p=10. Hence Var(T)=10−25/4=15/4. Failures before success are T−1 and have mean 3/2. This argument uses finite moments and an index shift, without interchanging an infinite sum with differentiation.

At p=1, T=1 almost surely, and P(T>3)=0; the displayed conditional ratio is undefined. At p=0, every positive finite trial count has probability zero, so these masses sum to zero rather than one. One would need an extended waiting-time value ∞ to describe never succeeding; that is a different support from the stated law.

### 16. Poisson sums and a conditional allocation

For k≥0, convolution and the binomial theorem give

\[
P(K_1+K_2=k)
=e^{-2}\sum_{r=0}^k\frac{(1/2)^r(3/2)^{k-r}}{r!(k-r)!}
=e^{-2}\frac{2^k}{k!}.
\]

Thus the sum has Poisson parameter two, and P(K₁+K₂=2)=2e⁻². For k=0,1,2, division of the joint mass by this positive probability gives

\[
P(K_1=k\mid K_1+K_2=2)
=\binom2k\left(\frac14\right)^k
                 \left(\frac34\right)^{2-k}.
\]

Explicitly the probabilities at 0,1,2 are 9/16,3/8,1/16; outside those values they are zero. The conditional mean is 3/8+2/16=1/2. This derives the binomial-shaped allocation instead of assuming it.

For each fixed nonnegative integer k and sufficiently large n,

\[
\binom nk\left(\frac2n\right)^k
\left(1-\frac2n\right)^{n-k}
=\frac{2^k}{k!}
 \prod_{r=0}^{k-1}\left(1-\frac rn\right)
 \left(1-\frac2n\right)^n
 \left(1-\frac2n\right)^{-k}
\longrightarrow e^{-2}\frac{2^k}{k!}.
\]

The empty product for k=0 is one. No numerical finite-n error bound is supplied by this limit, including at n=50. Finite fixed collections of counts can be summed term by term. Substituting a changing k=k(n), or summing over a changing range, requires a further argument or bound; it is not justified by this fixed-k calculation alone.

### 17. Without replacement changes the variance

There are C(9,3)=84 equally likely unordered samples. For k marked items, choose k of the four marked and 3−k of the five unmarked:

\[
P(K=k)=\frac{\binom4k\binom5{3-k}}{\binom93},\qquad k=0,1,2,3.
\]

The four numerators are 10,40,30,4, so the masses are 5/42,10/21,5/14,1/21. They sum to one.

Using an ordered version of the uniform sample, each draw indicator has mean 4/9 and variance 20/81. For two distinct draws,

\[
E[I_iI_j]=\frac49\frac38=\frac16,
\qquad
\operatorname{Cov}(I_i,I_j)
=\frac16-\left(\frac49\right)^2=-\frac5{162}.
\]

Therefore E[K]=3·4/9=4/3 and

\[
\operatorname{Var}(K)
=3\frac{20}{81}+6\left(-\frac5{162}\right)=\frac59.
\]

Three independent Bernoulli(4/9) draws would have variance 20/27. Without replacement multiplies this by (9−3)/(9−1)=3/4, yielding 5/9. Sampling every item makes the count exactly four, with variance zero. More generally a one-item population and any allowed sample size zero or one give a deterministic marked count; compute it directly rather than using a formula with denominator N−1=0.

## Densities transformed laws and missing moments

### 18. A density height is not an event probability

Normalization requires c∫₀¹(1−x)dx=c/2=1, so c=2. The CDF is

\[
F(t)=\begin{cases}
0,&t\le0,\\
2t-t^2,&0<t<1,\\
1,&t\ge1.
\end{cases}
\]

The moment integrals give

\[
E[X]=2\int_0^1(x-x^2)\,dx=\frac13,
\qquad E[X^2]=2\int_0^1(x^2-x^3)\,dx=\frac16,
\]

so Var(X)=1/6−1/9=1/18. A median solves 2t−t²=1/2 in (0,1), giving t=1−1/√2. The CDF is strictly increasing there, so this median is unique.

The density height p(1/4)=3/2 is a rate per unit length. The point probability P(X=1/4)=0, whereas P(0<X≤1/4)=F(1/4)=7/16. Since F(1/2)=3/4>0,

\[
P(X\le1/4\mid X\le1/2)=\frac{7/16}{3/4}=\frac7{12}.
\]

Changing a finite density value at one point changes no integral and therefore no law. A density gives a continuous CDF, but the reverse implication has not been established by these lessons and is false in general: singular continuous probability laws exist. Their construction is outside this assessment; no argument here relies on that construction.

### 19. Asymmetric support changes the number of inverse branches

The map v=1−2x sends the interval (−1,2) to (−3,3). Its inverse has absolute derivative 1/2, so V has density (1/3)(1/2)=1/6 on (−3,3), zero elsewhere. Its closed distributional support is [−3,3]: every open interval around a point of this closed interval has positive probability, while each point outside has a sufficiently small neighborhood of probability zero. The endpoints themselves carry zero mass. The absolute value of the derivative accounts for reversed orientation.

For y≥0, the event X²≤y is −√y≤X≤√y, intersected with (−1,2). For 0≤y≤1 both inverse branches remain within the original interval and this intersection has length 2√y. For 1<y≤4 the lower endpoint has already passed −1; the intersection has length 1+√y. Thus

\[
F_Y(y)=\begin{cases}
0,&y<0,\\
2\sqrt y/3,&0\le y\le1,\\
(1+\sqrt y)/3,&1<y\le4,\\
1,&y>4.
\end{cases}
\]

Differentiating on the open intervals gives a density

\[
p_Y(y)=\begin{cases}
1/(3\sqrt y),&0<y<1,\\
1/(6\sqrt y),&1<y<4,\\
0,&\text{elsewhere},
\end{cases}
\]

where assigning finite values at the isolated breakpoints does not affect integrals. The negative inverse branch −√y leaves the original interval at y=1. The density integrals are 2/3 over (0,1) and 1/3 over (1,4), totaling one. In particular P(Y≤1)=2/3.

Moments can be computed from X without reintegrating the transformed density:

\[
E[Y]=E[X^2]=\frac13\int_{-1}^2x^2\,dx=1,
\qquad
E[Y^2]=E[X^4]=\frac13\int_{-1}^2x^4\,dx=\frac{11}{5}.
\]

Hence Var(Y)=6/5. The CDF is continuous at both zero and one, so neither point is an atom. An unbounded density near zero or a change in density formula at one does not create a CDF jump.

### 20. A nonzero atom cannot be hidden in a density

The mixture CDF is

\[
F_Z(z)=\begin{cases}
0,&z\le-1,\\
3(z+1)/8,&-1<z<1,\\
3/4,&1\le z<2,\\
1,&z\ge2.
\end{cases}
\]

It gives F_Z(−1)=0, F_Z(1)=3/4, and F_Z(2)=1. The atom at two has probability 1/4, so P(Z≥2)=1/4 while P(Z>2)=0.

The continuous component has mean zero and second moment 1/3. Therefore

\[
E[Z]=\frac14\,2=\frac12,
\qquad E[Z^2]=\frac14\,4+\frac34\frac13=\frac54,
\qquad \operatorname{Var}(Z)=1.
\]

The unique median solves 3(z+1)/8=1/2 in (−1,1), giving z=1/3. For an integrable g,

\[
E[g(Z)]=\frac14g(2)+\frac38\int_{-1}^1g(z)\,dz.
\]

Here integrability means the analogous expression with |g| is finite. The ordinary derivative of the CDF away from its jump equals 3/8 on (−1,1) and zero elsewhere. Its total integral is only 3/4, losing the atom's probability 1/4. A large finite height at the single point two still integrates to zero and cannot restore that mass.

### 21. A finite mean with infinite variance

For R≥1,

\[
\int_1^R\frac{c}{x^3}\,dx
=\frac c2(1-R^{-2}).
\]

Normalization as R→∞ gives c=2. With survival defined as P(X>t), the result is one for t<1 and t⁻² for t≥1. There are no atoms, so P(X≥t) has the same values.

The truncated first and second moment integrals are

\[
\int_1^R\frac{2x}{x^3}\,dx=2(1-R^{-1})\longrightarrow2,
\qquad
\int_1^R\frac{2x^2}{x^3}\,dx=2\log R\longrightarrow\infty.
\]

Thus the mean is two and the second moment is infinite. The centered second moment is infinite as well: for x≥4, (x−2)²≥x²/4, so its tail integral diverges with the second-moment tail.

The true P(X≥4)=1/16. Markov gives P(X≥4)≤E[X]/4=1/2. The integral version follows directly from E[X]≥∫₄^∞x p(x)dx≥4∫₄^∞p(x)dx, so no discrete-to-continuous shortcut is needed.

The weak-law proof in 058 assumes discrete iid variables with finite variance; this model is continuous and has no finite variance. Its finite-valued bounded Hoeffding theorem also does not apply: this law is neither finite-valued nor bounded. These failures of hypotheses mean those particular proofs provide no conclusion. They do not prove that averages fail to converge. Broader laws of large numbers are beyond the stated result and this assessment.

## Concentration convergence and evaluation protocols

### 22. Three bounds use different information

The sample average is nonnegative with expectation 1/4, so direct Markov gives

\[
P(\bar X_n\ge3/8)\le\frac{1/4}{3/8}=\frac23.
\]

It uses only the unchanged mean, explaining the lack of n in this bound. Independence and Bernoulli variance give Var(bar_X_n)=3/(16n). For ε=1/8, Chebyshev therefore gives

\[
P(|\bar X_n-1/4|\ge1/8)\le\min(1,12/n).
\]

The iid variables are finite-valued in [0,1], so 058's Hoeffding theorem gives

\[
P(|\bar X_n-1/4|\ge1/8)
\le\min(1,2e^{-n/32}).
\]

To make the displayed bound at most 1/20, Chebyshev requires n≥240, with smallest integer 240. Hoeffding requires n≥32 log 40≈118.0441, with smallest integer 119. These are sufficient sample sizes certified by these formulas; they are not claims about the smallest n that the exact distribution needs.

At n=8 the one-sided event means at least three successes. Its exact binomial probability is

\[
1-\frac{3^8+8\,3^7+\binom82\,3^6}{4^8}
=\frac{21067}{65536}.
\]

This is about 0.32146, below Markov's 2/3. The two-sided Chebyshev and Hoeffding bounds at n=8 are both one after capping, since 12/8>1 and 2e⁻¹ᐟ⁴>1. They also bound the one-sided event by inclusion, but were derived for a larger, two-sided event. Even when applied to the same event, an upper bound need not be attained. A probability guarantee also does not guarantee that a particular realized average has small error.

### 23. Summable failures and a moving-event counterexample

Let E_n={|bar_X_n−μ|≥1/5}. The width of [−2,3] is five. Hoeffding gives

\[
P(E_n)\le2\exp\left(-\frac{2n}{625}\right).
\]

Write c=2/625. A countable union bound, obtainable by finite union bounds followed by continuity from below, gives

\[
P\left(\bigcup_{n\ge N}E_n\right)
\le\min\left(1,\frac{2e^{-cN}}{1-e^{-c}}\right)
\longrightarrow0.
\]

These tail unions decrease as N increases. Their intersection is the event that infinitely many E_n occur. Continuity from above therefore gives that intersection probability zero. Thus errors at least 1/5 occur only finitely often almost surely. The events E_n did not need independence; independence of the original X_i was used in the Hoeffding bound.

For tolerance 1/k, the same argument has exponent constant 2/(25k²)>0 and proves that errors at least 1/k occur only finitely often outside a null event B_k. The countable union of all B_k is null. Outside it, given any ε>0 choose k with 1/k<ε; eventually every average has error <1/k<ε. This proves almost-sure convergence to μ.

For the separate counterexample, use the uniform probability model on Ω=(0,1), with its usual interval probabilities P([a,b)∩Ω)=b−a for 0≤a≤b≤1, and U(ω)=ω. The already introduced uniform continuous law supplies this model; all events used below are intervals and countable combinations of them. For n=2ᵐ+j, the defining interval has length 2⁻ᵐ, so P(A_n)=2⁻ᵐ. As n→∞ its block index m→∞. For 0<ε≤1,

\[
P(|Z_n|\ge\varepsilon)=2^{-m}\longrightarrow0;
\]

for ε>1 the probability is zero. This proves convergence in probability to zero.

For any fixed ω∈(0,1), the 2ᵐ half-open cells in block m partition (0,1) after intersection with Ω. Exactly one cell contains ω, including when ω lies on a dyadic boundary. Consequently Z_n(ω)=1 exactly once in each block. For m≥1 there is at least one other cell, so Z_n(ω)=0 at least once in each such block. There are infinitely many blocks; both values recur arbitrarily far out. The sequence therefore fails to converge for every ω∈(0,1).

All variables in this construction use the same U. They are not averages of the stipulated iid finite-valued sequence from the first part. Moving small-probability events can repeatedly visit every outcome, so this example separates convergence in probability from almost-sure convergence without contradicting the proved strong law.

### 24. Selection from a fixed family is a different experiment

For each predictor j fixed before the evaluation data, its errors across iid examples are iid finite-valued variables in [0,1] with mean R_j. At tolerance 1/10, Hoeffding gives

\[
P(|\widehat R_j-R_j|\ge1/10)\le2e^{-n/50}.
\]

The union over twelve predictors is bounded by

\[
P\left(\exists j:\ |\widehat R_j-R_j|\ge1/10\right)
\le\min(1,24e^{-n/50}).
\]

For a failure bound at most 1/20, it suffices that n≥50 log 480≈308.6893, so n=309 suffices. Dependence among the predictors' errors on an example, and among their deviation events, does not invalidate a union bound.

On the simultaneous good event, all deviations are <1/10. Let j_hat minimize empirical error within the fixed family and let j_star minimize true error. Then

\[
R_{j_{\rm hat}}
\le\widehat R_{j_{\rm hat}}+\frac1{10}
\le\widehat R_{j_{\rm star}}+\frac1{10}
\le R_{j_{\rm star}}+\frac15.
\]

Any tie-breaking among empirical minimizers preserves this argument. Selection within the previously declared family is covered by its simultaneous event; choosing the empirically best member does not require that selection itself be independent of the data.

A predictor newly designed after seeing the evaluation labels need not be among these twelve fixed objects. The displayed event therefore says nothing about its error, and relabeling that chosen predictor as a fixed family of size one would change the experiment. Likewise, a guarantee at one fixed n does not automatically cover an unplanned repeated-look stopping rule. A predeclared finite set of looks could be handled by another union bound; unrestricted sequential behavior needs a further argument.

Duplicating rows does not create independent observations, so the iid variance or concentration calculation cannot use the nominal duplicated row count. A deployment distribution change alters the target risk R_j; an evaluation bound under the old distribution supplies no automatic bound for the new one. Neither problem is repaired by merely reporting a larger n.

## Using the answers

For remediation links and the advancement gate, return to the [assessment](06_probability_core.md#advancement-gate-and-remediation). A correct worked calculation is evidence of understanding that stipulated model. It does not prove that data are iid, select an application model, certify a learned predictor outside the declared evaluation protocol, or complete the deferred advanced probability topics.

[Assessment](06_probability_core.md) · [Course map](../COURSE_MAP.md)
