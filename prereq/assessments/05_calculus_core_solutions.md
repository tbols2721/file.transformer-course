# Calculus core assessment worked solutions

These solutions accompany the [assessment](05_calculus_core.md). Check each argument's hypotheses as well as its final value. Exact mathematical errors, discretization errors, and floating-point errors are different quantities.

## 1. Quantifier repair and explicit tolerances

The definition is: for every ε>0 there exists a positive integer N such that every integer n≥N satisfies |a_n−2|<ε. Here

`a_n−2=[2n+1−2(n+2)]/(n+2)=−3/(n+2)`.

Choose any positive integer N>3/ε, whose existence follows from the Archimedean property. For n≥N, `3/(n+2)<3/N<ε`. A sharper threshold is possible but unnecessary.

For the weakened definition, let a_n=2 at even n and a_n=3 at odd n. For any ε>0, choose N=1 and then an even n≥N. The required single successful term exists. But infinitely many odd terms have error one, so no threshold controls the whole tail for ε=1/2. Even the stronger condition “beyond every N there is some successful n” would still fail to express convergence.

For the function limit, use `δ=min(1,6ε)`. If 0<|x−1|<δ, then x>0 and x+2>2, so

`|1/(x+2)−1/3|=|x−1|/[3|x+2|]<|x−1|/6<ε`.

This neighborhood also avoids the excluded input −2. The order is: receive ε, select one δ, then control every allowed x inside that radius. Choosing a radius separately after seeing x would not supply the promised neighborhood.

## 2. Two sensors and one continuity guarantee

Suppose the output differences do not tend to zero. The negation of convergence supplies ε₀>0 and an increasing sequence of indices n_k with `|f(x_(n_k))−f(y_(n_k))|≥ε₀`. The bounded sequence x_(n_k) has a convergent subsequence by Bolzano–Weierstrass; write its indices as n_(k_j) and its limit as c.

Closedness gives c∈[−2,3]. The triangle inequality shows

`|y_(n_(k_j))−c|≤|y_(n_(k_j))−x_(n_(k_j))|+|x_(n_(k_j))−c|→0`.

Continuity at c sends both output subsequences to f(c). Their difference therefore tends to zero, contradicting the fixed lower bound ε₀. Boundedness obtained the subsequence, closedness kept its limit in the function's domain, and continuity controlled the outputs there. This is the mechanism behind uniform continuity on a closed bounded interval; the full input sequences need not converge.

On (0,1), choose f(x)=1/x, x_n=1/(n+1), and y_n=1/(n+2). Input distance is `1/[(n+1)(n+2)]→0`, while output distance is one. Their common limiting location is the missing endpoint zero, where no continuity assumption is available.

## 3. Small successive changes are not enough

The neighboring difference is `s_(n+1)−s_n=1/(n+1)→0`. But

`s_(2n)−s_n=Σ_(k=n+1)^(2n) 1/k≥n/(2n)=1/2`.

There are n summands, each at least 1/(2n). For ε=1/2, every proposed Cauchy threshold N fails: take n≥N and m=2n. Both indices exceed the threshold, yet |s_m−s_n|≥ε. Thus the sequence is not Cauchy. Every convergent sequence is Cauchy, so it has no finite real limit. This argument already suffices; proving divergence to positive infinity is a stronger, separate statement.

A genuinely Cauchy sequence is bounded: use tolerance one to bound a tail relative to one fixed term, then include the finite prefix. Bolzano–Weierstrass supplies a subsequence with limit L. Given ε, make all late terms mutually closer than ε/2 and select a subsequence term that is both sufficiently late and within ε/2 of L. The triangle inequality places every late original term within ε of L. Real completeness enters through the convergent-subsequence theorem.

## 4. Rules must preserve the domain

The logarithm requires 2−x²>0, and the denominator requires x≠−1. Therefore

`D=(−√2,√2) \ {−1}`.

On this open domain, the chain rule gives `(ln(2−x²))′=−2x/(2−x²)`. The quotient rule then gives

`q′(x)=[−2x(1+x)/(2−x²)−ln(2−x²)]/(1+x)²`.

At zero this is −ln 2, which is negative and is not zero. Thus zero is not a stationary point. The question does not ask us to locate every stationary point by solving the remaining transcendental equation.

The rational expression `(x²−4)/(x−2)` equals x+2 only for x≠2. Its derivative is one at every point of its original domain ℝ without two. It has no derivative at two because it has no value there. Defining a new function with value four at two produces the continuous extension x+2 on all ℝ, whose derivative is one everywhere. The extension must be stated, not silently substituted for the original function.

## 5. Inverse calibration and stable evaluation

p is a continuous polynomial and `p′(t)=1+3t²>0`. The mean value theorem makes p strictly increasing. For R>0, p(R)≥R and p(−R)≤−R. Given any target y, choose R>|y|; the intermediate value theorem on [−R,R] supplies a preimage. Strict increase makes it unique. The continuous strictly monotone inverse theorem then supplies a continuous inverse g:ℝ→ℝ.

Since p(1)=2 and p′(1)=4≠0, the inverse derivative theorem applies: `g′(2)=1/p′(1)=1/4`. No cubic formula is needed.

The chain rule gives `s′(t)=2 exp(2t)/(1+exp(2t))=2 sigmoid(2t)`. At zero, s(0)=ln 2 and s′(0)=1. A stable mathematical rearrangement is

`s(t)=max(2t,0)+ln(1+exp(−|2t|))`.

For t≥0, factor exp(2t) from the original logarithm; for t<0 the expression already has a nonpositive exponent. A numerical implementation can evaluate the logarithmic correction with `log1p`, provided the input and intermediate arithmetic remain representable. This rearrangement avoids a positive exponential argument; it does not make arbitrarily large finite machine inputs immune to overflow in 2t.

Mathematically s′(t)>0 for every finite real t. Far on the negative side, floating-point exp(2t) can underflow to zero, producing a computed derivative of zero. More generally, representable values can saturate or lose tiny differences. A finite function result does not certify that its computed derivative retains every nonzero real contribution.

## 6. A derivative bound is a global claim on an interval

For x<y in [1,4], ln is continuous on [x,y] and differentiable inside, with derivative 1/t between 1/4 and one. The mean value theorem gives `ln y−ln x=(y−x)/c` for some c∈(x,y), and hence the absolute change is at most y−x. Exchange x,y for the reverse order; equality of inputs is immediate.

Across the full interval, the average slope is ln 4/3. Solving `1/c=ln 4/3` gives `c=3/ln 4`. MVT guarantees at least one point strictly inside where the equality holds; because 1/t is strictly decreasing, that point is unique, so this expression belongs to (1,4). Equivalently MVT gives 1/4<ln 4/3<1, which yields the same location bounds.

On ℝ without zero, define h(x)=0 for x<0 and h(x)=7 for x>0. Its derivative is zero at every domain point, yet it has two values. A segment crossing zero is not contained in the domain, so MVT cannot connect the two components. Each interval component does have a constant value.

## 7. A certified logarithm approximation

For f(x)=ln(1+x), the first three derivatives are `1/(1+x)`, `−1/(1+x)²`, and `2/(1+x)³`, valid for x>−1. Their values at zero give `T₂(x)=x−x²/2`. Thus `T₂(1/5)=1/5−1/50=9/50`.

On [0,1/5], the third derivative is positive and at most two. Taylor's theorem gives

`0<f(1/5)−9/50≤2(1/5)³/3!=1/375`.

Consequently `9/50<ln(6/5)≤9/50+1/375=137/750`. The derivative is continuous on the segment, so the theorem's hypotheses hold. The positive sign comes from the Lagrange remainder with a positive third derivative and positive displacement, not merely from a numerical comparison.

For equality with the infinite Taylor series at a fixed input x, the remainders `f(x)−T_n(x)` must tend to zero as n→∞. Having all derivatives at the center does not establish this. Smooth functions can have all derivatives zero at a point while being positive immediately to one side, as the exponential flat-function example in lesson 042 shows. Any bound used as n grows must account for the possible n-dependence of its derivative constant.

## 8. Signed accumulation from lower and upper sums

The width is 2/n. Since f decreases, the right endpoints give lower heights and left endpoints give upper heights. Using `Σ_(k=1)^n k=n(n+1)/2`,

`L_n=(2/n)Σ_(k=1)^n (3−4k/n)=2−4/n`,

`U_n=(2/n)Σ_(k=0)^(n−1) (3−4k/n)=2+4/n`.

The gap is 8/n, tending to zero. The lower and upper integrals are therefore equal, and their common value is two. This argument uses the integral definition; no antiderivative was assumed. For `8/n<1/100`, require n>800, so the smallest integer is 801.

The zero is at x=3/2. The positive triangular area is `(1/2)(3/2)(3)=9/4`; the magnitude of the negative triangular area is `(1/2)(1/2)(1)=1/4`. Thus the signed integral is 9/4−1/4=2, while `∫_0^2 |f|=9/4+1/4=5/2`. The latter counts both contributions positively.

## 9. An arbitrarily tall finite spike

If K=1, the function is constant and every sum equals one. Otherwise choose a partition containing points 1/3−η and 1/3+η, with 0<η<1/3. Only the enclosed subinterval can contain the exceptional value. Its oscillation is |K−1| and its width is 2η; all other subintervals have zero oscillation. Hence `U−L=2η|K−1|`. Choose η small enough to make this less than a requested ε.

More explicitly, if K>1 the sums are `L=1` and `U=1+2η(K−1)`. If K<1 they are `L=1−2η(1−K)` and `U=1`. Sending η to zero traps the integral at one in either case. For a larger |K−1|, the chosen exceptional interval must be narrower to meet the same error budget. Finite height matters; this proof is not a treatment of an infinite-valued spike.

For d, every positive-width subinterval contains both kinds of inputs. Its infimum is zero and supremum one on every subinterval. Thus every lower sum is zero and every upper sum one, whatever partition is used. The gap cannot shrink, so d is not Riemann integrable. Harmless changes at one point do not imply harmless changes on an arbitrary infinite set.

## 10. Both accumulation bounds move

Let `H(u)=∫_0^u sqrt(1+t⁴) dt`. The integrand is continuous on ℝ, so FTC gives `H′(u)=sqrt(1+u⁴)`. Additivity and orientation give `A(x)=H(x²)−H(x)`. Therefore

`A′(x)=2x sqrt(1+x⁸)−sqrt(1+x⁴)`.

At zero, A(0)=0 and A′(0)=−1. At one, A(1)=0 and `A′(1)=2√2−√2=√2`. A zero accumulated value does not imply a zero rate of change as its bounds move.

For 0<x<1, x²<x and the integrand is positive. The oriented integral from x down to x² is negative. Unsigned area would give −A(x) on this interval and would consequently have derivative −A′(x) there. Taking an absolute area before differentiating changes the mathematical function.

## 11. Substitution across a turning point

Write the original integrand as half of `2x/(1+x²)`. With u=1+x², the derivative-form substitution gives

`I=(1/2)∫_2^5 du/u=(1/2)ln(5/2)`.

The theorem follows by differentiating an antiderivative composed with g(x)=1+x². It requires continuous f(u)=1/u on the positive image and a continuously differentiable g; it does not require an inverse for g. The factor 2x accounts for the decreasing part followed by the increasing part.

For J, split at zero. On [−1,0], |x|=−x; on [0,2], |x|=x. Therefore

`J=−(1/2)[ln(1+x²)]_(−1)^0+(1/2)[ln(1+x²)]_0^2`

`=(1/2)ln 2+(1/2)ln 5=(1/2)ln 10`.

Using the single signed result for J would cancel a contribution that the absolute value requires us to add positively. Indeed J>I here, in agreement with the integral triangle inequality.

## 12. Integration by parts with a remainder integral

Take u=ln(1+x) and v′=x, so u′=1/(1+x) and v=x²/2. These functions have the required continuous derivatives on [0,1]. Integration by parts gives

`∫_0^1 x ln(1+x) dx=(ln 2)/2−(1/2)∫_0^1 x²/(1+x) dx`.

Polynomial division yields `x²/(1+x)=x−1+1/(1+x)`. The remaining integral is `1/2−1+ln 2=ln 2−1/2`. Substitution gives the final value 1/4; the logarithmic terms cancel.

The original integrand is positive on (0,1], confirming a positive answer. Also `0≤ln(1+x)≤x` on [0,1], since MVT applied between zero and x bounds its derivative by one. Hence `0≤x ln(1+x)≤x²`, giving an integral at most 1/3. The result 1/4 is consistent with both bounds. These bounds check plausibility but would not uniquely determine the answer.

## 13. Two improper endpoints

Define the proposed integral as the sum of `lim_(ε→0+)∫_ε^1` and `lim_(R→∞)∫_1^R`, provided each limit is finite. For 0<ε<1<R, put x=u² with u>0. The positive derivative factor 2u cancels √x=u, giving

`∫_ε^1 dx/[√x(1+x)]=2[arctan u]_(√ε)^1`,

`∫_1^R dx/[√x(1+x)]=2[arctan u]_1^(√R)`.

As ε→0+, continuity gives the first limit `2(π/4−0)=π/2`. As R→∞, arctan√R→π/2, so the second is π/2. The latter limit follows from arctan's range (−π/2,π/2), strict increase, and tan approaching positive infinity at the upper endpoint. Both required limits exist separately, giving total π.

For x^(−p), integrate on truncated intervals. If p≠1, its antiderivative is x^(1−p)/(1−p). Near zero a finite limit exists exactly when 1−p>0, or p<1. At infinity a finite limit exists exactly when 1−p<0, or p>1. At p=1, logarithms diverge at both ends. No p satisfies both requirements, so no integral in that family converges on (0,∞). Coupling two divergent cutoffs would not repair these separate-limit conditions.

## 14. A quadrature error budget

For f(x)=exp(−x), `f″(x)=exp(−x)` and |f″|≤1 on [0,2]. The midpoint theorem therefore bounds discretization error by

`M(b−a)³/(24n²)=8/(24n²)=1/(3n²)`.

To make this at most 1/1000, require `n²≥1000/3`. Since 18²=324<1000/3 and 19²=361>1000/3, the smallest integer certified by this bound is nineteen. An antiderivative is −exp(−x), so the exact integral is `1−exp(−2)`.

The bound concerns the exact midpoint sum. Floating-point errors in function evaluations, widths, products, and summation require their own analysis before bounding the implemented result's total error. Also a sufficient upper bound need not be attained. An observed error below 1/1000 at n=13 would not contradict the theorem or the minimal n certified by this particular bound; it would simply be a stronger observation about that particular computation.

## 15. Directional tests can miss a curved approach

Along either axis r is zero, so both origin partial derivatives are zero. Along a direction (a,b) with b≠0, for nonzero t,

`r(ta,tb)=t a²b/(t²a⁴+b²)`.

After subtracting r(0,0) and dividing by t, the directional derivative is `a²/b`. If b=0, the entire line restriction is zero and its derivative is zero, including the zero direction. Thus every fixed direction has a finite directional derivative. These values are not a linear function of direction: the two axis values are zero, but direction (1,1) has derivative one.

More strongly, along y=x² with x≠0, `r(x,x²)=x⁴/(2x⁴)=1/2`. The points approach the origin but their outputs do not approach zero. Hence r is not continuous there and cannot be totally differentiable.

A directional derivative fixes a direction before taking the scalar limit. A multivariable limit must control all sufficiently small perturbations with one neighborhood, including perturbations whose direction changes as they shrink. Here each straight-line restriction even tends to zero, while the curved approach defeats continuity. Quantifier order, rather than the number of straight lines checked, is decisive.

## 16. A Jacobian with a controlled remainder

F(a)=(0,3). Differentiating the two components with respect to x,y,z gives

`J_F(a)=[[2,0,0],[1,1,−1]]`.

This is a 2-by-3 map, applied to a 3-component column perturbation to produce a 2-component output change. The prediction is `(2s,s+t−u)`. Direct expansion gives the exact remainder

`r(h)=(st+u², exp(s−u)−1−(s−u))`.

Put ρ=‖h‖≤1/2. Each coordinate magnitude is at most ρ, so `|st+u²|≤2ρ²`. Also |s−u|≤2ρ≤1. Taylor's first-degree remainder for exp around zero, on a segment contained in [−1,1], is at most `(e/2)(s−u)²`. The inequality `(s−u)²≤2(s²+u²)≤2ρ²` makes this at most eρ².

The Euclidean norm of a two-component vector is at most the sum of its component magnitudes, so `‖r(h)‖≤(2+e)ρ²`. For ρ>0, division by ρ leaves at most (2+e)ρ→0. This proves total differentiability with the displayed Jacobian. The explicit estimate controls every direction simultaneously, rather than only establishing three partial derivatives.

## 17. Compose, push forward, pull back

At (2,−1), g=(−2,4). The two Jacobians and their product are

`J_g=[[-1,2],[1,−2]]`,

`J_F(−2,4)=[[-4,1],[4,−2]]`,

`J=J_F J_g=[[5,−10],[−6,12]]`.

The outer derivative uses the intermediate values (−2,4), not the original input (2,−1). For the forward direction, first compute `J_g(1,1)=(1,−1)`, then `J_F(1,−1)=(−5,6)`. This equals the product matrix applied to the same direction.

For the backward sensitivity, first `J_Fᵀ(3,−1)=(−16,5)`, then `J_gᵀ(−16,5)=(21,−42)`. This is the input gradient of the scalar output combination `3F₁−F₂`, after composition with g.

The two dot products are `3(−5)−6=−21` and `21−42=−21`. Their equality expresses the same first-order scalar change viewed from the outputs or the inputs. The input direction has norm √2, so this is change per unit of its path parameter, not a unit-distance directional derivative.

## 18. Shared nodes and repeated argument positions

Introduce u=x*t so that every node has a single primitive operation: t=−2, q=4, u=−4, r=q+u=0, and L=r+q+y=3.

Seed bar_L=1. The final addition sends one to r, one directly to q, and one directly to y. The r node sends one to q and one to u, giving bar_q=2 and bar_u=1. From u=x*t, x receives `bar_u*t=−2`, while t receives `bar_u*x=2`.

At q=t*t, each argument position contributes `bar_q*t=−4` to t. Those two contributions sum to −8, combining with its existing two to give bar_t=−6. Finally t=xy sends `bar_t*y=6` to x and `bar_t*x=−12` to y. Accumulation yields

`bar_x=−2+6=4`, `bar_y=1−12=−11`.

Direct expansion gives `L=2x²y²+x²y+y`. Its derivatives are `4xy²+2xy` and `4x²y+x²+1`, giving four and −11 at the chosen input. With fresh accumulators and seed −1/2, every sensitivity scales by −1/2, producing input sensitivity `(−2,11/2)`; the stored forward values are unchanged.

There are several distinct opportunities to lose paths: q receives contributions both directly from L and through r; t receives two argument-position contributions from q plus one from u; x receives contributions through both u and t. Overwriting any of these accumulated sums can leave forward evaluation correct while corrupting the derivative.

## 19. A dense layer and one mean reduction

Shapes are X:3-by-2, W:2-by-2, b:2, and A,R,G:3-by-2. Forward evaluation gives

`A=[[1,3],[−2,1],[−2,−1]]`,

`R=[[1,2],[−1,0],[−2,1]]`.

The sum of squared residuals is eleven, so L=11/6. Differentiating each squared term cancels the factor two, giving `G=R/3`. The denominator is B, not BH.

To derive the gradients, write the first-order loss change as `Σ_ij G_ij ΔA_ij`, and substitute `ΔA_ij=Σ_k (ΔX_ik W_jk+X_ik ΔW_jk)+Δb_j`. Collect coefficients of each independent perturbation. This gives `gradient_W=GᵀX`, `gradient_X=GW`, and `gradient_b=Σ_i G_ij`.

The exact values are

`gradient_W=[[1,−4/3],[1/3,1/3]]`, shape 2-by-2,

`gradient_b=(−2/3,1)`, shape 2,

`gradient_X=[[5/3,−1/3],[−1/3,1/3],[0,2/3]]`, shape 3-by-2.

For example, the first W-gradient row is `(1/3)[1(1,0)−1(0,2)−2(−1,1)]=(1,−4/3)`. The shared bias receives the sum of all three row contributions.

Dividing any of these completed gradients by B again makes it one third of the stated objective's derivative. If instead the objective is changed to `(1/(2BH))Σ_ij R_ij²`, its value and all its data gradients are half the stated ones because H=2. Both reductions can be defined, but they are different objectives. Identical shapes cannot reveal the missing factor.

## 20. Regularization, duplicated data, and shared inputs

The squared weight norm is `1²+(−1)²+2²+0²=6`. The regularizer contributes `(3/20)6=9/10`, giving

`J=11/6+9/10=41/15`.

Its W derivative adds λW to the data gradient. Therefore

`gradient_W J=[[13/10,−49/30],[14/15,1/3]]`.

The regularizer has no direct dependence on b or X, so those gradients remain as in problem 19. It is not part of G=∂L/∂A: it reaches W through an additional dependency that must be added.

Duplicating each observation and target doubles the summed data loss and changes the averaging denominator from three to six. Thus the mean data objective is unchanged. The two copies of each parameter-gradient contribution each carry half the old weight, so their sum leaves the W and b data gradients unchanged. The regularizer and its derivative also remain unchanged; hence J and both shared parameter gradients are unchanged.

If duplicate input rows are independent variables, each copy's gradient is half its corresponding original row gradient: the three row types are `(5/6,−1/6)`, `(−1/6,1/6)`, and `(0,1/3)`. There are two copies of each. If instead both uses refer to the same mathematical input variable, their two half-sized contributions accumulate back to the original input gradient. Which variables are shared is part of the function definition, not merely a storage detail.

The intended six-row objective is `(1/12)Σ_(i=1)^6 Σ_j R_ij²+(λ/2)‖W‖²`. Dividing this already averaged regularized objective by six would incorrectly scale everything again. Alternatively, averaging an unaveraged sum of half-squared data losses together with one unscaled regularizer would incorrectly reduce the regularizer by six. State the full scalar objective first, then differentiate each path exactly once.

## What successful work establishes

These arguments connect real completeness to calculus and connect local linear maps to gradient accumulation. They do not constitute a proof that a numerical differentiation implementation is correct for every input, nor do they establish optimization success or model generalization. A useful follow-up is to invent one changed domain, reduction, or shared dependency and predict which proof or derivative must change before computing anything.

[Assessment](05_calculus_core.md) · [Course map](../COURSE_MAP.md)
