# Worked solutions: initialization and propagation

These answers solve the [24 exercises](EXERCISES.md). They are original mathematical calculations and scoped evidence interpretation, not observations from a paper 05 run. The [tutorial](TUTORIAL.md) supplies the derivations. Source/scope and implementation reviews remain separate; no principal experiment is authorized by these answers.

## 1. Four summaries

The empirical mean is μ=(0+0+2+2)/4=1. The second moment is q=(0+0+4+4)/4=2. Squared centered deviations are all one, so population variance is v=4/4=1, standard deviation is one and RMS is √2. Sample variance is 4/3. For the centered record (−1,−1,1,1), μ=0, q=1, v=1, standard deviation and RMS both one; sample variance is still 4/3. Centering changes the mean and second moment but preserves centered squared deviations. Dividing the same sum by 4 or 3 defines different quantities; calling both “variance” without the target/divisor is ambiguous.

## 2. Probability space and realization

H equals zero or two with probabilities 1/2 each. Therefore E[H]=1, E[H²]=2 and Var(H)=2−1²=1. With observed S=−1, H's realized value is 0. It does not replace E[H]=1: one function value differs from the weighted average of its possible values. A fixed-network data expectation keeps weights fixed while varying data outcomes; an initialization expectation varies weights under a stated parameter law, possibly also varying data/probe values. An equation should declare that choice before asserting independence.

## 3. Covariance

For H=(S,S), means vanish and `Σ=[[1,1],[1,1]]`. Multiplying gives wᵀΣw=4; directly Z=2 S confirms Var(Z)=4. For H=(S,−S), `Σ=[[1,−1],[−1,1]]`; wᵀΣw=0 and Z is identically zero. The diagonal entries are unchanged. The two off-diagonal covariance contributions account for the difference. Equal marginal spread does not state how deviations align jointly.

## 4. Pooled decomposition

Unit means are 0 and 2. Each has centered deviations (−1,1), hence within-unit variance 1. Pooled mean is (−1+1+1+3)/4=1; second moment is (1+1+1+9)/4=3; variance is 3−1=2. The mean within-unit variance is 1. The two unit means have empirical variance `[(0−1)²+(2−1)²]/2=1`. Their sum is 2. Pooling mixes variation among data within a unit with offsets among units; those mechanisms should not be silently treated as one homogeneous data variance.

## 5. Uniform moments

Integrate w² against density 1/(2 a): `(1/(2a))[w³/3]_(−a)^a=a²/3`. The mean is zero by odd symmetry, so this is also variance. For a=1/4, v=1/48 and standard deviation 1/(4√3); the factor 16 v=1/3. For a=√3/4, v=1/16 and standard deviation 1/4; the factor 16 v=1. Treating a as standard deviation incorrectly uses a² instead of a²/3, a threefold variance error. Repeated layer gains would compound this error, rather than merely shift the last plot slightly.

## 6. Exact ensemble counts

Each product W_iH_i is an independent equally likely sign ±1/2. Over 16 joint outcomes, Z counts are 4 at −1, 8 at 0, and 4 at 1. Mean is 0; second moment and variance are 8/16=1/2. Shifting H to (0 or 2) leaves centered input variance 1 but doubles its second moment to 2.

For shifted inputs, the four input configurations each occur with four weight-sign configurations. (0,0) gives four zeros. (2,0) and (0,2) each give two values of −1 and two values 1. (2,2) gives one value of −2, two zeros and one 2. Thus final counts are (1,4,6,4,1) at (−2,−1,0,1,2). The mean is 0 and variance `(4+4+4+4)/16=1`. The ensemble identity `v Σ E[H_i²]` gives (1/4)(2+2)=1. Using centered variances alone would give 1/2, the wrong model prediction.

## 7. Shared weights

For independent W₁,W₂, Z has support −1, 0, 1 with probabilities 1/4,1/2,1/4, giving variance 1/2. With shared V, Z=2 V equals −1 or 1 equally, giving variance 1. In the square expansion, the cross term uses E[W₁W₂]. Independence and mean zero originally made it zero; now E[V²]=1/4, and twice that cross term adds 1/2. Empirical zero correlation would not prove model independence, and even exact zero covariance does not imply independence in general. The stipulated factorization must be justified independently of one sample summary.

## 8. Rectangular factors

Forward coordinate second moment is n_in v q=2·(1/4)·1=1/2. Reverse coordinate variance is n_out v r=3·(1/4)·1=3/4, assuming an independent centered output probe. Compromise variance is 2/(2+3)=2/5, giving forward factor 4/5 and reverse factor 6/5. Exact unit factors would respectively require v=1/2 and v=1/3, which cannot both hold. Equal widths are necessary for this one-scalar solution, not an automatic property of all network layers.

## 9. Coordinate versus total

For 16→32, n_in v=16/24=2/3. Input expected squared norm is 16; output expected squared norm is 32·2/3=64/3. Their ratio is 4/3. Reverse n_out v=32/24=4/3; output-probe squared norm is 32 and input-adjoint squared norm is 16·4/3=64/3, giving ratio 2/3. Multiplying a per-coordinate quantity by a changed coordinate count reverses the apparent contraction/expansion relationship.

For 32→8, v=2/40=1/20. Forward factor is 32/20=8/5 and reverse factor is 8/20=2/5. For independent unit input moments, expected total forward squared-norm ratio is n_out v=2/5. These are stipulated ensemble averages; a finite sample is not forced to equal them.

## 10. Linear depth

H_l second moments for l=0,…,4 are `(1,1/3,1/9,1/27,1/81)`. G_l second moments in that same order are `(1/81,1/27,1/9,1/3,1)`. Forward and reverse traverse the maps in opposite directions. The prediction follows from independent centered weights/probes and linear maps, with factor 1/3 at each step. It is not a per-realization guarantee. Nonlinear derivatives, nonzero activation offsets and dependence can change the calculation's premises rather than violate a theorem that never applied.

## 11. Per-example weight derivative

H_l has second moment q₀a^l. G_(l+1) has second moment r₀a^(L−l−1). The former depends on input/upstream weights, the latter on the independent terminal probe/downstream weights. Under these specific linear independent-stream hypotheses they are independent and centered. Hence g's mean is 0 and variance/second moment is

`q₀a^l·r₀a^(L−l−1)=q₀r₀a^(L−1)`.

For L=4, q₀=r₀=1 and a=1/3, this is 1/27 at every map. Early activation adjoints can shrink substantially even though weight-derivative scales agree across layers. For the shared sum, `Var(Σ_n g_n)=Σ_n Var(g_n)+2Σ_(n<m) Cov(g_n,g_m)`. Antithetic H/dZ pairs yield equal, not independent, weight contributions. If g₂=g₁, then Var(g₁+g₂)=4 Var(g₁), whereas an independent-pair argument would give 2 Var(g₁). Therefore no unconditional factor B is justified.

## 12. Nonlinear values and slopes

Since exp(log 3)=3, σ(log 3)=3/4 and σ′=p(1−p)=3/16. Tanh(log 3)=(3²−1)/(3²+1)=4/5, so its derivative is 1−16/25=9/25. Softsign(3)=3/4, with derivative 1/(1+3)²=1/16. Logistic and softsign share output 3/4 in these examples but differ in local derivative by a factor 3. At zero, tanh/softsign have value 0 and derivative 1; logistic has value 1/2 and derivative 1/4. Identity is also centered and unit slope. The symmetric unit-slope local calculation applies near zero to identity/tanh/softsign, not raw logistic; remaining near zero still requires justification.

## 13. Centered sigmoid

c(0)=0 and c′(0)=1/4. Since σ(−z)=1−σ(z), `c(−z)=−c(z)`. Its mathematical range is (−1/2,1/2). Four times c has derivative 1 at zero and range (−2, 2), changing both slope and output scale.

For raw sigmoid at input 0, first preactivation is 0 and first hidden output 1/2. The second preactivation is 1/2, second output σ(1/2); derivatives are 1/4 and σ(1/2)(1−σ(1/2)). For centered sigmoid, both preactivations and hidden outputs are 0, with both derivatives 1/4. Subtracting the offset changes the next operating point but does not change the activation derivative law or impose slope 1. A training benefit does not follow from this hand calculation.

## 14. Softsign regularity

For h≠0, f(h)/h=1/(1+|h|), which tends to 1. Thus f′(0)=1. For h>0, oddness gives centered derivative `[f(h)−f(−h)]/(2h)=1/(1+h)`. Its difference from 1 has absolute value h/(1+h), asymptotically order h, not h².

For z>0, f″(z)=−2/(1+z)³, tending to −2 at zero. For z<0, f″(z)=2/(1−z)³, tending to 2. A smooth centered-error theorem's hypotheses fail. A separate declared check can compare the zero-point numerical derivative to exact 1/(1+h) and its exact error h/(1+h), while the main finite-difference fixture stays away from zero. This explains the boundary rather than hiding it by inflating all tolerances.

## 15. Full reverse calculation

Shapes: X(2,2), W₁(2,3), b₁(3,), H(2,3), W₂(3,1), b₂(1,), O/Q(2,1). Forward rows are H=(1,5,−1),(−1,3,−2); outputs −4 and −7; Ψ=−4+7=3.

Seed dO=Q. Output weight gradient `HᵀQ=(2,2,1)ᵀ`; output bias gradient 1−1=0. Hidden adjoints are `QW₂ᵀ=[[2,−1,1],[−2,1,−1]]`. Identity derivative is 1, so dZ=dH. Then

```text
dW1=[[4,−2,2],[2,−1,1]]   shape(2,3)
db1=[0,0,0]               shape(3,)
dW2=[[2],[2],[1]]         shape(3,1)
db2=[0]                   shape(1,)
dX=[[3,−3],[−3,3]]        shape(2,2).
```

For example, dW₁,00=1·2+(−1)(−2)=4; dW₁,10=2·2+1(−2)=2. A nonlinear activation replaces dZ by dH*f′(Z) before the parameter/input-map formulas; it does not change the matrix multiplication shapes or erase shared sums.

## 16. Two wrong derivatives

Ψ/2=3/2 differentiates to half every listed gradient: dW₁=`[[2,−1,1],[1,−1/2,1/2]]`, dW₂=(1,1,1/2)ᵀ, dX=`[[3/2,−3/2],[−3/2,3/2]]`; bias gradients remain 0. This is correct for a different scalar probe and wrong for the declared sum probe.

The last example has x=(−1,1), hidden adjoint (−2, 1, −1). Its input-map weight contribution is outer(x,dH)=`[[2,−1,1],[−2,1,−1]]`. Overwriting a running gradient with this array loses the first example. Correct dW₁ adds both contributions, giving the exercise 15 array. Zero db₂ follows from Q's actual summed values; diagnosing an omitted derivative requires a nonzero-bias-sensitivity fixture or intermediate comparisons, not the zero alone.

## 17. Jacobian orientation

J=W₂ᵀW₁ᵀ=(3,−3), shape (1, 2). With v=(1,0), Jv=3. With q=2, Jᵀq=(6,−6); q·Jv=6 and vᵀJᵀq=6. Direction (1, 1) is killed because 3−3=0; direction(1,0) is not. Null response is directional information, not proof of a globally zero derivative. Biases affect the forward constant but not this affine map's Jacobian.

## 18. Spectral quantities

Singular values are 2 and 1/2. Their arithmetic mean is 5/4; absolute determinant is 1; squared Frobenius norm is 17/4; RMS singular value is √(17/8). Maximum unit-input gain is 2 and minimum is 1/2. A centered isotropic sign input has E‖JU‖²=17/4, so average output-coordinate second moment is 17/8. Since input/output dimensions both equal 2, average squared norm gain for a unit sign direction U/√2 is also 17/8 here.

The arithmetic mean averages linear stretches; the determinant multiplies stretches for area; the squared Frobenius norm sums their squares; the extremes describe worst/best directions. A value near 1 in one summary does not make these statements interchangeable or make all singular values near 1.

## 19. Composed maps

For J₂=diag(1/2,2), product J₂J₁=I, spectrum (1, 1), mean 1 and condition ratio 1. For J₂=J₁, product=diag(4,1/4), spectrum (4, 1/4), mean 17/8 and condition ratio 16. Both local lists sort to (2,1/2), with mean 5/4 and condition ratio 4.

Multiplying local means gives 25/16 in either case, agreeing with neither composed mean. The direction expanded by the first map is contracted or expanded by the second depending on alignment. Singular vectors/directions and matrix order carry information lost by marginal lists. Equal determinant products also do not force equal directional conditioning.

## 20. Rectangular nullity

For 8×16, rank≤8 and rank-nullity gives input nullity 16−rank≥8. Eight positive conventional singular values imply exact full row rank only if they are exact values; even then input nullity is 8, not 0. Numerical positivity is additionally affected by rounding/tolerance. For 8×32 output maps, input nullity is at least 24. For 32×16 first maps, shape alone forces no input-null direction but forces at least 16 left-null directions, since the output column space has dimension at most 16.

A rule such as τ=max(m,n) epsilon s_max and count(s>τ) defines a numerical rank policy. It does not prove exact rank or distinguish every tiny real singular direction from accumulated error. The exact shape lower bounds remain valid whatever threshold is chosen. A positive minimum of the conventional 8-value list cannot certify invertibility on 16-dimensional input space.

## 21. Antithetic gradients

For tanh, hidden values are (t,−t), where t=tanh(1). Hidden adjoints from the linear unit output and probes are (2,−2). Derivatives both equal 1−t². Thus dZ=(2(1−t²),−2(1−t²)); bias sum is 0; input-weight gradient is `1·2(1−t²)+(−1)(−2(1−t²))=4(1−t²)`. Identity gives dZ=(2,−2), db=0 and dW=4.

Inductively, zero biases plus odd activations keep paired forward values opposite; even derivatives preserve opposite reverse adjoints. Bias contributions cancel, whereas the product of opposite H and opposite dZ has the same sign/value in each pair. Shifted nonlinear inputs are not opposite, so that argument does not apply. Finite evaluation/reduction may leave residuals even where the exact identity holds.

For two raw-sigmoid hidden layers, first outputs are p and 1−p, p=σ(1)>1/2. Top-hidden dZ values are 2σ′(p) and −2σ′(1−p), so its bias gradient is 2[σ′(p)−σ′(1−p)]. On positive arguments, `σ″(z)=σ′(z)(1−2σ(z))<0`; hence σ′ decreases there. Since p>1−p>0, this bias gradient is negative. Raw sigmoid breaks the deeper odd-forward pairing despite the first layer's even derivative. Every linear output-bias gradient still sums Q to 0. This designed probe cancellation does not establish insensitivity to a different training loss.

## 22. Scope of diagnostics

Zero centered variance and nonzero RMS can describe a constant nonzero activation; they reveal no variation over the chosen records but a nonzero offset. Small derivative RMS suggests small local sensitivity over those points, but its source may involve activation operating points, scales or particular inputs. The adjoint also depends on the downstream maps/probe. Distinguish these with individual unit means/spreads, derivative values, initial arrays, directional Jacobians and controlled interventions; successful causation claims need more than one statistic.

A ratio with zero denominator is undefined under its stated formula. Encode JSON null with a reason, not a fabricated zero, infinity or unreported epsilon. Keep exact zeros as zero counts or dedicated plot markers; log(0) is not a finite plotted value. No hypothetical statistic here identifies the cause of paper 04 failures or predicts a future study's outcome.

## 23. Pairing and retention

Rows R and −R, and probes S and −S, are intentionally dependent pairs. Initializer families sharing U are matched comparisons; depth prefixes sharing earlier hidden maps are also dependent. Distinct integer stream keys specify deterministic pseudorandom procedures, not a theorem of stochastic independence. The exact finite-law oracle explicitly constructs independence in its mathematical sample space instead.

Retain every planned run ID, parameter/data/probe arrays and stream keys, original layer arrays/adjoints, summaries with denominators, source/runtime hashes, completed/failure states, first immutable outcome before reference/aggregation, and no-overwrite evidence. A later reference failure must not erase already computed manual values. All unfavorable seeds and numeric/range failures belong in the first record. Selection/retries/extensions require a distinct protocol; source-bound evidence cannot silently be replaced by a nicer trajectory.

## 24. Scope and the next study

The draft proposes 320 initialized plain-network cells and ten offset interventions, each with one forward/manual reverse evaluation and bounded Jacobian measurements. It studies specified moment/derivative mechanisms at fixed parameters. It cannot establish original benchmark errors, faster training convergence or escape from saturation during learning; no such trajectory or dataset evaluation exists here.

A residual map x+F(x) has derivative I+J_F, not merely J_F. F(x)=−x cancels the identity and gives zero derivative, disproving guaranteed signal preservation. Mean removal C(x)=x−mean(x)1 has derivative I−11ᵀ/n, which annihilates the constant direction and couples coordinates; LayerNorm additionally differentiates a data-dependent scale and affine parameters under its own definition. Neither is represented by an unqualified scalar iid fan rule.

A later training study would need a declared task/data provenance, labels and data roles, loss/output combination, matched architecture/init/optimizer/state/budgets, seed and selection rules, checkpoints, negative controls and all-outcome retention. Generalization claims would require an appropriate independent evaluation boundary and mathematical uncertainty assumptions. That is a new study, not an implicit consequence or extension of this held proposal. Further QR/SVD, normalization and Transformer work retain their distinct scopes.
