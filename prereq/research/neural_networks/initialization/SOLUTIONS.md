# Initialization and signal propagation: complete solutions to the 14 transfer exercises

These solve [the new exercises](EXERCISES.md). Stipulated hand scenarios are mathematical calculations; only solution 14 interprets the explicitly identified existing first-study record. They add no training, experiment cells, seed selection or universal initialization recommendation.

## 1. Separate conditional and joint spread

H is 1 or 3; W is −1/4 or +1/4. The four equally likely products are −1/4,+1/4,−3/4,+3/4. Symmetry gives mean zero. Second moment is (1/16+1/16+9/16+9/16)/4=5/16, also the centered variance.

Fix W=+1/4. Outputs are 1/4 and 3/4, mean 1/2, variance [(−1/4)²+(1/4)²]/2=1/16. The other weight draw has mean −1/2 and the same within-draw variance. Mean conditional variance is therefore 1/16. Variance of the two conditional means is 1/4. Their sum is 5/16. The joint ensemble variance is larger without either fixed network having larger data spread.

Adding fixed bias 1/2 shifts means but preserves both centered variances. The joint output mean becomes 1/2, so its second moment is 5/16+(1/2)²=9/16. This is the q=v+μ² identity, not a claim that bias variance was sampled.

## 2. A correlated input can satisfy the one-layer ensemble formula

Z=(S/2)(T_1+T_2). T_1+T_2 is −2 with probability 1/4, zero with probability 1/2, and +2 with probability 1/4. Multiplying by S leaves the symmetric law: Z=−1 or +1 each with probability 1/4 and zero with probability 1/2. Mean zero and variance/second moment are 1/2.

For fixed W=(1/2,1/2), Z=S and variance is one. In the joint ensemble cross expectation E[W_1W_2H_1H_2], H_1H_2=1, but E[W_1W_2]=0. Weight/input independence separates those factors. The two correlated H coordinates need not be independent for this cancellation. Sharing T_1=T_2 instead gives Z=ST_1 and variance one: E[W_1W_2]=1/4 and the doubled cross contribution is 1/2, added to diagonal contribution 1/2. Centered marginal weight distributions did not prevent it.

## 3. Convert the bounds and count dimensions

Paper-standard bound is 1/√4=1/2. Its variance is (1/2)²/3=1/12. Forward coordinate factor is 4/12=1/3 and reverse factor 16/12=4/3. Forward ratio of expected squared lengths is 16/12=4/3; reverse ratio is 4/12=1/3.

Normalized bound is √(6/20)=√(3/10). Variance is (3/10)/3=1/10. Forward coordinate factor is 4/10=2/5, reverse factor 16/10=8/5. Forward squared-length ratio is 8/5, reverse squared-length ratio is 2/5. In each family, a shrinking coordinate quantity can coexist with a growing total squared-length quantity because dimensions change.

These formulas involve second moments and sums of squares. An expectation of a square generally cannot be square-rooted into an expectation of length. For a scalar Y that is zero or two equally likely, E|Y|=1 while √E[Y²]=√2. This counterexample does not require any network distribution assumptions.

## 4. A local objective selects its own compromise

Expand C(v)=272v²−40v+2. Its derivative is 544v−40, giving v*=40/544=5/68≥0; its second derivative 544 is positive, so this is the global minimizer on v≥0. The coordinate factors are 4v*=5/17 and 16v*=20/17. The criterion is (−12/17)²+(3/17)²=153/289=9/17≈.529411765.

Normalized v=1/10 gives factors 2/5 and 8/5, hence C=(−3/5)²+(3/5)²=18/25=.72. It has equally sized opposite coordinate-factor deviations, but is not the minimizer of this particular squared-error criterion. A different objective, dimension weighting or desired signal could choose a different compromise.

Nothing here rejects the published derivation under its own reasoning, adds a third frozen family, measures task learning or chooses a universal winner. It proves only that a specified formula is not automatically the optimizer of every later criterion someone invents.

## 5. Outgoing asymmetry separates incoming gradients

Both hidden values equal 3/4. Output is (1/5+2/5)(3/4)=9/20=.45. L′=o−1=−11/20. Because f′=1 and x=1, incoming weight and bias derivatives are −11/100=−.11 for unit 1 and −11/50=−.22 for unit 2. Both outgoing derivatives are (−11/20)(3/4)=−33/80=−.4125.

A rate-.1 step gives w_1=.511, w_2=.522, b_1=.261, b_2=.272. Outgoing coefficients become .24125 and .44125; they receive equal increments but remain unequal. Hidden incoming equality has broken. The symmetry theorem required equal outgoing coefficients as well as equal incoming parameters and matching update states/rules. Equal hidden activations alone did not imply equal incoming sensitivities.

## 6. Update state is part of the equality hypothesis

Here g=−7/50=−.14. First velocity becomes (9/10)(1/100)−(1/10)(−7/50)=9/1000+14/1000=23/1000. Second becomes −9/1000+14/1000=5/1000. New weights are 523/1000=.523 and 505/1000=.505.

Current gradients matched, but the old velocity contributed different updates. A stateful symmetry proof must include the update state, not only current parameters. These numbers apply to the stated hypothetical recurrence. The paper05 experiment has no optimizer or updates, so they are not its observations.

## 7. Spread, local sensitivity and composition differ

Both activations are constant across examples, so both data variances are zero. Identity outputs 10 with local derivative one. Sigmoid outputs σ(10)=1/(1+e⁻¹⁰), with derivative e⁻¹⁰/(1+e⁻¹⁰)²≈4.53958077×10⁻⁵. Its small slope is additional information absent from the variance.

Multiplying either activation by downstream coefficient zero makes the complete input derivative zero. A large local slope can be annihilated downstream; a small local slope is not the sole possible reason for a zero composed sensitivity. No training or correctness conclusion follows from the pooled activation variance alone.

## 8. Different derivative objects can be zero for different reasons

Centered sigmoid at zero is zero, so every hidden activation remains zero. Every local slope is 1/4. The linear output slope is one, giving total input derivative 4⁻¹²=1/16,777,216≈5.960464477539063×10⁻⁸. No local hidden slope is below 10⁻³.

At hidden layer l numbered 1…12, the preactivation sensitivity is 4^{−(13−l)}: layer 12 has 1/4, layer 11 has 1/16, and layer 1 has 4⁻¹². Its bias derivative equals that preactivation sensitivity for this one example. Each hidden weight derivative multiplies it by the incoming activation, which is zero even at the first layer because input x=0. Hence all hidden weight derivatives are zero. The linear output weight derivative is also zero; if an output bias were included, its derivative would be one.

A nonzero input derivative and zero weight derivatives are consistent derivatives of different coordinates. The zeros result from the incoming activation factors. They do not show that the chain rule was omitted or that all bias sensitivities vanish.

## 9. Use an orientation witness

The ordered product J₂J₁ is [[2,2],[0,1]]. Applying it to (1,−1) gives (0,−1). Its transpose is [[2,0],[2,1]]; applied to q=(1,2) it gives (2,4). qᵀJv=(1,2)·(0,−1)=−2, while (Jᵀq)ᵀv=(2,4)·(1,−1)=−2.

Wrong order J₁J₂ is [[2,1],[0,1]], yielding JVP (1,−1). Its q-dot value is −1 instead of −2. All shapes remain 2×2, so shape validation cannot catch this error. A hand-computed expected vector or scalar catches it. Merely checking a dot identity using the same wrong matrix on both sides would not: the transpose identity holds for that matrix too. Independence of the expected ordered product matters.

## 10. Restore the omitted input directions

JJᵀ=diag(4,1), so the two conventional singular values are 2 and 1. Exact rank is two; input nullspace is span{(0,0,1)}. The positive two-value list says nothing about that third input direction.

Independent sign coordinates have E[UUᵀ]=I, hence E‖JU‖²=Σs²=5. Dividing by output width two gives average output-coordinate second moment 5/2 for that unit-variance input. Dividing the input direction by √3 makes its length one; average squared output length becomes 5/3. The denominators refer to different input normalization and output aggregation.

For this particular sign vector and this particular diagonal rectangular J, ‖JU‖²=5 for every draw, so E‖JU‖=√5 indeed equals √E‖JU‖². That equality follows from its constant norm, not from the general formula. Exercise 3’s zero-or-two example shows why the equality fails in general.

## 11. Pooled spread includes unit offsets

Unit means are zero and two. Unit variances are one and zero. Pooled values are −1,1,2,2; mean is one, second moment is (1+1+4+4)/4=5/2 and variance is 5/2−1=3/2.

Mean within-unit variance is (1+0)/2=1/2. Variance of the two unit means is [(0−1)²+(2−1)²]/2=1. Their sum is 3/2. For each fixed j, averaging H_ij−μ_j over examples gives zero. Therefore the cross average 2(H_ij−μ_j)(μ_j−μ) is zero; no independence or random sampling assumption is needed.

The second unit never varies across examples. A pooled variance above one did not prove that both units preserve example variation.

## 12. The probe can be blind to a loss-sensitive coordinate

Ψ=−(−2w+b)+(2w+b)=4w, so ∂Ψ/∂w=4 and ∂Ψ/∂b=0 for every w,b. The fixed opposite probe adds the input-weight factors and cancels the bias factors.

For L=[(−2w+b−1)²+(2w+b−1)²]/2, the two residuals at w=b=0 are both −1. The weight derivative is (−1)(−2)+(−1)(2)=0. The bias derivative is −1−1=−2. This loss and the linear probe have different reverse seeds and different sensitivities. A zero probe-bias derivative does not prove that biases are irrelevant for this or every training loss. Neither derivative calculation requests an update or expands the principal protocol.

## 13. State the average before transforming the display

The arithmetic mean is (.01+.02+.04+.08+.16)/5=.31/5=.062. The values form a ratio-two sequence, so the geometric mean is the middle value .04. The mean log10 value is log10(.04)≈−1.397940009; back-transforming gives .04. This is not the arithmetic mean .062.

The protocol’s equal-seed arithmetic mean remains .062 even if a chart uses log10 coordinates. Dropping .16 changes the average to (.01+.02+.04+.08)/4=.15/4=.0375 and changes the selection rule. The stipulated five hand values alone justify no sampling confidence interval, held-out/generalization claim, task-training success or universal ranking. A later statistical claim needs its own model/protocol, not a log-axis choice.

## 14. Interpret the identified actual observation

Pooled final-H variance measures all entries around their overall mean. Mean within-unit variance measures example variation inside each unit; variance of unit means measures between-unit offsets. Here the tiny within-unit term and the substantial between-unit term add to the pooled variance within floating error. The visible spread mostly reflects offsets. It is not evidence that units retain appreciable variation across examples.

Mean singular value averages length stretches on the conventional directions. RMS singular value is the square root of their mean square and is at least the arithmetic mean; inequality can be strict when the stretches differ. Their numerical difference is not a new discrepancy or two methods measuring one quantity. An 8×16 Jacobian has at least eight input-null directions despite eight positive conventional values, and its numerical rank remains a threshold heuristic.

The recorded table policy prints nonzero magnitudes below 10⁻⁴ with eight significant digits in scientific notation: the cited mean becomes `2.5883851e-8` and RMS `3.9752484e-8`. Zeros remain zero; log display omits undefined log-zero points with counts, never a fake floor. Raw recorded values remain accessible.

The record does not establish successful learning, a causal explanation of paper04’s four failures, a universal preference for one initializer, held-out generalization, or behavior of residual/normalized Transformers. It is an accepted finite initialized-network observation under the specified linear probe. Consult all five seed curves and all groups rather than turning the named example into a selected study outcome.

## Transfer checkpoint: one complete witness

Choose incoming-neuron equality. Set w_1=w_2 and b_1=b_2, but c_1≠c_2 in a differentiable scalar loss with nonzero L′f′. Then the preactivation derivatives L′c_1f′ and L′c_2f′ differ, producing different incoming updates. The missing hypothesis is matching outgoing coefficients (and update states/rules). Exercise 5 supplies exact numbers. This algebraic counterexample verifies a logical implication; it is not another cell in the frozen initialization-only manifest.
