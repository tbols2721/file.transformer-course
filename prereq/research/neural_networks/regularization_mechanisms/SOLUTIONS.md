# Complete solutions to twenty-four regularization transfers

These solve [the fixed exercises](EXERCISES.md) in the [mechanisms-only chapter](../10_regularization_dropout_and_stopping.md). They are algebra, finite-law and designed-policy calculations. No optimizer API is invoked, no task rows are sampled and no NN09 performance is inferred. Where a proposal needs additional code/state, the answer names that requirement instead of pretending the implementation already exists.

## 1. A selected-coordinate penalty

Hold a fixed while differentiating. Only the term with index j depends on θ_j, so `∂R/∂θ_j=(λ/2)a_j·2θ_j=λa_jθ_j`. The third a entry is zero. Substituting gives `R=(1/4)(4+1)=5/4` and `∇R=(1,−1/2,0)`. Add the supplied mean data gradient coordinatewise to obtain `(1,3/2,4)`.

Excluding a bias removes only its penalty derivative. Its data derivative can be nonzero and is four here. Dropping the whole third gradient would incorrectly change the prediction-fitting objective as well as the regularizer.

## 2. A genuinely short batch

For B=1, the data sum is g=(0,2,4) and dividing by actual B leaves it unchanged. For B=32 with the stipulated identical row gradients, their sum is (0,64,128) and the mean is again(0,2,4). Add the same penalty gradient once to either result: total(1,3/2,4).

The flawed one-row procedure produces `(1/32,3/64,1/8)`. It first uses nominal 32 where actual 1 is required and also divides a penalty that was not a sample sum. Another flawed procedure that forms the correct data mean but divides only its penalty gives `(1/32,127/64,4)`: it is a different error and objective. Identical row gradients are a designed condition for this calculation; real batches need not have equal data means.

## 3. Plain SGD, stated equivalence

The coupled update is `(2,−1,3)−(1/10)(1,3/2,4)=(19/10,−23/20,13/5)`.

The selected old coordinates shrink by factor 1−αλ=19/20. This gives `(19/10,−19/20,3)` before subtracting αg=(0,1/5,2/5), yielding the same answer.

Coordinate j proves the identity:

`θ_j−α(g_j+λa_jθ_j)=(1−αλa_j)θ_j−αg_j`.

If decay is expressed as κ directly, equality requires κ=αλ, or λ=κ/α for α>0. The calculation assumes plain SGD, same actual mean objective, same excluded coordinates, same positive rate and same old theta/gradient. A momentum buffer or adaptive coordinate scaling changes the transition and needs a different derivation. Equality of exact real formulas also does not promise bitwise equality under every floating operation order.

## 4. The order of decay

Data-only SGD first gives `(2,−6/5,13/5)`. Shrinking its first two coordinates by 19/20 gives `(19/10,−57/50,13/5)`, namely second coordinate−1.14.

Expand post-update shrinkage:

`(1−αλa)⊙(θ−αg)`
`=(1−αλa)⊙θ−αg+α²λa⊙g`.

The extra term is `(0,1/100,0)`; old-state result−1.15 becomes−1.14. This is a nonzero rational difference before any rounding. The orders happen to coincide when `αλa_jg_j=0` in every coordinate (for example λ=0 or data gradients zero on all decayed coordinates). Such a special case does not prove universal equivalence.

## 5. Coupled Adam, complete first step

The supplied gradient is g_c=(1,3/2,4). Starting at m0=v0=0:

`m1=(1−1/2)g_c=(1/2,3/4,2)`;
`v1=(1−3/4)g_c²=(1/4,9/16,4)`.

Bias corrections are c1=1/2 and c2=1/4, hence `m̂1=(1,3/2,4)` and `v̂1=(1,9/4,16)`. The square root is (1,3/2,4), and the denominator adds 1/100 outside it. Updates are

`(1/10)/(101/100)=10/101`,
`(3/20)/(151/100)=15/151`,
`(2/5)/(401/100)=40/401`.

Subtracting gives `(192/101,−166/151,1163/401)`. No decay term is added afterward in this coupled route. Treating v as centered variance would produce another denominator/state; moving epsilon inside the root would also change every nonzero update.

## 6. Decoupled Adam, a different state

Use only raw g=(0,2,4): m1=(0,1,2), v1=(0,1,4), m̂1=(0,2,4), v̂1=(0,4,16). Adaptive update is `(0,20/201,40/401)`. Separately subtract `(1/20)a⊙θ_old=(1/10,−1/20,0)`, giving

`θ_new=(19/10,−19/20−20/201,1163/401)`.

Compare coordinate one: 19/10 versus 192/101. Also coupled m1=(1/2,3/4,2) differs from raw m1=(0,1,2); coupled v1=(1/4,9/16,4) differs from raw v1=(0,1,4). Penalty-gradient normalization and memory are part of the distinction, not just final theta arithmetic.

Coordinate three is excluded and has exactly the same stipulated data gradient and initial moments in this first step, so it matches. Once different earlier parameters change a network's later data gradients, excluded biases can evolve differently too. No later bias-equality theorem follows.

## 7. Three different zero statements

When λ=λ_d=0, the penalty addition and decay term both vanish, and both routes are the same declared Adam recurrence. That zero-coefficient boundary is a necessary future adapter control.

For scalar θ=2, initial zero moments and raw g=0, coupled gradient λθ=1. Therefore m1=1/2,v1=1/4,m̂1=v̂1=1 and update 10/101, yielding 192/101. Decoupled raw moments remain zero; adaptive update is zero but old theta shrinks by 1/20, yielding 19/10. Neither necessarily leaves theta unchanged.

For old m=1,v=1,time 1 and raw g=0, the next m is 1/2 and v is 3/4. At time 2 the corrections give `m̂2=(1/2)/(3/4)=2/3`, `v̂2=(3/4)/(7/16)=12/7`. The adaptive update is `(1/10)(2/3)/(sqrt(12/7)+1/100)>0`. The current gradient is zero while the history is not; no contradiction exists.

## 8. Sum, mean and the half factor

Divide the whole sum objective by m=5 to get mean SSE plus `(3/10)‖w‖²`. Thus λ_mean=3/10. The chapter writes `(λ/2)‖w‖²`, so λ=3/5.

At scalar w=2, the sum penalty derivative is `2λ_sum w=6`. Mean penalty derivative is `2λ_mean w=6/5`; chapter half-square derivative is λw=6/5. The sum data gradient must also be divided by five when forming the equivalent mean objective. The intercept derivative from the penalty remainszero in every convention.

Scaling a whole objective by a positive constant preserves its minimizers. It scales its gradients. Finite SGD steps need a corresponding rate convention; Adam also carries historical moments and positive epsilon, so identical minimizers alone imply no trajectory identity.

## 9. Penalty units under feature scaling

Since u=2x, substitute x=u/2 to get `a+w_xx=a+(w_x/2)u`. The same function has w_u=w_x/2. Equating λ_u w_u²/2 and λ_xw_x²/2 for every w_x gives λ_u=4λ_x.

With the quadratic term, x²=u²/4 and c_u=c_x/4. Preserving its original penalty requires coefficient 16λ_x on c_u²/2. Equivalent total penalty is `λ_x(4w_u²+16c_u²)/2`. For positive λ_x, a single unchanged isotropic coefficient cannot equal both 4λ_x and 16λ_x on arbitrary coefficient vectors. If λ_x=0, all these penalties are zero and any positive unit scaling preserves the unpenalized objective after coefficient conversion. The intercept is excluded throughout.

## 10. Enumerate the multiplier law

The outcomes of S are 0 with probability 1−r and 1/r with probability r. Their weighted sums are E[S]=1 and E[S²]=1/r, so Var(S)=1/r−1=(1−r)/r. Multiplying fixed h gives mean h, second moment h²/r and variance h²(1−r)/r.

At h=2,r=1/2, outcomes 0 and 4 have equal probabilities: mean 2, second moment 8, variance 8−4=4. At r=1, S=1 deterministically, with variance zero. At r=0 division by r is undefined; it is not a supported retention setting. An all-zero mask at a positive r is simply one realized event. For independent n coordinates its probability is (1−r)^n; none of that sets r to zero.

## 11. Nonzero-mean random activations

Joint independent outcomes(H,M)=(1,0),(1,1),(3,0),(3,1) each have probability 1/4. SH equals 0,2,0,6. Grouping values gives P(0)=1/2,P(2)=1/4,P(6)=1/4.

For H: E[H]=2, E[H²]=5, Var(H)=5−4=1. For SH: E[SH]=2, E[(SH)²]=10, Var(SH)=10−4=6. Conditional on H, mean isH and variance isH² since(1−r)/r=1. Average that conditional variance to get 5, then add variance of conditional mean H, which is 1: total 6.

The shortcut Var(H)/r=2 omits the nonzero mean's contribution. If M=1 exactly when H=3, the marginal mask still has retention 1/2, but it is not independent of H. SH is 0 or 6, mean 3 rather than 2; `E[SH | H]=H` fails. Naming a Bernoulli marginal does not establish the factorization premise.

## 12. Independent coordinate masks

The four outcomes and deviations about mean(2,−1) are:

| Mask | H̃ | Deviation |
| --- | --- | --- |
| 00 | (0,0) | (−2,1) |
| 01 | (0,−2) | (−2,−1) |
| 10 | (4,0) | (2,1) |
| 11 | (4,−2) | (2,−1) |

Each probability is 1/4. Averaging squared deviations gives 4 and 1; cross products−2,2,2,−2 averagezero. Thus covariance is[[4,0],[0,1]]. Scores with w=(1,2) are 0,−4,4,0. Mean is zero and variance is (0+16+16+0)/4=8. The quadratic form is `1²·4+2²·1+2·1·2·0=8`, agreeing with enumeration. h is fixed, so no random-input covariance is included.

## 13. One shared bit

Outcomes are (0,0) and(4,−2), each with probability 1/2. Marginal means stay(2,−1) and marginal variances stay 4 and 1. The deviations are (−2,1) and(2,−1), whose cross product is−2 in both cases. Covariance is[[4,−2],[−2,1]].

Scores are zero in both outcomes. The quadratic form is `4+4+2·1·2·(−2)=0`. Column summaries alone missed the cross covariance. A shared bit per row is a different joint mask model from independent bits per coordinate, even if each coordinate's marginal retention agrees.

## 14. A special marginalized objective

For fixed h,w,y, write T=wᵀH̃ and μ=wᵀh. Since E[T]=μ, expanding half squared residual gives

`E[(T−y)²/2]=(Var(T)+(μ−y)²)/2`.

Independent coordinate masks give `Var(T)=(1−r)Σ_j w_j²h_j²/r`. Therefore the expected objective is deterministic half squared loss plus that feature-weighted quadratic term. Differentiating its polynomial gives

`(wᵀh−y)h+(1−r)(h²⊙w)/r`.

At the specified values μ=0, Var(T)=8 and y=1, so expected loss 9/2. Gradient is (−2,1)+(4,2)=(2,3). Directly average the four realized gradients: (0,0),(0,10),(12,0),(−4,2), summing to(8,12) and dividing by 4.

The calculation assumes fixed h/y, a linear score, squared loss, independent coordinate Bernoulli masks and specified positive r. Deep nonlinear activations depend on masks, and nonlinear loss does not generally produce this polynomial. The weights of the induced penalty depend on h_j², so it is not ordinarily a uniform L 2 coefficient even in this linear case.

## 15. Nonlinearity and expectation

At r=1/2,h=1, H̃ is 0 or 2 equally. `f(0)=0`, `f(2)=3/2`, hence E[f(H̃)]=3/4. But E[H̃]=1 and f(1)=1/2. Also E[H̃²]=(0+4)/2=2 while E[H̃]²=1.

For an affine function f(u)=a+bu with fixed finite a,b, linearity gives E[f(H̃)]=a+bE[H̃]=f(E[H̃]); no independence is needed for this one-variable statement. For example f(u)=1+2u gives outcomes 1 and 5, mean 3, equal to f(1).

Thus preserved activation mean can preserve a following affine score mean under its premises. It does not preserve arbitrary nonlinear prediction or loss means. No direction of a task's performance change follows from this counterexample alone.

## 16. Reverse the exact forward multiplier

S=[[2,0],[0,2]]. Multiplying H entrywise gives H̃=[[4,0],[0,6]]. The local Jacobian is diagonal over flattened entries with exactly those multipliers, so `dH=dH̃⊙S=[[2,0],[0,8]]`.

The complement bits 1−M give a wrong multiplier[[0,2],[2,0]] and wrong reverse[[0,4],[6,0]]. Those nonzero coordinates were dropped in the actual forward. The cache must preserve the exact scaled forward mask and shape/mode/rate, rather than a seed to be redrawn. This calculation only differentiates multiplication by fixed S; an enclosing activation adds its own derivative at its cached Z.

## 17. Valid and invalid difference quotients

For fixed M=1,r=1/2, `ℓ(θ)=2θ²`; derivative 4θ equals 4 at θ=1. Central difference at any nonzero finite real h is

`[2(1+h)²−2(1−h)²]/(2h)=4`.

If the minus side instead uses M=0, its loss is zero and the quotient is `[2(1+h)²−0]/(2h)=(1+h)²/h=1/h+2+h`. At h=1/10,000 the exact value is 10,002.0001. As h decreases it diverges; this is another sampled function on one side, not a truncation-error problem.

ReLU at zero has unequal left/right derivatives 0 and 1. Its central secant is 1/2 for symmetric nonzero h. Choosing reverse slope 0 is a branch convention at a nondifferentiable point, not a classical derivative that a central quotient should confirm. Audit smooth fixed-mask neighborhoods separately and test the declared kink convention directly.

## 18. Compose two masked hidden layers

Forward: z1=2·(1/2)=1,h1=1,s1=2,h̃1=2; z2=2·1=2,h2=2,s2=1,h̃2=2. Logits are (2−2,−2+2)=(0,0). Probabilities are (1/2,1/2), one-row mean loss ln 2 and dO=(−1/2,1/2).

Output partials are `dv=h̃2dO=(−1,1)` and dc=(−1/2,1/2). Reverse from output: `dH̃2=v·dO=−1`. Multiply s2=1 to get dH2=−1; ReLU slope at z2>0 is 1, so dZ2=−1. Then dw 2=h̃1dZ2=−2,db 2=−1 and dH̃1=w2dZ2=−1. Multiply s1=2 to get dH1=−2; ReLU slope at z1>0 gives dZ1=−2. Finally dw 1=x dZ1=−4,db 1=−2 and dx=w1dZ1=−1.

The flat data gradient is `(-4,−2,−2,−1,−1,1,−1/2,1/2)`. No bias is averaged twice; actual B=1 has already been used in dO.

Weight-only mask is (1,0,1,0,1,1,0,0). With λ=1/2, its gradient at theta is `(1/4,0,1/2,0,1/2,−1/2,0,0)`. Add once to get `(-15/4,−2,−3/2,−1,−1/2,1/2,−1/2,1/2)`. Selected weight squares sum to 1/4+1+1+1=13/4, giving penalty 13/16. Biases c=(−2,2) do not enter R.

For one-coordinate-at-a-time perturbations of parameters or x with |h|≤.1, the smallest z1 is .8 (perturb w1), and every relevant z2 remains positive (at least 1.6 for that w1 perturbation). All output-bank perturbations leave hidden branches unchanged. Fixed masks and this smooth neighborhood make ordinary FD meaningful; a realized mask is never resampled between sides. This is a closed mathematical fixture, not a new executable dense trainer.

## 19. Constructed online stopping trace

At epoch 1, initialize best 1/2,epoch 1,bad 0. At 2,2/5 is strictly smaller, so best 2/5,epoch 2,bad 0. At 3 an exact tie keeps epoch 2 and increments bad to 1. At 4,9/20 exceeds 2/5, so bad 2 reaches patience and stops. Select the immutable epoch 2 predictor; terminal training is epoch 4.

The value 7/20 at 5 belongs to the supplied counterfactual hand suffix. The online procedure never produces or inspects it. Calling epoch 5 the “true best” of the actually reached procedure would conflate a designed counterfactual with an observation. No test value appears in this trace.

## 20. Different policies and tolerance state

Patience 1 stops on epoch 3's tie and selects 2. Patience 3 reaches 4 with bad 2, then reaches 5 with strict improvement 7/20<2/5, resets bad to zero and selects 5 at maximum 5. They are different policies and can consume different computation.

For the threshold example, treat the written decimals as exact rational hand numbers. A strict threshold from reference.500 requires value<.490. Therefore .495 and .490 do not reset patience; equality is not strict. If checkpoint replacement nevertheless accepts each decrease, checkpoint-best moves to.495 then.490 while significance reference remains.500. Both values and their last-change epochs are required state. A single field called “best” cannot silently serve both predicates.

One coherent alternative applies the same threshold predicate to both replacement and patience reset: retain.500 until reaching.480, if the fixed patience allows that check. Another coherent two-reference policy deliberately stores strict-minimum checkpoint and last-significant reference separately. Either must freeze counter/check/update/tie order and maximum budget beforehand. Neither changes the chapter's simpler zero-threshold rule, and none can peek at a test score to select its threshold.

## 21. Selected versus terminal state

The inference snapshot needs selected parameter bytes/digest, layout and architecture, activation conventions, preprocessing state if any, evaluation mode/dropout placement with identity at evaluation, and selected epoch/policy/data/metric provenance. It need not advance a shuffle or training dropout RNG to make a deterministic inference.

The terminal trainer additionally needs full optimizer theta/m/v/time/hyperparameters, sampler order/cursor/epoch/current generator state, hidden mask-generator states, partial epoch accumulators, penalty/decay mask/convention, stopping best score/checkpoint identity, bad count/check schedule/max budget, last completed check and terminal status. Owned source/data/schema identity is needed to know which state the bytes describe.

Combining epoch 2 theta with epoch 4 moments is not either checkpoint: future gradients and adaptive updates depend on different parameter/history pairs. Resetting initial seeds restarts streams rather than restoring their current positions. Ignoring the stopped flag introduces a new extension policy/budget. It must be explicitly authorized and retained rather than presented as the original stopping run's exact continuation.

## 22. Retain an active verifier failure

Keep the original completed result and state at step 12 unchanged. The active verifier's last accepted state is step 6; the step 7 proposal did not commit. Its partial observation includes X,Z1,H1, its phase is resume verification, and comparison progress is one successfully matched suffix transition. Retain the original exception and active state/source separately. In this nonprincipal fixture principal accepted updates are zero; the uninterrupted fixture's 12 accepted transitions remain distinct from the verifier comparison count.

Before verifier creation, retain a resume-setup error, original completed state 12, no new active verifier state and no newly produced partial arrays. A completed trainer's stale last observation is not a resume observation.

An unavailable prediction slot still has its declared slot ID, explicit validation-failure reason, availabilityfalse and checkpoint digestnull. A training-result digest that survived validation failure cannot fill that unavailable predictor field. If another valid predictor exists, seal the entire intended bundle and consume one delayed test factory for valid predictors; do not call again, reselect or retry failed slots. If a test prediction/storage error occurs, retain failed sealed slot/digest/seal/test identity, existing partial arrays or completed result and earlier predictors. These are exact requirements, not a task draw requested by the problem.

## 23. What remains held out?

Let I include all training draws, validation observations, initializations, masks, shuffling and the fixed stopping/selection procedure. Conditional on I, the selected predictor h is fixed. Under the ideal premise that fresh test examples remain iid from the stated population and independent of I, a bounded-error fixed-h concentration argument applies conditionally. Averaging its conditional failure probability over I preserves the stated one-predictor bound.

Choosing λ, best seed or patience using the same test outcomes makes final h depend on those outcomes. That conditioning no longer leaves an untouched independent test sample for this argument. No validation gradient is required for leakage; it is a decision-information issue.

For K prespecified predictors fixed before test, simultaneous coverage can use separately declared per-predictor failure allocations and a union bound. A one-predictor confidence statement is not automatically simultaneous. A finite-class theorem concerns an explicitly finite hypothesis set; the continuous network family is not made finite by publishing K realized runs. No theorem here ranks regularization choices, proves independence from PCG seed labels, or excuses test-based redesign.

## 24. Boundaries of mechanism evidence

Enumerate all independent two-bit masks with probability 1/4, evaluate their fixed linear scores/half squared losses and gradients, and compare weighted sums with problem 14's separately expanded formulas. Use exact rational arithmetic for this finite fixture. It should reject at least: missing 1/r scaling; one shared bit substituted for independent bits; loss at the mean score substituted for mean loss; missing feature-square coefficient in the induced penalty. Gradient audit also rejects a fresh backward mask, wrong half factor or a second sample averaging.

Smaller weight norm is parameter evidence. Lower penalized objective compares the declared objective, which contains a tradeoff. Validation loss participates in selection and can reflect favorable selection fluctuations. None alone is an untouched population-risk estimate, a causal explanation of a different NN09 experiment, or replication of historical image/speech benchmarks.

At the earlier teaching-draft checkpoint, independent mathematical/domain/fixture review and canonical desktop delivery were still pending. The complete theory and all 24 solution pairs now have independent review; the four designed panels also have canonical desktop acceptance (not included in public edition). A runnable regularized trainer would need source-bound numerical/reference/FD controls and full state/transaction/failure/replay tests; none is supplied by NN10. Correct hand calculations alone do not establish a principal study or canonical delivery.
