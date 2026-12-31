# Complete solutions to the twenty-four transfers

> **NN11 normalization and state.** Read the declared groups, complete reverse rule and state conventions, then use the four designed desktop panels. The linked standalone Python core has bounded implementation evidence; the panels evaluate hand-sized JavaScript examples and perform no Python fitting, training or study.

[NN11 chapter](../11_normalization_and_state.md) · [Code guide](README.md) · [Ten worked examples](HAND_EXAMPLES.md) · [24 exercises](EXERCISES.md) · [Full solutions](SOLUTIONS.md) · [Book contents](#contents)

[NN09 forward/reverse](../09_trainable_deep_dense_networks.md) · [NN10 regularization](../10_regularization_dropout_and_stopping.md) · Actual generic Python core (not included in public edition)

<details><summary>Historical source and evidence</summary>

<a data-original-source href="../staging/nn11_normalization_planning/SOLUTIONS.md.txt">Exact historical source</a> · <a data-original-source href="../staging/nn11_normalization_ui/UI_HANDOFF.json">Historical staged UI handoff (preserved snapshot)</a>

</details>

These answers are author-derived source teaching, with exact real arithmetic and radicals. These hand-derived values are not empirical study observations. They answer [the exercises](EXERCISES.md) under [the chapter's](../11_normalization_and_state.md) declared group and affine conventions. Reconstruct each argument and its assumptions before comparing answers.

## 1. Forward statistics and units

Mean is four, c=(−2,2), v=(4+4)/2=4, s=sqrt(4+12)=4 and h=(−1/2,1/2). Mean(h)=0; divisor-two variance is 1/4, equal to 4/(4+12). These are finite-group empirical statistics, not an assertion about an unknown sampling distribution. Epsilon carries square volts, so s is in volts and h is dimensionless. “Add a dimensionless epsilon to a variance” is not dimensionally the same rule unless input units have already been fixed by a stated convention.

## 2. Learned affine moments

Entry one is (−2)(−1/2)+1=2; entry two is 4(1/2)−1=1. Thus y=(2,1), mean 3/2 and centered variance `[(1/2)^2+(−1/2)^2]/2=1/4`. Equal numerical variance here is incidental, not a theorem for arbitrary gamma/beta. Gains and shifts vary by coordinate, so the affine-output mean is mean(gamma*h)+mean(beta), which need not vanish even though mean(h)=0.

## 3. Axis reconstruction

BN column means are (2,4), column deviations (−2,2) and variances (4,4). Moments kept as (1,2) give denominator sqrt(7) for both features and H_BN=[[-2,-2],[2,2]]/sqrt(7). Its feature affine parameters have shape (2,) and broadcast over rows.

LN row means are (1,5), deviations (−1,1) in each row, variances one and denominators two. Moments kept as (2,1) give H_LN=[[-1/2,1/2],[-1/2,1/2]]. Affine layout is still (2,), now varying within a group and reused across groups.

The global group has mean three, variance `(9+1+1+9)/4=5`, denominator sqrt(8), and H_global=[[-3,-1],[1,3]]/sqrt(8). For zero-based X_11=6, BN depends on X_01 and X_11, LN on X_10 and X_11, global normalization on all four entries. Self and companion dependencies both matter; retained singleton dimensions enable broadcasting without redefining groups.

## 4. Transformer coordinate/reuse map

There are B*T=6 groups, each D=4 entries. Moments have shape (2,3,1); normalized output retains (2,3,4). Gamma/beta have (4,), so dgamma_j=sum_{b,t} g_btj h_btj and dbeta_j=sum_{b,t} g_btj. The parameter-reuse reduction axes are (0,1); group mean reductions are only axis 2.

If all four upstream adjoints at (0,1) are zero, that group's input reverse is zero and its affine-gradient contribution is zero. The forward still normalized all four coordinates at that position. A later loss mask does not change any group count or remove a feature; other surrounding layers may route other gradients, which is a different question from this primitive's supplied g.

## 5. Derive the complete Jacobian

For delta x, `delta mu=(1/n)1^T delta x`, hence delta c=P delta x with P=I−11^T/n. Since sum(c)=0, `c^T P=c^T−(c^T1)1^T/n=c^T`. Therefore delta v=(2/n)c^T delta c=(2/n)c^T delta x. As s>0, delta s=delta v/(2s). Dividing c by s gives

```text
delta h = delta c/s−c*delta s/s^2
        = (1/s)[P−cc^T/(n s^2)] delta x.
```

Thus J=(1/s)[P−cc^T/(n s^2)]. The formula is valid at c=0, where J=P/sqrt(epsilon); no radial normalization by ||c|| was used. It is symmetric, kills the mean direction, and represents all statistic paths. Learned affine output appends diag(gamma) on the left, not inside P.

## 6. Derive reverse and a wrong-rule witness

First u=g⊙gamma. By symmetry, J^T u=(1/s)[u−mean(u)*1−c(c^T u)/(n s^2)]. With h=c/s, the last term becomes h mean(u*h), yielding dx=(u−mean(u)−h mean(u*h))/s.

Here h=(−1/2,1/2),u=(6,−4),mean(u)=1 and mean(u*h)=−5/2. Hence dx=(15/8,−15/8). Detaching all statistics gives u/s=(3,−2); detaching only the denominator gives `(u−mean(u))/s=(5/2,−5/2)`. Those differentiate different functions. A mean objective has already scaled g, so arbitrary extra averaging of dx would apply a second objective scale. The group means in J arise from derivatives of mu/v, not from a request to mean an objective again.

## 7. Shared affine reverse

Both normalized rows are (−1/2,1/2). Therefore dgamma=(2(−1/2)+4(−1/2),1(1/2)+3(1/2))=(−3,2), and dbeta=(2+4,1+3)=(6,4).

With unit gain, each row's core Jacobian is (3/16)[[1,-1],[-1,1]]. Multiplying by row adjoints (2,1) and (4,3) gives dX rows (3/16,−3/16) and (3/16,−3/16). Equal row differences produce equal input adjoints despite different row sums. If the intended objective instead supplies half these g values, every derivative above halves linearly. Once g is supplied, no additional division by row count belongs in parameter-reuse summation.

## 8. Gain zero does not freeze gain learning

h=(−1/2,1/2), so y=(0,1). Reverse into h is u=(0,8),mean(u)=4,mean(u*h)=2. Thus dx=[(0−4+1),(8−4−1)]/2=(−3/2,3/2). dgamma=g*h=(−3/2,2),dbeta=(3,4).

Gamma_1=0 blocks that output's direct contribution to u, but input coordinates remain coupled through the group statistics and the other output. Its own gain derivative is nonzero because varying gamma_1 changes y_1 by h_1. “Zero gain makes the whole input derivative zero” and “zero gain cannot learn” are both wrong in this example.

## 9. Shift and scale with a nonzero stabilizer

h(x)=(−1/2,1/2). Adding ten to both entries changes only mu, so h(x+10*1)=h(x). Scaling by two gives c=(−2,2),v=4 and h(2x)=(-2,2)/sqrt(7), different because epsilon remained three. Negating x gives c=(1,−1),v=1,so h(−x)=(1/2,−1/2)=−h(x).

Using epsilon'=2^2*3=12 with 2x yields denominator four and restores h(x). For epsilon=0 and nonconstant input, h(ax+b1)=h(x) for a>0 and =−h(x) for a<0; a=0 creates a constant zero-denominator group and is excluded. Positive fixed epsilon leaves exact real shift invariance but generally not exact positive scale invariance. Unit conversion and approximate negligible-epsilon behavior are separate statements.

## 10. Constant group gradient

Mean five gives c=0,v=0,s=2,h=0. J=P/2 has diagonal `(1−1/3)/2=1/3` and off-diagonal −1/6. Mean(g)=(1+0−2)/3=−1/3. Therefore dx=(g+1/3)/2=(2/3,1/6,−5/6), summing to zero. dgamma=(0,0,0), and separate coordinate shifts have dbeta=(1,0,−2).

The function is smooth here because epsilon>0; centered perturbations change h at first order. Its rank is two. For a scalar BN shift shared over these three samples, dbeta would instead be −1. Parameter sharing, not the word “constant,” determines that sum.

## 11. Singleton, empty and zero-epsilon domains

Singleton LN has mu=−8,c=v=h=0,s=1,so y=2. J=P/s=0,dx=0,dgamma=g*h=0,dbeta=7. A functional training BN feature with one sample has the same singleton core; multiple features are separate singleton groups. No input variance information survives through that training primitive.

Fixed inference with mu_run=0,var_run=3,epsilon=1 has s_run=2,h=−4,y=3(−4)+2=−10. Its derivative is dx=g*gamma/s_run=21/2,dgamma=g*h=−28,dbeta=7. It uses stored constants, not the one query's moments, so batch size one does not collapse it.

An empty group has no arithmetic mean and is invalid. Epsilon-zero constant/singleton groups divide zero by zero and are undefined. Stateful corrected variance Bv/(B−1) is undefined at B=1; the proposed state update rejects it atomically. That state restriction must not be falsely described as the functional positive-epsilon forward's undefined domain.

## 12. Rank and directional response

c=(−1,0,1),v=2/3,epsilon=1/3,s=1. The matrix in hand example 5 maps 1 to zero,c to c/3,w=(1,−2,1) to w. Three independent directions give eigenvalues 0,1/3,1 and rank two. Because it is a symmetric positive-semidefinite core, singular values equal those nonnegative eigenvalues.

For epsilon=0,s=sqrt(2/3),J kills both 1 and c,while w maps to w/s=sqrt(3/2)w. Rank is one, and that surviving direction expands. Generally centered-orthogonal directions have gain 1/s, so s<1 can magnify them. At positive epsilon the radial eigenvalue is epsilon/s^3, not zero. Coordinate-varying or zero gamma changes the affine-output Jacobian and can alter rank/singular values; do not transfer the core spectrum automatically.

## 13. Affine Jacobian orientation

J=(3/16)[[1,-1],[-1,1]]. With gamma=(2,−1), K=diag(gamma)J=(3/16)[[2,-2],[1,-1]]. Forward perturbation delta x=(1,0) gives K delta x=(3/8,3/16).

Column reverse adjoint for g=(3,4) is K^T g=(3/16)(2*3+1*4,−2*3−1*4)=(15/8,−15/8). The wrong product K g=(3/16)(−2,−1)=(−3/8,−3/16). A conventional row vector-Jacobian product is g^T K; its transpose is K^T g. The normalized core is symmetric, but the affine composition generally is not, so symmetry cannot excuse the orientation error.

## 14. Batch-context dependence

Batch (2,4) has mu=3,c=(−1,1),v=1,s=2; first output is −1/2. Its self derivative is 3/16 and companion derivative −3/16. Batch (2,8) has mu=5,c=(−3,3),v=9,s=sqrt(12)=2sqrt(3); first output is −sqrt(3)/2. For a two-entry group the centered-direction eigenvalue is epsilon/s^3, and the first row of J is `[epsilon/(2s^3),−epsilon/(2s^3)]`, here `(1/(16sqrt(3)),−1/(16sqrt(3)))`.

Fixed inference with mu_run=3,var_run=1,epsilon=3 yields h(2)=−1/2, self derivative 1/2 and no companion derivative. Its value agrees with the first training example at this point, but not its derivative or its batch dependence. A derivative test must evaluate the same function on both sides of each perturbation.

## 15. Biased forward variance and unbiased estimator

Use the identity `sum_i(X_i−Xbar)^2=sum_i(X_i−mu)^2−B(Xbar−mu)^2`. Taking expectations gives B*sigma^2−B*Var(Xbar). Iid finite-variance sampling gives Var(Xbar)=sigma^2/B: independence removes cross covariances and equal laws supply the equal marginal variances. Therefore E[v]=(B−1)sigma^2/B, and Bv/(B−1) is unbiased for that fixed-law variance when B>=2.

The empirical v itself is precisely the finite forward statistic; “biased” names an estimator relationship to a probabilistic target, not a faulty arithmetic definition. Replacing v with Bv/(B−1) in training changes s,h and their derivatives. The forward and running estimators may deliberately differ. Correlated/nonidentically distributed samples or a drifting activation law do not inherit the same unbiasedness claim without new premises.

## 16. Corrected running-state recurrence

Batch (0,4) has mu=2,v=4 and corrected variance eight. Half retention from (0,1,0) gives (1,9/2,1). Batch (2,6) has mu=4,v=4,corrected variance eight. Next state is `(5/2,25/4,2)`: mean `(1+4)/2=5/2`,variance `(9/2+8)/2=25/4`.

At x=3,epsilon=1,centered query is 1/2 and denominator sqrt(25/4+1)=sqrt(29)/2,so h=1/sqrt(29). Uncorrected tracking gives first variance 5/2,next 13/4,and output 1/sqrt(17); mean/count are unchanged. With rho=0, the second accepted state is (4,8,2), so h(3)=−1/sqrt(9)=−1/3. Count tracks accepted calls, not how many states currently contribute appreciable EMA weight.

## 17. State proposals, rejection and exact continuation

Committed state after the first accepted update is (1,9/2,1). The second batch proposes (5/2,25/4,2), but a rejected enclosing training update leaves accepted normalization state (1,9/2,1). Preserve the batch identity, forward moments, complete available cache/adjoints and rejected proposed state separately; do not relabel them accepted or discard them. No count advance is permitted by a mere diagnostic/forward call under this proposed convention.

A sufficient continuation record binds architecture and layer layout, current parameters including gamma/beta, optimizer moments/step, sampler and next-batch position, and each BN layer's committed mean/variance/count with rho,epsilon, estimator convention and mode. It also identifies the input/schedule source and numerical representation. The next proposal must consume that exact prior state. Count alone cannot reconstruct mixed means/variances; affine weights alone omit both optimizer and normalization history. This is a future transaction contract, not an implemented NN09 extension.

## 18. Normalization is not whitening

Centered feature columns are both (−2,2), divided by sqrt(7). Covariance entries are `[(−2)(−2)+2*2]/(2*7)=4/7`. Thus Cov=(4/7)[[1,1],[1,1]], rank one, eigenvalues 8/7 and zero. Each marginal variance is 4/7; correlation `(4/7)/sqrt((4/7)(4/7))=1`.

Identity covariance in two dimensions would require diagonal entries one and off-diagonal zero, with full rank two. Per-feature centering/rescaling does not remove duplicated feature dependence. Even choosing epsilon zero to make marginal variances one leaves covariance [[1,1],[1,1]]. Whitening is a distinct covariance transformation with rank/estimation conditions, not a new name for BN.

## 19. Within-feature versus pooled variation

LN gives identical rows (−1/2,1/2). Pooled mean is zero and variance one quarter. Feature means are (−1/2,1/2); each feature's across-row variance is zero, so mean within-feature variance is zero. Variance of the feature means around grand mean zero is `(1/4+1/4)/2=1/4`.

For equal row counts, writing H_ij−grandmean=(H_ij−featuremean_j)+(featuremean_j−grandmean) eliminates the cross term after summing rows. Pooled variance therefore equals mean within-feature variance plus variance of feature means: 1/4=0+1/4. Here row discrimination is lost despite nonzero pooled coordinate variation. The original rows differ by a constant feature shift, which LN's real shift invariance removes. No classifier performance or general loss behavior was evaluated.

## 20. Residual order and a closed linear witness

Postnorm N(x+F(x)) has Jacobian `J_N(x+F(x))(I+J_F(x))`. Conceptual prenorm x+F(N(x)) has `I+J_F(N(x))J_N(x)`. Both chain order and evaluation points are essential.

At x=0,epsilon=1,unit gains,zero biases, N's J is P=(1/2)[[1,-1],[-1,1]]. With A=diag(1,2), postnorm is

```text
P(I+A) = [[1,-3/2],[-1,3/2]],
I+A P  = [[3/2,-1/2],[-1,2]].
```

The matrices differ even though both block outputs at zero are zero. One loses the normalizer's mean direction at output; the other retains a direct identity term. This local witness does not rank real architectures or establish global depth conditioning. The accepted educational Transformer is postnorm and remains unchanged.

## 21. Read the real last-axis reverse

`mean(axis=-1,keepdims=True)` computes one scalar mean per leading coordinate, retaining a final singleton dimension to broadcast over D. With u=dout*gain, the two terms are mean_D(u) and normalized*mean_D(u*normalized). Dividing their subtraction from u by the cached scale gives input adjoints. Both statistical paths are retained.

For (B,T,D), dgamma=sum_{b,t}(dout_btj*normalized_btj) and dbeta=sum_{b,t}dout_btj, reductions over (0,1), not D. The public Transformer wrapper's matching cache contains gain and does not promise an owned copy of that parameter. Mutating gain between forward and reverse can make the multiplication use a different function's value; that violates its documented current contract. This packet proposes a stronger future cache contract without rewriting or falsely describing that existing source.

## 22. Finite differences and wrong-function comparisons

Define `Phi(x)=sum_i g_i[gamma_i h_i(x)+beta_i]` with fixed g=(3,4),gamma=(2,−1),beta fixed,epsilon=3 and the same group reduction at every evaluation. A centered difference for coordinate j is `[Phi(x+t e_j)−Phi(x−t e_j)]/(2t)`. Its target is the corresponding training dx=(15/8,−15/8) at x=(1,3). A future multi-step numerical test can use declared small t values and rounding allowances; none was executed here.

Inference forwards with stored statistics are another Phi and target another derivative. Mixing them with training reverse is invalid even when their base h values agree. Freeze g,gamma,beta,epsilon,group axes/mode and any required state between perturbations; use an independent cache for each forward rather than stale cached moments. With positive epsilon, constant and singleton groups are smooth real maps, not ReLU-like kink exclusions. Epsilon-zero constant groups are outside the function's domain.

## 23. Overflow, cancellation and epsilon placement

Exact mean is K. Centered squares are (1,1),giving v=1. Also mean(x^2)=[(K−1)^2+(K+1)^2]/2=K^2+1, so subtracting mean(x)^2=K^2 gives one in exact arithmetic. Floating arithmetic may round both large terms to the same number and lose that difference; squaring large entries may overflow before subtraction. Centered-square evaluation avoids that particular huge-square subtraction but can still lose small deviations if the input/mean itself cannot represent them. It is not immune to every error.

At v=1,epsilon=3, sqrt(v+epsilon)=2,whereas sqrt(v)+epsilon=4. Their outputs differ by a factor two for the same c. Epsilon in the first rule has squared-input units; an additive term outside the square root would need input units and is a differently parameterized function. Positive epsilon lower-bounds the real denominator but does not prevent overflow in other operations, input precision loss or large inverse scales when epsilon is tiny. A numerical implementation must validate finite outputs/adjoints rather than silently claim universal safety.

## 24. Train/evaluate and evidence boundaries

Declare dense BN axis 0 on actual B rows per feature, divisor-B forward variance, corrected B/(B−1) running statistic only for B>=2, positive finite inside-root epsilon, feature gamma/beta shared over rows, and explicit old-state retention rho. Name whether buffers are proposals committed with accepted parameter/optimizer/sampler updates. Require frozen-statistics inference with no held-row update; define count-zero and singleton-state policies before comparison.

Updating buffers on held rows changes the trained predictor's state using held data. Evaluating training mode on held rows makes a prediction depend on their companions and differs from the stated fixed-row inference map. Validation selection and test custody must bind the chosen complete state/mode, not only weights. The ordinary fixed-predictor independent-row assumptions need rechecking if the algorithm uses batch-context functions.

Primary papers' benchmark and motivating claims are source-specific reports. Local hand examples establish only their finite calculations. A later correctness implementation needs independent derivative, ownership, mode and state tests. An empirical training comparison additionally needs declared data/streams/budgets/failure retention/selection and independent release; none exists here. Normalization can change means/scales, remove information, preserve correlations or magnify directions. It does not alone establish task signal, avoidance of nonlinear saturation or improved generalization.
