# Ten fully worked normalization examples

> **NN11 normalization and state.** Read the declared groups, complete reverse rule and state conventions, then use the four designed desktop panels. The linked standalone Python core has bounded implementation evidence; the panels evaluate hand-sized JavaScript examples and perform no Python fitting, training or study.

[NN11 chapter](../11_normalization_and_state.md) · [Code guide](README.md) · [Ten worked examples](HAND_EXAMPLES.md) · [24 exercises](EXERCISES.md) · [Full solutions](SOLUTIONS.md) · [Book contents](#contents)

[NN09 forward/reverse](../09_trainable_deep_dense_networks.md) · [NN10 regularization](../10_regularization_dropout_and_stopping.md) · Actual generic Python core (not included in public edition)

<details><summary>Historical source and evidence</summary>

<a data-original-source href="../staging/nn11_normalization_planning/HAND_EXAMPLES.md.txt">Exact historical source</a> · <a data-original-source href="../staging/nn11_normalization_ui/UI_HANDOFF.json">Historical staged UI handoff (preserved snapshot)</a>

</details>

These are designed real-arithmetic calculations, not executed numerical tests, training observations or source-paper benchmark results. Use [the chapter](../11_normalization_and_state.md) for definitions and the scope note (not included in public edition) for primary formulas. Epsilon zero appears only in explicitly nonconstant analytic comparisons.

## 1. Forward moments, affine output and squared units

Take x=(1,3), n=2, epsilon=3. Mean is `(1+3)/2=2`; centered entries are (−1,1); divisor-two variance is `(1+1)/2=1`. Thus s=sqrt(1+3)=2 and h=(−1/2,1/2). Mean(h)=0 and variance(h)=(1/4+1/4)/2=1/4, exactly v/(v+epsilon).

With gamma=(2,−1), beta=(1,3), y=(2(−1/2)+1,−1(1/2)+3)=(0,5/2). Its mean is 5/4. Both centered deviations have magnitude 5/4, so centered variance is 25/16. The affine output does not inherit zero mean or the internal variance.

Changing input units by factor two gives x'=(2,6). Its variance is four. Keeping epsilon=3 gives h'=(-2,2)/sqrt(7), different from h. Converting epsilon to 12 gives denominator four and recovers h exactly. Epsilon has squared-input units; h is dimensionless. No floating bitwise-invariance assertion follows.

## 2. Same table, three reduction maps

Let X=[[1,3],[5,7]] and use analytic epsilon=0. BN axis 0 has feature means (3,5). Centered rows are (−2,−2),(2,2); both variances are four and denominators two. H_BN=[[-1,-1],[1,1]].

LN axis 1 has row means (2,6). Centered rows are (−1,1),(−1,1), variances one and denominators one. H_LN=[[-1,1],[-1,1]]. Gamma/beta of shape (2,) are shared across rows in both cases, despite different normalization groups.

Flattening into one group gives mean four, deviations (−3,−1,1,3), squared sum 20, divisor-four variance five, and H_global=[[-3,-1],[1,3]]/sqrt(5). It is not BN or LN. Keeping a dimension for broadcasting preserves the specified groups; reshape/reduction order can change them.

## 3. Full reverse, including both statistic paths

Use example 1's x, epsilon and gamma, with upstream objective adjoint g=(3,4). Then u=g⊙gamma=(6,−4), mean(u)=1, h=(−1/2,1/2), and mean(u⊙h)=(-3−2)/2=−5/2. The compact formula gives

```text
dx_1 = [6−1−(−1/2)(−5/2)]/2 = 15/8,
dx_2 = [−4−1−(1/2)(−5/2)]/2 = −15/8.
```

To reconstruct the intermediate reverse, `ds=−sum(u*c)/s^2=−(−6−4)/4=5/2`, `dv=ds/(2s)=5/8`, and `dc=u/s+2*c*dv/n=(19/8,−11/8)`. Mean(dc)=1/2, so mean reversal yields dx=(15/8,−15/8). The shared mean's scalar adjoint is `−sum(dc)=−1`.

The normalized-core Jacobian is `(3/16)[[1,-1],[-1,1]]`. The affine-output Jacobian is `(3/16)[[2,-2],[1,-1]]`, generally nonsymmetric. Its transpose times g gives the same dx. Detaching both statistics gives u/s=(3,−2); differentiating the mean but holding s fixed gives (5/2,−5/2). These are exact wrong-rule contrasts, not tolerance experiments.

For this one row, dgamma=g⊙h=(−3/2,2), dbeta=g=(3,4). Gamma affects input reversal but is not multiplied into its own derivative.

## 4. Shared affine gradients over two independent groups

Take example 2's table with LN epsilon=3 and gamma=(2,−1). Each row has v=1,s=2,h=(−1/2,1/2). Let g=[[1,2],[3,4]]. Then

```text
dgamma_1 = 1(−1/2)+3(−1/2) = −2,
dgamma_2 = 2(1/2)+4(1/2) = 3,
dbeta = (1+3,2+4) = (4,6).
```

For row one, u=(2,−2), mean(u)=0 and mean(u*h)=−1, so dx=(3/4,−3/4). For row two, example 3 gives (15/8,−15/8). Input reversal is group-local while affine derivatives collect parameter reuse across groups. Dividing dgamma/dbeta by two again would be wrong if g already includes any mean-objective scaling.

Setting gamma_1=0 removes the feature-1 contribution to u, but dgamma_1 remains −2 for the same h and g. A zero present gain does not freeze that parameter's derivative.

## 5. Three independent Jacobian directions

Take x=(1,2,3), n=3, epsilon=1/3. Mean two gives c=(−1,0,1), v=2/3 and s=1. Since `J=P−cc^T/3`,

```text
J = [[1/3,-1/3,0],[-1/3,2/3,-1/3],[0,-1/3,1/3]].
```

For e=(1,1,1), Je=0. For c, Jc=(−1/3,0,1/3)=c/3. For w=(1,−2,1), Jw=(1,−2,1)=w. The vectors are mutually orthogonal and span R^3. The eigenvalues are 0,1/3,1; the core singular values are their absolute values and rank is two.

At epsilon=0 with this same nonconstant x, s=sqrt(2/3). The mean and centered radial directions both vanish; w's eigenvalue becomes sqrt(3/2). Rank is one, not three, and the nonzero direction stretches by more than one. Positive epsilon changes both rank and directional scales; neither version guarantees contraction of an entire network.

## 6. Constant values, nonzero input derivative

Take x=(7,7,7), epsilon=1/4. Mean seven, c=0,v=0,s=1/2 and h=0. With unit gains and g=(1,2,6), mean(g)=3. Thus `dx=2(g−3*1)=(-4,-2,6)`. The sum is zero, as shift invariance requires.

The zero forward value is one point's output; nearby centered perturbations matter. `J=2P` has rank two. In a single LN group with separate per-coordinate gamma/beta, dgamma=(0,0,0) and dbeta=(1,2,6). Beta output learns even when normalized values are zero. If instead these three entries are samples for one BN feature sharing a scalar beta, dbeta=1+2+6=9. The parameter-sharing layout changes the gradient aggregation.

## 7. A fixed row can depend on its companions

Training BN feature batches (1,3) and (1,7) with epsilon=3 have means two and four, variances one and nine, denominators two and sqrt(12)=2sqrt(3). The first sample normalizes respectively to −1/2 and `−3/(2sqrt(3))=−sqrt(3)/2`. Its value one did not change.

For the first batch, normalized-core J is `(3/16)[[1,-1],[-1,1]]`: changing sample two perturbs sample one's output through a cross derivative −3/16. LN of row (1,3) uses only that row's features; a different companion row does not affect this primitive's group.

Inference with fixed stored mean two, variance one and epsilon three gives h(x)=(x−2)/2. At x=1 its value is −1/2, but its derivative is 1/2, rather than training BN's self derivative 3/16. Identical values at one input do not establish equal functions or equal derivatives.

## 8. Corrected running variance and exact continuation state

Choose local old-state retention rho=1/2, mean_old=0,var_old=1,count=0. For batch (1,3), mu_batch=2, biased-forward v=1, corrected estimator `Bv/(B−1)=2`. Therefore proposed state is `(mu,var,count)=(1,3/2,1)`.

For next batch (5,9), mu_batch=7, forward v=4, corrected estimator eight. Retaining half of the prior state gives mu=1/2+7/2=4 and var=3/4+4=19/4, count two. With inference epsilon=1/2, x=5 yields `(5−4)/sqrt(19/4+1/2)=2/sqrt(21)`.

If one silently tracks uncorrected forward v, the first running variance stays one and the second is `(1+4)/2=5/2`, yielding `1/sqrt(3)` instead. Both are possible declared tracking functions; they are not the same state. Exact continuation saves prior mean/variance/count, rho, estimator convention, mode and affine parameters, as well as the surrounding optimizer/sampler state. A rejected proposal must not replace the accepted state. This hand trace specifies the declared state convention; it is not an NN09 training extension.

## 9. Singleton training group versus fixed inference

For LN width one, x=(7), gamma=(2), beta=(3), epsilon=1/4 and g=(5). Mean seven makes c=v=h=0; y=3. Because P=[0], dx=0. dgamma=g*h=0, while dbeta=5. This holds for any finite singleton input, not merely input seven. Epsilon zero is undefined because denominator is zero.

For dense functional BN with B=1,D=2, X=[[1,3]], gamma=(2,−1), beta=(1,3), epsilon=3 and g=[[3,4]], both feature groups are singletons. H=[[0,0]], Y=[[1,3]], dX=[[0,0]], dgamma=(0,0), dbeta=(3,4). The proposed corrected state update rejects B=1 atomically; the functional map itself is defined.

With fixed inference means (2,2), variances (1,1) and epsilon three, the same query instead has H=[[-1/2,1/2]], Y=[[0,5/2]] and dX=[[3,−2]]. Query-batch size one does not make fixed-statistics inference a singleton-normalization map.

## 10. Positive epsilon does not whiten or restore example variation

For X=[[1,3],[5,7]], BN epsilon=3 gives centered columns (−2,2), denominator sqrt(7), H_BN=[[-2,-2],[2,2]]/sqrt(7). Both feature means are zero and divisor-two variances are 4/7. Their covariance is also 4/7, so

```text
Cov_features = (4/7)[[1,1],[1,1]].
```

It has eigenvalues 8/7 and zero, rank one and correlation one. Standardizing marginal moments did not decorrelate the duplicate centered features. Replacing epsilon by zero gives covariance [[1,1],[1,1]], still not identity.

LN epsilon=3 gives identical rows (-1/2,1/2). The four pooled entries have mean zero and variance 1/4, yet feature one is always −1/2 and feature two always 1/2 across examples: both within-feature example variances are zero. Pooled variance here is entirely variance of feature means. It supplies no proof of retained sample discrimination or useful task signal. Affine transforms or nonlinearities may change summaries again; no empirical training consequence was observed.
