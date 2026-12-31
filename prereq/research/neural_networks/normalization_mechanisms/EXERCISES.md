# Twenty-four normalization transfer exercises

> **NN11 normalization and state.** Read the declared groups, complete reverse rule and state conventions, then use the four designed desktop panels. The linked standalone Python core has bounded implementation evidence; the panels evaluate hand-sized JavaScript examples and perform no Python fitting, training or study.

[NN11 chapter](../11_normalization_and_state.md) · [Code guide](README.md) · [Ten worked examples](HAND_EXAMPLES.md) · [24 exercises](EXERCISES.md) · [Full solutions](SOLUTIONS.md) · [Book contents](#contents)

[NN09 forward/reverse](../09_trainable_deep_dense_networks.md) · [NN10 regularization](../10_regularization_dropout_and_stopping.md) · Actual generic Python core (not included in public edition)

<details><summary>Historical source and evidence</summary>

<a data-original-source href="../staging/nn11_normalization_planning/EXERCISES.md.txt">Exact historical source</a> · <a data-original-source href="../staging/nn11_normalization_ui/UI_HANDOFF.json">Historical staged UI handoff (preserved snapshot)</a>

</details>

All arrays are designed finite real hand values, not recorded study observations. Read [the chapter](../11_normalization_and_state.md), then reconstruct answers before [the complete solutions](SOLUTIONS.md). Use divisor-group-size variance and epsilon inside the square root unless an exercise explicitly states another analytic convention. Reverse adjoints belong to a scalar objective and include any objective scaling already. Use the chapter panels to compare the declared mechanisms; these exercises do not call for a training experiment.

## 1. Forward statistics and units

For x=(2,6), epsilon=12, calculate mu,c,v,s,h. Verify mean(h) and divisor-two variance. If x carries volts, give epsilon's units. Explain which statistics are empirical rather than unknown population quantities.

## 2. Learned affine moments

Use exercise 1's h with gamma=(−2,4), beta=(1,−1). Calculate y, its mean and centered variance. Explain why zero mean before affine output does not imply zero mean afterward.

## 3. Axis reconstruction

For X=[[0,2],[4,6]], derive training BN and LN normalized outputs at epsilon=3, naming each mean/variance and retained moment shape. Calculate the global-group output too. Identify which entries affect X_11's normalized output in each case, using zero-based sample/feature indices.

## 4. Transformer coordinate/reuse map

For X shape (2,3,4), last-axis LN, gamma/beta shape (4,), list group count, group size, moment shapes and reduction axes for dgamma/dbeta. What changes if token (0,1) has zero upstream loss adjoint? Does a loss mask remove a coordinate from any LN group?

## 5. Derive the complete Jacobian

For one size-n group, n>=1, positive epsilon, derive delta mu,delta c,delta v,delta s,delta h and J. Explain why c^T P=c^T. Include the case c=0 without dividing by ||c||.

## 6. Derive reverse and a wrong-rule witness

From J derive dx given affine-output adjoint g. For x=(1,3), epsilon=3, gamma=(2,−1), g=(3,4), compute u and dx. Compare derivatives from detached statistics and from a detached denominator only. Why does a training mean objective not demand an extra arbitrary mean of dx?

## 7. Shared affine reverse

For LN X=[[1,3],[5,7]], epsilon=3 and g=[[2,1],[4,3]], derive dgamma/dbeta. They share feature parameters across rows. If gamma=(1,1), derive both dX rows. State what changes if g has already been divided by two by a mean loss.

## 8. Gain zero does not freeze gain learning

For x=(1,3), epsilon=3, gamma=(0,2), beta=(0,0), g=(3,4), calculate y,u,dx,dgamma,dbeta. Explain the distinction between an input-path multiplier and a parameter derivative.

## 9. Shift and scale with a nonzero stabilizer

Using x=(1,3), epsilon=3, compare h(x),h(x+10*1),h(2x),h(−x). What epsilon must accompany 2x to recover h(x)? State the analytic epsilon-zero positive-scale rule with its nonconstant-domain restriction.

## 10. Constant group gradient

Take x=(5,5,5), epsilon=4, gamma=(1,1,1), g=(1,0,−2). Calculate h,J,dx,dgamma and per-coordinate dbeta for a single LN row. Explain why zero normalized value does not imply zero input derivative.

## 11. Singleton, empty and zero-epsilon domains

For LN x=(−8), gamma=(3), beta=(2), g=(7), epsilon=1, derive y and all derivatives. Compare functional training BN with one row, and fixed-statistics inference with mu_run=0,var_run=3,epsilon=1. Explain empty groups and epsilon-zero constant groups. Distinguish functional B=1 from the proposed stateful B=1 rejection.

## 12. Rank and directional response

For x=(1,2,3), epsilon=1/3, calculate J applied to 1,c and w=(1,−2,1). Infer rank/spectrum. Then calculate the nonconstant epsilon-zero case's rank and w eigenvalue. When can a normalized-core derivative stretch a direction?

## 13. Affine Jacobian orientation

For exercise 6, explicitly write K=diag(gamma)J. Compute K delta x for delta x=(1,0) and K^T g for g=(3,4). Compare to incorrectly multiplying K g. Explain row VJP versus column reverse notation.

## 14. Batch-context dependence

For fixed first sample x=2 in BN batches (2,4) and (2,8), epsilon=3, compute its normalized value and self/cross input derivatives. Compare a fixed inference function with mu_run=3,var_run=1,epsilon=3. Why are equal outputs at one point insufficient to identify the reverse rule?

## 15. Biased forward variance and unbiased estimator

Assume iid real X_1,...,X_B from one fixed law, B>=2, finite mean mu and variance sigma^2. Derive E[(1/B)sum(X_i−mean X)^2]=(B−1)sigma^2/B. Identify the independence step and the correction. Explain why substituting the corrected variance into training forward changes the function.

## 16. Corrected running-state recurrence

Under the chapter's local convention, rho=1/2 and initial state (mu,var,count)=(0,1,0). Update from batches (0,4), then (2,6), using corrected variances. Calculate the final state and inference h at x=3 with epsilon=1. Compare uncorrected tracking and rho=0. These are proposed buffers, not observed running statistics.

## 17. State proposals, rejection and exact continuation

After exercise 16's first accepted update, a second batch's forward/reverse completes but its parameter proposal is rejected for a nonfinite gradient. List committed versus proposed normalization state and what observations should remain. Then give a checkpoint sufficient to continue exactly under the declared convention. Explain why count alone, or affine weights alone, is insufficient.

## 18. Normalization is not whitening

Use X=[[1,3],[5,7]], training BN epsilon=3. Compute feature covariance matrix, rank and correlation. What would an identity covariance require? Why is a per-feature variance report insufficient to establish it?

## 19. Within-feature versus pooled variation

Use the same X with LN epsilon=3. Compute pooled mean/variance, mean within-feature variance across rows and variance of feature means. Verify their finite equal-row decomposition. Why does this example not support retained example-level discrimination?

## 20. Residual order and a closed linear witness

Write the postnorm and conceptual prenorm Jacobians for F and N. At a constant two-coordinate input x=0 with epsilon=1, unit gains/zero biases, set F(x)=A x with A=diag(1,2). Calculate both Jacobians and show their difference. Do not infer a general training comparison or change the actual Transformer source.

## 21. Read the real last-axis reverse

In the actual Transformer model, translate `mean(axis=-1,keepdims=True)` and the two mean terms in layer_norm_backward into group equations. For dout shape (B,T,D), name every reduction axis used for gain/bias gradients. Explain why modifying gain between the matching forward/reverse violates its current cache contract.

## 22. Finite differences and wrong-function comparisons

For a future test at x=(1,3),epsilon=3, define a scalar probe objective from fixed g,gamma,beta. Describe a centered difference for each x coordinate against the training reverse. Explain why replacing only the perturbed forwards by fixed-statistics inference is invalid, even if the base outputs coincide. Specify which state/cache must remain fixed and whether constant/singleton points are nonsmooth when epsilon>0.

## 23. Overflow, cancellation and epsilon placement

Compare `mean((x−mean x)^2)` with `mean(x^2)−mean(x)^2` for x=(K−1,K+1) in exact arithmetic, then explain their floating cancellation risks for very large K. Compare division by sqrt(v+epsilon) with division by sqrt(v)+epsilon at v=1,epsilon=3, including units. Does epsilon prevent all overflow or derivative amplification?

## 24. Train/evaluate and evidence boundaries

A proposed dense model would add BN between affine layers and nonlinearities. State the grouping, forward estimator, running estimator, epsilon, affine layout and commit/mode conventions needed before comparison. Explain how updating buffers from validation/test or changing held-out batch companions changes the predictor. Separate source-paper benchmark claims, local hand facts, a future correctness implementation and a future empirical study. Explain why normalization does not prove useful signal, saturation avoidance or better generalization.
