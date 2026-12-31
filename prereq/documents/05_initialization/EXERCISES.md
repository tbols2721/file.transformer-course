# Initialization and propagation: 24 exercises

These mathematical exercises accompany the initialization-only study. Their calculations are not substituted for recorded principal observations. Use the [tutorial](TUTORIAL.md), accepted frozen protocol (not included in public edition) and prerequisite links there. Show intermediate calculations and state each assumption. The [worked solutions](SOLUTIONS.md) are a separate reading step. Finite model calculations below are mathematical examples, not measured principal outcomes.

## 1. Four summaries of one record

For x=(0,0,2,2), calculate empirical mean, second moment, centered population variance, standard deviation and RMS. Calculate the sample variance with divisor three. Subtract one from every entry and recalculate. Which quantities remain unchanged, and why must a diagnostic state its denominator?

## 2. Name the probability space

A sign S is equally likely to be −1 or +1. Let H=S+1. Calculate E[H], E[H²] and Var(H). After realizing S=−1, what is H's realized value? Does that observation replace the model expectation? Explain the difference between averaging over data through a fixed network and averaging over newly initialized parameters.

## 3. Covariance cannot be deleted by notation

For H=(S,S) and w=(1,1), calculate the covariance matrix and Var(wᵀH). Repeat for H=(S,−S). Both coordinates have variance one in both examples. Why do equal marginal variances not determine the variance of their sum?

## 4. A pooled histogram mixes two effects

Two units have data values (−1,1) and (1,3). Find each unit's mean and empirical variance. Calculate the pooled mean, second moment and variance. Verify the within-unit/between-unit decomposition and explain what a single pooled histogram conceals.

## 5. Uniform bound and variance

Derive Var(W)=a²/3 for Uniform(−a,a). At equal width 16, compare bounds a=1/4 and a=√3/4: find each weight variance, standard deviation and linear coordinate moment factor 16 Var(W). If someone treats a as its standard deviation, what factor error enters the variance?

## 6. Enumerate a finite ensemble

Let H₁,H₂ be independent signs ±1 and W₁,W₂ independent signs ±1/2, independent of H. List the support/counts of Z=W₁H₁+W₂H₂ over the 16 equiprobable outcomes and find its mean/variance. Shift both inputs by +1, repeat the support/count calculation, and explain the changed variance despite unchanged centered input variances.

## 7. Shared weights violate the product model

Set the deterministic input to (1,1). First choose W₁,W₂ independently from ±1/2; then set both equal to one sign variable V∈{−1/2,1/2}. Calculate output variance in each model. Which step of the independent-weight expansion fails in the second model? Would observing zero empirical correlation prove that the factorization is valid?

## 8. Derive both rectangular coordinate factors

A 2→3 linear map has independent centered weights of variance 1/4. Its input vector is independent of the weights, and each input coordinate has mean zero and second moment one; an independent centered output adjoint has variance one per coordinate. Calculate forward/reverse coordinate variances. Derive the compromise variance for this width pair and compare its two factors with one.

## 9. Per-coordinate and total gains

For 16→32 at variance 1/24, use mutually independent centered weights, input coordinates of mean zero and second moment one independent of the weights, and an independent centered output probe of coordinate second moment one. Compute expected input/output squared norms and do the reverse calculation. Explain how forward coordinate variance can shrink while total forward squared norm grows. Repeat the coordinate factors for 32→8 under compromise variance.

## 10. Four equal-width linear maps

Under the independent linear probe assumptions, let each map have factor a=1/3, with input and terminal-probe coordinate variances one. Calculate every H_l and G_l second moment for l=0,…,4. Does the formula assert the same exact numbers for every finite sampled network/batch?

## 11. A weight derivative can look uniform across layers

For L independent equal-width linear maps, derive the single-example second moment of g_l,ij=H_l,i G_(l+1),j. Explain why H_l and G_(l+1) are independent in this particular model. Evaluate the result for L=4 and a=1/3. Why is the batched shared-gradient variance not automatically B times that result for antithetic or otherwise dependent examples?

## 12. Output value does not determine derivative

Calculate σ(log 3), σ′(log 3), tanh(log 3), tanh′(log 3), softsign(3) and softsign′(3). Which two output values coincide while their derivatives differ? Compare derivatives at zero and identify which activations satisfy the unit-slope centered local approximation.

## 13. Centering is not gain correction

For c(z)=σ(z)−1/2, derive c(0), c′(0), its oddness and range. Compare with 4 c(z). Through two scalar identity-weight, zero-bias hidden maps at input zero, calculate the raw-sigmoid versus centered-sigmoid hidden outputs and preactivations. Explain exactly what an offset-only intervention changes and what it keeps.

## 14. Softsign at zero

Prove softsign is differentiable at zero. Derive its centered-difference derivative for h>0, exact derivative error, and one-sided second derivatives. Why is a universal O(h²) error gate inappropriate at that point? Give a suitable separate check that does not loosen every other derivative tolerance.

## 15. Rebuild every gradient in a nonsquare network

Use B=2, identity hidden activation,

```text
X=[[1,2],[-1,1]], W1=[[1,0,1],[0,2,-1]], b1=[0,1,0],
W2=[[2],[-1],[1]], b2=[0], Q=[[1],[-1]].
```

Calculate H, O and Ψ=sum(O*Q); dW₁, db₁, dW₂, db₂, dH and dX. Give every shape. Explain which equations change for a nonlinear hidden layer.

## 16. Objective and accumulation mistakes

For exercise 15, calculate the gradients of the **mean** probe Ψ/2. Then calculate what a last-example-only implementation would return for dW₁. Contrast this with the correct shared sum. Is a zero db₂ proof that the bias derivative code was skipped?

## 17. Orient the Jacobian and check a null direction

For exercise 15, calculate the total conventional column Jacobian J from the two input coordinates to one output. Compute Jv and Jᵀq for v=(1,0), q=2 and verify the scalar dot-product identity. Find a nonzero null vector. Why does a zero response in that direction not establish J=0?

## 18. Three spectral summaries and a worst case

For J=diag(2,1/2), calculate arithmetic mean singular value, absolute determinant, squared Frobenius norm, RMS singular value, largest/smallest directional gains and the average output-coordinate second moment for a centered isotropic sign input. Distinguish the associated questions rather than equating the values.

## 19. Spectra cannot be multiplied entrywise without directions

Let J₁=diag(2,1/2). Compare J₂=diag(1/2,2) with J₂=J₁. Calculate each product, its spectrum, arithmetic mean and condition ratio. Both local spectrum lists agree. What does that say about multiplying local arithmetic means or predicting the composed map from those lists alone?

## 20. Rectangular nullspace and numerical rank

Suppose an 8×16 J has eight positive returned singular values. State the strongest shape-based input-nullity conclusion and explain why J is not injective on all 16 inputs. Do the corresponding shape analysis for 32→8 and 16→32 maps. Explain what a thresholded numerical rank does and does not add to these exact shape constraints.

## 21. Antithetic cancellation is designed

Use scalar inputs (1,−1), probes (2,−2), zero biases and unit weights. For a one-hidden-layer tanh network with linear output, set t=tanh(1) and derive the hidden bias and input-weight gradients. Repeat with identity. Prove the paired dZ/bias cancellation for multiple odd hidden activations and explain why paired weight contributions add. Does shifted nonlinear data inherit this argument? For two raw-sigmoid hidden layers, write the top-hidden bias gradient in terms of p=σ(1), and determine its sign.

## 22. Interpret a diagnostic table without inventing a cause

A hypothetical table has zero centered activation variance but nonzero RMS, a very small derivative RMS, and an adjoint moment ratio with zero denominator. Give explanations consistent with these descriptions and state what additional evidence would distinguish them. How should the undefined ratio and exact zeros appear in JSON and a log plot? These are invented diagnostic conditions, not paper 05 observations.

## 23. Paired streams and evidence accounting

The proposed data pairs R with −R, and two initialization laws scale the same base matrix U. Explain which comparisons are intentionally paired and which observations are not iid. Does using distinct PCG64 keys prove mathematical independence? List what must be retained to distinguish a first outcome from a favorable rerun and to test a failure during later verification.

## 24. Design the next claim without overreaching

State the exact scope of the proposed 320 initialization cells plus ten centering interventions. Name three original-paper claims it cannot establish. Contrast a plain Jacobian product with a residual map's derivative and mean-removal normalization's derivative. Give a small counterexample to guaranteed signal preservation by a residual path. Propose what a later training study would additionally need, while keeping that study separate from the current held proposal.
