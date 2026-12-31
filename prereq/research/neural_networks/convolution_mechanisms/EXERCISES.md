# Twenty-four progressive convolution exercises

Use [the chapter](../13_convolutions_shared_weights_and_pooling.md) and attempt these before opening [the solutions](SOLUTIONS.md). Arrays and scalar seeds are fixed designed examples. All operations are unflipped cross-correlation, zero padding, floor window starts and unit stride/dilation unless stated. Do not infer a mean denominator from the word gradient. No executable convolution API is assumed.

## 1. Name the coordinates

An input has shape (2,3,5,7), kernel (4,3,3,2), bias (4,), groups one. Name each axis, derive the valid output shape, count parameters and count literal kernel-product terms across this forward call. Explain why the parameter count does not multiply by two samples.

## 2. Reversal is observable

For x=(2,-1,3,0),k=(1,2),b=-1, calculate valid correlation and reversed-kernel valid convolution at aligned origins. State the full-convolution indices corresponding to the latter. Would k=(2,2) detect reversal?

## 3. Padding and a leftover tail

For L=8,M=3,d=1,s=3,pL=1,pR=2, derive output length and list all original-coordinate windows. Identify real input coordinates never read. Is every stored coordinate guaranteed to participate merely because padding was added?

## 4. Dilation is not stride

Use x=(1,0,2,0,3,0,4), k=(2,-1,1),d=2,s=2,no padding. Derive effective extent/output length and calculate outputs. Which input coordinates are read? Contrast the parameter count with an unconstrained size-five kernel.

## 5. Two-dimensional asymmetric shape

X has H=6,W=7, Kh=3,Kw=2, dh=2,dw=1, sh=2,sw=3, padding (pt,pb,pl,pr)=(1,2,0,1). Derive Ho,Wo and the six real-coordinate tap pairs of output (u,v)=(1,1). State whether any of those taps is padded.

## 6. First complete reverse

Use x=(2,1,-1),k=(3,2),b=-2 with valid unit settings and Delta=(2,-1). Calculate Y,Psi,dX,dK,db. Verify the affine input dot identity including bias. Explain one overlap accumulation.

## 7. A padded reverse

Use x=(2,3),k=(1,-2),pL=1,pR=0,Delta=(1,4),b=0. List windows, calculate Y and all reverse arrays, then explain why there is no input-gradient entry for the padded value. Check both input and kernel dot identities.

## 8. Two samples share one kernel

Sample one x=(1,2,3), sample two x=(-1,0,2), one common k=(2,1), common b=0. Output seeds are (1,2) and (3,-1). Calculate each sample's dX and the single accumulated dK,db. Explain why averaging the two samples' kernel derivatives changes the supplied objective.

## 9. Complete two-dimensional reverse

Use X=[[1,0],[2,3]],K=[[2,-1]], no padding, so the kernel has height one and width two. Output seed is Delta=[[1],[2]]. Calculate Y,dX,dK,db and a signed inner-product check. What shape should dK have?

## 10. Pointwise mixing

At one spatial position input channels are x=(2,-1,3). Two 1-by-1 output kernel rows are (1,2,0) and (-1,0,2), with b=(1,-2), Delta=(3,-1). Calculate Y,dX,dK,db. Does a pointwise layer combine neighboring pixels?

## 11. Group connectivity and counts

Set C=6,O=8,G=2,Kh=Kw=3. Count kernel and bias parameters and identify connected input channels for output o=5. Explain why G=4 is invalid. For depthwise C=6,O=12,G=6, count parameters and the number of kernels per input channel.

## 12. Shared versus copied parameter identity

Two separate calls use xA=(1,2), xB=(3,4), a shared one-tap scalar k=2 and bias zero. Seeds are gA=(1,-1),gB=(2,0). Calculate the shared scalar derivative. Then treat the two equal initial scalars as independent kA,kB and calculate both derivatives. Explain why a common numeric value is insufficient to decide the first case.

## 13. Transpose is not inverse

Write the matrix A for x of length three, k=(1,-1), valid unit settings, b=0. Calculate Ax and A^Tg for x=(2,5,7),g=(3,-2). Verify the dot identity, identify one null vector, and determine whether A^TAx=x.

## 14. Transposed extent ambiguity

For forward stride s=3,effective extent E=2, symmetric padding p=1 and output length Lo=3, derive every positive input length compatible with that output. For each, say what additional information a matching reverse needs. Does choosing an output-padding/remainder value recover lost values?

## 15. Explicit patch matrix and its scatter adjoint

For x=(1,2,3),k=(2,-1), define patch rows P=[[x0,x1],[x1,x2]], giving y=P k. With seed g=(3,4), derive the patch sensitivity, then scatter it into dX. Calculate dK. Explain why reshaping the patch sensitivity cannot replace scatter-add.

## 16. Receptive span and actual support

Compose size-two stride-two no-padding correlation followed by size-two dilation-two stride-one no-padding correlation, all taps nonzero. Derive (r,j,c) after each layer and enumerate input locations reaching second-layer output zero. Distinguish span from support and nominal geometry from actual derivative coefficients.

## 17. Full-lattice translation and finite cropping

Prove unit-stride full-lattice correlation commutes with an integer shift T_t. Then use finite x=(1,2,3),k=(1,1),right padding one to calculate F(Tx) and T(Fx) for a one-position right shift/crop. Explain exactly which premise changed.

## 18. Average-pool overlap

Pool x=(0,2,4,6) with size three,stride one,no padding,full divisor. Use Delta=(3,-6). Calculate Y and dX and verify a dot identity. Would assigning instead of adding gradients at x1 give the right answer?

## 19. Average boundary denominators

Use x=(3,6),size three,stride one,pL=pR=1,Delta=(2,-1). Calculate Y,dX for include-padding and exclude-padding divisors. State a refusal for a window with no real entries under the exclude policy. Explain why the divisor is metadata rather than differentiated sample content.

## 20. Max-pool ties and negative boundaries

For x=(-4,-4,-5),size two,stride one,left pad one,right pad zero, calculate outputs and stored winners under first-real-row-major tie policy. With Delta=(1,2,3), calculate dX. For the tied real pair's seed two, compute central finite difference with respect to the first coordinate and contrast the selected branch derivative. Why would zero padding change the first output?

## 21. Pooling loses information without providing invariance

Find two different length-two arrays with equal maximum. Then give a length-four array and its one-position right shift for which size-two/stride-two max pooling changes. Explain why discarded coordinates establish noninvertibility but do not prove arbitrary shift invariance.

## 22. Shape-changing residual shortcut

At each of two positions the input channel vector is (1,2) then (3,4). Define pointwise branch F with row weights (1,-1),bias zero, and shortcut P with weights (2,1),bias one. Each produces one output channel. Calculate Y=P(X)+F(X), then dX and both separate weight/bias derivatives for Delta=(2,-1). Explain why a fixed identity shortcut is impossible here.

## 23. Normalize only after naming spatial groups

For one sample/two channels/two positions, X channel zero=(1,3), channel one=(5,7). Define channelwise spatial BN over sample and position, and per-position LN over channels, both with epsilon=3,gamma=1,beta=0. Calculate both forward outputs and each group size. State which axes each shared channel gamma derivative sums for the BN choice. Is that the existing dense BN core's direct rank-four input API?

## 24. Reconstruct and challenge the operation

Write pseudocode for grouped 2D forward and all three reverses with asymmetric padding, stride and dilation. Declare required metadata and owned forward cache, winner cache for max pooling, and original input shape for an adjoint. Give at least six specific wrong implementations and a hand witness for each. Outline a derivative audit separating a smooth correlation, fixed unique-max branch and a max tie. Explain why success on these examples would still not prove a trained classifier or framework parity.
