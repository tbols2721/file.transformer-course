# Complete solutions to the twenty-four convolution exercises

These are hand derivations for [the fixed exercise statements](EXERCISES.md). They establish the intended mathematical values, not an executable engine's acceptance. Use zero-based indices and collect every reuse contribution.

## 1. Name the coordinates

B=2,C=3,H=5,W=7; O=4,Kh=3,Kw=2. Valid origins number Ho=5-3+1=3 and Wo=7-2+1=6, so Y:(2,4,3,6). Parameters are 4*3*3*2+4=76. Kernel-product terms are 2*4*3*6*3*3*2=2592 in the literal loop. Each kernel entry is used at 2*3*6=36 sample/spatial locations, rather than instantiated as 36 distinct trainable entries. Parameter identity defines the count.

## 2. Reversal is observable

Correlation: `(2+2*(-1)-1, -1+2*3-1, 3+2*0-1)=(-1,4,2)`. Reverse k to (2,1): `(4-1-1,-2+3-1,6+0-1)=(2,0,5)`. The latter corresponds to full-convolution indices 1,2,3 because M-1=1. A symmetric (2,2) gives the same sequence after reversal; it cannot distinguish the implementations. Equality on that witness is therefore weak evidence.

## 3. Padding and a leftover tail

Padded length is 11,E=3,Lo=floor(8/3)+1=3. Origins are -1,2,5. Windows use indices (-1,0,1),(2,3,4),(5,6,7); only -1 is padding. Every real coordinate 0 through 7 is read in this particular example, so the never-read set is empty. The padded tail positions 8,9 are unused. Participation is not generally guaranteed: changing M to two with the same stride leaves real coordinates 1,4,7 outside the tap windows. Derive coverage from the index map, not from the existence of padding.

## 4. Dilation is not stride

E=2*(3-1)+1=5,Lo=floor((7-5)/2)+1=2. Origin zero reads (x0,x2,x4)=(1,2,3), giving 2-2+3=3. Origin two reads (x2,x4,x6)=(2,3,4), giving 4-3+4=5. Real support is {0,2,4,6}; odd indices are absent. There are three kernel entries. An unconstrained length-five kernel has five; a length-five representation with its odd taps fixed zero can emulate the dilated function, but those fixed zeros are not new trainable coordinates.

## 5. Two-dimensional asymmetric shape

Eh=2*(3-1)+1=5,Ew=2. Ho=floor((6+1+2-5)/2)+1=3; Wo=floor((7+0+1-2)/3)+1=3. Output (1,1) has origin (1,3), then reads rows {1,3,5} and columns {3,4}. The six pairs are (1,3),(1,4),(3,3),(3,4),(5,3),(5,4), all real. A 3-by-3 output grid does not imply square kernel or equal strides. In particular this problem has nine outputs, not six; six describes taps in one window.

## 6. First complete reverse

Y=(3*2+2*1-2,3*1+2*(-1)-2)=(6,-1). Psi=2*6+(-1)*(-1)=13. Window zero sends (6,4) to x0,x1. Window one sends (-3,-2) to x1,x2, so dX=(6,1,-2). Shared dK=(2*2-1*1,2*1-1*(-1))=(3,3), db=2-1=1. X dot dX=12+1+2=15; b*db=-2, giving 13. Kernel dot dK is 9+6=15 before the bias term. x1's two independent routes 4 and -3 must add to one.

## 7. A padded reverse

Windows are (0,2) and (2,3), giving Y=(-4,-4),Psi=-4-16=-20. The first sends -2 to x0; its other input is constant. The second sends 4 to x0 and -8 to x1. Thus dX=(2,-8), dK=(1*0+4*2,1*2+4*3)=(8,14),db=5. X dot dX=4-24=-20, K dot dK=8-28=-20. Zero extension does not add trainable source coordinates, so the returned dX remains length two even though one conceptual window coordinate is -1.

## 8. Two samples share one kernel

Sample one sends (2,1) then (4,2), yielding dX1=(2,5,2). Sample two sends (6,3) then (-2,-1), yielding dX2=(6,1,-1). Kernel contributions from sample one are (1+4,2+6)=(5,8); sample two are (-3+0,0-2)=(-3,-2). Shared dK=(2,6),db=1+2+3-1=5. Averaging would give (1,3) and db=5/2, derivatives of half the prescribed summed probe. The forward loss seed must supply any required factor; the layer must not add one silently.

## 9. Complete two-dimensional reverse

Kernel height one means each output reads one row. Y=[[2*1-0],[2*2-3]]=[[2],[1]]. First row gets (2,-1); second row gets (4,-2): dX=[[2,-1],[4,-2]]. dK=[[1*1+2*2,1*0+2*3]]=[[5,6]], shape (1,2) before restoring singleton channel axes. db=3. Delta dot Y=2+2=4; X dot dX=2+0+8-6=4; K dot dK=10-6=4. A flattened two-element dK may contain the values but violates the declared kernel shape.

## 10. Pointwise mixing

Y=(2-2+0+1,-2+0+6-2)=(1,2),Psi=3-2=1. dX=3*(1,2,0)-1*(-1,0,2)=(4,6,-2). dK rows are 3*x=(6,-3,9) and -x=(-2,1,-3); db=(3,-1). It mixes input channels at one position. Kh=Kw=1 means it does not read neighboring pixels, even though several channels participate. Input dot dX=8-6-6=-4 plus b dot db=3+2=5 gives one.

## 11. Group connectivity and counts

C/G=3,O/G=4. Kernel count is 8*3*3*3=216; with eight biases total224. Output five has group floor(5/4)=1 and sees channels 3,4,5. G=4 divides O but not C; channel-group widths would not be integral, so refuse it. Depthwise G=6,C/G=1,O/G=2 gives two output kernels per input channel; total12*1*3*3+12=120. Grouping lowers connectivity, not merely the numeric kernel values.

## 12. Shared versus copied parameter identity

Call A contributes 1*1-1*2=-1. Call B contributes 2*3+0*4=6. One shared scalar receives dK=5. Independent scalars receive dKA=-1,dKB=6 separately. Equality kA=kB=2 at this evaluation point does not tie their future changes or objective partials. An explicit bank/graph identity decides whether the gradients add into one coordinate. This is the same shared-route issue as the array tape's repeated parent occurrences.

## 13. Transpose is not inverse

`A=[[1,-1,0],[0,1,-1]]`. Ax=(-3,-2). A^T(3,-2)=(3,-5,2). Dot checks give -9+4=-5 and 6-25+14=-5. v=(1,1,1) is a nonzero null vector. A^T Ax=(-3,1,2), which differs from x=(2,5,7). Even a perfectly evaluated adjoint discards no less information than was already lost in the forward output. It satisfies an inner-product relation, not reconstruction.

## 14. Transposed extent ambiguity

The floor relation gives `L=3*(3-1)-2+2+r=6+r`,0<=r<3. Compatible lengths are6,7,8, all positive. A matching reverse needs the actual original length and the same padding,stride,dilation/kernel layout. The corresponding scatter spaces have different tail lengths. Selecting r restores that shape choice but does not reveal any input coordinate in a nullspace or omitted tail. An extra output dimension and a recovered value are different things.

## 15. Explicit patch matrix and its scatter adjoint

The derivative of y=P k with respect to P is g k^T: rows (6,-3) and (8,-4). The patch map duplicated x1 at P[0,1] and P[1,0], so its reverse sums those entries: dX=(6,-3+8,-4)=(6,5,-4). dK=P^Tg=(1*3+2*4,2*3+3*4)=(11,18). Four patch entries cannot be reshaped into three original entries. The adjoint is a scatter-sum over reused coordinates, just as reverse broadcasting sums reuse fibers.

## 16. Receptive span and actual support

First E=2: r=2,j=2,c=1/2. Second E=2*(2-1)+1=3: r=2+2*2=6,j=2,c=1/2+1*2=5/2. The second window reads first outputs0 and2; they read input {0,1} and {4,5}. Support is {0,1,4,5}, four coordinates, while the bounding span [0,5] has length six and holes2,3. Nonzero taps ensure these paths exist algebraically; cancellation between multiple paths or subsequent nonlinear gates can still alter derivative support in other examples. Geometry alone does not establish the gradient's values.

## 17. Full-lattice translation and finite cropping

For `(T_t x)[i]=x[i-t]`, correlation gives `C(T_t x)[u]=sum_a k[a]x[u+a-t]=Cx[u-t]`. This equals T_t(Cx) on the whole integer lattice. For finite x=(1,2,3), F(x)=(3,5,3); Tx=(0,1,2), F(Tx)=(1,3,2), while T(Fx)=(0,3,5). Only the middle entry agrees. Cropping shifted output and filling the absent boundary with zero differs from applying the original full-lattice function before cropping. The proof's unlimited spatial domain changed; sharing alone did not remove that boundary effect.

## 18. Average-pool overlap

Y=((0+2+4)/3,(2+4+6)/3)=(2,4). Seeds contribute (1,1,1) and (-2,-2,-2) to the two windows, so dX=(1,-1,-1,-2). Delta dot Y=6-24=-18; X dot dX=0-2-4-12=-18. Assigning the later -2 at x1 would lose the earlier +1 and incorrectly return -2 there. No trainable-kernel derivative exists for this fixed averaging operation.

## 19. Average boundary denominators

Both windows sum to nine. Full divisor three yields Y=(3,3); real-count divisor two yields (9/2,9/2). Seeds sum to one across each real input's two uses, so dX=(1/3,1/3) or (1/2,1/2). Excluding padding with zero real count would divide by zero; this local interface refuses the window. Divisor depends on discrete shape/index metadata, held fixed for input-value derivatives. It does not depend on whether a particular input happens to equal zero.

## 20. Max-pool ties and negative boundaries

Windows are (-infinity,x0),(x0,x1),(x1,x2). All outputs equal -4. Winners are indices0,0,1 under the declared first-real-row-major policy, so dX=(1+2,3,0)=(3,3,0). In the isolated real tie with seed two, positive h at x0 changes the probe by2h; negative h changes it by zero. Central difference is `(2h-0)/(2h)=1`; chosen first-branch partial is2. No smooth partial exists there. A padded zero is larger than -4, changing the first output to zero and severing its real-input path, which is why max padding cannot inherit the correlation's zero rule.

## 21. Pooling loses information without providing invariance

(1,3) and (-8,3) both have maximum3, yet differ in a discarded entry. For length four choose x=(0,3,0,0); size-two/stride-two pooling returns(3,0). Right-shift/crop gives Tx=(0,0,3,0), pooling(0,3), so output is changed. The same demonstration establishes neither arbitrary shift invariance nor equality to a fixed output shift in all situations. Information loss concerns many inputs mapping to one output; invariance concerns a specified transformation acting within those input fibers.

## 22. Shape-changing residual shortcut

F values are1-2=-1 and3-4=-1. P values are2*1+2+1=5 and2*3+4+1=11, giving Y=(4,10). Complete input weights per position are (2,1)+(1,-1)=(3,0); thus dX at two positions is (6,0) then(-3,0). Each route's own dK is the seed-weighted input sum `(2*1-1*3,2*2-1*4)=(-1,0)`; each route's db is1. Identical gradient values here do not make the two parameter banks tied. A fixed identity would return two channels while F returns one, so X+F(X) would not be a coordinate-matched sum. The learned shortcut maps the correct channel space first.

## 23. Normalize only after naming spatial groups

BN groups each channel's two positions. Means are2 and6, centered values(-1,1) in both, variance1, denominator sqrt(1+3)=2. BN output planes are(-1/2,1/2) and(-1/2,1/2). Per-position LN groups channel pairs(1,5) and(3,7). Means3,5; centered pairs(-2,2); variance4,denominator sqrt7. LN output planes are(-2/sqrt7,-2/sqrt7) and(2/sqrt7,2/sqrt7). Both group sizes happen to equal two, but their entry membership differs.

For the declared spatial BN gain gamma[c] reused across n,i,j, dgamma[c]=sum_{n,i,j}Delta[n,c,i,j]*normalized[n,c,i,j], and dbeta sums Delta over those same axes. It does not reduce c. The existing standalone dense BN contract is for (B,D), not a direct rank-four image normalizer. A deliberate gather/reshape plus full matching inverse coordinate map, or a new image-specific function, would be needed; a formula's reuse is not an existing API promise.

## 24. Reconstruct and challenge the operation

Forward validates positive integer dimensions/strides/dilations, legal groups/nonnegative pads, finite values and nonempty output. It copies matching X,K,b and metadata into an owned cache, initializes Y, then loops n,o,u,v. It sets each output to b[o] once. With group g=floor(o/Og), for c,a,t it computes i=sh*u-pt+dh*a,j=sw*v-pl+dw*t and adds K[o,c,a,t]*X[n,g*Cg+c,i,j] only for real i,j. Zero-extension contributes zero otherwise.

Reverse validates matching Delta, initializes dX,dK,db to zero. For each output, db[o]+=Delta once. For each real tap, dX at its original coordinate adds Delta*K and dK at the shared tap adds Delta*X. Never mutate the cache, update parameters or apply a loss mean here. A transposed/adjoint request retains original shape and full indexing metadata; max-pool reverse retains its actual winner indices and tie rule from the matching forward. Cache identity/version must reject a changed kernel/input computation rather than silently recompute a branch.

Specific wrong implementations and fixed witnesses include:

1. Reverse the forward kernel: asymmetric example2 distinguishes it.
2. Assign dX instead of adding: example1's middle coordinates or example12's repeated max winner distinguishes it.
3. Average dK over locations: exercise8 has prescribed dK=(2,6), not(1,3).
4. Add bias per tap: example1 db=2 becomes4 for two taps; a multi-channel example amplifies it further.
5. Ignore groups: example7 output zero must have zero partial to channel two.
6. Confuse dilation with stride: example4's pairs (0,2),(1,3),(2,4) differ from moving origins by two.
7. Use zero max padding: example11's first negative output changes from-3 to0.
8. Treat A^T as inverse: example8 recovers(3,3,7,7), not(1,2,3,4).
9. Recompute max winners after caller mutation: example12's cached first winner must remain tied to its original input state.

A smooth correlation audit compares manual coordinates with independent direct sums/matrix construction and finite differences of the fixed scalar probe, including input/kernel/bias and nontrivial grouped/padded/strided cases. The adjoint identity checks input routes but alone cannot detect a consistently wrong forward and reverse pair. For unique max branches, perturbations must keep all winner gaps positive; explicitly check that condition. At a tie, check the chosen branch and nonsmooth counterexample rather than demand equality to central differences. Structural/ownership/refusal checks are separate from derivatives. None of these finite checks establishes training success, generalization, framework-specific tie parity, accelerated backend behavior or a recreated vision benchmark.
