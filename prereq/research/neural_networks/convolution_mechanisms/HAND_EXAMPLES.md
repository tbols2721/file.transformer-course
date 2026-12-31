# Twelve complete spatial hand calculations

All arrays below are designed exact finite examples, not program output or learned image features. Use [the chapter's notation](../13_convolutions_shared_weights_and_pooling.md). A vector suppresses singleton batch/channel/height axes for readability. Kernels are unflipped cross-correlation kernels unless reversal is explicitly requested. Each reverse uses the stated fixed seed and scalar probe `Psi=sum Delta*Y`; no hidden mean-loss denominator is introduced.

## Example 1. One-dimensional forward and every reverse array

Let x=(1,2,3,4), k=(2,-1), b=1, valid/unit stride/unit dilation. There are three windows:

```text
y0=2*1-2+1=1,
y1=2*2-3+1=2,
y2=2*3-4+1=3.
```

Choose Delta=(1,2,-1). Psi=1+4-3=2. For each window write contributions to x:

| Window | Contributions at its two input coordinates |
| --- | --- |
| u=0, seed 1 | x0:2, x1:-1 |
| u=1, seed 2 | x1:4, x2:-2 |
| u=2, seed -1 | x2:-2, x3:1 |

Add collisions: dX=(2,3,-4,1). Kernel reuse gives dK0=1*1+2*2-1*3=2 and dK1=1*2+2*3-1*4=4. The bias has three uses: db=1+2-1=2. A reverse that simply writes each use would end with the wrong x1 and x2 values.

For a simultaneous perturbation dx=(1,0,0,0), dk=(0,1), db=1, the differential coefficient is `2+4+2=8`. At window zero dx contributes 2, dk contributes x1=2 and db contributes 1, totaling 5. At window one the total is x2+1=4; at window two it is x3+1=5. Thus deltaY=(5,4,5) and deltaPsi=5+8-5=8. Omitting one bias use would break this coefficient check.

This differential is first order in a simultaneous x/k change. The finite difference has an additional second-order cross term `delta k * delta x` when both affect a product. Here the chosen nonzero dx and dk tap do not meet at the same use, so that particular cross term is zero.

## Example 2. Kernel reversal and origin alignment

Reuse x=(1,2,3,4), omit bias. Cross-correlation with k=(2,-1) gives (0,1,2). Reverse the kernel to (-1,2): outputs are `-1+4=3`, `-2+6=4`, `-3+8=5`. The values differ, although output shapes agree.

On the integer line define convolution `z[t]=2*x[t]-x[t-1]`. Its valid entries at t=1,2,3 are (3,4,5), matching reversed-kernel valid windows at u=0,1,2 after setting t=u+1. Comparing u and t without this shift would confuse a coordinate convention with a wrong numerical value. A symmetric kernel (1,1) cannot witness reversal because it equals its own reverse; asymmetric (2,-1) can.

## Example 3. Asymmetric padding and stride, including padded gradients

Let x=(1,2,3,4,5), k=(1,-1,2), b=0, stride two, dilation one, pL=1,pR=2. E=3, padded length eight, output length `floor((8-3)/2)+1=3`. Origins in real coordinates are -1,1,3:

```text
u0 reads (0,1,2) => 0-1+4=3,
u1 reads (2,3,4) => 2-3+8=7,
u2 reads (4,5,0) => 4-5+0=-1.
```

Choose Delta=(1,-2,3), giving Psi=3-14-3=-14. The first window contributes -1 to x0 and 2 to x1; its first tap reads a constant. The second contributes -2 to x1, 2 to x2 and -4 to x3. The third contributes 3 to x3 and -3 to x4; its last tap is constant. Therefore dX=(-1,0,2,-1,-3).

```text
dK0=1*0-2*2+3*4=8,
dK1=1*1-2*3+3*5=10,
dK2=1*2-2*4+3*0=-6,
db=1-2+3=2.
```

With bias zero, x dot dX is -1+0+6-4-15=-14, matching Delta dot Y. Padded coordinates affect which products exist, but no returned dX entry corresponds to them. A right-padding value of two means two extra zero positions, not two extra observed pixels.

## Example 4. Dilated taps and an interior collision

Let x=(1,2,3,4,5), k=(1,-1), d=2,s=1,no padding,b=0. E=3 and Lo=3. Tap pairs are (0,2),(1,3),(2,4), producing y=(-2,-2,-2). A size-two dilated kernel is not a size-three trainable kernel: its middle coefficient is an absent connection.

With Delta=(1,2,3), contributions are x0:+1,x2:-1; x1:+2,x3:-2; x2:+3,x4:-3. Thus dX=(1,2,2,-2,-3), dK=(1+4+9,3+8+15)=(14,26), db=6. Psi=-12 and x dot dX=1+4+6-8-15=-12. The middle input x2 participates in two different windows even though each window skips its own middle location.

## Example 5. Full two-dimensional forward and reverse

Set B=C=O=1, no padding, unit stride/dilation, b=0,

```text
X = [[1,2,3], [4,5,6], [7,8,9]],
K = [[1,0], [-1,2]].
```

The four outputs are `1-4+10=7`, `2-5+12=9`, `4-7+16=13`, `5-8+18=15`, so Y=[[7,9],[13,15]]. Choose Delta=[[1,2],[-1,1]], giving Psi=7+18-13+15=27.

The center X[1,1] is used in all four windows: coefficients in its reverse are 2, -2, 0 and 1, totaling one. Expanding all coordinates gives

```text
dX = [[1,2,0], [-2,1,4], [1,-3,2]],
dK = [[6,9], [15,18]],
db = 1+2-1+1 = 3.
```

For example dK[1,0]=1*4+2*5-1*7+1*8=15. The top-left dX is one, although X's contribution through another tap may be zero. The input dot check is `1+4-8+5+24+7-24+18=27`. The kernel dot check is `6+0-15+36=27`. These are two different checks: each holds the other argument fixed. Adding both dot checks would count the bilinear output twice.

## Example 6. Two channels, two outputs, one spatial tap

Let one sample have two spatial positions. The input planes are channel zero (1,2) and channel one (3,4). Set K's two output-channel rows to (2,-1) and (-1,3), with b=(1,0). A 1-by-1 kernel uses no neighboring spatial position but mixes channels:

```text
Y channel 0 = (2*1-3+1, 2*2-4+1) = (0,1),
Y channel 1 = (-1+9, -2+12) = (8,10).
```

Use output seeds (1,2) and (-1,1). Input channel zero adjoints are `(2*1+(-1)*(-1), 2*2+(-1)*1)=(3,3)`; channel one adjoints are `(-1*1+3*(-1), -1*2+3*1)=(-4,1)`. Kernel gradient rows are (5,11) and (1,1); bias gradient is (3,0).

Psi=0+2-8+10=4. For the affine map the correct identity is `Delta dot Y = X dot dX + b dot db`: the right side is (3+6-12+4)+3=4. Dropping bias from the check would falsely expect equality with one. Shared spatial biases reduce over positions; channels have separate identities.

## Example 7. Groups are connectivity blocks

Let B=1,H=W=1,C=O=4,G=2 and x=(1,2,3,4). Group zero sees (1,2); group one sees (3,4). Kernel rows for outputs zero through three are (1,2),(-1,1),(2,0),(0,-1). Bias is (0,1,0,2). Hence y=(5,2,6,-2).

For Delta=(1,-1,2,3), dX=(2,1,4,-3). dK rows are (1,2),(-1,-2),(6,8),(9,12), and db=Delta. Output zero's partial derivative with respect to input channel two is zero because there is no connection; a numerically equal channel-zero value would not create one.

The parameter count is `4*2+4=12`, compared with `4*4+4=20` at G=1. At G=4,O=4, one scalar tap per channel gives four independent channelwise maps. Set each tap to two and bias zero: y=2x and dX=2Delta; this has eight parameters including four biases. Equal weights do not make those channels one shared parameter unless explicitly tied.

## Example 8. Transpose, nullspace and ambiguous input extent

With k=(1,1),s=2,no padding, L=4, flatten the operation into

```text
A = [[1,1,0,0], [0,0,1,1]],
A^T(p,q) = (p,p,q,q).
```

For x=(1,2,3,4), Ax=(3,7), while A^T Ax=(3,3,7,7). The null vector v=(1,-1,0,0) satisfies Av=0. Therefore x and x+v have identical outputs: no function of those outputs alone can identify both inputs correctly.

Choose q=(2,-1). q dot Ax=6-7=-1 and (A^T q) dot x=(2,2,-1,-1) dot x=2+4-3-4=-1. This is exactly the adjoint identity despite failed inversion.

At L=5, A has a fifth all-zero column and produces the same length-two shape. Its adjoint ends with zero. The length formula `L=2*(2-1)+2+r=4+r`, r=0 or 1, explains both shapes. Selecting L=5 does not supply a value for the fifth pixel; that coordinate was never observed by this operation.

## Example 9. Receptive-field span versus sampled support

Begin r=1,j=1,c=0. First layer k=3,d=1,s=2,pL=0 has E=3, giving r=3,j=2,c=1. Second layer k=3,d=2,s=1,pL=0 has E=5. It adds four old spacings: r=3+4*2=11; c=1+2*2=5; j=2.

For output zero, second-layer taps read first-layer outputs 0,2,4. Those read original coordinate sets {0,1,2}, {4,5,6}, {8,9,10}. Their union has nine positions and holes at 3 and 7. The bounding span is [0,10], length eleven; it does not mean every coordinate is used. This explicit enumeration also prevents an incorrect claim that stacked dilation automatically fills all holes. With nonzero kernels these nine positions have paths; nonlinear gates could remove current derivative support further.

A single size-three dilation-two layer has taps {0,2,4}, span five but support three. A zero middle tap would reduce nonzero linear support to {0,4} without changing geometric settings. In two dimensions track one span per axis; the actual support is determined by the paired tap paths, channels and coefficients, not by area alone.

## Example 10. Finite boundaries and stride phase defeat blanket equivariance

Use x=(1,2,3,4), k=(1,1),s=1,pL=0,pR=1. The finite output is F(x)=(3,5,7,4). Right-shift/crop x to T(x)=(0,1,2,3), obtaining F(Tx)=(1,3,5,3). Right-shift/crop F(x) instead gives T(Fx)=(0,3,5,7). Coordinates one and two agree; boundary coordinates zero and three disagree. The full-lattice proof did not crop or replace shifted-away outputs with zero.

For stride two/no padding, use x=(1,0,0,0),k=(1,1). Ax=(1,0), while a one-pixel right shift gives A(Tx)=(1,0), not the one-output-position shift (0,1). A two-pixel right shift gives (0,1) for this example, illustrating alignment with the stride phase. It is not a proof of finite global equivariance for every boundary/input.

Invariance would require F(Tx)=F(x), which the first example also disproves. Downsampling does not turn the full-lattice equivariance statement into universal translation invariance.

## Example 11. Average denominators and negative max padding

Valid size-two/stride-one average pooling on x=(2,4,8) gives y=(3,6). With Delta=(2,-1), the first window adds one to each of x0,x1; the second adds -1/2 to x1,x2. So dX=(1,1/2,-1/2).

Now x=(2,4),size three,stride one,one pad on each side has windows (0,2,4) and (2,4,0). Including padded zeros in divisor three gives (2,2); excluding them with divisor two gives (3,3). Delta=(1,2) gives dX=(1,1) under full divisor and (3/2,3/2) under real-count divisor. Neither policy differentiates the padding constants.

Max pooling x=(-3,-2),size two,stride one,left pad one,right pad zero has windows (-infinity,-3) and (-3,-2), giving (-3,-2). Zero-padding would incorrectly give (0,-2). With Delta=(1,2), the declared negative-infinity rule returns dX=(1,2); an invented padded zero must not receive an input-coordinate gradient. A window with no real coordinates is refused, not returned as a successful -infinity output.

## Example 12. Unique max, tie branch and complete residual reverse

Valid size-two/stride-one max pooling x=(1,3,2) gives y=(3,3), both won by x1. Delta=(2,-1) yields dX=(0,1,0), by addition of the two wins. Tied x=(3,3,1) has y=(3,3). First-row-major tie policy chooses x0 in the first window and x1 in the second, giving dX=(2,-1,0). A latest-winner assignment would not implement the declared rule.

For the isolated tied first window with seed two, perturb only x0. Positive perturbations change the probe by 2h; negative perturbations change it by zero. The central quotient is one, whereas the chosen first-winner reverse coordinate is two. A finite-difference mismatch at a tie is not evidence that the declared branch was implemented incorrectly; a smooth derivative does not exist there.

Finally use a one-channel 1-by-1 correlation F(x)=2x+1 at two positions x=(1,3), and Y=x+F(x)=(4,10). With Delta=(2,-1), the shortcut contributes (2,-1), branch contributes (4,-2), total dX=(6,-3). Shared kernel gradient is 2*1-1*3=-1 and shared bias gradient is 1. If an explicit post-sum ReLU were added, both present outputs are positive so this seed is unchanged; at other values its branch rule must be applied before splitting. With F(x)=-x instead, Y=0 and the two input routes cancel exactly. A matching shortcut is a graph route, not a guarantee that its total gradient is nonzero.
