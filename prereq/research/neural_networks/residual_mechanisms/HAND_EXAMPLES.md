# Twelve complete hand reconstructions

These are stipulated real-algebra examples, independently derived here by hand. No candidate, reference constructor, NumPy import, engine execution or new training observation produced them. Use the [chapter's definitions](../12_residual_connections_and_path_sums.md). Each g is the adjoint of an already specified scalar objective; no implicit mean is added.

## Example 1 — two signed identity routes

Take x=(1,2)ᵀ, F(x)=Ax with A=diag(2,−1), α=1/2, and L=3y₁+4y₂. F=(2,−2), so y=x+F/2=(2,1). The branch Jacobian is A and K=I+A/2=diag(2,1/2). With δx=(1,−2), JVP=(2,−1). Upstream g=(3,4) gives shortcut adjoint (3,4) and branch adjoint (3,−2), hence g_x=(6,2). Their dot checks agree: gᵀKδx=6−4=2 and g_xᵀδx=6−4=2. A trainable α would have g_α=gᵀF=6−8=−2. The complete second-coordinate derivative shrinks even though its shortcut derivative is one.

## Example 2 — a dimension-changing shortcut with bias

Let d=2,e=3, x=(1,2),

```text
P=[[1,0],[0,1],[1,-1]], c=(0,1,0),
F(x)=(x₁+x₂,2x₁,−x₂), α=1/2, g=(2,−1,3).
```

Px=(1,2,−1), F=(3,2,−2), so y=(5/2,4,−2). Here

```text
J_F=[[1,1],[2,0],[0,-1]],
K=P+J_F/2=[[3/2,1/2],[1,1],[1,-3/2]].
```

Pᵀg=(5,−4), J_Fᵀg=(0,−1); total g_x=(5,−9/2). For δx=(2,−1), JVP=(5/2,1,7/2), giving gᵀJVP=5−1+21/2=29/2. The reverse dot is 10+9/2=29/2. Trainable shortcut derivatives are g_P=[[2,4],[−1,−2],[3,6]], g_c=(2,−1,3), and g_α=6−2−6=−2. F here is fixed, so no fictional branch-parameter gradient is requested. P is rectangular, not an orthogonal projection. An identity shortcut of these widths would be undefined.

## Example 3 — cancellation and the zero-gain distinction

Let F_θ(x)=θx, x=3, α=1, θ=−1, L=y. Then y=0, K=1+αθ=0, input adjoint 0. The two input routes are +1 and −1. Parameter derivatives are g_θ=αx=3 and g_α=θx=−3 despite zero input derivative. A constant-in-x map can still depend on parameters. At α=0 with the same θ,x, y=3, K=1, g_θ=0, g_α=−3. Skipping branch evaluation at zero α would lose the value needed for this last derivative if α is trainable.

## Example 4 — every dense and projection parameter

Use one row X=(1,−2), ReLU, and row-layout banks

```text
W₁=[[1,0],[0,1]], b₁=(0,3),
W₂=[[2,1],[-1,3]], b₂=(1,-1),
S=[[1,2],[0,-1]], c=(0,1), α=1/2,
G=(2,-1), L=2Y₁−Y₂.
```

Z=(1,1), H=(1,1), and both ReLU slopes are one. F=(2,3). XS+c=(1,5), Y=(2,13/2). Reverse E₂=αG=(1,−1/2). Therefore dW₂=[[1,−1/2],[1,−1/2]], db₂=(1,−1/2), dH=E₂W₂ᵀ=(3/2,−5/2), and E₁=dH. Then dW₁=[[3/2,−5/2],[−3,5]], db₁=(3/2,−5/2), dX_branch=(3/2,−5/2). Shortcut reverse GSᵀ=(0,1), so dX=(3/2,−3/2). dS=[[2,−1],[−4,2]], dc=(2,−1), and dα=2·2−3=1. All gradients match their banks' shapes. There are 12 branch coordinates, six shortcut coordinates and one gain: 19 if all are trainable. Bias c receives G, not E₂. These preactivations are away from the kink; no zero-slope convention is needed.

## Example 5 — two-row bias reuse, one objective

Let X=[[1],[3]], W₁=2,b₁=1, ReLU, W₂=1,b₂=−1, fixed identity and α=1/2. Z=H=[[3],[7]], F=[[2],[6]], Y=[[2],[6]]. Specify L=Y₁−2Y₂, hence G=[[1],[−2]], with no averaging. E₂=[[1/2],[−1]], dW₂=3/2−7=−11/2, db₂=1/2−1=−1/2. E₁=E₂, dW₁=1/2−3=−5/2, db₁=−1/2. Branch dX=[[1],[−2]], total dX=[[2],[−4]], and dα=2−12=−10. Each bias sums two uses. If instead the objective were L/2, every listed adjoint would halve once; halving db again would differentiate another objective.

## Example 6 — noncommuting depth and four paths

Let A=[[0,1],[0,0]], B=[[0,0],[1,0]], K₁=I+A, K₂=I+B. For x=(1,1), the first block gives (2,1), the second (2,3). K₂K₁=[[1,1],[1,2]]. Expand at this fixed linear configuration: Ix=(1,1), Ax=(1,0), Bx=(0,1), BAx=(0,1), sum (2,3). BA=[[0,0],[0,1]] whereas AB=[[1,0],[0,0]]. Reversing layer order gives K₁K₂=[[2,1],[1,1]] and output (3,2). With g=(0,1), the original reverse first uses K₂ᵀg=(1,1), then K₁ᵀ to obtain (1,2). The reversed network gives (1,1). These are different graphs, not alternative evaluation orders for one graph.

## Example 7 — one parameter used twice

Let x₀=2 and x₁=(1+θ)x₀, x₂=(1+θ)x₁, with θ=1/2 and L=x₂. Forward x₁=3, x₂=9/2. Input derivative is (3/2)²=9/4. The last use contributes ∂L/∂θ_last=x₁=3. The earlier use contributes (∂L/∂x₁)(∂x₁/∂θ_first)=(3/2)·2=3. The tied parameter receives their sum six, agreeing with differentiation of 2(1+θ)². Treating the layers as independent parameters gives two separate threes; retaining only one use for a shared θ is wrong.

## Example 8 — eigenvalues one, singular stretches unequal

Take K=[[1,2],[0,1]]=I+J with J=[[0,2],[0,0]]. Its characteristic polynomial is (λ−1)², so both eigenvalues are one. However KᵀK=[[1,2],[2,5]], with characteristic equation λ²−6λ+1=0 and eigenvalues 3±2√2. Singular values are √2+1 and √2−1, so κ₂=3+2√2. KᵀK differs from KKᵀ=[[5,2],[2,1]], making K nonnormal. Here ‖J‖₂=2; the general residual bound gives σ_max≤3 and σ_min≥0. Actual σ_min=√2−1>0: a zero lower bound did not prove singularity. Eigenvalue magnitudes alone missed the anisotropic stretch.

## Example 9 — condition one can grow; depth can shrink

Let J=[[0,−1],[1,0]], α=1/2. K=[[1,−1/2],[1/2,1]], and KᵀK=(5/4)I. Both singular values are √5/2>1 and κ₂=1. For ten identical linear blocks, K/ (√5/2) is orthogonal, so the product multiplies every norm by (√5/2)^10=(5/4)^5=3125/1024. Excellent relative conditioning does not imply absolute norm preservation.

Separately take a scalar J=1, α=1/10 for 20 blocks: complete derivative is (11/10)^20, not one; each factor is only 1.1. With J=−1 and α=1/2, 20 blocks give (1/2)^20=1/1048576. With J=−1 and α=1 one block is singular. These are local/linear algebra witnesses, not recorded optimizer or training outcomes.

## Example 10 — pre/post LN at specified constant points

Let width two, F(x)=Ax, A=diag(1,2), x=(0,0), α=1. N uses unit gain, zero bias and ε=1. At both x=0 and z=x+Ax=0 its Jacobian is Q=I−11ᵀ/2=[[1/2,−1/2],[−1/2,1/2]]. Normalized value is zero; this constant-group point still has a nonzero derivative. Then

```text
K_post=Q(I+A)=[[1,-3/2],[-1,3/2]],
K_pre=I+AQ=[[3/2,-1/2],[-1,2]].
```

For direction (1,0), the JVPs are (1,−1) and (3/2,−1). For g=(1,0), the VJPs are (1,−3/2) and (3/2,−1/2). K_pre(1,1)=(1,1) but K_post(1,1)=(−1/2,1/2), so post's lost direction need not be input 1. K_post rank is one; its null direction is (3,2). K_pre determinant is 3−1/2=5/2 and is full rank in this example. This example does not prove pre normalization is always full rank. Evaluation points were deliberately chosen so both N derivatives are Q; at general x they must be calculated separately.

## Example 11 — post-LN parameter reverse, not a detached path

Let x=(1,3), branch F_θ(x)=θx+b, θ=1, b=(0,0), α=1/2. Then z=(3/2,9/2), mean 3, centered (−3/2,3/2), variance 9/4. Choose ε=7/4, s=2, normalized h=(−3/4,3/4), γ=(2,−1), β=(1,0), giving y=(−1/2,−3/4). Specify L=y₁+2y₂, g=(1,2). Affine reverse u=g⊙γ=(2,−2), mean u=0, mean(u⊙h)=−3/2. Thus q=∂L/∂z=(1/2)[u−h(−3/2)]=(7/16,−7/16).

Input derivative is q+αθq=(21/32,−21/32). Branch bias derivative αq=(7/32,−7/32); shared scalar θ derivative αqᵀx=(1/2)(7/16−21/16)=−7/16. dα=qᵀF=−7/8. Normalization gain derivative g⊙h=(−3/4,3/2); normalization bias derivative g=(1,2). Detaching moments would give q_detached=u/s=(1,−1) and a wrong input derivative (3/2,−3/2). The normalizer's means and denominators remain derivative paths.

For a separate constant z=(4,4) with γ=(0,0), any input adjoint through N is zero, but dβ=g remains nonzero; dγ=g⊙h=0 at this point. This distinguishes output/input dependence from parameter dependence without pretending it is the nonconstant calculation above.

## Example 12 — fixed branch mask and direct route

Let x=(1,2), F(x)=Ax with A=[[1,2],[−1,1]], α=1/2 and fixed multiplier m=(2,0). F=(5,1), m⊙F=(10,0), y=(6,2). D_mA=[[2,4],[0,0]], so K=I+D_mA/2=[[2,2],[0,1]]. With g=(3,4), branch output seed α(m⊙g)=(3,0), branch input adjoint Aᵀ(3,0)=(3,6), direct=(3,4), total=(6,10). A trainable α receives gᵀ(m⊙F)=30. For δx=(1,−1), JVP=(0,−1), and both forward/reverse dots equal −4. Multiplying the shortcut seed by m instead of leaving it alone would give a wrong total (9,6). The zero branch multiplier on coordinate two did not remove its identity shortcut. Evaluation m=(1,1) defines another fixed map. No masks or generator states have been sampled here.
