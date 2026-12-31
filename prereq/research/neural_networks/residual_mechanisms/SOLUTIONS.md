# Complete solutions to all twenty-four transfers

Read [the problems](EXERCISES.md) first. Every value here follows from stipulated algebra, not execution. We use the [chapter's definitions](../12_residual_connections_and_path_sums.md); g/G already denotes the derivative of the question's specified scalar objective.

## Solution 1 — the actual two-coordinate map

F=(3,−2), y=(7/2,−2). J_F=[[1,−1],[0,2]], K=[[3/2,−1/2],[0,2]]. Shortcut g=(1,3); branch αJ_Fᵀg=(1/2,5/2); total dx=(3/2,11/2), agreeing with Kᵀg. Addition requires equal output coordinates: replacing F by width three gives no R² identity sum. A broadcast between a row and a column may create a matrix, which is another function, not a fix to the declared vector map.

## Solution 2 — bank dimensions and counts

X:(4,3), W₁:(3,5), b₁:(5,), Z/H:(4,5), W₂:(5,2), b₂:(2,), F:(4,2), S:(3,2), c:(2,), Y/G:(4,2). E₂:(4,2), dH/E₁:(4,5), dW₂:(5,2), db₂:(2,), dW₁:(3,5), db₁:(5,), dS:(3,2), dc:(2,), dX:(4,3), dα scalar. Branch has 15+5+10+2=32 coordinates; shortcut adds 6+2=8, gain adds one: total 41. An identity would have no shortcut parameters but requires d=e. For a valid 3→3 version with h=5, the branch count becomes 15+5+15+3=38 and scalar gain makes 39; simply deleting S from the original 3→2 network is invalid. B controls repeated uses, not these counts.

## Solution 3 — all paths and banks

Z=2·2−1·1+1=4, H=4 with ReLU slope one, F=(4,−7), Y=(4,−9/2). G=(3,1), E₂=(3/2,1/2), dW₂=[[6,2]], db₂=(3/2,1/2). Hidden adjoint is (3/2)·1+(1/2)(−2)=1/2; E₁=1/2. Hence dW₁=[[1],[−1/2]], db₁=1/2, branch dx=(1,1/2), total dx=(4,3/2). dα=3·4−7=5. Row reverse must multiply E₂ by W₂ᵀ, shape (2,1); using W₂ directly with row E₂ either fails shapes or encodes a different map. No activation follows the residual sum in this question, so its negative output remains legal.

## Solution 4 — mean once

F=(3,5), y=(5/2,9/2), errors=(3/2,5/2). L=(9/4+25/4)/4=17/8. Differentiating gives G=errors/B=(3/4,5/4). Thus dw=αΣx_iG_i=(1/2)(3/4+10/4)=13/8, db=αΣG=1, and dx_i=(1+αw)G_i=2G_i, giving (3/2,5/2). dα=ΣG_iF_i=9/4+25/4=17/2. Dividing db's already normalized sum by two produces 1/2, a wrong second division. L has a half-square and one actual B denominator, not one denominator at every layer.

## Solution 5 — fixed and trainable gain

F=3·2+1=7; y=2. Upstream g=4. dx=4(1+αθ)=4, dθ=αgx=0, db=αg=0, dα=gF=28. If α is trainable the branch value must be available for its derivative even though it contributes zero to y and its own parameters have zero gradients at this point. A fixed α=0 requires no dα; an optimized implementation can then omit the branch under an explicitly equivalent fixed-function contract. It cannot silently use that optimization to invent a zero trainable-gain derivative.

## Solution 6 — rank from the sum

P²=P but Pᵀ=[[1,0],[1,0]]≠P, so P is an idempotent oblique projection, not orthogonal. J_F=[[0,0],[0,1]], K=[[1,1],[0,1]], determinant one and full rank. Shortcut Px=(3,0), branch=(0,2), y=(3,2). Pᵀg=(2,2), branch J_Fᵀg=(0,−1), total dx=(2,1). dP=gxᵀ=[[2,4],[−1,−2]], dc=(2,−1). The rank-one shortcut's null direction can be restored by a branch; conversely a branch can cancel an invertible shortcut. Rank is determined by the complete sum.

## Solution 7 — identity is one contribution

At α=1/4, K=I+(1/4)(−4I)=0, so every input adjoint is zero. Shortcut g and branch −g cancel. At α=1/8, K=I/2, complete stretch 1/2, shortcut g plus branch −g/2 gives g/2. The two paths exist in both cases. Neither a count of two nor a large individual norm proves a positive complete lower stretch. Triangle inequality gives an upper bound; cancellation defeats a lower bound unless additional hypotheses are supplied.

## Solution 8 — preserve multiplication order

(I+B)(I+A)=[[1,1],[1,2]], giving (1,0) for x=(2,−1). Reverse g=(1,0) gives (1,1). The opposite product is [[2,1],[1,1]], output (3,1), reverse (2,1). The first expansion is I+A+B+BA with BA=[[0,0],[0,1]], while the second has AB=[[1,0],[0,0]]. The two single-branch terms are the same; the double-branch order changes. Reverse uses the transpose of the relevant product, or successively reverses last layer then first, with identical results for that graph.

## Solution 9 — eight ordered paths

The terms are I, A₁, A₂, A₃, A₂A₁, A₃A₁, A₃A₂, A₃A₂A₁. Transpose yields I, A₁ᵀ, A₂ᵀ, A₃ᵀ, A₁ᵀA₂ᵀ, A₁ᵀA₃ᵀ, A₂ᵀA₃ᵀ, A₁ᵀA₂ᵀA₃ᵀ, all summed. For L=0 there is one identity path; left multiplication by I+A_(L+1) doubles each existing term into skip and branch extensions, giving 2^(L+1) by induction. These are symbolic distributive terms of the local Jacobian at the one actual forward configuration. Nonlinear branches have evaluation points determined by that forward graph; independently executing subnetworks without some branches generally changes those points and is not this expansion.

## Solution 10 — the same parameter's two uses

x₁=3, x₂=6. Input derivative is (1+2θ)(1+θ)=2·(3/2)=3. Last use derivative is 2x₁=6; earlier use is (1+2θ)x₀=4; tied dθ=10. Direct y=2(1+θ)(1+2θ)=2+6θ+4θ² has derivative 6+8θ=10. With separate θ₁,θ₂ at the same numerical values, partials are four and six. Updating a tied coordinate requires their sum; keeping two independently updated copies changes the parameterization.

## Solution 11 — inequalities with hypotheses

For ‖v‖=1, ‖(I+αJ)v‖≤‖v‖+|α|‖Jv‖≤1+r. Maximize to bound σ_max. Reverse triangle gives ‖(I+αJ)v‖≥1−|α|‖Jv‖≥1−r; also lengths are ≥0, so minimize to get σ_min≥max(0,1−r). For r<1 the positive minimum implies invertibility and κ₂≤(1+r)/(1−r). For r≥1 the bound is only ≥0; an invertible and a singular matrix can both satisfy it. These are local square-map facts; they do not prove optimizer convergence or global nonlinear invertibility.

## Solution 12 — diagonal exact calculation

At α=1, K=diag(1/2,5/4). Singular values are its absolute diagonal entries, σ_min=1/2,σ_max=5/4,κ=5/2. Since ‖J‖=1/2,r=1/2, bounds give min≥1/2,max≤3/2,κ≤3; the upper/condition bounds are loose. At α=3, K=diag(−1/2,7/4) is invertible with min 1/2,max7/4,κ7/2. r=3/2 gives lower zero and upper5/2, so no certified positive lower bound from that inequality. At α=2 the first entry is zero and second3/2; the exact matrix is singular. A bound and an exact calculation answer different questions.

## Solution 13 — nonnormal calculation

det(K−λI)=(1−λ)²; eigenvalues both one. KᵀK=[[1,2],[2,5]], trace six, determinant one, roots3±2√2. Their positive square roots are √2±1, so κ=(√2+1)/(√2−1)=3+2√2. KKᵀ=[[5,2],[2,1]] is different. Directional norm changes depend on KᵀK, not on eigenvalues of a defective/nonnormal K. Here the eigenvalues do not make K orthogonal or its condition number one.

## Solution 14 — scale and condition

Ten factors1/2 give derivative1/1024 and y=x/1024; L=y has input adjoint1/1024. Ten factors2 give derivative1024 and y=1024x; input adjoint1024. In one dimension the sole singular value is |K|, so its ratio to itself is one whenever nonzero. Condition number measures relative disparity between directions, which is absent in one dimension. It does not bound absolute amplification or attenuation. A zero scalar factor instead gives no inverse and no finite inverse condition number.

## Solution 15 — loose product bounds

Each block has σ_min=1/2,σ_max=2,κ=4. Product K₂K₁=I, actual min=max=1,κ=1. Products bound min≥1/4,max≤4,κ≤16. A strongly stretched direction in the first block is compressed by the second at this fixed configuration, and vice versa. These inequalities remain true but do not assert equality or predict orientation alignment. Both blocks' condition numbers can exceed one while this particular product is identity; perturbing the matrices can change that outcome.

## Solution 16 — evaluation points and transposes

N(0)=0; constant-group ε=1 gives Q=I−11ᵀ/2=[[1/2,−1/2],[−1/2,1/2]], not zero. Post z=x+Ax=0 and pre u=N(x)=0; both branch arguments happen to be zero and J_F=A everywhere because F is linear. K_post=Q(I+A)=[[1,−3/2],[−1,3/2]], K_pre=I+AQ=[[3/2,−1/2],[−1,2]]. For δx=(0,1), JVPs are (−3/2,3/2) and (−1/2,2). For g=(0,1), VJPs are (−1,3/2) and (−1,2), obtained from the second rows. At a general nonlinear F and nonconstant x, J_F(x) and J_F(N(x)) need not agree, and N's post input z also differs from x.

## Solution 17 — preserve one direction, not every direction

LN's shift invariance means J_N(x)1=0, including fixed affine gains/biases. Thus (I+αJ_F(N(x))J_N(x))1=1. For post, rank of J_N(z)(I+αJ_F(x)) cannot exceed rank J_N(z)≤d−1; the image dimension cannot increase under this left factor. But K_post1 need not vanish because the preceding branch matrix can turn 1 into a nonconstant vector. Exercise16 gives K_post1=(−1/2,1/2), while K_post(3,2)=0. One preserved direction cannot prove pre invertible: at x=0,ε=1,unit γ in width two, choose linear F with J_F=−I and α=1. K_pre=I−Q=11ᵀ/2, which preserves1 and kills any centered direction. It is rank one. Therefore neither architecture gets a blanket stability/invertibility claim.

## Solution 18 — pre normalization parameter upstream

For x=(1,3),μ=2,c=(−1,1),v=1,ε=3,s=2,h=(−1/2,1/2). N(x)=γ⊙h=(−1,1/2). Since αF(N)=N, y=(0,7/2). Branch upstream at N is α(2I)ᵀg=g=(1,2). Hence dγ=g⊙h=(−1/2,1),dβ=(1,2). For normalization input reverse use u=g⊙γ=(2,2); mean u=2 and mean(u⊙h)=0, so the LN contribution to dx is zero. Add the direct g to obtain dx=(1,2). Nonzero gain/bias gradients coexist with zero normalization input contribution. In post the affine-normalization parameters receive the final g directly, but its normalized h is computed at z=x+αF(x), not at x. Branch parameters and input routes receive q=J_N(z)ᵀg first. Here the coincidence of pre's N upstream with g came from αJ_F=I, not from a general equivalence.

## Solution 19 — mask only the branch

F=(3,2),m⊙F=(0,4),y=(2,5). K=I+αD_mI=diag(1,2). Upstream g=(4,1); branch seed αD_mg=(0,1), so dx=(4,2). dA=(0,1)ᵀxᵀ=[[0,0],[2,3]], db=(0,1),dα=gᵀ(m⊙F)=4. Masking the shortcut gives D_mg=(0,2), then adding the branch produces wrong dx=(0,3). This calculation holds m fixed; it differentiates neither a sampled Boolean bit nor a mask probability. A future trainable α still uses the masked F in its partial derivative.

## Solution 20 — routes reach different variables

For self input, dx=g+q+kv=(1,2)+(2,−1)+(−3,4)=(0,5). The query and memory arguments refer to the same input identity, so both contribute. With independent memory m, decoder dx=g+q=(3,1), and dm=kv=(−3,4), a different input's adjoint. In the actual postnorm graph, first reverse normalization to obtain the seed at the residual sum; g,q,kv in the simple question are the seeds/contributions at that unnormalized sum, not the final LN output. Actual base `loss_and_grad` and notebook `reverse_encoder`/`reverse_decoder` reflect this order. Cross memory routes go to encoder state and accumulate across decoder uses; they must not be added to a decoder input just because widths match.

## Solution 21 — preserve feature axis

Sum four position rows of G: (1+0−1+2,−2+3+4−1)=(2,4). Branch bias db₂=α sum G=(1,2); shortcut dc=sum G=(2,4); both shape(2,). Sum axes(0,1), keeping the last feature axis. If G already contains a selected-token-mean denominator, these exact sums remain the rule; do not divide again by B,T or selected count. Reducing B alone would leave shape(T,e)=(2,2), assigning separate position biases when the stated parameter has one shared feature vector. Position-specific bias would be a different parameterization.

## Solution 22 — selected rule is not a classical derivative

For x<0,y=x; for x>0,y=2x. Left derivative at zero is one and right derivative two, so no classical derivative exists. For h>0,y(h)=2h and y(−h)=−h; centered quotient is3/2. The zero-ReLU-slope reverse convention gives 1+0=1 for upstream one. It is neither the nonexistent classical derivative nor the centered quotient. Future evidence should test the selected rule directly and mark a smooth finite-difference/JVP claim unavailable at this kink, rather than enlarge a tolerance until1 and3/2 appear to agree.

## Solution 23 — arithmetic and custody are additional contracts

Let finite stored x=10^308, α=1, and exact branch F(x)=2x−3x=−x. Exact residual y=x+F=0, but naive float64 evaluation of 2x and3x overflows before cancellation. This is a symbolic warning, not an executed fixture or a claim that all implementations use that order. A future API must validate finite intermediates/results or declare a different independently checked stable implementation; it cannot use exact cancellation to promise the naive floating computation succeeds.

Cache ownership/binding needs input values/shapes, parameter names/shapes/version, α and trainability, branch activation/preactivation/slopes, shortcut mode/S/c, normalization placement/ε/γ/β and its intermediate statistics, any fixed multiplier and its declared layout. Reject changed parameter versions and mismatched upstream shapes before publishing partial gradients; wrong cache owner/placement/multiplier are further concrete refusals. Owned copies prevent ordinary caller aliases from changing the derivative question. A deliberately hostile interpreter can bypass ordinary object conventions, so this is no authentication/security theorem. After a refusal the UI's current numeric result is null with a reason; a retained earlier valid result may be separately labeled previous, never shown as if produced by the refused input.

## Solution 24 — concrete integration gates

First specify branch/shortcut/normalizer ordering, row widths, gain trainability, bias inclusion, parameter sharing and objective. Inspect actual `staging/nn09_training/model.py`: `Network`, `layout`, `version`, `forward`, `objective`, `reverse`. Adding shortcut banks changes layout/version and assembly; the old API has no residual option. Inspect actual `documents/03_transformer/model.py`: `_forward`, `_feedforward_backward`, `_norm_backward`, `loss_and_grad`, and notebook `encoder_layer_forward`/`reverse_encoder` for postnorm/stored-mask routing. Those are references, not ready-made pre-LN switches.

Then freeze independent hand/JVP/VJP/parameter/bias references and smooth-branch finite-difference settings before candidate imports, test matching cache ownership/version/refusals and finite arithmetic with first-failure custody, and obtain independent runnable acceptance. Trainable integration separately needs flat banks/optimizer authoritative state, checkpoint/resume, BN buffers if BN is added, exact mask RNG placement/state if sampling is added, sampler and transaction boundaries. A study separately needs data/provenance/splits, prespecified comparisons/selection/budgets, retained failures and an appropriate uncertainty interpretation. No such protocol, engine execution or principal result is released here. Twenty-four reasoned answers and four static specifications are source teaching obligations, not implementation, benchmark or publication acceptance. Residual mechanism foundations do not reproduce paper11 ResNet's convolutional architecture or training study.
