# Twenty-four transfer exercises

Use the notation in [the chapter](../12_residual_connections_and_path_sums.md), then compare with [full solutions](SOLUTIONS.md). Every array below is stipulated. Do not import an engine or treat a calculation as a study observation. Column convention applies unless the question explicitly says row layout. State the scalar objective before interpreting an adjoint.

## Exercise 1 — legal sum and complete adjoint

For x=(2,−1), F(x)=(x₁−x₂,2x₂), α=1/2 and g=(1,3), calculate y,J_F,K, both input routes and their sum. Explain why replacing F by a width-three vector makes an identity sum undefined, even if a library can broadcast some other shapes.

## Exercise 2 — widths, layout and parameter count

In row layout let B=4,d=3,h=5,e=2. State every forward shape and every gradient shape for X,W₁,b₁,Z,H,W₂,b₂,S,c,Y. Count parameters for a learned biased shortcut with trainable α. What changes for a fixed identity shortcut? Explain why the requested d→e identity is invalid here.

## Exercise 3 — reconstruct all dense branch derivatives

Use row X=(2,−1), W₁=[[2],[1]], b₁=1, ReLU, W₂=[[1,−2]], b₂=(0,1), α=1/2 and fixed identity. Specify L=3Y₁+Y₂. Calculate every forward value, dW₁,db₁,dW₂,db₂,dX and dα. Identify the ReLU branch and one plausible wrong transpose.

## Exercise 4 — actual mean and shared bias

Use two scalar rows x=(1,2), F=wx+b with w=2,b=1, α=1/2, identity, targets t=(1,2), and L=Σ_i(y_i−t_i)²/(2B), B=2. Calculate y,G,dw,db,dx and dα. Show the wrong db from dividing the shared bias sum by B again.

## Exercise 5 — zero gain is not zero gain derivative

For y=x+α(θx+b), x=2,θ=3,b=1,α=0,L=4y, calculate y,dx,dθ,db,dα. Can a forward shortcut that never obtains θx+b supply all these derivatives? Explain the fixed-versus-trainable α distinction.

## Exercise 6 — learned projection and rank

Let P=[[1,1],[0,0]], F(x)=(0,x₂), α=1,c=0. Is P an orthogonal projection? Compute P², Pᵀ, K and its determinant. For x=(1,2),g=(2,−1), calculate y,dx,dP,dc. Explain why the shortcut's rank alone did not determine the block's rank.

## Exercise 7 — cancellation with large separate routes

Let F(x)=−4x,α=1/4,L=gᵀy in any finite width. Derive K and dx for any g. Now change α to 1/8. Compare complete stretch and each route. Does path count alone give a positive lower gradient bound?

## Exercise 8 — order matters in forward and reverse

Using A=[[0,1],[0,0]], B=[[0,0],[1,0]], compute (I+B)(I+A) and (I+A)(I+B). Apply each to x=(2,−1); reverse g=(1,0) through each. Expand the first product into four ordered terms and identify the term that changes on reversal.

## Exercise 9 — all eight depth-three paths

For arbitrary same-width local matrices A₁,A₂,A₃, expand (I+A₃)(I+A₂)(I+A₁) into exactly eight ordered terms. Transpose the entire result for reverse mode. Prove by induction how many symbolic path terms occur at depth L, and explain why this is not 2^L nonlinear-model execution.

## Exercise 10 — tied parameters with different gains

Let x₀=2, x₁=(1+θ)x₀ and x₂=(1+2θ)x₁ with the same scalar θ=1/2. For L=x₂, calculate x₁,x₂,dx₀ and dθ by summing the two use sites. Check with a direct scalar polynomial derivative. What would separate θ₁,θ₂ gradients be?

## Exercise 11 — prove the stretch bound

Starting from Euclidean triangle and reverse triangle inequalities, prove σ_max(I+αJ)≤1+r and σ_min≥max(0,1−r), r=|α|‖J‖₂. State the extra hypothesis needed for the displayed condition bound and derive it. Explain why a zero lower bound is not a singularity verdict.

## Exercise 12 — exact stretches versus loose bounds

Take J=diag(−1/2,1/4). For α=1 calculate exact singular stretches, condition number and residual bounds. Repeat the invertibility analysis for α=3 and α=2. Show that the α=3 zero lower bound can coexist with an invertible matrix.

## Exercise 13 — nonnormal spectral trap

For K=[[1,2],[0,1]], compute eigenvalues, KᵀK, its eigenvalues, singular values and κ₂. Give KᵀK and KKᵀ to test normality. Explain why the eigenvalues did not certify norm preservation.

## Exercise 14 — depth growth and absolute scale

For ten identical scalar blocks with K=1/2, find the complete derivative. For ten K=2 blocks do the same. Each nonzero scalar matrix has condition number one: explain why this does not contradict vanishing/exploding absolute adjoints. State the exact reverse gain for L=y and input x.

## Exercise 15 — depth bounds can be loose

Let K₁=diag(2,1/2), K₂=diag(1/2,2). Compute per-block stretches/condition numbers, product and its condition number. Compare to product stretch bounds and product condition bound. Can every block be poorly conditioned while their product is identity at this fixed configuration?

## Exercise 16 — pre/post at actual points

Let width two, F(x)=diag(1,2)x, x=0, unit LN gains, zero LN biases, ε=1,α=1. Derive the LN Jacobian, K_post and K_pre. Apply both to δx=(0,1) and reverse g=(0,1). Name the two branch evaluation points and why they happen to agree here.

## Exercise 17 — null direction versus rank loss

For differentiable LN with ε>0, prove K_pre1=1 for y=x+αF(N(x)). Prove rank(K_post)≤d−1 for y=N(x+αF(x)). Does K_post1=0 necessarily follow? Use Exercise16's matrix to exhibit a nonzero K_post1 and an actual null vector. Does pre's one preserved direction prove invertibility?

## Exercise 18 — normalization parameters receive another upstream

Use x=(1,3), N with ε=3,γ=(2,1),β=0, F(u)=2u,α=1/2 and pre y=x+αF(N(x)). Specify g=(1,2). Calculate N(x),y, the upstream at N, dγ,dβ and dx using the full LN reverse. Explain how the post-normalized parameter upstream would differ by graph structure without pretending its normalizer has the same input.

## Exercise 19 — fixed mask, branch weights and gain

For column F(x)=Ax+b, A=I₂,b=(1,−1),x=(2,3),α=1/2,m=(0,2),identity and g=(4,1), calculate y,K,dx,dA,db,dα. Show the wrong result from masking the shortcut adjoint. This is a fixed multiplier; is a derivative with respect to a sampled Boolean bit being claimed?

## Exercise 20 — self versus cross-attention routes

In an unnormalized identity sum y=x+F(query=x,memory=x), F's reverse returns q=(2,−1),kv=(−3,4), and upstream g=(1,2). Compute dx. If F instead receives memory m independent of x, compute decoder dx and memory dm. Explain where actual postnorm reverse must occur and why adding encoder memory derivatives to the decoder shortcut would be wrong.

## Exercise 21 — shared token axes

For (B,T,e)=(2,2,2), let G at the four token positions be (1,−2),(0,3),(−1,4),(2,−1), with α=1/2. Calculate branch output bias gradient, learned shortcut bias gradient and their shapes. How do the formulas change if G already includes a selected-token mean denominator? Explain why reducing only B gives the wrong feature bias shape.

## Exercise 22 — a residual does not remove a kink

For scalar y=x+ReLU(x), evaluate the left and right derivatives at x=0 and the centered quotient [y(h)−y(−h)]/(2h), h>0. State the selected reverse value when ReLU uses zero slope at zero and g=1. Is that value the classical derivative or the centered quotient? How should future derivative evidence label this point?

## Exercise 23 — finite arithmetic and cache custody

A proposed block has finite float64 inputs/parameters. Give a symbolic example where a branch intermediate can overflow although the exact residual sum cancels. Specify which values a matching reverse cache must own or bind, and two mismatches it must reject. Distinguish owned-copy safety from a hostile-interpreter security claim. Describe a refusal's current-result versus prior-result display.

## Exercise 24 — integration and evidence checkpoint

Design a concrete boundary checklist for adding a projection residual block, optional fixed/sampled branch dropout and pre/post LN to a banked trainer. Separate the block math from trainable state and a future task study. Name the actual existing Transformer and NN09 APIs you would inspect. Explain why these 24 exercises, a generic proposed API and four static specifications do not establish runnable acceptance, training improvement, publication or a ResNet paper recreation.
