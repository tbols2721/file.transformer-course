# Twenty-four regularization transfer exercises

These are fixed mathematical exercises for the [mechanisms-only chapter](../10_regularization_dropout_and_stopping.md). No array below is sampled task data and no validation curve is an NN09 observation. Use exact fractions where possible. State which object is being differentiated or averaged and which hypotheses it needs. [Complete solutions](SOLUTIONS.md) follow each problem's numbering.

## Objective and update conventions

### 1. A selected-coordinate penalty

Let θ=(2,−1,3), a=(1,1,0), λ=1/2 and `R(θ)=λΣ_j a_jθ_j²/2`. The third coordinate is an excluded bias. Compute R, every coordinate of ∇R, and the total gradient when the mean data gradient is (0,2,4). Explain whether excluding that bias also excludes its data gradient. Derive the coordinate formula before inserting numbers.

### 2. A genuinely short batch

For an actual one-row batch, the row data gradient is (0,2,4) and the penalty is problem 1's R. For an actual 32-row batch, stipulate each row has that same data gradient. Compute both total mean-objective gradients. A flawed trainer divides the already formed total gradient by 32 for the one-row batch; compute its result and name both errors. Distinguish actual from nominal batch size.

### 3. Plain SGD, stated equivalence

Using problem 1 and α=1/10, compute `θ−α(g+λa⊙θ)` and `(1−αλa)⊙θ−αg`. Prove their equality coordinatewise. If a different reference uses a per-step decay fraction κ rather than λ, derive the coefficient mapping. State exclusions, order and optimizer assumptions.

### 4. The order of decay

Compute `(1−αλa)⊙(θ−αg)` for problem 3. Expand its difference from old-state decoupled decay. Which coordinates differ, by how much, and why is the difference not numerical rounding? Give a condition under which these two orders would happen to coincide.

### 5. Coupled Adam, complete first step

Use θ,a,g,λ from problem 1, β₁=1/2, β₂=3/4, α=1/10, ε=1/100 and zero initial moments/counter. Apply the penalty gradient before Adam moments. Derive m,v,m̂,v̂,update and new theta in every coordinate. Do not put epsilon under the square root or center v.

### 6. Decoupled Adam, a different state

Use the same initial state as problem 5, but supply only raw data g to Adam and apply old-state decay κ=αλ_d=1/20 on coordinates selected by a. Compute moments, corrected moments, update and theta. Compare with problem 5. Which excluded-coordinate equality is specific to this fixed first-step example, and why must it not be generalized to later training?

### 7. Zero coefficient, zero data gradient and stale moments

Explain what both routes reduce to when λ=λ_d=0. Then take a scalar selected weight θ=2 with g=0, initially zero moments, λ=λ_d=1/2 and the hyperparameters from problem 5. Compute coupled and decoupled new theta/moments. Finally, with old m=1,v=1 and time 1, compute the next moments when raw g=0; explain why the adaptive update need not vanish. These are three separate state hypotheses.

### 8. Sum, mean and the half factor

ML04's fixed-data objective is `SSE+λ_sum‖w‖²`, with m=5 rows, λ_sum=3/2 and an unpenalized intercept. Derive the equivalent mean-SSE coefficient and this chapter's half-square λ. At w=2, compute the penalty derivative in each objective. Explain why matched minimizers do not assert identical finite Adam steps.

### 9. Penalty units under feature scaling

For `a+wx`, set u=2x and preserve the function with w_u=w_x/2. Find λ_u that preserves `λ_xw_x²/2`. Then include a quadratic term c_xx², so c_u=c_x/4. Derive both new coefficient-penalty weights and explain why one scalar cannot generally preserve the original equal-weight penalty. Include the zero-coefficient boundary.

## Conditional laws and mask dependence

### 10. Enumerate the multiplier law

For `M∼Bernoulli(r)`, `S=M/r`, `0<r≤1`, derive E[S], E[S²], Var(S) and fixed-h conditional moments. At h=2,r=1/2 compute every outcome/probability. State the r=1 boundary, why r=0 is excluded, and how an all-zero realized mask at valid r differs from r=0.

### 11. Nonzero-mean random activations

Let H=1 or 3, equally likely, independent of M∼Bernoulli(1/2). Enumerate SH's full law. Compute E[H], Var(H), E[H²], E[SH], E[(SH)²] and Var(SH). Derive total variance explicitly. Diagnose the shortcut Var(H)/r. What assumption would fail if M were set to 1 exactly when H=3?

### 12. Independent coordinate masks

For fixed h=(2,−1) and independent retention 1/2 bits, enumerate all four dropped vectors, deviations, covariance matrix and score values for w=(1,2). Compute score mean and variance from both the outcome table and quadratic form `wᵀCov(H̃)w`. Independence applies to masks; h is fixed here.

### 13. One shared bit

Replace problem 12's two bits with a single shared Bernoulli(1/2) bit. Compute marginal means/variances, cross covariance and score variance. Explain why inspecting only each column's mean/variance misses this difference. Is a per-row shared mask the same mathematical model as independent per-coordinate dropout?

### 14. A special marginalized objective

For fixed h,w,y and independent Bernoulli coordinate masks with retention r, derive `E[(wᵀH̃−y)²/2]` by expanding around the score mean. Differentiate the finite mask expectation with respect to w on its smooth linear domain. Evaluate loss and gradient at h=(2,−1),w=(1,2),r=1/2,y=1. List the assumptions that prevent calling this a universal deep-network L 2 identity.

### 15. Nonlinearity and expectation

For h=1,r=1/2 and `f(u)=ReLU(u−1/2)`, compute E[f(H̃)] and f(E[H̃]). Also compare E[H̃²] with E[H̃]². Give a finite affine f for which expectation does commute and prove why. Explain which conclusion about training/evaluation losses is justified.

## Reverse mode, domains and continuation

### 16. Reverse the exact forward multiplier

Let H=[[2,−1],[1,3]], r=1/2 and M=[[1,0],[0,1]]. Compute S,H̃ and dH for upstream dH̃=[[1,2],[3,4]]. Redo reverse with the deliberately wrong complement mask 1−M; compute the wrong result and identify the cached object that must have been preserved. Assume no activation derivative is being applied in this single dropout operation.

### 17. Valid and invalid difference quotients

Use scalar `ℓ(θ,M)=(Mθ/r)²/2`, θ=1,r=1/2. Derive the exact derivative for fixed M=1. Compute the central difference at any positive h with M=1 on both sides. Then use M=1 at plus and M=0 at minus; derive the resulting quotient and evaluate it at h=10⁻⁴. Separately consider ReLU(z) at z=0 with the declared reverse slope 0 and central secant 1/2; explain why no classical derivative comparison exists at that point.

### 18. Compose two masked hidden layers

Use one sample x=2 and positive-branch ReLU hidden layers:
`z1=xw1+b1`, `h1=ReLU(z1)`, `h̃1=s1h1`,
`z2=h̃1w2+b2`, `h2=ReLU(z2)`, `h̃2=s2h2`,
and two logits `o_j=h̃2v_j+c_j`.
Set w1=1/2,b1=0,w2=1,b2=0, v=(1,−1),c=(−2,2). First mask has r 1=1/2,M1=1, so s1=2; second has r 2=1,M2=1, so s2=1. Target is class 0, actual B=1. Compute every forward/cache value, mean categorical loss, dO, all eight flat parameter partials in order(w1,b1,w2,b2,v0,v1,c0,c1), and input partial. Add weight-only λ=1/2 penalty to those eight partials. State a nonempty neighborhood where both ReLU branches stay smooth for fixed-mask FD.

## Stopping, custody and interpretation

### 19. Constructed online stopping trace

Use designed validation values[1/2,2/5,2/5,9/20,7/20], checked after complete epochs 1–5. Strict decrease improves best; exact ties retain earlier epoch; no epoch-zero selection; patience 2; maximum 5. Tabulate best value/epoch, consecutive bad count and action after each actually reached check. Label unreachable values. Do not treat this as NN09 data.

### 20. Different policies and a tolerance ambiguity

Repeat problem 19 for patience 1 and 3. Now a designed trace is[.500,.495,.490,.480] with minimum-improvement thresholdδ=.01. Suppose a policy resets patience only for `value < reference−δ` but replaces “best checkpoint” on every strict decrease. Explain why “best” and “reference” now need distinct state, and why the equality boundary .490 cannot be silently treated as a strict improvement from .500. Give a coherent declared alternative without claiming it is the chapter's zero-threshold policy.

### 21. Selected versus terminal state

Problem 19 selects epoch 2 but stops at 4. Enumerate the inference snapshot fields versus full terminal continuation fields. A loader combines epoch 2 theta with epoch 4 moments and resets dropout/shuffle seeds: explain why it reproduces neither state. A later continuation request wants to ignore the saved stopped flag; explain the protocol decision it introduces.

### 22. Retain an active verifier failure

A fixed nonprincipal uninterrupted run has completed 12 accepted updates. Its verifier starts from 5, exactly compares/accepts transition 6, and faults after producing X,Z1,H1 while proposing 7. Specify the original state, active state, partial observation names, comparison progress and accepted principal-update count that should be retained. Contrast a setup failure before the verifier is created. An unrelated valid predictor exists while another slot's validation fails: specify the unavailable slot's identity/digest/reason and test-gate behavior. No principal/task execution is requested.

### 23. What remains held out?

A patience policy chooses a checkpoint using validation only. State the ideal sampling/conditioning argument that permits a fixed-selected-predictor test bound. Explain three changes that break this particular argument: choosing λ on test, choosing best test seed, and revising patience after reading test results. Distinguish a one-predictor statement, simultaneous coverage for K prespecified predictors, and a finite-class theorem for a continuous network parameter family. No numerical bound need be applied to a training observation.

### 24. Boundaries of mechanism evidence

Design an exact four-mask hand audit for problem 14 and name at least four wrong implementations it should reject. A separate proposed experiment might report a smaller selected weight norm, lower training objective or lower validation loss. Explain why none alone proves lower population error, a causal explanation of NN09 behavior or faithful reproduction of the source papers' benchmarks. Specify the mathematical fixture evidence, runnable code evidence and canonical desktop delivery evidence still missing in this mechanisms-only teaching draft.
