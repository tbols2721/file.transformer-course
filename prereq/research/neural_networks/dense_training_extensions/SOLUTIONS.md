# Full solutions to the 24 connecting transfers

Try [the problems](EXERCISES.md) first. These solutions derive designed values or read expressly identified saved fields. They are not new engine executions or optional-study outcomes.

## 1. Shapes and parameters

W1:3×4, b1:4; W2:4×2, b2:2; W3:2×3, b3:3. Gains/shifts are γ1, β1: length4 and γ2, β2: length2. BN μ1, v1, s1 are 1×4; LN μ2, v2, s2 are 5×1. Z1/U1/H1/T1 are 5×4; Z2/U2/H2/T2 are 5×2; O is 5×3. Weight entries:12+8+6=26. Bias entries:4+2+3=9. Gain/shift entries:2(4+2)=12. Total P=47. The current penalty selects the 26 W entries, excluding the other21.

## 2. Packed ownership

F intervals are W1[0,4), b1[4,6), γ1[6,8), β1[8,10), W2[10,14), b2[14,16), γ2[16,18), β2[18,20), W3[20,24), b3[24,26). Selected queried indices are 2,11,21. Indices5,7,15,25 are excluded. γ still receives Σ_i(dU_i h_i) and an Adam update from that data gradient; only its penalty/decay contribution is zero.

## 3. Two grouping functions

BN columns have μ=(3,5), c=[(−2,−2),(2,2)], v=(4,4), s=(√7,√7). Hence h=[(−2/√7,−2/√7),(2/√7,2/√7)]. LN rows have μ=(2,6), c=(−1,1) in each, v=1, s=2 and h=(−1/2,1/2). Both use divisor-group-size variance. Their group memberships differ, so equality is not expected.

## 4. Full forward

Z=(1,3), μ=2, c=(−1,1), v=1, s=2, h=(−1/2,1/2), U=2h+2=(1,3), H=(1,3), S=(2,0), T=(2,0). Output rows are (2,−2) and (0,0). Both rows stay in the B=2 mean. The second row contributes log2 and an output-bias derivative. Dropping an activation is not removing a sample.

## 5. Seed the exact scalar objective

First-row probabilities are (1−p, p); second-row probabilities are (1/2,1/2). Row losses are log(1+exp(−4)) and log2. Their mean divides by 2. Subtract one-hot targets and divide by 2: dO rows (−p/2, p/2),(1/4,−1/4). No other downstream parameter reduction adds a second mean.

## 6. Output derivatives

dW2=TᵀdO=2(−p/2, p/2)+0(1/4,−1/4)=(−p, p). db2 is the row sum (1/4−p/2,−1/4+p/2). dT=dO·(1,−1)ᵀ=(−p,1/2). A further division of db2 by 2 would make it half the derivative. The output bias is downstream of the dropped hidden route, so the second row's nonzero dO still reaches it.

## 7. Hidden derivatives

dH=dT⊙S=(−2p,0); ReLU slopes are (1,1), so dU=(−2p,0). dγ=ΣdU·h=p; dβ=ΣdU=−2p. u=γdU=(−4p,0), mean(u)=−2p, mean(uh)=p. Dividing `u−mean(u)−h·mean(uh)` bys=2 gives (−3p/4,3p/4). Thus dW1=1(−3p/4)+3(3p/4)=3p/2, db1=0, dX=dZ. The 1/q occurs in S; γ occurs before the normalization reverse. Neither disappears because the objective uses a mean.

## 8. Shared LN affine derivatives

h=(−1/2,1/2) in each row; U=(1,5/2). dγ=(−1/2−3/2,1+2)=(−2,3), dβ=(1+3,2+4)=(4,6). For row1 u=(2,−2), mean(u)=0, mean(uh)=−1, so dZ=(3/4,−3/4). For row2 u=(6,−4), mean(u)=1, mean(uh)=−5/2, so dZ=(15/8,−15/8). XᵀdZ has first row (3/4+75/8,−3/4−75/8)=(81/8,−81/8) and second row (9/4+105/8,−9/4−105/8)=(123/8,−123/8). Bias sums are (21/8,−21/8). W1=I gives dX=dZ. Adding 1/B would differentiate an undeclared rescaled probe.

## 9. Constant is not singleton

μ=7, c=0, v=0, s=1/2, h=0. The core dx=(g−mean(g))/s=2[(1,2,6)−(3,3,3)]=(−4,−2,6). The shared BN feature gain has dγ=Σg_i h_i=0, shift dβ=Σg_i=9. For a singleton, centering is identically zero: dx=0, dγ=0, dβ=5. The forward singleton exists at positive ε, but Bv/(B−1) for its running estimator is undefined. The enclosing trainer refuses that transition before masks. At ε=0 the constant forward itself is undefined.

## 10. Zero gain

u=γdU=(0,0), so dZ=(0,0). Yet dγ=1(−1/2)+2(1/2)=1/2, and dβ=3. γ's derivative asks how changing the gain changes the loss; it does not contain the currentγ. Input reverse does containγ. These are distinct derivatives.

## 11. Buffers versus gradient parameters

Corrected batch variance is 2·1/(2−1)=2. Proposal mean=(1/2)0+(1/2)2=1; variance=(1/2)1+(1/2)2=3/2; count 1. Old live buffers remain (0,1,0) before acceptance. W, b, γ, β enter the packed Adam vector. Running mean/variance/count use the explicit buffer update, not Adam gradients. They are based on this old-parameter batch, not recomputed after the optimizer trial.

## 12. Fixed inference and companions

Fixed s=√(3/2+3)=3/√2. At x=5, c=4, h=4√2/3, U=2+8√2/3. At x=9, h=8√2/3, U=2+16√2/3. Evaluating both together leaves the x=5 value unchanged because buffers are constants. Training BN on (5,9) instead has μ=7, c=(−2,2), v=4, s=√7, U=(2−4/√7,2+4/√7). A singleton training query would give U=2. Count-zero fixed inference refuses rather than treating initial placeholders as calibrated data.

## 13. Tail merging

Initial cuts (0,3),(3,6),(6,7) become (0,3),(3,7). B values are3 and4. Weighted mean is `(3·1/3+4·1/2)/7=3/7`. Unweighted mean is5/12 and is wrong for row accounting. Width2 masks consume6 then8 entries, total14. These are online batch losses at changing parameters, masks and training groups; their weighted aggregate is not a loss at one fixed inference checkpoint.

## 14. Same multiplier in reverse

S=[[2,0],[0,2]], T=[[4,0],[0,6]], dH=dT⊙S=[[2,0],[0,8]]. Cache owns the original multiplier and forward/activation/normalization values. Editing caller M afterward must not alter its reverse. A fresh mask would seed another function, even if its retention setting matches.

## 15. Exact finite mask law

Four outputs: (0,0),(0,−2),(4,0),(4,−2), each probability 1/4. Their mean is (2,−1). Coordinate second moments are8 and2; subtract squared means4 and1 to obtain variances4 and1. Independent masks give covariance0. Shared masks give two outputs (0,0),(4,−2), each1/2; cross moment −4 minus mean product−2 gives covariance−2. These are sums over a specified law, not observed draws. PCG reproducibility supplies no independence proof.

## 16. Fixed-mask difference

With M=1, q=1/2, f=2θ; the central quotient is `[2(θ+h)−2(θ−h)]/(2h)=2`. With different masks it becomes `2(θ+h)/(2h)=θ/h+1`; at θ=1, h=1/1000 it is 1001. This is not approximation error for derivative2; it compares two different functions. If a zero multiplier removes an internal ReLU route, the composition can be constant and smooth while its internal preactivation sits at zero. A strict-nonzero-branch audit conservatively withholds that case; it does not prove whole-objective nondifferentiability.

## 17. Penalty and actual B

Selected squared norm is 2²+(−1)²=5, R=(1/4)5=5/4. Penalty derivative (1,−1/2,0) adds to data gradient to give (1,3/2,4). The data seed (P−Y)/B_actual contains the batch denominator. R has no sample sum and is added once without another division. Decoupled decay does not add R to the objective in this adapter; it reports penalty 0 and modifies the parameter transition separately.

## 18. Coupled and decoupled Adam

Coupled m=(1/2,3/4,2), v=(1/4,9/16,4). At first step m̂=g and v̂=g², so θ_new=(2−10/101,−1−15/151,3−40/401)=(192/101,−166/151,1163/401). Decoupled uses data gradient: m=(0,1,2), v=(0,1,4). Raw parameters are (2,−1−20/201,1163/401). Subtract κaθ_old with κ=αλ=1/20 to obtain (19/10,−19/20−20/201,1163/401). Coordinate 3 is excluded and agrees. Coordinate 1 has zero raw data moment in decoupled mode but a nonzero coupled moment; this cannot be described as the same Adam objective/update.

## 19. Use old θ

Correct result is192/101−1/10=1819/1010. Wrong result is(19/20)(192/101)=1824/1010. Wrong minus correct is5/1010=1/202=κ(θ_old−θ_raw). Raw Adam m, v, t describe the data-gradient history; decay changesθafter that trial without rewriting those moments. The separate `raw_adam` observation preserves this distinction.

## 20. One publication

Serial live bank commits can leave counts (1,0) beside optimizer/sampler step 0. That mixed live state is not an accepted transition. In a private trial counts may be (1,0) before failure, but live θ, m, v, t, sampler, mask streams, both old BN realms, controller and epoch accounting stay unchanged. Computed forward/reverse arrays, private stream positions and private bank wires can remain as failed observations. They are neither an accepted bundle nor fabricated durability. Successful acceptance publishes one complete compatible candidate. Ordinary serial in-process publication adds no filesystem-crash or multithread guarantee.

## 21. Exact interior state

After fixed F step 2, t=2, each BN count 2, each fixed mask cursor 2. Each layer consumed 2 batches×2 rows×2 features=8 mask entries. Sampler is epoch 0, batch_cursor 2; completed epochs 0; partial_count 4, partial_loss_sum=2L1+2L2, epoch_means empty. Next fixed indices are (4,5). Layer 1's third mask is [[0,1],[1,0]], layer 2's third mask[[0,1],[1,1]]. The saved PCG third indices are (4,0); its layer 1 mask[[1,0],[1,1]] and layer 2 mask[[1,1],[0,1]]. These are copied saved PCG values, not newly generated draws. Resetting seeds returns to initial streams rather than their accepted positions. Endpoint equality can hide wrong intermediate masks/inputs/state; the accepted checks compare every step 3–6 old/proposed/accepted bundle and observation.

## 22. Fixed selection policy

Epoch 1: first observed score 1/2, best 1, bad 0. Epoch 2:2/5 is lower, best 2, bad 0. Epoch 3 ties 2/5, best 2, bad 1. Epoch 4 score 9/20 is higher, best 2, bad 2: stop 4. Epoch 5's 7/20 is not observed under this designed policy. Selected inference checkpoint: epoch 2 model plus calibrated BN buffers. Terminal continuation checkpoint: epoch 4θ, m, v, t, sampler, streams, buffers, controller and accounting. F has no enabled controller; do not present this trace as a saved F result. Test never decides patience or selection.

## 23. Fresh values are not old handles

Actual cache identity/version belongs to its old network. Equal θ/configuration in another network does not grant cache ownership. Proposals are bound to a trainer and its specific old live bundle; accepting another proposal makes old siblings stale. Canonical restore can reconstruct compatible equal values but creates fresh realms/caches; it does not recover old proposal identities or authenticate the labels' provenance. If a writer accepted an event but publication did not occur, the recorded candidate is already the continuation authority. The trainer halts;`recover(writer)` checks exact accepted readback before publication. Another ordinary proposal would risk replaying an already-recorded transition.

## 24. Evidence scope

26 parameter+12 input+168 suffix coordinates=206; three fixed h values yield 618 comparisons. Suffix cuts supply local seeds through every declared intermediate graph route, including shared normalization statistics; only checking dX would not expose every wrongly assembled internal adjoint. Separate A30 checks cover the smooth positive-ReLU hand branch; they are not included in 618. The independent saved audit reduced the actual retained quotients, references and full transition payloads; some executed hand/refusal/A arrays have only retained source/assertion receipts, not independent per-coordinate raw arrays. Two cwd PASS checks establish bounded portability, not statistical replication. Six F losses concern changing batches/masks/parameters, not learned accuracy or normalization benefit. PCG seeds do not prove probability independence; file bytes do not prove crash atomicity. Optional comparison/control group 19 remains unselected.
