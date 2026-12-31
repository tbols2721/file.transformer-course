# NN14 continuation: composing a head, a loss and a tied embedding bank

## 1. What is delivered here and what is still evidence

This package connects the initial embedding/masked-tanh API and the gated LSTM/GRU API to an affine vocabulary head and weighted cross-entropy. It is one sequence-chapter expansion, not a general trainer. Its first twenty-three fixed checks have an accepted saved outcome. Read the dated primitive bridge for the earlier twenty-four/thirty-one scopes; a separate accepted composition result supplies the new head/tied-chain evidence.

Read the existing NN14 CHAPTER.md.txt and the initial/gated CODE_GUIDE.md.txt first. Then follow this guide's equations, reconstruct its numbers, read composition.py, compare references.py and the fixed test definitions. The fixed task method remains at its original METHOD.md.txt path. Its separate first-study report records a negative memory result; composition checks alone do not establish task learning.

Prerequisites: shapes/tensor contractions (lesson030), shared-node reverse accumulation (046), matrix/reduction derivatives (062), float64 ownership/numerical contracts (064), stable log-sum-exp/softmax/log loss (073), NN06 array reverse and the existing NN14 gather/recurrence/BPTT/mask derivations. These are actual delivered paths described in the initial chapter; this guide adds no prerequisite chapter or replacement roadmap.

Learning goals: derive vocabulary logits and CE; distinguish supplied objective weights from state masking; reverse the whole saved graph; add both tied-parameter routes exactly once; distinguish a single parameter identity from equal-valued independent banks; reconstruct a hand example, audit a full nonlinear Jacobian fixture, and state which task questions remain unanswered.

## 2. Notation, pronunciation and exact shapes

| Symbol | Say it | Meaning |
|---|---|---|
| B,T,V,D,H | batch,time,vocabulary,input width,hidden width | positive integers |
| ids[b,t] | input token ID | int64 B by T, each in0,...,V-1 |
| E | embedding bank | float64 V by D |
| x[b,t]=E[ids[b,t]] | gathered row | B by T by D |
| h[b,t] | returned hidden state | B by T by H, excludes initial h0 |
| O | output bank | float64 H by V |
| a | output bias | float64 V |
| q | logit, an unnormalized score | B by T by V |
| y[b,t] | target class | int64 B by T, including zero-weight positions |
| w[b,t] | objective weight | finite nonnegative float64 B by T |
| p[b,t,v] | model probability | softmax of q row |
| L | scalar weighted sum | sum_b,t w[b,t] CE(q[b,t],y[b,t]) |
| m[b,t] | state-active flag | Boolean B by T; independent of w |
| s_L | scalar loss seed | finite Python float, default1.0 |
| bar q | logit seed | reverse sensitivity arriving at a score |

Our head has no intermediate projection. Tied mode REQUIRES H=D and sets O=E transpose using one declared parameter identity. Untied mode takes an independent O, even if O equals E transpose numerically or the caller supplied aliased arrays. Explicit tied=True defines the graph, not pointer equality or a guessed resemblance.

The composition's small educational admission is B<=4,T<=16,V<=16,D/H<=8 and <=4096 elements per supplied array. The accepted primitives retain their own larger finite bounds. This composition is deliberately smaller; it does not change old limits. Every supplied float must be finite. Shapes/dtypes are exact; no lists, float32, subclasses, arbitrary broadcasting or implicit casting. Float64 is the selected platform's native dtype; int64 IDs/targets and Boolean flags are constants with no gradients.

## 3. Head equations before code

For each batch row/time/class:

q[b,t,v]=a[v]+sum_j h[b,t,j] O[j,v].

Every hidden coordinate contributes to every vocabulary score. Let M=max_v q[v], e[v]=exp(q[v]-M), Z=sum_v e[v]. Then

p[v]=e[v]/Z,

CE(q,y)=log(Z)+(M-q[y]).

This is the stable log-sum-exp expression. Do NOT compute -log(p[y]): an extremely small probability may underflow to0 while its finite score gap still defines a finite loss. Since at least one shifted score is0, Z>=1. Exponent arguments are nonpositive, so exp cannot overflow on this step. A finite score pair may still have an unrepresentable subtraction; this checked-float64 contract refuses such a shifted difference rather than silently accepting -inf. Stable does not mean every finite input graph has representable intermediates.

The library defines L=sum w*CE. It performs no division. For a token mean, the caller supplies w=valid/count_valid, refusing count0 in that separate choice. For a sum, supply0/1. For a sequence mean, weights differ when lengths differ. All-zero supplied weights are a DEFINED weighted sum0, not an implicit request for a mean of zero items.

The head evaluates every state, even a frozen inactive state. The state mask controls whether recurrence runs. The objective weight controls the loss contribution. Neither controls the other, and all targets/weights are validated even at weight0.

## 4. Derive the local and full reverse

For ordinary CE, dCE/dq[v]=p[v]-1[v=y]. With loss seed s_L and independent direct logit seeds d[b,t,v],

bar q[b,t,v]=s_L*w[b,t]*(p[b,t,v]-1[v=y])+d[b,t,v].

Direct logits seeds may come from another scalar objective; they add, not replace CE. Negative s_L is an admitted reverse seed, though w itself must be nonnegative. Objective weights are treated as fixed supplied constants; this API returns no derivative with respect to them.

Reverse the head:

bar h[b,t,j]=sum_v bar q[b,t,v] O[j,v],

dO[j,v]=sum_b,t h[b,t,j]*bar q[b,t,v],

da[v]=sum_b,t bar q[b,t,v].

The output bank and bias are SHARED across every batch/time position, so these are sums. A second average in reverse would change the derivative. If additional direct hidden-state seeds exist, add them to bar h before recurrent reverse. LSTM direct cell seeds and extra final hidden/cell seeds go to their declared separate inputs. The accepted recurrence returns input seeds bar x, all shared recurrent-bank gradients and initial-state seeds. No hidden detach or parameter update appears.

Reverse gather:

dE_gather[v,d]=sum_(b,t:ids[b,t]=v) bar x[b,t,d].

Repeated token IDs scatter-add, rather than last-write. In untied mode this is dE, and dO is an independent bank. In tied mode O[j,v]=E[v,j], so the output route into E is

dE_output[v,j]=dO[j,v],

dE=dE_gather+dE_output.

This is one node with two outgoing uses: reverse must SUM both incoming sensitivities. One bank with two uses is not two optimizers or two copies updated independently. Diagnostic embedding_routes in the return are explanations, not additional parameter banks to update. There is no optimizer in this package.

## 5. Worked numbers A: underflow is not infinite loss

Let logits=(1000,-1000), target1, weight1. M=1000, e=(1,exp(-2000)), which float64 may store as(1,0). Z=1, CE=0+(1000-(-1000))=2000. The local score seed is(1,-1). Computing -log(0) instead would wrongly turn this representable stable score-gap loss into an infinity.

This does not admit logits=(1e308,-1e308) under our strict contract: the difference overflows before exp/CE. It is an honest numerical refusal, even if the target happens to be the maximum class. Checking an intermediate does not prove all finite-input losses fit float64.

## 6. Worked numbers B: both tied routes are nonzero

Take B=T=D=H=1,V=2, input ID0, E=[[0],[1]], h0=0. Tanh recurrence uses W_x=1,W_h=0,b=atanh(1/2). Thus gathered x=0 and h=1/2. Tied O=E transpose=(0,1), head bias a=(0,-1/2); logits=(0,0), target1,weight1. L=ln2 and bar q=(1/2,-1/2).

Head gives bar h=(1/2)*0+(-1/2)*1=-1/2. Tanh reverse gives bar z=(-1/2)*(1-(1/2)^2)=-3/8. Gather scatters that into row0:

dE_gather=[[-3/8],[0]].

Head dO=h*bar q=(1/4,-1/4), so

dE_output=[[1/4],[-1/4]], dE=[[-1/8],[-1/4]].

Recurrent db=-3/8; dW_x=x*bar z=0,dW_h=h0*bar z=0. Output bias derivative=(1/2,-1/2). The output bias value is chosen at this forward point and remains an independent constant parameter; it is NOT a formula depending on E during differentiation.

A wrong reverse that forgets the output route returns row0=-3/8,row1=0. A wrong reverse that averages the two routes returns(-1/16,-1/8). Neither is the derivative of the declared graph.

## 7. Worked numbers C: equal-valued untied is another graph

Use exactly the same values, but supply independent O=(0,1) with tied=False. Forward logits and loss are unchanged. Now dE=[[-3/8],[0]] and dO=(1/4,-1/4) are SEPARATE gradients. The tangent of a perturbation of E alone does not perturb O. The tied derivative corresponds to simultaneously perturbing E and its transposed output use; therefore it equals dE_untied+dO_untied transpose at this equal-valued point.

This illustrates parameter identity, not a numerical heuristic. If an untied caller hands a transposed view of E, the API takes separate snapshots and still differentiates two independent declared parameters. Only explicit tied=True shares identity.

## 8. Worked numbers D: repeated IDs and supplied weights

Repeat workedB's input twice, target1 both times, W_h=0 and weights(1,2). Both hidden states remain1/2 and both logits remain0. Loss=3ln2. Head/gather paths scale by total weight3, so combined dE=((-3/8),(-3/4)), recurrent db=-9/8 and output bias=(3/2,-3/2).

The recurrent W_h derivative is NOT zero just because W_h's saved value is zero. At step1 h_prev=0, its contribution is0. At step2 h_prev=1/2 and bar z=-3/4, so dW_h=-3/8. This is another shared-bank path distinct from gather repetition. No division byT or by sum_weights occurs inside reverse.

## 9. Worked numbers E: frozen state can still have a loss

One inactive tanh step freezes h0=.4; input embedding could be(2,-1), but recurrence never consumes it. Take O=(1,-1), bias0, target1, weight1. Logits=(.4,-.4), p0=1/(1+exp(-.8)), and bar h=p0*1+(p1-1)*(-1)=2p0, greater than1. This seed travels through the inactive identity into h0. Gather/recurrent-bank gradients are zero, but output-head gradients and initial-state gradient need not be zero.

If instead weight0 with no direct seeds, the CE contributes no derivative. If direct state/final seeds exist, those still propagate. For a three-step inactive LSTM with direct hidden seeds1 each and final hidden seed4, dh0=7; direct cell seeds-2 each and final cell seed5 give dc0=-1. State masks are not loss masks.

## 10. Walk composition.py in source order

1. Imports define the module. `_load` resolves exactly two accepted source paths, hashes them against literal digests, creates uniquely named modules and registers them before execution for dataclass support. On FUTURE ordinary import it executes only their module definitions, not their old test suites. Source preparation did not invoke this loader. This is a tiny source-binding adapter, not a plugin or dynamic training engine. Trusted interpreter/process namespace behavior is assumed; no hostile module-cache or filesystem security claim is made.
2. `_finite`, `_add`, `_mul` check arithmetic results immediately. `_array` requires exact base array/dtype/rank/positive axes/element bound, checks all float entries, then copies. `_shape` forbids broadcasting. `_scalar` accepts only a finite Python float seed, not bool/int/np scalar. These exact admission decisions make examples reconstructable.
3. `_pack` makes immutable shape/dtype/byte snapshots; `_unpack` builds read-only saved views. `_HeadCache` carries only such snapshots and the local trusted module stamp. This does not promise hostile private-cache-forgery resistance, concurrent mutation safety during copying or persistent tapes.
4. `head_loss_forward` copies h,O,a,targets,w. It derives B,T,H,V, checks finite axes, exact bank/target/weight shapes, all target domains and nonnegative weights. Integer targets are not replaced or ignored at weight0.
5. The b,t,v,j loops implement q=a+sum h*O. v is vocabulary coordinate, j hidden coordinate. Every multiply/add is checked. The head is computed at every position, including frozen states.
6. Per row, choose maximum, exponentiate checked shifted scores, sum denominator, and store probabilities. Exponents cannot be positive. For loss, compute log denominator plus checked maximum-minus-target gap; multiply by weight, and add into scalar loss. Zero weight is a valid sum contribution, not mean normalization. Return owned logits and a saved head cache.
7. `head_loss_reverse` validates head cache and scalar loss seed. Required data come from the saved forward. Optional direct logit seeds are exact B,T,V copies; absent seeds are zeros. It allocates fresh dh,dO,da.
8. Its b,t,v loop computes g=s_L*w*(p-onehot)+direct. Add g to bias gradient; each j adds g*O[j,v] into dh and h[j]*g into dO. Additions accumulate shared uses, never overwrite them or average.
9. `_CompositionCache` saves the cell kind/tied identity and the opaque lookup, recurrence and head caches. It stores no mutable caller array. Its nested caches retain the accepted primitives' immutable old state.
10. `compose_forward` validates exact cell label/Boolean tied, owns table, IDs, initial hidden and mask, admits the small composition axes and exact head key set. Tied mode forbids a separate bank and requiresH=D. Non-LSTM initial_c is refused. It calls accepted embedding_forward on the owned table/IDs.
11. Tanh mode requires exactly wx/wh/bias and calls rnn_forward. LSTM calls its modern gate API with initial_c; GRU calls its write/reset-before API. These primitives enforce their recurrent-bank dtype/shape/finiteness and state-mask contracts. Outputs use saved history excluding initial states.
12. Tied mode passes owned table transpose into the head; the head takes its own byte snapshot. Although that is a copied numerical operand, the declared composition cache still records ONE identity via tied=True. Untied mode uses the explicitly supplied independent bank. The result contains loss/logits/states/finals/cell outputs/cache; cell outputs are None for non-LSTM.
13. `compose_reverse` validates matching cache and rejects cell seeds for non-LSTM. It reverses the head once. Optional direct state seeds are copied/shape-checked and checked-added to the head's hidden seed.
14. Dispatch recurrent reverse using the correct full seed signature. LSTM carries direct cell and final hidden/cell seeds; tanh/GRU carry hidden final seeds. No seed is divided or silently detached. Collect old recurrent-bank and initial-state gradients.
15. Reverse lookup using recurrent input seeds. The accepted gather reverse sums repeated IDs. In tied mode transpose the saved head gradient, then checked-add it element by element to the gather gradient. In untied mode return the independent output bank gradient. Integer IDs, targets, weights and masks remain constants.
16. Return fresh banks and diagnostic embedding_routes. The combined embedding is the tied optimizer bank; route arrays are not extra updates. Mutating outputs, input arrays or returned diagnostics after forward/reverse cannot change the saved cache. Concurrent mutation during source/copy operations and hostile private construction remain outside the ordinary trusted contract.

## 11. Independent reference and the new fixed checks

references.py imports no candidate, accepted primitive or backward helper. It seeds every float coordinate before the first step and carries a full derivative vector FORWARD. Gather selects coordinate nodes; recurrence independently spells the tanh/LSTM/write-reset-before equations. Tied heads use the SAME embedding coordinate nodes again; untied heads seed separate output coordinates. A stable shifted-exp/log forward graph builds CE, and the caller's direct/logit/state/final objectives add to that scalar. Extracting its coordinate tangent produces all float bank/initial-state derivatives. There is no reverse sweep. A constant numerical logsumexp shift is valid: its formal derivative cancels, so the reference holds that chosen shift fixed while differentiating the same logsumexp function.

The reference shares the declared graph and floating-point transcendental functions. It is not an exact transcendental proof, production validator or overflow oracle. Its max512-coordinate fixture bound is for small trusted source-defined inputs. An exact Fraction affine-transpose check tests a LINEAR subgraph only; test05 then separately exercises the candidate's direct-logit head reverse. It must not be called a complete rational CE/recurrence reference.

The full Jacobian fixtures have B=2,T=3,V=3,D=H=2, repeatedIDs, signed nonzero initial h/c, all recurrent/head banks, mixed token weights, mask holes and arbitrary direct/final seeds. Six separate groups cover tanh/LSTM/GRU tied/untied graphs. Hand/wrong-rule controls distinguish the tied sum, equal-valued independent banks, missing output route, extra average, weighted sums and inactive loss. Additional schema/resource/overflow/ownership checks exercise explicit contract boundaries.

Default forward-Jacobian tolerances are6e-12 relative/absolute; fixed embedding central-direction diagnostic uses step1e-6 and absolute2e-8. These are prospective thresholds for these finite fixtures, not universal error bounds. The accepted first twenty-three-check outcome (not included in public edition) supplies the finite numerical evidence.

Ordinary practice command, from the workspace root:

```text
/usr/bin/python3 -I -B staging/nn14_sequence_composition/test_composition.py
```

The test explicitly adds its own directory, and composition.py binds the two accepted public modules by path/digest. No installation, download, trainer, RNG or old test replay is part of this command.

## 12. Reconstruction exercises with full solutions

1. **Head shapes.** B2,T3,H2,V3: shapes of h,O,q,a,dO? **Solution:**(2,3,2),(2,3),(2,3,3),(3,),(2,3). Every dO coordinate adds six token-row outer-product uses.
2. **Stable shift.** q=(3,1),target1: write CE without a large positive exponential. **Solution:**M3,Z=1+exp(-2),CE=log(1+exp(-2))+2. p1=exp(-2)/Z. The logit seed with weight1 is(p0,p1-1).
3. **Shift derivative.** Why may the reference hold M constant? **Solution:**logsumexp(q)=M+log sum exp(q-M) for ANY fixed finite M. Choose M from the current point for stable evaluation, then differentiate that equivalent fixed-shift expression. The resulting softmax derivative does not need a separately propagated max derivative.
4. **Underflow.** q=(1000,-1000),y1: what are the implemented loss and limiting score seed? **Solution:**CE2000,p numerically(1,0),seed(1,-1), not -log0. q=(1e308,-1e308) can instead refuse its shifted subtraction.
5. **Weighted seed.** w=.25,s_L=-2,p=(.6,.4),y1, direct=(.1,-.2): find barq. **Solution:**CE route(-.3,.3); add direct ->(-.2,.1). Loss weights are nonnegative; a negative sensitivity seed is legitimate.
6. **No mean.** Three weights(1,1,1) vs(1/3,1/3,1/3): how do derivatives differ? **Solution:**the latter scale the loss route by1/3. Reverse introduces no other scaling. Dividing the final bank again would change the chosen objective.
7. **Gather.** IDs(2,1,2), input seeds(1,2),(3,4),(5,6): dE? **Solution:**row2=(6,8),row1=(3,4),others0. Assignment of the last row2 use would lose(1,2).
8. **Tied head.** O=E transpose, so how does dO map? **Solution:**dE_output[v,j]=dO[j,v]. Transpose changes index labels; it does not average or negate the derivative.
9. **Complete hand tie.** Reconstruct workedB dE. **Solution:**gather row0=-3/8,output rows(1/4,-1/4); total(-1/8,-1/4). Both paths are nonzero and enter one bank.
10. **Untied equality.** Does O=E transpose in values imply tied gradients? **Solution:**no. Independent input coordinates give separate dE and dO, even if the arrays alias at call time. The explicit identity flag defines the graph.
11. **Wrong output route.** What would missing head-to-E return in workedB? **Solution:**(-3/8,0). It differs by(1/4,-1/4), the complete missing output route. Averaging routes is another wrong rule.
12. **Repeat/time sums.** Solve workedD's dWh. **Solution:**first priorh0=0 gives0; second priorh=.5 and dz=-.75 gives-.375. Saved Wh0 does not make dWh0. Combined dE scales by totalweight3 to(-3/8,-3/4).
13. **Inactive state.** Why is initial_h derivative nonzero in workedE? **Solution:**the head reads copied h0 and the weighted CE supplies a seed; inactive recurrence passes that seed through identity. Input/recurrent derivatives vanish, not head/initial derivatives.
14. **All-zero weights.** Is forward loss invalid? **Solution:**not for the explicit weighted SUM: loss0 is defined. A caller-requested mean with zero valid tokens is a separate undefined reduction that must be refused before computing weights.
15. **LSTM extra seeds.** What does final_c_seed influence? **Solution:**the saved cell path and through earlier gate dependencies, including shared banks and initial cell/hidden seeds. It is not added into hidden seed arbitrarily; accepted LSTM reverse carries the two paths separately.
16. **Direct logits and loss.** If loss_seed0 but directlogitseed is nonzero, is reverse zero? **Solution:**no. The direct head objective still propagates into hidden/recurrent/gather and output banks. Zero CE weight cannot erase independent seeds.
17. **Shape tie.** E V×D,hiddenH withH!=D: can this tied head work without another map? **Solution:**no. A projection would define an additional parameter/graph; this package refuses rather than broadcasting or inventing it.
18. **Targets at zero weight.** May target999 be ignored when w0? **Solution:**not under this declared strict API. Every supplied target must be withinV; valid structural padding targets are chosen explicitly.
19. **Gradient ownership.** Which values does reverse use after caller overwrites E/O? **Solution:**immutable saved old gather/recurrent/head snapshots. This is ordinary trusted ownership, not private-object-forgery defense or a concurrent-mutation guarantee.
20. **Study versus checks.** Would passing the23 fixed new groups show delayed-copy learning? **Solution:**no. It would check the declared composition derivative/refusal examples. METHOD defines the separate law/splits/baselines/selections/budget. Its accepted first study records constant predictions, not successful memory; that study and desktop evidence are separate from these composition checks.

## 13. Checkpoint and unfinished destination

Draw the whole graph E->gather->recurrence->head->CE with E also feeding a tied head. Derive both bank routes independently, show why they sum, and reconstruct workedB without the code. Explain every head loop index, every accumulation, what a mask freezes and what a weight scales. Rebuild one nonsquare seeded reference fixture, then identify which checks catch missing paths, extra means and equal-value/identity confusion.

The separate first task study supplies finite negative memory evidence and the educational panels have staged desktop evidence. Successful memory and canonical delivery are separate questions. Stage8 residual vision and image classification baselines remain open; no duplicate vision implementation is added here. The full mathematics/ML/DL roadmap, not this finite package, remains the user's destination.


## Loss does not by itself establish memory

After the head derivation and tied-route examples, read [loss and memory interpretation](INTERPRETATION.md). It constructs seven input-independent logits whose CE falls while argmax stays class 1. These are hypothetical logits, not the uncaptured logits of the actual first study (not included in public edition). Its lower validation loss coexists with constant test predictions; no causal explanation is inferred.
