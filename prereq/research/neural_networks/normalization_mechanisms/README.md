# Standalone normalization source bridge

> **NN11 normalization and state.** Read the declared groups, complete reverse rule and state conventions, then use the four designed desktop panels. The linked standalone Python core has bounded implementation evidence; the panels evaluate hand-sized JavaScript examples and perform no Python fitting, training or study.

[NN11 chapter](../11_normalization_and_state.md) · [Code guide](README.md) · [Ten worked examples](HAND_EXAMPLES.md) · [24 exercises](EXERCISES.md) · [Full solutions](SOLUTIONS.md) · [Book contents](#contents)

[NN09 forward/reverse](../09_trainable_deep_dense_networks.md) · [NN10 regularization](../10_regularization_dropout_and_stopping.md) · Actual generic Python core (not included in public edition)

<details><summary>Historical source and evidence</summary>

<a data-original-source href="../staging/nn11_normalization_development/CODE_GUIDE.md">Exact historical source</a> · <a data-original-source href="../staging/nn11_normalization_ui/UI_HANDOFF.json">Historical staged UI handoff (preserved snapshot)</a>

</details>

Read the [NN11 tutorial](../11_normalization_and_state.md), [ten hand examples](HAND_EXAMPLES.md) and source API boundary (not included in public edition) before the standalone module (not included in public edition). Compare its explicit input, owned-cache and state contracts with the equations below.

<details><summary>Dated implementation input snapshot</summary>

INPUTS_BEFORE.json (not included in public edition) binds the dated source input. The preserved source contains the two narrowly reviewed preset/reset repairs.

</details>

This new module proposes a stronger local owned-cache/state contract than the existing Transformer normalizer. It edits no Transformer, NN09 trainer or feature-pipeline source and transfers no original ownership. No convolution, RMS, masked/grouped/distributed variant, trainer/optimizer/sampler hook, stochastic data, UI or empirical comparison is included.

## Explicit input boundary

Learners supply exact base NumPy ndarrays with dtype float64, nonzero rank and every dimension nonempty. Strided arrays may be accepted through explicit copied C-order values. Complex, masked/subclass/object/integer/float32 arrays and nonfinite values refuse; no implicit core conversion. The learner can independently construct ordinary arrays using `np.array(...,dtype=np.float64)` for ordinary local exploration. Gamma/beta are exact base float64 arrays of shape(D,); group width is n. Epsilon is a positive finite base Python float; rho is a finite base float in[0,1). Zero/signed entries are valid. Generic APIs consult no approved fixture manifest or agent permission gate.

Implementation uses centered squared deviations, divisor n and inside-root epsilon. Finite means, centered entries, squares, variance, divisor, normalized/affine results and derivatives are checked. NumPy overflow/invalid/divide exceptions become `NormalizationError('range',operation,...)`. Rounded zero variance on nonconstant raw groups refuses. Accepted constant/singleton groups use their identical raw value as mu so their c/h are exactly zero; mean arithmetic must still be finite before that canonicalization. Tiny nonzero values can still round under this policy; it is not an all-range precision/bit-invariance guarantee. No clipping, imaginary variance repair, fallback precision or sampled retry occurs.

`NormalizationError` has stable `code` and public `operation`; incidental prose is not an oracle. Codes are `type,shape,domain,range,ownership,mismatch,stale,limit,serialization`. Cache/state matching and atomicity are ordinary trusted-interpreter invariants, not hostile-Python containment or provenance authentication.

## Pure maps and owned cache

| Prepared call | Proposed return/layout |
| --- | --- |
| `group_forward(x,gamma,beta,epsilon)` | x/gamma/beta(n,),returns(y,cache),one group,per-coordinate affine |
| `group_backward(g,cache)` | Matching g(n,),returns(dx,dgamma,dbeta),no parameter reuse axes |
| `group_jacobians(cache)` | Detached core J and affine K=diag(gamma)J |
| `group_jvp(direction,cache)` | Detached K*direction,not a reverse adjoint |
| `layer_norm_forward(x,gamma,beta,epsilon)` | x(...,D),last-axis groups,returns(y,cache) |
| `layer_norm_backward(g,cache)` | Input reverse and affine sums over every leading axis; for x(D,)no reuse sum |
| `batch_norm_train_forward(x,gamma,beta,epsilon)` | Functional x(B,D),axis0 groups,returns(y,cache); B1 defined; no buffers |
| `batch_norm_train_backward(g,cache)` | Matching dense training reverse; affine sums over rows |
| `cache_values(cache)` | Detached copies of x,gamma,beta,mu,c,v,s,h for reading; no private storage/owner escape |

`_forward` validates inputs, computes all finite moments/results locally, then registers a frozen Cache identity. Private stored arrays independently copy x/gamma/beta/moments and are readonly. Returned y and cache diagnostics own separate copies. The existing forward caller can mutate input or gains after this proposed forward without changing this new cache's captured function; the old Transformer still has its documented matching no-mutation contract.

`_backward` first validates actual owned matching cache/kind/metadata, then finite g with its original shape. It formsu=g*gamma,subtracts the group mean term and h*mean(u*h),then divides by s. The gain/shift derivatives use g*h and g, with parameter-reuse sums distinct from group means. No extra objective division. Returned derivatives and Jacobian/JVP arrays detach from cache/input/other results. Future ownership/storage tests must inspect memory sharing and mutations; equality alone is insufficient.

## Local owned dense-BN state

| Prepared call | Proposed transition/meaning |
| --- | --- |
| `bn_create(layer_id,width,epsilon,rho)` | New owned layer and accepted mean0,var1,count0 state; equal names can create separate realms |
| `bn_train_forward(layer,state,x,gamma,beta)` | Current accepted owned state; matching(B,D); no buffer/count update; cache binds actual layer/base-state identities |
| `bn_propose(layer,state,cache)` | Matching stateful train cache only,B>=2; local correctedBv/(B−1),EMA,count+1; accepted state unchanged |
| `proposal_values(layer,state,proposal)` | Detached tuple-valued proposal diagnostics; actual proposal/base matching |
| `bn_commit(layer,state,proposal)` | Validate actual current base and matching owned proposal,then return fresh accepted state identity |
| `bn_reject(layer,state,proposal)` | Discard matching pending proposal,return same accepted state/count |
| `bn_state_values(layer,state)` | Detached tuple-valued diagnostics for owned state,including historical states |
| `bn_snapshot(layer,state)` | Current accepted state to bounded canonical16KiB bytes |
| `bn_restore(layer,wire)` | Validate typed canonical configuration/scalars,then explicitly install fresh owned accepted state; stale pending bases remain invalid |
| `bn_inference_forward(layer,state,x,gamma,beta)` | Current matching state,count>=1; fixed stored moments, no proposal/update |
| `bn_inference_backward(g,cache)` | Reverse of the captured fixed-statistics map,dx=g*gamma/s; affine row sums |

The configuration binds layer ID,width,epsilon,rho,axis,forward divisor,corrected estimator,rho meaning and fixed inference policy. Runtime/source bindings belong to the future evidence receipt. The wire has exact format/configuration/mean/variance/count fields, finite canonical float hex, base integer count0..2^31−1, nonnegative variance, countzero numeric initial0/1 values, sorted compact ASCII JSON and one newline. Duplicate/unknown/missing/noncanonical/bad-type/incompatible fields refuse. No pickle/eval or external allowlist. A valid compatible declared checkpoint restores without privileged approval; it is not proof of collection truth or a whole trainer continuation.

Only accepted local commit/restore changes the accepted pointer. Proposal registration and rejection are separately visible pending-state bookkeeping, not buffer calibration. Old current-state/proposal reuse after commit/restore refuses by actual identity. Functional BN caches lack a bound layer/base state and cannot drive an owned proposal; inference caches cannot be proposed as training updates. B1 functional forward/reverse is valid,while corrected proposals refuse before registration. Countzero inference refuses; one-row fixed inference is valid after a positive accepted count.

An inference cache owns the fixed moments/gains used at its forward. Later buffer commits do not silently replace that captured function during its reverse. The forward itself requires current accepted state. This isolated module does not claim atomicity with an optimizer/sampler or enforcement of external train/held provenance. A caller can label held values as a training call; preventing that scientific leakage needs a separate data/custody protocol. The tested obligation planned here is that inference/diagnostics never update buffers and that inference caches cannot enter proposal/commit paths.

## Readable unexecuted learner sketch

This unregistered source sketch uses real prepared signatures but has no fixture/stdout/run claim. It is intentionally `python-stage`.

```python-stage
import numpy as np
from normalization import (bn_create, bn_train_forward, bn_propose,
                           bn_commit, bn_inference_forward)
layer, state = bn_create('hand_state', 1, 0.5, 0.5)
x = np.array([[1.0], [3.0]], dtype=np.float64)
gamma = np.array([1.0], dtype=np.float64)
beta = np.array([0.0], dtype=np.float64)
y, cache = bn_train_forward(layer, state, x, gamma, beta)
proposal = bn_propose(layer, state, cache)
state = bn_commit(layer, state, proposal)
query = np.array([[5.0]], dtype=np.float64)
y_query, query_cache = bn_inference_forward(layer, state, query, gamma, beta)
```

At this first committed state the running mean/variance are1,3/2. The source H08 final query2/sqrt(21) requires the second accepted batch(5,9); do not assign that two-step result to this one-step sketch. HAND_EXPECTATIONS.md (not included in public edition) supplies formulas; DEVELOPMENT_PROTOCOL.md (not included in public edition) records the standalone implementation protocol. This learner sketch has not been executed or registered as an output fixture.

<details><summary>Historical implementation records</summary>

RELEASE.md (not included in public edition) and HANDOFF.md (not included in public edition) preserve the bounded implementation record.

</details>

<!-- NN11-PUBLICATION-NUMERIC-APPENDIX-BEGIN -->
## Publication teaching appendix: the same formula can have different finite evaluation paths

**Added teaching note, separately removable.** This appendix explains the JavaScript geometry helper's source amendment. It leaves the full historical Python code guide above unchanged. The exact amended helper `1964367e…` now has independent staged joint closure (not included in public edition) with semantic receipt (not included in public edition), accepted by Main. That closure combines the reviewed source delta and targeted checks with the earlier finite desktop evidence; it is not exhaustive continuous-domain, universal-precision or canonical publication acceptance. This new teaching appendix still requires independent publication conversion/source review. No new panel, preset, control, Python example execution or accuracy guarantee is introduced here.

### First distinguish the equation from its arithmetic

For one nonconstant group, let $\mu$ be the mean, $c=x-\mu\mathbf{1}$ the centered input, $v=\frac{1}{n}\sum_i c_i^2$ the population variance, and $s=\sqrt{v+\epsilon}$ with $\epsilon>0$. For the normalization map $h=c/s$ before learned gain and shift, the Jacobian's eigenvalue along the centered input direction is

$$\lambda_{\mathrm{radial}}=\frac{\epsilon}{s^3}
=\frac{\epsilon}{v+\epsilon}\frac{1}{s}.$$

The second equality uses $s^2=v+\epsilon$ in real arithmetic. An eigenvalue here tells how a small perturbation along that direction is scaled. The source's `eigenGeometry` reports this normalization geometry; it is not a claim about every affine gain choice or an end-to-end trained network. The original helper archive (not included in public edition) (`04d34211…`, function `eigenGeometry`) multiplies the three stored scales first. The amended helper (not included in public edition) (`1964367e…`, same function) evaluates `(epsilon/(v+epsilon))/s`. Read the literal source diff (not included in public edition) and original-author explanation (not included in public edition).

Binary64 has finite range and rounds intermediate results. A real-arithmetic identity therefore does not establish identical floating-point outputs: rounding the stored square root need not reproduce $v+\epsilon$ when squared, and an intermediate product may become zero even when the final analytic result is finite. Changing evaluation order here avoids forming the problematic cube; it does not prove a universal relative-error bound.

### A tiny continuous-API example, not a selector preset

Consider group shape `(2,)`, $x=(-10^{-125},10^{-125})$, $\gamma=(1,1)$, $\beta=(0,0)$, $\epsilon=10^{-250}$ and reverse seed $g=(0,0)$. The decimals specify the public helper's ordinary binary64 input numbers; the following hand algebra idealizes the printed decimals as exact real values. The mean is zero, $c=x$, $v=10^{-250}$, and $s=\sqrt{2}\,10^{-125}$. Consequently

$$s^3=2\sqrt{2}\,10^{-375},\qquad
\lambda_{\mathrm{radial}}=\frac{10^{125}}{2\sqrt{2}},\qquad
\frac{\epsilon}{v+\epsilon}=\frac12.$$

The cube is smaller than half the smallest positive binary64 subnormal. Forming that cube first rounds it to zero, so the original division produces positive infinity. In the amended order the intermediate ratio is approximately $1/2$, then division by the approximately $\sqrt{2}\,10^{-125}$ scale produces a finite value. The zero reverse seed avoids attributing a separate large-gradient overflow to this geometry example. For this two-element group the mean direction has eigenvalue zero and the centered direction is the one radial direction; there are no other orthogonal centered directions. The independent source-derived finding UI-SOURCE-06 (not included in public edition) gives the exact input, source locators and reasoning; it explicitly did **not** execute the witness. The original author's frozen targeted input (not included in public edition) records the hand formula and its declared relative tolerance `2e-15`.

The original author's repository-root receipt (not included in public edition) and external-directory receipt (not included in public edition) each report the amended radial value `3.535533905932737e124`, scale `1.4142135623730952e-125`, eight checks, two numerical comparisons and two targeted refusals. These are **attributed author-run observations**, not computations performed by this publication author or independent acceptance. Their amendment receipt (not included in public edition) binds helper, test and input bytes. The selected desktop presets remain unchanged; this fresh continuous-API example is not a new preset or evidence that the finite selector grid covers every legal continuous value.

### Refusal and accuracy are separate obligations

The amended helper also checks returned numeric geometry fields with `Number.isFinite` and refuses a nonfinite result with `unsupported nonfinite geometry output`. Its two deliberately modified-result witnesses exercise this affected output guard, not ordinary fresh-result ownership. A finite returned number can still have rounding error, underflow to zero, cancellation or an unsuitable scale for a later calculation. The guard reports an unsupported nonfinite output; it does not certify derivative accuracy, conditioning, all continuous cases, Python/JavaScript numerical equivalence, or training benefit. The independent staged closure (not included in public edition) reports eight assertions, two independently checked numerical comparisons and two guard refusals for this source delta. Those checks belong to that reviewer, not this publication author; the original author-run observations above retain their attribution. Exact publication conversion/source review and Main's final integration/desktop/publication decisions remain required.
<!-- NN11-PUBLICATION-NUMERIC-APPENDIX-END -->
