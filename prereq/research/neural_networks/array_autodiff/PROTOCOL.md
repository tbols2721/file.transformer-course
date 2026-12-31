# Array reverse-mode verification protocol — version 1

Declared on 2026-10-04 before this project's numerical comparisons run. Implementation tests may expose defects that require repair; record those repairs without choosing new fixtures, tolerances, or gates to conceal failed results. This project extends the scalar tape to owned float64 arrays; it is not a training, performance, or generalization experiment.

## Public contract

`engine.Tape()` owns its graph. `leaf` accepts only plain finite float64 ndarrays, including scalar shape `()`, with no zero-length axes. It snapshots caller storage. Nodes belong to one tape; invalid or foreign handles fail. `value(node)` returns an independent writable copy. Private implementation attributes are not a security boundary against hostile Python introspection.

Operations: broadcasting elementwise add/subtract/multiply, negation, tanh, exp, log; sum and mean over specified axes; rank-two transpose; rank-two matrix multiplication; stable elementwise binary cross-entropy from rank-two one-column logits and exact-shape fixed numeric binary targets. All operands of ordinary graph operations are nodes; constants must be explicit leaves. Fixed targets are copied and not differentiated.

Axes may be None, one nonboolean Python integer, or a tuple of such integers. Negative axes normalize by rank; duplicates after normalization and out-of-range axes fail. Empty tuple means identity reduction. For a scalar, None and () are valid and explicit axes are rejected. `keepdims` must be an actual bool. Mean divides by the product of reduced axis lengths once. No rank-one/batched matmul, implicit dtype conversion, empty arrays, arbitrary reshape/indexing, or higher-order AD is admitted.

`backward(output, seed=None)` returns a new dictionary from every tape node to its independently stored float64 adjoint. Only ancestors of output propagate; other nodes have zero adjoints. Repeated calls do not accumulate or modify tape state. The seed can be omitted only for shape(), where it is one. Explicit scalar seeds are finite nonboolean Python int/float or scalar float64 ndarray. Non-scalar outputs require a plain float64 ndarray with exactly the output shape; seed broadcasting is rejected. Results are gradients of the scalarization sum(seed*output) with the supplied seed held fixed.

Forward values and stored elementwise local factors must be finite. Backward contributions and accumulated adjoints must be finite and have exact parent shapes. Overflow, invalid operations, invalid log domains, and shape errors fail clearly. Underflow may round stable exponential tails to zero. Failed forward operations append no node. Forward and backward operations preserve caller values and previous returned gradients.

## Generic graph fixtures

Use these four deterministic graphs. All specified arrays use C-order float64 values. Every leaf coordinate is compared, not sampled.

1. **shared_tanh_square:** X shape(2,3), values `[1,-2,0.5,0.25,1.5,-1]`; b shape(3,), `[0.2,-0.3,0.4]`; scalar s=1.25. H=tanh((X+b)*s), output=mean(H*H), scalar seed one. Ten leaf coordinates.
2. **rank3_broadcast:** A shape(2,1,3), `[1,-2,3,0.5,4,-1]`; B shape(1,4,1), `[0.25,1,-0.5,2]`; scalar c=-0.2. T=tanh(A*B+c), output=sum(T,axis=(0,2)), shape(4,), seed `[1,-2,0.5,3]`. Eleven leaf coordinates.
3. **nonsquare_matmul_mean:** A shape(2,3), `[1,-2,0.5,0.25,1.5,-1]`; B shape(3,4), `[0.2,-0.5,1,0.3,0.7,0.4,-0.6,1.2,-0.8,0.9,0.1,-0.2]`; bias shape(1,4), `[0.1,-0.2,0.3,-0.4]`. Output=mean(A@B+bias,axis=1,keepdims=True), shape(2,1), seed `[[2],[-1]]`. Twenty-two leaf coordinates.
4. **elementary_chain:** x shape(3,), `[-0.8,0.3,1.1]`; output=sum(log(exp(x))-(-x)+x*x), scalar seed one. Three leaf coordinates.

Independent Python/math indexed expressions provide values and manually derived leaf gradients. A graph built solely from the existing scalar tape primitives supplies an additional scalarized objective and gradients. Fixed central finite differences of the separate Python/math objective use requested h=1e-5, actual representable upper-minus-lower span, and reject collapsed/nonfinite stencils. Record midpoint shift and half-step asymmetry.

Each graph has seven comparison groups: output values against the indexed expression; scalarized objective against scalar AD; leaf gradients against manual derivatives, scalar AD, and finite differences; repeated backward gradients; and doubled-seed gradients. Four graphs give 28 groups and 46 distinct fixture leaf coordinates.

## Existing dense-network fixtures

Reuse the four exact fixture definitions and Python-random initialization from `../arrays/PROTOCOL.md`: d1_h2_seed2, d2_h3_seed7, d3_h2_seed19, and singleton_d2_h3_seed7. These cover 44 parameter coordinates. Construct this project's dense graph from matmul, transpose, bias additions, tanh, stable binary loss, and mean. Do not call manual forward/backward code inside this graph.

Each fixture has fourteen groups: loss/logits/parameter-gradient against the manual array model; loss/gradient against the manual scalar model; loss/logits/gradient against scalar AD; parameter gradient against the existing separate Python/math finite-difference objective; one update at rate 0.5 against the manual array step; duplicated-batch loss/gradient; and reversed-row-order loss/gradient. Four fixtures give 56 groups. The existing reference implementations and their source hashes are included in provenance.

## Tolerances and wrong controls

An ordinary coordinate passes when `abs(actual-reference) <= 1e-12 + 1e-10*max(abs(actual),abs(reference))`. Finite differences use absolute allowance 1e-8 plus relative allowance 1e-5. Every coordinate must pass; nonfinite discrepancies or allowances fail. Report maximum absolute/scaled error, worst scaled coordinate, and coordinate count. No epsilon sweep, seed change, or tolerance selection is allowed after seeing results.

Detect all five defects: average rather than sum the six broadcast reuses of B in the rank3 graph; drop one repeated-parent edge in x*x+x at scalar x=3 (wrong gradient 4 instead of 7); use the missing transpose in a nonsquare matmul pullback (required shape error); average the already averaged matmul gradient a second time (divide by 4); and accept a rank-one seed for a shape(2,1) output (required public API rejection, despite an accidental (2,2) broadcast being possible). These are sensitivity controls, not candidate implementations.

## Gate and reproducibility

Pass every declared unit test without skips, all 84 numerical groups (28 generic + 56 network), and all five wrong controls. Counts are checks, not independent statistical trials. Source-hashed JSON includes complete fixtures/reference results, finite-difference estimates and geometry, comparison metrics, wrong controls, the exact test inventory, and Python/NumPy/platform metadata. The verifier writes only with explicit --output; --check reruns and compares the full deterministic record. Exact equality is scoped to this runtime and sources, while the mathematical gates use their declared tolerances.

The graph is eager, CPU float64, and first-order. Backward computes numeric arrays without recording another graph. There is no optimizer, training study, GPU, mixed precision, performance benchmark, compiled graph, checkpointing, real-data evaluation, or guarantee for every possible finite input. Algebraically equivalent floating-point implementations need not be bitwise equal. The numerical derivatives represent the chosen real-valued primitives evaluated with float64 arithmetic; they are not a derivative of the discrete rounding map.
