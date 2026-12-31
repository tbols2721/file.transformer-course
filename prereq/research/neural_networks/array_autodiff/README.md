# An owned array tape for reverse-mode differentiation

Build a small first-order NumPy differentiation engine, then audit its derivatives. This project turns the matrix calculus from the preceding lessons into executable pullbacks. It does not train a model or evaluate generalization.

## Prerequisites

Read [array shapes and storage](../../../lessons/07_scientific_python/061_array_storage_shapes_strides_and_indexing.md), [broadcasting and matrix derivatives](../../../lessons/07_scientific_python/062_broadcasting_reductions_and_matrix_derivatives.md), [floating-point error](../../../lessons/07_scientific_python/063_floating_point_rounding_and_error.md), and [dtype and ownership contracts](../../../lessons/07_scientific_python/064_numpy_dtypes_ownership_and_numerical_contracts.md). Work through the [scalar tape](../autodiff/README.md) and [manual array model](../arrays/README.md). The companion [array reverse-mode chapter](../06_array_reverse_mode.md) develops the derivations before implementation.

A shape lists axis lengths. A rank is the number of axes. A rank-zero array has shape `()` and one scalar value; shape `(1,)` has one axis and is not a scalar under this API. A derivative describes the local change of an output under a small input change. The chain rule combines derivatives along paths through a computation.

## Learning goals

- Translate an indexed derivative into a pullback with an exact input shape.
- Explain why a broadcast pullback sums repeated uses of a parent coordinate.
- Restore reduced axes and divide by the correct count for a mean.
- Accumulate shared edges while keeping successive backward calls independent.
- Distinguish a correct finite-difference comparison from a proof for every input.
- State what copying arrays protects and what this Python interface does not protect.

## Run the project

The existing repository environment supplies NumPy. From the repository root:

```console
.venv/bin/python -B research/neural_networks/array_autodiff/demo.py
.venv/bin/python -B -m unittest discover -s research/neural_networks/array_autodiff -p test_engine.py -v
.venv/bin/python -B research/neural_networks/array_autodiff/verify.py --check
```

The demo prints:

```text
row totals: [14.0, 32.0]
d(sum(seed * row_totals))/dx: [[1.0, 2.0, 3.0], [-1.0, -2.0, -3.0]]
d(sum(seed * row_totals))/db: [-3.0, -3.0, -3.0]
shared x*x+x: 12.0
shared gradient: 7.0
```

Verification succeeds only when all 23 declared tests, all 84 numerical comparison groups, and all five defect controls pass. `--check` also requires exact equality with the saved record, including runtime metadata and source hashes. It resolves the default record beside the script, so it works outside the repository:

```console
cd /tmp
/home/learner/file.oai/.venv/bin/python -B /home/learner/file.oai/research/neural_networks/array_autodiff/verify.py --check
```

To preserve a new observation separately, supply `--output /tmp/array-ad-observed.json`. Running without either flag checks the mathematical gates and writes nothing. A different Python or NumPy version may pass those gates while failing exact replay. Read the difference before replacing evidence. [PROTOCOL.md](PROTOCOL.md) freezes fixtures, tolerances, controls, and scope; REPORT.md (not included in public edition) records actual results.

## Mental model

The tape is an append-only list of evaluated operations. Each record owns a value, remembers earlier parent positions, and holds a *pullback*: a function that converts the output's incoming derivative into contributions for its parents. A `Node` is a handle identifying one position on one tape. It is not an ndarray and performs no arithmetic by itself.

The forward pass computes values. The backward pass starts with an output seed and visits relevant records in reverse order. It adds every contribution into the corresponding parent. If two argument positions refer to the same node, both contributions matter. For `x*x+x`, the three routes contribute `x`, `x`, and `1`, yielding `2*x+1`.

An *adjoint* here is an ndarray with the same shape as its node. Each coordinate tells how a chosen scalar objective changes with that node coordinate. For array output Y and fixed seed G, backward computes the gradient of

`S = sum over all output coordinates of G[index] * Y[index]`.

This is a vector-Jacobian product, abbreviated VJP: the seed contracts the output side of the derivative. We never build the entire Jacobian matrix of all output-by-input partial derivatives. The seed is held constant; it is not a trainable leaf.

## Speaking the language

| Term | Meaning in this project |
| --- | --- |
| Leaf | An input snapshot with no parents; constants also use leaves. |
| Parent edge | One argument position of an operation; repeated positions are retained. |
| Pullback | A local VJP from an incoming output adjoint to parent contributions. |
| Unbroadcast | Sum contributions for every output coordinate that reused one parent coordinate, then restore the parent shape. |
| Reduction | Sum or mean over selected axes. A reduced axis disappears unless `keepdims=True`. |
| Snapshot | A separately owned copy whose value cannot change through caller storage. |
| Scalarization | The scalar `sum(G*Y)` whose gradient a seeded backward call requests. |
| First-order | Backward returns numbers; its operations are not recorded for another derivative. |

## API and ownership contract

Use `Tape()` from `engine.py`. Construct each leaf with a plain `np.ndarray` whose dtype is exactly `np.float64`. Lists, integer arrays, float32 arrays, array subclasses, nonfinite values, and zero-length axes are rejected. Conversion is an explicit caller decision: `np.array(data, dtype=np.float64)`.

`leaf(array)` copies all values, including read-only and noncontiguous inputs. `value(node)` returns a fresh writable copy. Operation results and fixed binary targets are also copied. `backward` copies its seed and returns separately stored arrays. Caller mutation therefore cannot silently change a recorded forward computation or a previous derivative result. These guarantees concern public methods; Python callers can deliberately tamper with private attributes, so this is not an isolation or security boundary. Concurrent graph mutation is outside the contract.

| Method | Admitted operation |
| --- | --- |
| `add(a,b)`, `sub(a,b)`, `mul(a,b)` | NumPy-compatible broadcasting, elementwise arithmetic. Both operands must be nodes on this tape. |
| `neg(x)`, `tanh(x)`, `exp(x)`, `log(x)` | Elementwise functions. Log requires positive values and a finite reciprocal local factor. |
| `sum(x, axis=None, keepdims=False)` | Sum all axes, one axis, or a tuple of distinct axes. |
| `mean(x, axis=None, keepdims=False)` | Same shapes as sum; divide once by the product of reduced axis lengths. |
| `transpose(x)` | Swap the two axes of a rank-two array only. |
| `matmul(a,b)` | `(m,k) @ (k,n) -> (m,n)` only. No vectors or batch axes. |
| `binary_loss(logits, targets)` | Stable coordinatewise binary loss for `(N,1)` logits and exact-shape binary float64 target arrays. Targets are fixed, not nodes. |
| `backward(output, seed=None)` | Return a new dictionary from every node to its adjoint. |

The default seed is one only for scalar shape `()`. A scalar seed can instead be a finite nonboolean Python int/float or a scalar float64 ndarray. Every non-scalar output requires a plain float64 ndarray seed with exactly its shape. A `(2,)` seed for `(2,1)` output is rejected even though ordinary multiplication could accidentally produce `(2,2)`.

Axes are `None`, a nonboolean Python integer, or a tuple of those integers. Negative axes count from the end. Duplicates after normalization fail: rank-three axes `(0,-3)` repeat the same axis. `axis=()` reduces nothing and is an identity for both sum and mean. A scalar accepts `None` and `()`; it rejects explicit axes, deliberately stricter than some NumPy scalar reduction behavior. `keepdims` must be an actual bool.

Backward starts from zeros each time. It propagates only through ancestors of the chosen output, but returns zero arrays for disconnected nodes too. It does not add to a persistent `.grad` field. To combine objectives, build their scalar sum or deliberately add returned gradients outside the tape. Rebuilding a graph with updated leaf arrays is necessary for a parameter update; mutating an old caller array does not update a tape.

## Translation practice

First write the shape equation. Then write the indexed derivative. Finally translate it into the pullback operation.

For Y=A+b with A shape `(2,3)` and b shape `(3,)`, `Y[i,j]=A[i,j]+b[j]`. The output adjoint G has shape `(2,3)`. A coordinate appears once, so `dS/dA[i,j]=G[i,j]`. Each b coordinate appears twice, so `dS/db[j]=G[0,j]+G[1,j]`. Summing axis zero restores `(3,)`. Averaging would define a different derivative.

For A shape `(2,1,3)` and B shape `(1,4,1)`, multiplication produces `(2,4,3)`. Before reducing, contributions are `G*B` to A and `G*A` to B. Restore A by summing axis one with that axis retained. Restore B by summing axes zero and two with both retained. Each B coordinate has six uses; none of those uses can be discarded.

For Y=`mean(X, axis=(0,2))` with X shape `(2,3,4)`, Y has shape `(3,)`. Restore the missing axes of a seed `(3,)` to make `(1,3,1)`, broadcast to `(2,3,4)`, and divide by `2*4=8`. The unreduced length three is not in the denominator.

For Y=A@B with A `(2,3)`, B `(3,4)`, and G `(2,4)`, the pullbacks are `G@B.T` shape `(2,3)` and `A.T@G` shape `(3,4)`. Nonsquare dimensions make incorrect transpose choices visible.

## Worked examples

The executable [demo.py](demo.py) builds X=`[[1,2,3],[4,5,6]]` and b=`[1,2,3]`. Its two row totals are `1+4+9=14` and `4+10+18=32`. Seeding them with `[1,-1]` requests the derivative of `14-32` at these inputs. X's first-row derivative is b and its second-row derivative is minus b. The derivative for each b coordinate sums its two weighted uses: `[1-4,2-5,3-6]=[-3,-3,-3]`. A seed of all ones would request a different scalarization.

The demo then constructs scalar `x*x+x` at x=3. The forward value is 12; backward returns 7. `mul(x,x)` contains two parent-edge slots pointing to the same handle. Converting those slots into a dictionary keyed by parent would lose one, producing 4. The defect control executes that wrong miniature traversal and confirms disagreement with the real tape.

The dense-network graph uses X `(N,d)`, W1 `(h,d)`, b1 `(1,h)`, W2 `(h,1)`, b2 `(1,1)`. It constructs `H=tanh(X@W1.T+b1)` and logits `Z=H@W2+b2`. Stable binary loss is computed coordinatewise as `max(z,0)-z*y+log1p(exp(-abs(z)))`, with derivative `sigmoid(z)-y`. Its final mean divides by N once because the other axis has length one. Extreme logits such as 1000 and -1000 avoid overflow in exponential tails; finite inputs still do not guarantee every possible sum or derivative fits float64.

The [experiment](experiment.py) checks every leaf coordinate in four generic graphs against independent indexed derivatives, the existing scalar tape, and finite differences. It also reconstructs the four manual-array-network fixtures using only this tape's operations. Those network comparisons cover all 44 parameter coordinates across the fixtures, and check a single update, row reversal, and duplicated-batch mean invariance. The generic graphs cover 46 fixture leaf coordinates. Counts describe coverage, not statistical trials.

## Exercises

1. X has shape `(2,3)` and b has shape `(3,)`. With output `sum(X+b)`, predict both leaf adjoint shapes and every value.
2. Replace that sum with mean. Which factor changes? Explain why a broadcast mean is still not the general unbroadcast rule.
3. For `(2,1,3)*(1,4,1)`, list the axes reduced in each parent pullback, and count the uses of each parent coordinate.
4. With X `(2,3,4)`, compute the output and seed shapes for `mean(X, axis=(-1,0), keepdims=True)`. Give the derivative at each input coordinate for seed values `[2,-1,4]` along the surviving axis.
5. Predict `mean(s,axis=())`, its shape, and its gradient when s is a scalar 7. Explain why `axis=0` is rejected here.
6. Why must a `(2,1)` output reject a `(2,)` seed? Give the accidental broadcast shape and identify the missing question about the intended scalar objective.
7. Compute the derivative of `(x*x+x)*(x*x+x)+(x*x+x)` at x=3. Trace why shared nodes must accumulate contributions before their pullback runs.
8. Build A `(2,3)` and B `(3,4)`. Write the two matmul pullback shapes. Show why `G@B` cannot be used for A in this case.
9. A caller creates a leaf from an array, changes the original array, and changes an array returned by `value`. Predict what a later backward pass differentiates. Explain how to evaluate at new parameters.
10. Compute the output and logit derivative for binary targets 0 and 1 at logits 1000 and -1000. State what happens to sufficiently small exponential tails.
11. Why do central finite differences use the actual representable span rather than blindly dividing by `2*h`? Name a stencil the verifier must reject and one reason a passing comparison is not a universal proof.
12. After `backward(loss)` succeeds, another call with a huge seed overflows. What must a third ordinary call return? Explain why this does not provide higher-order derivatives.

## Worked solutions

1. X's adjoint is a `(2,3)` array of ones. b's adjoint has shape `(3,)` and every coordinate is 2, the sum of its two row uses.
2. Mean divides the entire scalar sum by 6. X's entries become 1/6; b's entries become 2/6=1/3. The mean factor belongs to the output reduction. Unbroadcast still sums the two weighted contributions for each b coordinate; replacing that sum with another mean would divide by two incorrectly.
3. For A `(2,1,3)`, sum axis one and keep it, because every A coordinate was used four times. For B `(1,4,1)`, sum axes zero and two and keep them, because every B coordinate was used `2*3=6` times. Form `G*B` and `G*A` before these sums.
4. Negative axis -1 normalizes to 2. Output and seed both have shape `(1,3,1)`. The derivative is constant along reduced axes; at surviving indices 0, 1, 2 it is respectively 2/8, -1/8, and 4/8. There are eight contributing input coordinates per output coordinate.
5. No axes are reduced, so the output is scalar 7 with shape `()` and gradient 1. Rank zero has no axis zero under this project's explicit axis contract. `axis=None` is also valid and reduces the empty set of actual axes.
6. Right alignment treats the output's last axis of length one and the seed's axis of length two as broadcastable, creating `(2,2)`. This neither pairs one seed with each output row nor states which scalarization was intended. An exact `(2,1)` seed makes that pairing explicit.
7. Let q=x*x+x. At x=3, q=12 and dq/dx=7. For q*q+q, the derivative with respect to q is 25, so the derivative with respect to x is 175. Reverse order first gathers both multiplication paths and the direct addition into q's adjoint, then propagates that total through q's own graph.
8. `G@B.T` is `(2,4)@(4,3) -> (2,3)`. `A.T@G` is `(3,2)@(2,4) -> (3,4)`. `G@B` attempts `(2,4)@(3,4)` and fails because the contracted dimensions 4 and 3 differ.
9. It differentiates the original snapshot. Both caller storage and returned value storage are separate from recorded arrays. Create a new tape and new leaves from the updated arrays to evaluate the new parameter point.
10. At z=1000, y=0 gives loss approximately 1000 and derivative approximately 1; y=1 gives approximately 0 and 0. At z=-1000, y=0 gives approximately 0 and 0; y=1 gives approximately 1000 and -1. The implementation permits underflow to zero in exponential tails. These are floating-point approximations of smooth real-valued formulas.
11. Stored `x+h` and `x-h` need not lie exactly h from x, so the quotient must use their actual difference. If a large x swallows h so an endpoint equals x, reject the stencil. Finite-difference error combines rounding and truncation; a finite fixture set cannot establish all shapes, values, or local rules universally.
12. It must return the original finite gradient again. A failed call does not mutate the tape or retain partly accumulated gradients. Returned gradients are numeric arrays, and backward arithmetic is not recorded as a differentiable graph, so calling backward does not create a Hessian computation.

## Checkpoint

Before extending the operation set, derive the proposed pullback in coordinates and verify its parent shapes. Be able to explain the demo's five lines, the mean divisor 8, the two matmul transposes, and the repeated-edge gradient 7 without running code. Run the contract tests and the full saved replay from an unrelated working directory. A passing run establishes this declared finite contract and fixture evidence, not a general NumPy replacement.

## Limits and sources

This is CPU float64, eager, first-order AD. There is no GPU, mixed precision, arbitrary indexing or reshape, vector/batched matmul, higher-order tape, optimizer, training study, performance study, or real-data evaluation. Internal arrays are retained for the tape lifetime; no memory optimization is claimed. Overflow or nonfinite values fail, while underflow is allowed. Even positive finite log inputs can fail if their reciprocal derivative overflows. Floating-point arithmetic differentiates the chosen real-valued primitives approximately; it does not differentiate the discontinuous machine-rounding map.

NumPy's primary documentation defines the array semantics used here: [broadcasting rules](https://numpy.org/doc/stable/user/basics.broadcasting.html), [sum and reduced axes](https://numpy.org/doc/stable/reference/generated/numpy.sum.html), [matrix multiplication](https://numpy.org/doc/stable/reference/generated/numpy.matmul.html), and [copies and views](https://numpy.org/doc/stable/user/basics.copies.html). The public tape deliberately admits only the subset stated in [PROTOCOL.md](PROTOCOL.md). Its mathematical pullbacks are derived in the course and tested here; NumPy itself does not provide this tape.
