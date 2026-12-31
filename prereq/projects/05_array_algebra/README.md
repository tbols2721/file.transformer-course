# Exact array storage and derivative project

An array operation acts on indexed values, but an implementation also has to say where those values are stored. This project connects those two descriptions. You will inspect shapes and strides, construct views, reduce axes, multiply matrices, and verify reverse derivative rules with exact rational arithmetic. The recorded experiment tests mathematical identities without floating-point tolerances.

Read linear algebra through 030, Python through 036 and 059–060, and scientific-array lessons [061](../../lessons/07_scientific_python/061_array_storage_shapes_strides_and_indexing.md) and [062](../../lessons/07_scientific_python/062_broadcasting_reductions_and_matrix_derivatives.md). Calculus through 046 supplies the derivative interpretation. This is a transparent standard-library reference. The separate NumPy implementation remains necessary for the course's actual vectorized-array work; this project does not establish its behavior or performance.

## Start from the mathematical question

Suppose a row of three parameters is added to every row of a two-by-three matrix. In forward evaluation, each parameter is reused twice. In reverse differentiation, its derivative receives two contributions. Copying the first row's derivative loses a path; dividing their sum by two changes the objective unless an averaging operation really occurred. The derivative rule follows from which input index supplied each output, not from a preference for sums or means.

A second question concerns a matrix product C=AB. With upstream derivative G having C's shape, the pullbacks are GBᵀ and AᵀG. Reading those formulas is only the beginning: which array dimensions must agree, what happens when an inner axis has length zero, and what exact scalar identity do the formulas satisfy? The fixture below gives each question a checkable answer.

## Run the fixed experiment

From the course root, run:

```bash
uv run --offline python projects/05_array_algebra/test_arrays.py
uv run --offline python projects/05_array_algebra/experiment.py --check
```

The first command runs the unit and evidence checks. The second recomputes the declared experiment and compares it with the saved result without replacing that file. Running the experiment without `--check` prints a fresh JSON record to standard output. It does not silently overwrite the existing evidence.

Read the [protocol](PROTOCOL.md) before the observed report (not included in public edition). results.json (not included in this public edition) contains every comparison and control, with runtime and source identifiers. A source or runtime mismatch is a provenance difference to investigate; the check deliberately does not erase it by regenerating evidence automatically.

## Four fields describe a view

The [implementation](arrays.py) uses the record `(shape, strides, offset, buffer)`. Each field is immutable: the record, shape, strides, and buffer are tuples, and numerical entries are `Fraction` objects. Construction copies numerical values from a caller's list into a rational tuple. Later modification of that list cannot change the constructed array.

`shape=(2,3)` means two choices on axis zero and three on axis one. `strides=(3,1)` means advancing the first coordinate by one moves three buffer entries, while advancing the second moves one. These are **element strides**, not byte counts. This buffer is a Python tuple of references to rational objects, not a compact fixed-width numerical byte buffer. The implementation makes no claim that each rational occupies one constant number of bytes.

For `offset=0`, index `(i,j)` reads buffer position `3*i+j`. A transpose changes the shape to `(3,2)` and strides to `(1,3)`, reusing the same buffer tuple. Its logical row-major sequence is therefore 1,4,2,5,3,6 when the original sequence is 1,2,3,4,5,6. The buffer's physical order did not change; the coordinate interpretation did.

The record's offset permits a view that starts inside a larger buffer. For example, shape `(2,2)`, strides `(4,2)`, and offset one select positions 1,3,5,7. Validation checks that the largest reachable buffer position exists. Because this project's strides are nonnegative, that largest position is `offset + sum((length-1)*stride)` whenever at least one element exists. An empty view has no reachable element; its separate offset rule permits a position from zero through the buffer length inclusive.

These are intentionally limited views. Negative strides and mutable buffers are unsupported. A broadcast view may map several logical coordinates to the same rational buffer entry, but no operation can assign through that view. This avoids an ambiguous repeated-write policy without pretending that a general numerical library has no aliasing concerns.

## Read the public operations by their contracts

`make(shape, values)` accepts a shape tuple and exactly the required number of integers or Fractions. Booleans and floats are rejected even when they happen to represent zero or one. The purpose is to preserve an explicit exact-arithmetic contract. `shape_size(())` is one: an array with no axes contains one scalar. A shape with any zero axis has zero elements.

`indices(shape)` enumerates valid coordinate tuples in logical row-major order. It gives one empty coordinate for a scalar and no coordinates when any axis is empty. `get(array, index)` checks the full coordinate before reading storage. Negative indices are rejected in this small API, so do not assume NumPy's index normalization rules apply here.

`values(array)` returns the logical row-major values. `materialize(array)` constructs contiguous storage in that order. `reshape(array, shape)` always uses those logical values to create a new contiguous representation with the same number of entries. It does not promise a zero-copy reshape. That declared policy makes reshaping a transpose unambiguous.

`transpose(array, axes)` permutes axes and their strides together. The default reverses the axis sequence. For three axes, a supplied permutation is not generally its own inverse: find where each original axis moved before undoing it. The implementation validates the complete permutation, including rejection of booleans used as axis numbers.

`broadcast_shape(left, right)` aligns axes from the end. Equal lengths are compatible; otherwise a length-one side may expand to the other length. This is not always the numerical maximum: lengths zero and one produce zero. `broadcast_to(array, target_shape)` requires that the target is an expansion of that input, then uses zero strides for repeated coordinates. `add` and `multiply` apply these rules and construct newly materialized results.

`sum_axes` and `mean_axes` accept a tuple of distinct nonnegative axis numbers. `keepdims=True` retains reduced axes with length one; otherwise they are removed. An empty axis tuple reduces nothing, so the mean divisor is the empty product one. For a reduction containing a zero-length axis, sum produces zero at each retained coordinate, while mean raises `ValueError` because its denominator is zero. An empty retained output and an empty reduction domain are different situations: reducing the length-two axis of shape `(2,0,3)` leaves shape `(0,3)` and requires no division by zero.

`matmul` requires two matrices, with precisely matching inner dimensions. It does not silently promote vectors or broadcast leading batch axes. `inner` requires identical shapes and sums coordinatewise products; it never broadcasts. These restrictive contracts help identify accidental shape changes before an arithmetic result hides them.

## Explain the reverse rules

`broadcast_pullback(gradient, source_shape)` builds one total for each source coordinate. It visits each output coordinate, maps it to the source coordinate used in forward evaluation, and adds the upstream value into that source total. A missing leading input axis and an expanded length-one axis both send several coordinates to one total.

For a source row `(10,20,30)` and output gradient rows `(1,2,3)` and `(4,5,6)`, the source derivative is `(5,7,9)`. The forward and reverse inner products both equal 460. This checks the identity `inner(broadcast(b),G)=inner(b,broadcast_pullback(G))`. It is the finite-dimensional adjoint relation from lesson 062, not a statistical averaging argument.

An empty output has no derivative contributions. Broadcasting a source of shape `(1,3)` to `(0,3)` therefore pulls an empty gradient back to three zeros, not to an empty source gradient. The derivative's shape belongs to the input being differentiated. Shape validation and numerical comparison answer different questions.

These derivative routines treat logical input entries as the coordinates of their mathematical arguments. They do not automatically differentiate the construction of an arbitrary view. If several logical entries share one underlying parameter or buffer position, their contributions must also be accumulated through that earlier address map. `broadcast_pullback` performs that extra accumulation for the particular broadcast map; a matrix pullback alone does not recover every possible storage-sharing dependency.

`matmul_pullback(A,B,G)` returns `(G @ B.T, A.T @ G)`. The protocol's nonsquare input matrices deliberately avoid making a mistaken transpose look plausible. In a perturbation `(dA,dB)`, the differential of multiplication is `dA @ B + A @ dB`. Taking its inner product with G must match the sum of the two input inner products. Both sides equal 62 in the declared fixture.

The experiment also uses a separate scalar expression for the objective and perturbs every matrix coordinate at two rational step sizes. With one matrix fixed, the objective is affine in a coordinate of the other. Its centered difference equals the derivative exactly; there is no Taylor truncation term or rounding cancellation here. This fact is specific to the bilinear fixture. It does not establish that finite differences of a nonlinear floating-point network are exact.

## Read the implementation and tests

Start with `shape_size`, `c_strides`, and `indices`. Trace `_get` using pencil-and-paper buffer addresses. Then read validation before examining views: callers may construct a tuple directly, so each public operation checks it. The internal `_get` helper skips repeated validation inside already-validated loops; the underscore identifies it as an implementation detail rather than the checked public interface.

Read the reduction routines as two phases: allocate one exact zero per output coordinate, then accumulate input contributions. Read broadcast pullback in the same way. Their similarity comes from grouping a finite sum, not from sharing an automatic-differentiation engine. This project implements individual derivative rules, not a graph that records and differentiates arbitrary array programs.

The [tests](test_arrays.py) combine independent hand constants, scalar and empty boundary cases, input preservation, storage identity, adjoint identities, invalid-input rejection, saved-evidence tampering, and external-directory execution. The three wrong-answer controls target specific mistakes. They do not imply that every possible defect would be detected.

## Exercises

1. For shape `(2,3,4)`, derive the row-major element strides and the buffer offset of coordinate `(1,2,3)`. How many coordinates exist? Explain why a scalar shape and a zero-length axis give different counts.
2. Transpose a shape `(2,3)` array whose buffer is 1,…,6. State the resulting shape, strides, and logical values. Then reshape that transposed view to `(2,3)` using this project's policy. Which values form its first row?
3. Broadcast source shape `(3,)` into `(2,1,3)`. If the upstream values in row-major order are 1,…,6, find its pullback. State the source shape of the answer and verify an inner-product identity using source values `(1,0,−1)`.
4. An array has shape `(2,0,3)`. Give shapes and values after summing axis one, summing axis zero, and summing all axes. Which corresponding means are rejected and why?
5. For A=(1,2) of shape `(1,2)`, B=(3,4) of shape `(2,1)`, and scalar-shaped-as-matrix upstream G=(5) of shape `(1,1)`, calculate the product and both pullbacks. Would a zero-axis scalar upstream shape `()` be accepted?
6. Explain why these three changes are wrong under the protocol: returning the first gradient row for a broadcasted bias; dividing its sum by two; and replacing the zero/one broadcasting rule by `max`. Give the actual wrong and correct fixture values. Then explain one case where dividing by a batch size would be correct.

## Worked solutions

1. The strides are `(12,4,1)`, since one step along an axis skips all combinations of later coordinates. The offset is 12+8+3=23. There are 2·3·4=24 coordinates, with offsets zero through 23. The empty product for shape `()` is one, whereas a factor zero makes the product zero. One scalar and no elements are distinct arrays.
2. The transpose has shape `(3,2)` and strides `(1,3)` over the unchanged buffer. Its logical values are `(1,4,2,5,3,6)`. Reshape materializes that order as two rows of length three, so the first row is `(1,4,2)`. It does not recover the original rows simply because the final shape matches the original shape.
3. The absent leading axes behave as length-one axes; the source's three values are reused in two leading positions. The pullback has shape `(3,)` and values `(1+4,2+5,3+6)=(5,7,9)`. The forward pairing is 1−3+4−6=−4; the reverse pairing is 5−9=−4. The equality expresses the same weighted sum grouped in two orders.
4. Summing axis one gives shape `(2,3)` with six zeros. Summing axis zero gives shape `(0,3)` with no values. Summing all axes gives shape `()` with the scalar zero. Means over axis one and all axes are rejected because their reduction-size product contains zero. Mean over axis zero has divisor two and an empty output, so it is accepted with shape `(0,3)`.
5. The product is 1·3+2·4=11 with shape `(1,1)`. The A pullback is `(15,20)` with shape `(1,2)` and the B pullback is `(5,10)` with shape `(2,1)`. Upstream shape `()` is rejected even though it also contains one numerical value: the contract requires the exact product shape `(1,1)`.
6. The first-row control returns `(1,2,3)` instead of `(5,7,9)`. Extra division gives `(5/2,7/2,9/2)` instead of `(5,7,9)`, changing the stated sum objective. The maximum-length rule gives `(1,3)` instead of `(0,3)` for `(0,3)` and `(1,3)`. A true average loss over two observations contributes a factor 1/2 once in its derivative. If that factor is already in the upstream gradient, dividing again is still wrong.

## Completion checkpoint

Derive an offset, trace a transpose without moving storage, and reconstruct a broadcast pullback by grouping output coordinates. Verify both derivative identities independently, explain the scalar/empty distinctions, and name the limits of exact arithmetic. The next array-library work must add actual dtype semantics, ownership behavior, floating-point execution, and verified neural-network comparisons; the present exact reference does not complete those requirements.

[Course map](../../COURSE_MAP.md) · [Protocol](PROTOCOL.md) · Observed report (not included in public edition)
