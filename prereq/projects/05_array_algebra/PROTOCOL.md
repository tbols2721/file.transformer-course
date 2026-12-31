# Exact array algebra protocol

This protocol is fixed before running the experiment. The reference uses only Python's standard library and exact rational values. It complements the pending NumPy implementation; it is not a substitute for executing that implementation or evaluating vectorized performance.

## Representation and domain

An array is an immutable tuple of shape, element strides, nonnegative offset, and a tuple of rational buffer values. Shapes contain nonnegative plain integers; the empty shape represents one scalar, while any zero-length axis gives zero elements. Views may share immutable storage. Negative strides, mutation, arbitrary dtype conversion, general advanced indexing, and large-array efficiency are outside this implementation. Reshape always materializes logical row-major values; transpose and broadcast may share storage.

Every public operation validates its structural contract. Numerical values must be integers or Fractions, excluding booleans and floats. Reductions accept distinct nonnegative axes; an empty axis tuple means no reduction. Empty sums are zero. A mean with an empty reduction domain is rejected. Matrix multiplication accepts exactly two axes, with no vector promotion or implicit batched multiplication. Gradient arrays must have exactly the output's shape.

## Fixed fixtures and criteria

Use A of shape (2,3), row-major values 1,2,3,4,5,6; B of shape (3,2), values 1,0,0,1,1,1; and upstream G of shape (2,2), values 2,−1,3,4. Require AB values 4,5,10,11. Require A's pullback GBᵀ values 2,−1,1,3,4,7. Require B's pullback AᵀG values 14,15,19,18,24,21.

Use row bias b=(10,20,30) of shape (1,3). Require A+b values 11,22,33,14,25,36. With upstream values 1,…,6, the bias pullback is (5,7,9). The exact inner-product identity between broadcast forward and its pullback must hold. For shape (2,0,3), reduce axis one to shape (2,3) with six zeros; reject the corresponding mean. Broadcasting shapes (0,3) and (1,3) must give (0,3), not (1,3).

Verify the matrix differential identity against independent perturbations dA=(1,−2,3,0,2,−1) and dB=(2,1,−1,0,3,−2): inner(G,dA·B+A·dB) must equal inner(dA,GBᵀ)+inner(dB,AᵀG). Check exact central differences of the scalar bilinear objective with steps 1/2 and 1/1000 for every entry of A and B. Holding the other matrix fixed makes this objective affine in each coordinate, so these differences are exact identities without truncation error.

Transpose twice must preserve shape and logical values. A transpose must retain the original buffer object; materializing it must give the transposed logical order. Row sums, column sums, axis-preserving sums, all-element mean, and scalar/empty-array indexing have independently stated unit checks. Invalid shapes, indices, buffer bounds, axes, broadcasting targets, matrix dimensions, and numerical types must be rejected; inputs must remain unchanged.

## Rejection controls and evidence

Reject a missing broadcast reduction by comparing a copied first upstream row with (5,7,9). Reject dividing the bias pullback by the batch size when the objective supplied a sum gradient. Reject using the numerically larger axis for the zero/one broadcast pair. These are explicit wrong-answer controls and must fail their declared criteria.

Record actual rational results as strings, every gate and control, Python/platform metadata, and hashes of the source, tests, and this protocol. Save results only after executing the fixed experiment. Check both external-working-directory execution and exact readback; source/runtime mismatches must be reported before any result is replaced. There is no timing, training, NumPy, GPU, or generalization claim in this protocol.
