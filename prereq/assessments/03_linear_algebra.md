# Linear algebra and tensor reasoning assessment

Complete lessons 021–030. Work by hand before running code. For every calculation, name the spaces and shapes, state the domain or rank assumptions, and explain what the result means. Use the [worked solutions](03_linear_algebra_solutions.md) only after an independent attempt.

## Problems

1. For u=(1,−2,2), v=(3,0,−1), calculate 2u−v, uᵀv, and ‖u‖₂. Interpret the signs and units if coordinates represent compatible lengths.
2. Project y=(4,1) onto the line spanned by a=(1,2). Give the projection coefficient, projected vector, residual, and squared error. Verify orthogonality.
3. For A=[[1,2,0],[0,1,−1]] and B=[[1,0],[0,1],[2,3]], find AB. Does BA exist, and if so what is its shape? Explain why these are generally different maps.
4. Solve `x+2y+z=4`, `2x+4y+2z=8` completely. Give a particular solution, a nullspace basis, rank, and nullity. What changes if the second right side becomes nine?
5. Is the set `{(x,y,z):z=x−2y}` a subspace? Give a basis and justify both spanning and independence. Is the set z=x−2y+1 a subspace?
6. Find determinant, eigenvalues, and a basis of eigenvectors for [[4,1],[1,4]]. Normalize the eigenvectors and express a vector (3,1) in that orthonormal basis.
7. Explain why [[3,1],[0,3]] is not diagonalizable despite being invertible. Compare it with 3I.
8. Fit a constant to y=(2,3,7) by least squares. Give the residual and its squared norm, and prove the minimum by orthogonal decomposition or completing the square.
9. Fit an affine line to (0,1),(1,1),(2,4). Form and solve the normal equations. Verify both residual orthogonality conditions.
10. Use Gram–Schmidt on (1,1) and (1,−1). Give Q and R and verify QR reconstructs the two columns. Explain which step would fail if the second column instead equaled (2,2).
11. Classify [[1,−1],[−1,1]] as PD, PSD, or indefinite. Find its eigenvalues, a nonzero null vector, and its singular values.
12. For A=[2 2] and target y=6, find every exact solution, the minimum-norm solution, and the positive singular value. Explain what the pseudoinverse selects.
13. Center observations (3,3),(−1,−1),(2,0),(0,2). Find the covariance matrix with divisor m−1, the leading PCA direction and explained variance ratio, and the squared error after a rank-one reconstruction.
14. For A=diag(1,10^−5), compute κ₂(A) and κ₂(AᵀA). With b=(1,0), give a small RHS perturbation that causes a solution change of norm one. Under atol=0,rtol=10^−4, what is its numerical rank and exact rank?
15. A batch has shape (8,5), weights shape (3,5), and feature bias shape (3). Give the dense preactivation shape and indexed equation. Distinguish this shared bias from a per-example offset. Count parameters including a single scalar output layer.
16. Reshape [[1,2,3],[4,5,6]] into shape (3,2) under row-wise traversal and compare with its transpose. Give one test design that catches accidental confusion when shapes match.

## Advancement gate

For vector and shape errors revisit 021–023. For systems, subspaces, and rank revisit 024–025. For eigenspaces and determinant claims revisit 026. For projection and least squares revisit 027. For PSD, SVD, and pseudoinverses revisit 028. For PCA and numerical sensitivity revisit 029. For tensor-axis semantics revisit 030.

Before advancing, derive a projection or normal equation without copying it, classify a rank-deficient system, check a decomposition by reconstruction, and explain a shape-correct but semantically wrong operation. Complete the [exact linear algebra project](../projects/03_linear_algebra/README.md) and inspect its residual checks. Passing these tasks does not fill the explicitly deferred analysis proofs, numerical algorithms, or statistical interpretation.

[Course map](../COURSE_MAP.md)
