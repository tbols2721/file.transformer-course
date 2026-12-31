# Linear algebra assessment worked solutions

Check the reasoning as well as final numbers. A vector's space and an array's axis meaning are part of its mathematical type.

1. `2u−v=(−1,−4,5)`, `uᵀv=3−2=1`, and `‖u‖₂=√9=3`. Signed components describe coordinate direction; the norm is nonnegative. A dot product of compatible lengths has squared-length units, while the norm has length units.
2. aᵀy=6 and aᵀa=5, so the coefficient is 6/5. Projection `(6/5,12/5)`, residual `(14/5,−7/5)`. Dotting the residual with a gives zero. Squared error `(196+49)/25=49/5`. Coefficient and projected vector are different objects.
3. AB is 2-by-2: `[[1,2],[−2,−2]]`. BA exists with shape 3-by-3. A maps ℝ³ to ℝ² and B maps ℝ² to ℝ³, so the two compositions act on different input and output spaces; neither can be assumed equal to the other.
4. The second row repeats twice the first. Let y=s,z=t, then x=4−2s−t. Particular `(4,0,0)`, null basis `(−2,1,0),(−1,0,1)`, rank one, nullity two. Changing eight to nine yields 0=1 after eliminating, so the system becomes inconsistent; its homogeneous nullspace remains the same.
5. `(x,y,x−2y)=x(1,0,1)+y(0,1,−2)`. The generators span and are independent by their first two coordinates, forming a two-vector basis. The translated plane excludes zero and is not a subspace.
6. Determinant fifteen. Eigenvalues five and three, with eigenvectors (1,1) and (1,−1), respectively. Normalize by √2. Dotting (3,1) with these unit vectors gives coordinates `2√2` and `√2`. Multiplying the basis vectors by these coefficients reconstructs (3,1).
7. Its only eigenvalue is three with algebraic multiplicity two, but `(A−3I)v=0` requires v₂=0, leaving one independent eigenvector. Determinant nine makes it invertible; that does not provide an eigenbasis. For 3I every nonzero vector is an eigenvector, so an eigenbasis exists.
8. The design is the all-ones column. Normal equation `3θ=12` gives θ=4. Residual (−2,−1,3), squared norm fourteen. For θ=4+t, total squared error is `14+3t²` because the residual sum is zero, proving a unique minimum at t=0.
9. Design rows (1,0),(1,1),(1,2). AᵀA=[[3,3],[3,5]], Aᵀy=(6,9). Equations yield slope 3/2 and intercept 1/2. Fitted values (1/2,2,7/2), residual (1/2,−1,1/2). Residual sum zero and input-weighted sum `0−1+1=0`. SSE is 3/2.
10. They are already orthogonal, both norm √2. Q has columns `(1,1)/√2`, `(1,−1)/√2`, and R=diag(√2,√2). QR gives the originals. If a₂=2a₁, subtracting its projection leaves zero and normalization fails; the columns do not supply two independent directions.
11. The form is `(x₁−x₂)²`, so PSD but not PD. Eigenvalues two and zero, null vector (1,1). Its singular values are two and zero, since this symmetric matrix has nonnegative eigenvalues.
12. All solutions satisfy θ₁+θ₂=3. Minimum norm chooses `(3/2,3/2)`; writing any other as `(3/2+t,3/2−t)` adds 2t² to squared norm. AᵀA has all entries four and eigenvalues eight and zero, so the positive singular value is √8=2√2. The pseudoinverse selects the minimum-norm exact fit here.
13. Mean (1,1). Centered rows (2,2),(−2,−2),(1,−1),(−1,1), so covariance is `(1/3)[[10,6],[6,10]]`. Leading direction `(1,1)/√2` up to sign, eigenvalues 16/3 and 4/3, ratio 4/5. The discarded centered rows contribute squared error four. Add mean (1,1) after reconstructing to return to original coordinates.
14. κ₂=10⁵ and Gram condition number 10¹⁰. Perturb b by `(0,10^−5)`; solution changes from (1,0) to (1,1). The threshold is 10^−4, giving numerical rank one; exact rank remains two. The tolerance changes the interpretation of a small scale, not the exact matrix entries.
15. Shape (8,3), with `A_ij=Σ_{k=0}^4 X_ik W_jk+b_j`. A per-example offset needs a separate `(8,1)` shape under right-aligned broadcasting. Parameters are `5×3+3+3+1=22`, independent of batch size eight.
16. Reshape gives [[1,2],[3,4],[5,6]], while transpose gives [[1,4],[2,5],[3,6]]. Use distinguishable nonsymmetric entries, check a specific coordinate's source, and compare against an indexed hand calculation. A shape-only assertion cannot distinguish these two outcomes.

## A small numerical check is not a general proof

To translate the projection calculation into Python, use `Fraction(6,5)` for its coefficient, multiply each coordinate of a, and check the exact residual dot product. For the line fit, calculate `sum(residual)` and `sum(x_i*r_i)` independently. For eigenvectors, compare Av with λv; for QR, reconstruct the original columns. These checks test supplied cases, while the derivations explain why the formulas hold under their stated assumptions.

[Assessment](03_linear_algebra.md) · [Course map](../COURSE_MAP.md)
