# Exact systems, projections, and sensitivity

Build and inspect a small linear algebra reference using exact rational arithmetic. Its central questions are concrete: when does a system have a solution, what freedom remains in that solution, how does a fitted line project observations onto a model space, and why can a small change in the observations cause a large change in the answer?

All observations and matrices in this project are authored synthetic fixtures. There are no downloads, external packages, random seeds, timing measurements, or GPU requirements. The implementation in [linear.py](linear.py) uses Python's standard-library `Fraction` for every matrix entry and every arithmetic operation in the solver. It handles small exact examples; it is not a general numerical linear algebra package.

## Prerequisites and stage connections

Study the linear algebra sequence in order. This project directly exercises vectors, dot products, matrices, elimination, nullspaces, least squares, and conditioning. Determinants, eigenvalues, SVD, PCA, and tensors provide the surrounding stage context; this program does not implement those algorithms.

| Lesson | Connection to the project |
| --- | --- |
| [021 Vectors and shapes](../../lessons/03_linear_algebra/021_vectors_and_shapes.md) | Inputs, unknowns, observations, and their dimensions |
| [022 Dot products, norms, and projections](../../lessons/03_linear_algebra/022_dot_products_norms_and_projections.md) | Orthogonality, squared residual length, projection onto a line |
| [023 Matrices and linear maps](../../lessons/03_linear_algebra/023_matrices_and_linear_maps.md) | Matrix-vector and matrix-matrix products |
| [024 Elimination and linear systems](../../lessons/03_linear_algebra/024_elimination_and_linear_systems.md) | Exact row reduction and solution classification |
| [025 Spaces, bases, rank, and nullspace](../../lessons/03_linear_algebra/025_spaces_bases_rank_and_nullspace.md) | Particular solution plus homogeneous directions |
| [026 Determinants and eigenvalues](../../lessons/03_linear_algebra/026_determinants_and_eigenvalues.md) | The sensitivity example has a small nonzero determinant |
| [027 Orthogonality, least squares, and QR](../../lessons/03_linear_algebra/027_orthogonality_least_squares_and_qr.md) | Normal equations and the limits of this exact implementation |
| [028 Symmetric matrices and SVD](../../lessons/03_linear_algebra/028_symmetric_matrices_and_svd.md) | Why singular values matter beyond exact rank |
| [029 PCA, conditioning, and numerical rank](../../lessons/03_linear_algebra/029_pca_conditioning_and_numerical_rank.md) | Separate data sensitivity from arithmetic error |
| [030 Tensors, shapes, and contractions](../../lessons/03_linear_algebra/030_tensors_shapes_and_contractions.md) | Follow input/output axes; higher-order tensors remain outside this code |

## Run and inspect

From the course root:

```bash
uv run --offline python projects/03_linear_algebra/linear.py
uv run --offline python projects/03_linear_algebra/test_linear.py
```

The first command prints the experiment's JSON record. The second runs ten test methods, including an external-working-directory CLI check and comparison with the saved results.json (not included in this public edition). The tests use only the standard library. The worked report (not included in public edition) records actual results and the runtime used.

The JSON uses strings such as `"9/10"` and `"0"` for exact rational values. Integers used as schema identifiers, ranks, and column indices remain JSON numbers. This is a representation choice: converting a rational output into a JSON decimal would lose the exactness the exercise is intended to preserve. No timestamp is embedded, so identical source produces identical output on this protocol.

Read the functions in their source order. `matrix` and `vector` copy and validate inputs. `dot`, `transpose`, `matvec`, and `matmul` implement their mathematical definitions. `rref` performs elementary row operations, and `solve` interprets an augmented matrix. `least_squares` assembles one exact normal-equation system. `report` supplies the fixed data; the command-line interface prints that report and accepts no custom data arguments.

The supported input contract is deliberately small: nonempty lists or tuples, rectangular matrices with at least one column, and entries that are Python integers or `Fraction` values. Floats, booleans, strings, ragged rows, empty vectors, and incompatible dimensions raise `ValueError`. Zero-dimensional linear algebra is mathematically meaningful, but this interface intentionally excludes it. A rank-deficient matrix is valid for `solve`; it is rejected by `least_squares`, which requires linearly independent columns.

## Task 1: classify systems and expose their freedom

Start with:

```text
A = [[1, 2, -1],       b = [3, 6].
     [2, 4, -2]]
```

The second equation is twice the first. With unknowns x₁,x₂,x₃, the single independent condition is `x₁+2x₂−x₃=3`. Set x₂=s and x₃=t. Then every solution has the form:

```text
x = [3, 0, 0] + s[-2, 1, 0] + t[1, 0, 1].
```

The first vector is a **particular solution**: it produces b. The other two form a **basis of the nullspace**: each produces zero, and their free-coordinate entries show they are independent. There are three unknowns, rank one, and nullity two. The mathematical parameters s and t can be any real numbers; the supplied exact calculation and tests use rational examples.

`solve` reports status `infinite`, coefficient-matrix rank, zero-based pivot/free column indices, the particular solution obtained by setting free variables to zero, and one nullspace basis vector per free column. The basis need not be orthogonal or normalized. For an inconsistent system, `particular` is `None`; the returned nullspace still belongs to A, but adding its vectors cannot create a solution to an inconsistent equation.

Replace b by `[3,7]`. Subtracting twice the first equation from the second gives `0=1`. Predict status `inconsistent`. Now compare the rectangular three-equation system with rows `[1,0]`, `[0,1]`, `[1,1]` and target `[2,3,5]`. It is consistent and has the unique solution `[2,3]`; having more equations than unknowns alone does not decide consistency.

The row reducer selects a nonzero pivot, swaps its row into place, divides that row by its pivot, and eliminates the pivot column from every other row. Those operations preserve the solution set of an augmented system. Exact arithmetic permits a literal zero test; this is not an appropriate numerical-rank policy for measured floating-point matrices.

## Task 2: fit an intercept and a slope

Use observation locations `t=[0,1,2,3]` and responses `y=[1,2,2,4]`. The model is `prediction=β₀+β₁t`, so the design matrix is:

```text
A = [[1, 0],       β = [intercept, slope].
     [1, 1],
     [1, 2],
     [1, 3]]
```

There is one row per observation and one column per parameter. The vector Aβ has length four. Minimize the sum of squared residuals `||y−Aβ||²`, using **observed minus predicted** as the residual convention throughout this project.

At the least-squares solution the residual r is perpendicular to every column of A, giving `Aᵀr=0` and hence `AᵀAβ=Aᵀy`. Compute these small matrices by hand:

```text
[[4, 6], [6, 14]] β = [9, 18].
```

Solving yields β₀=β₁=9/10. The fitted vector is `[9/10,9/5,27/10,18/5]` and the residual is `[1/10,1/5,−7/10,2/5]`. Its entries sum to zero, and their dot product with `[0,1,2,3]` is zero. Those are the two column-orthogonality checks. The squared residual length is 7/10.

Why does orthogonality establish a minimum? For any coefficient change d,

```text
||y−A(β+d)||² = ||r−Ad||² = ||r||² + ||Ad||²,
```

because `rᵀAd=0`. The additional term cannot be negative. Here A has independent columns, so Ad=0 only when d=0, proving uniqueness. The tests check this identity at several rational changes; the argument explains it for every real d.

## Task 3: project onto a line

Project y=`[3,0]` onto the span of u=`[1,2]`. The one-column design matrix makes least squares minimize `||y−cu||²`. Derive:

```text
c = (uᵀy)/(uᵀu) = 3/5.
projection = cu = [3/5,6/5].
residual = [12/5,−6/5].
```

Check `uᵀ residual=0`. The squared lengths satisfy `9/5+36/5=9`, matching `||y||²`. The regression fit in task 2 is the same geometric idea in four-dimensional observation space, projecting onto a two-dimensional column space.

## Task 4: distinguish sensitivity from arithmetic error

Set ε=1/1,000,000 exactly and keep A fixed:

```text
A = [[1, 1], [1, 1+ε]].
b = [2, 2+ε]           gives x = [1,1].
b_changed = [2, 2+2ε]  gives x_changed = [0,2].
```

Subtracting the first row from the second gives `εx₂=b₂−b₁`. Perturbing b₂ by ε therefore changes x₂ by one; x₁ compensates by changing by negative one. Both answers have an exactly zero residual for their own system. The infinity norm, the largest absolute entry, measures input change ε and output change one. Their ratio is 1,000,000. This is an **absolute amplification for the specified perturbation**, not a reported condition number.

For the identity matrix, changing `[1,1]` to `[1,1+ε]` changes the solution by the same ε, so the corresponding ratio is one. The sensitive example's large response exists even with exact fractions. No rounding error is needed to produce it. A zero residual alone therefore does not establish that a solution is insensitive to measurement error.

## Numerical and modeling limits

The normal equations are useful here because they expose orthogonality with exact small numbers. For full-column-rank A, `κ₂(AᵀA)=κ₂(A)²`; forming the normal equations in floating-point arithmetic can worsen numerical behavior. QR and SVD methods are the later numerical alternatives. This project implements neither one, makes no floating-point stability claim, and rejects rank-deficient least squares instead of returning a pseudoinverse solution.

Fractions remove rounding in these rational operations, but their numerators and denominators can grow substantially. The row reducer has no sparse storage, scaling policy, pivot tolerance, memory bound, or performance optimization. Exact rank of authored rational data is different from numerical rank of noisy measurements. A small residual verifies agreement with supplied numbers, not the quality of a real-world model or unseen predictions.

## Exercises and checkpoints

1. Derive the two nullspace basis vectors by setting each free variable to one in turn. Substitute a nonzero rational combination into both equations.
2. Explain why changing `[3,6]` to `[3,7]` alters consistency without changing A's nullspace.
3. Recompute the regression normal matrix and right-hand side using column dot products, then verify the residual's two orthogonality conditions.
4. Prove the projection Pythagorean identity from a zero dot product. Name the space containing each vector.
5. In the sensitivity example replace the RHS change ε by δ. Derive the solution change `[-δ/ε,δ/ε]` and its infinity norm.
6. Explain why the implemented exact normal-equation calculation does not justify choosing normal equations for a large floating-point training problem.

Worked checks appear in the derivations above and the experiment report (not included in public edition). Before proceeding, explain the difference between a particular solution, the full solution set, a least-squares minimizer, and a solution's sensitivity to the data.

[Course map](../../COURSE_MAP.md)
