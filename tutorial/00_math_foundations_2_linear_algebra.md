# Math Foundations, part 2: Linear algebra

> **Level:** 101 → 301. Assumes real arithmetic, fractions, functions, sums, and elementary trigonometry from part 1; no previous matrix course.
> **Goal:** Calculate, explain, and verify the geometry and array algebra behind attention, gradients, low-rank adaptation, and numerical experiments.
> **Code:** [math2.py](../code/math/math2.py), [CPU tests](../code/math/test_math_math2.py) · notebook: [notebooks/nb00m_2_linear_algebra.ipynb](../notebooks/nb00m_2_linear_algebra.ipynb).
> **Time:** Plan several study sessions: work each example on paper, attempt the exercises, then use the solutions and code as feedback.

Linear algebra studies combinations and the maps that preserve them. Embeddings are vectors; weights are matrices; attention combines matrix products with nonlinear normalization. We will reconstruct these operations from coordinates and geometry.

Read $x\in\mathbb R^d$ as “x has d real coordinates.” Lowercase indices select components; capital letters usually name matrices. Mathematical indices start at one, Python indices at zero. A superscript $\top$ means transpose, not a power. Unless explicitly marked as rows, vectors in derivations are columns. Tutorial code usually stores tokens as rows; we translate that convention explicitly. All arithmetic here is real except the brief complex-eigenvalue boundary example.

The [math primer](00_primer_math.md) is the short entrance. [Part 3](00_math_foundations_3_calculus_optimization.md) develops calculus; [part 4](00_math_foundations_4_probability_statistics_information.md) develops probability. Here we teach their vector and matrix operations, including covariance and derivative notation.

**Running checks.** From the repository root, use the commands below. Each snippet assumes `import numpy as np`; `--item` selects its exact code. **[run here]** outputs come from this x86 CPU. Display rounding is not exact arithmetic. Runs check examples; proofs establish general claims.

```bash
OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 .venv/bin/python -B code/math/math2.py --item projection
OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 .venv/bin/python -B -m pytest -q -p no:cacheprovider code/math/test_math_math2.py
```

How to run the tests, on a laptop or on the Spark under the GPU lock: [`code/README.md`](../code/README.md).

## Contents

- [Chapter A: coordinates and geometry](#chapter-a)
- [1. Vectors: lists, arrows, functions, shapes](#vectors)
- [2. Addition and scalar multiplication](#arithmetic)
- [3. Linear combinations and span](#span)
- [4. Dot products and similarity](#dot)
- [5. Norms and unit vectors](#norms)
- [6. Normalization, LayerNorm, RMSNorm](#normalization)
- [7. Orthogonal projection](#projection)
- [Chapter B: matrices as maps](#chapter-b)
- [8. Matrices and linearity](#matrices)
- [9. Matrix–vector multiplication](#matvec)
- [10. Matrix–matrix multiplication and cost](#matmul)
- [11. Transpose and adjoint identity](#transpose)
- [12. Identity, diagonal, and permutation matrices](#identity)
- [13. Inverses and their limits](#inverse)
- [14. Elimination and systems](#elimination)
- [15. Column space, nullspace, and rank](#spaces_rank)
- [16. Independence and bases](#basis)
- [17. Change of basis](#change_basis)
- [Chapter C: geometry of a map](#chapter-c)
- [18. Orthogonality, rotations, and QR](#orthogonal_qr)
- [19. Determinants and volume](#determinant)
- [20. Eigenvalues and power iteration](#eigen)
- [21. Symmetry, quadratic forms, spectral theorem](#symmetric)
- [22. SVD and pseudoinverse](#svd)
- [23. Low-rank approximation and LoRA](#low_rank)
- [24. PCA: fitting coordinates to data](#pca)
- [Chapter D: tensors, derivatives, and numerics](#chapter-d)
- [25. Outer products](#outer)
- [26. Batches, broadcasting, and Kronecker products](#batches)
- [27. Contractions and the attention equation](#contractions)
- [28. Matrix calculus preview](#calculus)
- [29. Conditioning and numerical rank](#conditioning)
- [30. Precision and numerical practice](#precision)
- [🔬 Do: measure matmul growth](#do)
- [📓 Act: turn a calculation into evidence](#act)
- [Sources and routes into the prerequisite course](#sources)

<a id="chapter-a"></a>
## Chapter A: coordinates and geometry

> **Mental model.** A vector is an object you can add and scale. Coordinates are its address in a chosen system. Length and angle add geometry to those coordinates. Before calculating, name the slots, their order, and their units; matching shapes alone cannot detect a swapped meaning.

<a id="vectors"></a>
### 1. Vectors: lists, arrows, functions, shapes

**Definition.** A real coordinate vector is an ordered list of real numbers. Each number is a **component**, also called a coordinate. Ordered means that each position has its own role: exchanging positions can change what the list describes. Two coordinate vectors are equal precisely when they have the same number of components and every matching component is equal.

**Why it exists / intuition.** One number can describe one measurement. To describe several measurements together, we need several named slots. Suppose we describe a displacement in a room using the order east, north, up, with metres as the unit in every slot. Positive means east, north or up; negative means west, south or down. The vector $x=(2,-1,3)$ then describes a displacement two metres east, one metre south and three metres up. Its second component is negative one, not “the second step of a journey.” The components describe the net displacement; many paths can produce it.

| Slot | Meaning in this coordinate convention | Component of $x$ |
|---|---|---|
| First | Eastward displacement in metres | $2$ |
| Second | Northward displacement in metres | $-1$ |
| Third | Upward displacement in metres | $3$ |

These numbers are not meaningful by themselves. If we choose north, east, up as the slot order, the **same physical displacement** has coordinates $(-1,2,3)$. We changed the description, not the motion. If we keep the original slot meanings and instead replace $x$ by $(-1,2,3)$, we describe a different motion. This distinction is the first reason to write the coordinate convention before calculating. Section 17 develops more general changes of coordinates.

A point is a location relative to a chosen origin, the location we call zero. A displacement is the change from one point to another. Moving the origin changes point coordinates, but does not change displacement coordinates when the axes and units stay fixed: the same offset is subtracted from both endpoints and cancels in their difference. An arrow can therefore picture a displacement wherever we place its tail.

**Reading the notation.** We write

$$x=(x_1,\ldots,x_d)\in\mathbb R^d.$$

We say, “x is the ordered vector with components x sub one through x sub d, and belongs to R to the d.” Here $x$ names the whole vector; the subscript $i$ in $x_i$ selects slot $i$. The dots mean that the intermediate components follow the same pattern. The letter $d$ is the number of slots, a positive integer here. The symbol $\mathbb R$ names the real numbers, and $\mathbb R^d$ names all ordered lists with $d$ real components. The symbol $\in$ means “belongs to.” The superscript $d$ in this notation does not ask you to take a numerical power of a vector.

In our room example $d=3$, $x_1=2$, $x_2=-1$ and $x_3=3$. We call $\mathbb R^3$ three-dimensional because three coordinates can be chosen independently to specify a member. Dimension here counts independent coordinate choices, not examples or array axes. The final component need not equal the dimension. Later, a line inside $\mathbb R^3$ will have dimension one even though its vectors are stored with three components: the coordinates on that line cannot vary independently.

**Worked example, by hand.** To connect dimension and storage shape, write the same three components as a column or a row:

$$\begin{bmatrix}2\\-1\\3\end{bmatrix}
\qquad\text{or}\qquad
\begin{bmatrix}2&-1&3\end{bmatrix}.$$

The column has shape $(3,1)$: we say “three rows, one column.” The row has shape $(1,3)$: “one row, three columns.” Both store three components. Shape records the size of each array axis in order. NumPy also permits shape `(3,)`: one axis holding three entries, without explicit row or column orientation. The comma marks a Python tuple with one entry. It does not add an axis. Thus a vector in a three-dimensional coordinate space can be stored in a one-axis array or a two-axis column array. Mathematical dimension and the number of array axes answer different questions.

The Python check below constructs both orientations from the same `x`. In `x[:, None]`, `:` keeps all entries and `None` inserts a new axis after them. In `x[None, :]`, the new axis comes first. Neither operation changes a component. Mathematical slot two is Python index `1`, because Python starts counting at zero.

**Another meaning for the same slots.** Coordinate vectors need not describe motion. If the slots instead mean constant, linear and quadratic polynomial coefficients, then $x=(2,-1,3)$ represents $p(t)=2-t+3t^2$. We say, “p of t equals two minus t plus three times t squared.” The letter $t$ is the function's input, and $p(t)$ is its output. At $t=2$, $p(2)=2-2+3(2^2)=0+12=12$. This is a new interpretation of the list, not a claim that a displacement is a polynomial. A token representation similarly uses ordered learned feature slots rather than east, north and up; those slots need not have familiar physical names.

**In Python.** Item `vectors`:

```python
x = np.array([2, -1, 3])  # (3,), ordered features
column = x[:, None]  # (3,1)
row = x[None, :]  # (1,3)
print(x.tolist(), x.shape, column.shape, row.shape)
print(x[1], (lambda t: 2 - t + 3*t*t)(2))
```

**[run here: actual output]**

```text
[2, -1, 3] (3,) (3, 1) (1, 3)
-1 12
```

**Common mistakes.**

- Treating coordinates as an unordered set; repeated values and positions matter.
- Assuming `.T` turns a one-axis array into an explicit column.
- Confusing three features with three separate examples.

**Where you will use this.** Chapter 2.2 defines embeddings; Chapter 8.1 uses token rows of width $d_\text{model}$. Paper §3.2.1, Eq. 1 requires query and key coordinates in the same space.

**Exercises.**

Attempt these before opening the solutions. State the slot meanings as well as the numbers.

1. ★ In the room convention above, identify $x_2$, its direction and its Python index. Give the dimension of the coordinate space and all three storage shapes used in the check.
2. ★★ A displacement has coordinates $(4,0,-2)$ in east, north, up order. Describe the motion in words, then write the same displacement in north, east, up order. Would leaving the numbers unchanged preserve the motion?
3. ★★ Explain why $(1,3)$ and $(2,2)$ are unequal even though their component sums agree. Can a shape check alone detect swapped slot meanings?
4. ★★ Transfer the idea to polynomials. What polynomial would $x$ describe if the coefficient order were quadratic, linear, constant? Evaluate it at $t=2$ and explain why changing slot meanings changes the result.

<details><summary>Solutions</summary>

1. $x_2=-1$ means one metre south; Python retrieves it as `x[1]`. The coordinate space has dimension three. The one-axis, column and row shapes are `(3,)`, `(3, 1)` and `(1, 3)`. Shape alone does not tell us which direction each slot describes.
2. The motion is four metres east, no northward change and two metres down. Its reordered coordinates are $(0,4,-2)$. Leaving $(4,0,-2)$ unchanged under the new convention would describe four metres north instead of four metres east.
3. Their first components differ, as do their second components. Both sums are four, but a sum loses information about the individual slots. Both arrays also have shape `(2,)`. Equal shapes are necessary for matching coordinate lists, but cannot check their meanings.
4. Descending powers make it $2t^2-t+3$. At $t=2$ this is $8-2+3=9$, whereas the original convention gave twelve. The stored numbers did not change; the rule for decoding them did.

</details>

With slots defined, we can combine vectors.

<a id="arithmetic"></a>
### 2. Addition and scalar multiplication

**Definition.** To add coordinate vectors, add matching components. To scale a vector, multiply every component by the same real number, called a **scalar**. Both operations return a vector with the original number of components.

**Why it exists / intuition.** Suppose $u$ and $v$ describe successive displacements, with the same slot order, axes and units. During the first move we change each coordinate by its component of $u$; during the second we change it by its component of $v$. The total change in each direction is their sum. This explains why we add matching slots rather than adding all the numbers into one total. You can draw the arrow for $v$ with its tail at the tip of $u$; the arrow from the starting point to the final point represents $u+v$.

```text
origin --u--> intermediate --v--> endpoint
origin ------------u+v----------> endpoint
```

For displacements, multiplication by two doubles every directional change. For a nonzero displacement, a scalar strictly between zero and one shortens the arrow without changing its direction. A positive scalar greater than one lengthens that arrow without changing its direction; being written as a fraction does not imply that a scalar is less than one. Multiplication of a nonzero displacement by a negative scalar reverses its direction and multiplies its length by the scalar's absolute value. Multiplication by zero produces a zero in every slot: a displacement with no motion. The zero vector stays zero under every scalar multiplication and has no direction. The slots remain present. For feature vectors, scaling adjusts every feature's contribution; the arrow picture is a model for the arithmetic, not necessarily physical motion.

**Worked example, by hand.** Adapted from prerequisite assessment 03, problem 1: let $u=(1,-2,2)$ and $v=(3,0,-1)$. Use east, north, up order and metres again. The first move goes one metre east, two south and two up. The second goes three east, no northward change and one down. Add east to east, north to north and up to up:

$$u+v=(1+3,-2+0,2+(-1))=(4,-2,1).$$

We say, “u plus v equals the vector four, negative two, one.” The result means four metres east, two south and one up. Negative one in the last slot cancels part of the upward displacement. No coordinate was summed away.

Now calculate $2u-v$. First scale: $2u=(2,-4,4)$. Subtracting $v$ means adding its reversed displacement, $-v=(-3,0,1)$. Thus

$$2u-v=(2-3,-4-0,4-(-1))=(-1,-4,5).$$

We say, “two times u minus v equals the vector negative one, negative four, five.” This represents one metre west, four south and five up. In the last component, subtracting a downward change increases the upward change. That is the meaning of the second negative sign in $4-(-1)$.

**The general rule and its reading.** For vectors $u,v\in\mathbb R^d$ and scalar $a\in\mathbb R$,

$$ (u+v)_i=u_i+v_i,\qquad (au)_i=au_i. $$

We say, “component i of u plus v equals component i of u plus component i of v,” and “component i of a times u equals a times component i of u.” Here $i$ is any slot from one through $d$; the subscript outside the parentheses selects a component of the **result**. Subtraction is $u-v=u+(-1)v$: we say, “u minus v equals u plus negative one times v.” The vector $-v$ is the **additive inverse** of $v$, because their sum is the zero vector.

The same number of components is required, and the meanings must match. Adding east, north, up coordinates to north, east, up coordinates mixes different directions until one list is reordered. Matching shapes do not repair that mistake. Nor should an explicit column of shape `(3, 1)` be added to a NumPy array of shape `(3,)` without deciding the intended shape: NumPy's broadcasting rules can produce shape `(3, 3)`. Broadcasting expands axes to perform array arithmetic; it does not establish that the result represents the intended vector sum. Section 26 explains that behavior.

**Theorem (distributivity).** $a(u+v)=au+av$. We say, “a times the sum of u and v equals a times u plus a times v.” To see why, select any slot $i$. Its left-side component is $a(u_i+v_i)$. Real-number distributivity makes this $au_i+av_i$, the right-side component. Equality in every slot proves vector equality. Addition also inherits associativity (grouping does not matter) and commutativity (order does not matter) from real-number addition. Floating-point evaluation orders may round differently; that is a property of computer arithmetic rather than a failure of the real-number law.

**In Python.** Item `arithmetic`:

```python
u = np.array([1, -2, 2])  # (3,)
v = np.array([3, 0, -1])  # (3,)
w = 2*u - v  # (3,)
print(w.tolist(), (u + v).tolist())
```

**[run here: actual output]**

```text
[-1, -4, 5] [4, -2, 1]
```

**Common mistakes.**

- Using Python list `+`, which concatenates instead of adding coordinates.
- Dropping the second negative sign in $4-(-1)$.
- Adding incompatible feature orders because their lengths agree.

**Where you will use this.** Chapter 8.10's residual update $x_{\ell+1}=x_\ell+F_\ell(x_\ell)$; paper §3.1's residual connections. Chapter 18.3's parameter updates are vector additions and scalings.

**Exercises.**

1. ★ Find $-u$ for the worked vector and describe the reversed motion. Then find $u-u$ and state its NumPy shape when `u` has shape `(3,)`.
2. ★★ Independently calculate $u+2v$ using the worked vectors. Write the intermediate scaled vector and interpret the final displacement.
3. ★★ A second instrument reports the same $v$ in north, east, up order as $(0,3,-1)$. Find the correct total with $u$, and the incorrect total obtained by adding the stored arrays directly. Explain why a shape check accepts both.
4. ★★ Transfer to a fractional scale: calculate $\tfrac12(u+v)$ and $\tfrac12u+\tfrac12v$ separately. Why should they agree before you calculate? Explain geometrically why $(u+v)-v=u$.
5. ★★★ Prove $(a+b)u=au+bu$ coordinatewise, then explain why the scalar and vector zero are different types.

<details><summary>Solutions</summary>

1. Negating each component gives $(-1,2,-2)$: one metre west, two north and two down. Each component of $u-u$ subtracts itself, producing $(0,0,0)$ with shape `(3,)`. Zero displacement still has three slots.
2. First $2v=(6,0,-2)$. Then $u+2v=(1+6,-2+0,2-2)=(7,-2,0)$: seven metres east, two south and no upward change.
3. Reorder the instrument's vector to $(3,0,-1)$ before adding. The correct result is $(4,-2,1)$. Direct array addition instead gives $(1,1,1)$ by mixing north with east. Both results have shape `(3,)`; array shape contains no direction labels.
4. Half of the sum is $(2,-1,\tfrac12)$. Separately, $\tfrac12u=(\tfrac12,-1,1)$ and $\tfrac12v=(\tfrac32,0,-\tfrac12)$, whose sum is again $(2,-1,\tfrac12)$. Distributivity guarantees agreement for exact real arithmetic. Following displacement $v$ and then $-v$ returns to the point reached after $u$. Algebraically, associativity gives $u+(v-v)=u+0=u$, where $0$ here means the zero vector.
5. For every slot $i$, real-number distributivity gives $(a+b)u_i=au_i+bu_i$. Therefore the vectors agree in every slot. The real zero is a scalar; the vector zero has one zero in each slot. Multiplying by scalar zero produces the zero vector of the input's shape, rather than erasing its shape.

</details>

**From coordinate lists to vector spaces.** We now have concrete objects and two operations. A **vector space** abstracts this pattern: its members can be added and scaled while staying in the set, and these operations obey the familiar associative, commutative, identity, inverse and distributive laws. Real coordinate vectors are one example. We will study smaller sets of allowed coordinate vectors next, and identify their independent directions in section 16. A full list of numbers can store such a vector even when its components are constrained.

Functions provide another example. They can be added and scaled at each input: $(f+g)(t)=f(t)+g(t)$ and $(af)(t)=af(t)$. We say, “the sum function at t equals f at t plus g at t,” and “the scaled function at t equals a times f at t.” Here $f$ and $g$ are real-valued functions on the same input domain, $t$ is an input and $a$ is a real scalar. With the coefficient order constant, linear, quadratic, adding or scaling polynomials does exactly the same thing to their coefficient vectors. Adding $a+bt+ct^2$ and $r+st+qt^2$ gives $(a+r)+(b+s)t+(c+q)t^2$; Here $a,b,c,r,s,q$ are real coefficients, and $t$ is the input. The result is still of degree at most two. “Exactly degree two” would exclude the zero polynomial, although scaling any such polynomial by zero produces it. This is why specifying the allowed set matters.

Before proceeding, explain aloud what each slot means, why a three-component vector need not use three array axes, and why addition keeps the slots. All possible combinations of vectors then describe what we can reach.

<a id="span"></a>
### 3. Linear combinations and span

**Definition.** A linear combination of $v_1,\ldots,v_k$ is $\sum_{j=1}^k c_jv_j$ with real coefficients $c_j$. Their span is the set of all these combinations. A subspace contains zero and is closed under addition and scalar multiplication.

**Why it exists / intuition.** Generators supply directions; coefficients control their amounts. Span extends beyond the region between drawn arrows.

```text
one nonzero direction → line through zero
independent pair      → plane through zero
redundant directions  → no additional reachable points
```

**Theorem.** A span is a subspace. Set all coefficients to zero to reach zero. If $x=\sum a_jv_j$ and $y=\sum b_jv_j$, then $sx+ty=\sum(sa_j+tb_j)v_j$, another allowed combination. This also proves closure under the two individual operations.

**Worked example, by hand.** From lesson 025, take $u=(1,0,1)$ and $v=(0,1,1)$. Every combination is $au+bv=(a,b,a+b)$. Thus the span is precisely the plane $z=x+y$. Coefficients $a=2,b=-1$ give $(2,-1,1)$. Conversely a point on that plane has third coordinate equal to the sum of its first two, so choosing those coordinates as coefficients reconstructs it. This proves both inclusions.

A **convex combination** additionally requires nonnegative coefficients summing to one. With two inputs it stays on their segment. Attention weights impose these extra restrictions on values; arbitrary span coefficients do not.

**In Python.** Item `span`:

```python
u = np.array([1, 0, 1])  # (3,)
v = np.array([0, 1, 1])  # (3,)
z = 2*u - v  # (3,)
print(z.tolist(), bool(z[2] == z[0] + z[1]))
```

**[run here: actual output]**

```text
[2, -1, 1] True
```

**Common mistakes.**

- Assuming every plane is a subspace; translated planes can exclude zero.
- Restricting span coefficients to positive integers.
- Treating a convex combination and a general linear combination as equivalent.

**Where you will use this.** Chapter 17.2's reachable outputs and Chapter 8.9's weighted value averages; paper Eq. 1's final multiplication by $V$.

**Exercises.**

1. ★ Express $u+v$ using coordinates.
2. ★★ Does $(2,-1,0)$ belong to the worked span?
3. ★★ Is $z=x+y+1$ a subspace? Give a decisive test.
4. ★★★ Prove that the span of a nonzero vector contains its negative. Explain why a ray with only nonnegative coefficients is not a subspace.

<details><summary>Solutions</summary>

1. Add coordinates to obtain $(1,1,2)$.
2. No: its first two coordinates force coefficients $2,-1$, which force third coordinate one, not zero.
3. No. At the zero vector the equation would require $0=1$. Containing zero is necessary for a subspace.
4. Choose coefficient $-1$ to obtain $-u$. A nonnegative ray through nonzero $u$ contains $u$ but cannot contain $-u$: equality $cu=-u$ would force $c=-1$ from any nonzero coordinate. Thus it fails closure under negative scaling.

</details>

Alignment produces a scalar instead.

<a id="dot"></a>
### 4. Dot products and similarity

**Definition.** In real orthonormal coordinates, $u\cdot v=u^\top v=\sum_i u_iv_i$. For nonzero vectors this equals $\|u\|_2\|v\|_2\cos\theta$, where $\theta$ is their angle. Equivalently it is the length of one vector times the signed scalar projection of the other onto its direction.

**Why it exists / intuition.** The coordinate, angle, and projection descriptions connect computation to geometry. A similarity score still depends on magnitudes.

```text
v direction ----------------->
u tilted upward: its shadow along v supplies the signed projection
```

**Theorem (cosine formula).** Expand $\|u-v\|_2^2$ to get $\|u\|_2^2+\|v\|_2^2-2u\cdot v$. The same triangle, with one side on the horizontal axis, has squared opposite side $(a-b\cos\theta)^2+(b\sin\theta)^2=a^2+b^2-2ab\cos\theta$. Equating these with $a=\|u\|_2,b=\|v\|_2$ proves the formula. Signed projected length is $\|u\|_2\cos\theta$, so multiplying it by $\|v\|_2$ gives the third description.

**Worked example, by hand.** For $u=(3,4)$ and $v=(4,0)$, coordinate products are $12,0$, so $u\cdot v=12$. Their lengths are $\sqrt{9+16}=5$ and four. Hence cosine similarity is $12/(5\cdot4)=3/5$. The shadow of $u$ along the positive horizontal direction has length three; multiplying by the length four of $v$ also gives twelve.

**In Python.** Item `dot`:

```python
u = np.array([3., 4.])  # (2,)
v = np.array([4., 0.])  # (2,)
score = u @ v  # scalar
cosine = score / (np.linalg.norm(u)*np.linalg.norm(v))
print(score, cosine, (u*v).tolist())
```

**[run here: actual output]**

```text
12.0 0.6 [12.0, 0.0]
```

**Common mistakes.**

- Returning the elementwise products without summing them.
- Calling an unnormalized dot product cosine similarity.
- Assigning an angle to the zero vector.

**Where you will use this.** Chapters 2.3 and 6.2; paper §3.2.1, Eq. 1 scores query–key pairs. The score measures learned compatibility, not necessarily human semantic similarity.

**Exercises.**

1. ★ What happens to the score when $v$ doubles?
2. ★★ What happens to cosine similarity under that same change?
3. ★★ Find all $t$ for which $(1,t)$ is orthogonal to $(2,-1)$.
4. ★★★ Prove bilinearity: $(au+bv)\cdot w=a(u\cdot w)+b(v\cdot w)$.

<details><summary>Solutions</summary>

1. Every product doubles, so the score becomes twenty-four.
2. The numerator and $v$'s norm both double; their ratio stays $3/5$. Positive scaling preserves direction.
3. Orthogonal means dot product zero. The equation is $2-t=0$, hence $t=2$.
4. Expand the left side as $\sum_i(au_i+bv_i)w_i$. Distribute each scalar product and split the finite sum to obtain $a\sum_i u_iw_i+b\sum_i v_iw_i$, exactly the right side. Symmetry supplies linearity in the other argument too.

</details>

Next, define the length used above.

<a id="norms"></a>
### 5. Norms and unit vectors

**Definition.** A norm $\|x\|$ is nonnegative, vanishes only at zero, obeys $\|ax\|=|a|\|x\|$, and satisfies $\|x+y\|\le\|x\|+\|y\|$. Important examples are $\|x\|_1=\sum_i|x_i|$, $\|x\|_2=\sqrt{\sum_i x_i^2}$, and $\|x\|_\infty=\max_i|x_i|$. A unit vector has norm one; Euclidean normalization is $x/\|x\|_2$ for $x\ne0$.

**Why it exists / intuition.** L1 measures total absolute discrepancy, L2 geometric distance, and infinity norm the worst coordinate. Their planar unit boundaries differ:

```text
L1: diamond       L2: circle       infinity: square
```

**Theorem (Cauchy–Schwarz).** $|u\cdot v|\le\|u\|_2\|v\|_2$. For $v\ne0$, substitute $t=(u\cdot v)/(v\cdot v)$ into $0\le\|u-tv\|_2^2$. Expansion gives $0\le\|u\|_2^2-(u\cdot v)^2/\|v\|_2^2$; rearrange and take roots. For $v=0$ both sides vanish. Consequently $\|u+v\|_2^2\le(\|u\|_2+\|v\|_2)^2$, proving the L2 triangle inequality. The L1 and infinity versions follow from $|a+b|\le|a|+|b|$, by summing or taking the maximum.

**Worked example, by hand.** For $x=(3,-4)$, L1 is $3+4=7$, L2 is $\sqrt{9+16}=5$, and infinity norm is four. Its Euclidean unit vector is $(3/5,-4/5)$: the squared length is $9/25+16/25=1$. Distance from $x$ to zero is five, not the sum of its signed entries.

**In Python.** Item `norms`:

```python
x = np.array([3., -4.])  # (2,)
sizes = [np.linalg.norm(x, ord=p) for p in (1, 2, np.inf)]
unit = x / np.linalg.norm(x)  # (2,)
print(sizes, unit.tolist(), np.linalg.norm(unit))
```

**[run here: actual output]**

```text
[np.float64(7.0), np.float64(5.0), np.float64(4.0)] [0.6, -0.8] 1.0
```

**Common mistakes.**

- Using a negative scalar without the absolute value in the scaling law.
- Normalizing zero by division.
- Confusing squared norm, with squared units, and norm.

**Where you will use this.** Chapter 18.6 clips gradient L2 norm; Chapter 17.8 compares matrix and vector sizes. Paper Eq. 1's scores depend on query/key lengths, though its scaling is a variance argument, not a norm guarantee.

**Exercises.**

1. ★ Find the three norms of $-x$.
2. ★★ Does L2 normalization also give L1 norm one here?
3. ★★ When is equality attained in Cauchy–Schwarz for nonzero vectors?
4. ★★★ Derive the triangle inequality from Cauchy–Schwarz without appealing to a drawing.

<details><summary>Solutions</summary>

1. Absolute values and squares are unchanged, so the norms remain seven, five, and four.
2. No. The L1 norm is $3/5+4/5=7/5$. “Unit” needs a named norm.
3. In the proof equality means $\|u-tv\|_2^2=0$, hence $u=tv$. Conversely any real multiple gives equality after the dot product's absolute value is taken.
4. Expand the squared norm: $\|u+v\|_2^2=\|u\|_2^2+2u\cdot v+\|v\|_2^2$. Bound the middle term by $2\|u\|_2\|v\|_2$. The resulting expression is the square of the sum of norms. Both sides are nonnegative, so taking square roots preserves the inequality.

</details>

Normalization layers use this geometry differently.

<a id="normalization"></a>
### 6. Normalization, LayerNorm, RMSNorm

**Definition.** For $x\in\mathbb R^d$, define mean $\mu=d^{-1}\sum_i x_i$, population variance $v=d^{-1}\sum_i(x_i-\mu)^2$, and mean square $m_2=d^{-1}\sum_i x_i^2$. Before learned gains and offsets, LayerNorm returns $\hat x=(x-\mu\mathbf1)/\sqrt{v+\epsilon}$ and RMSNorm returns $x/\sqrt{m_2+\epsilon}$, with $\epsilon>0$ a stabilizing constant. Here $\mathbf1$ is the vector of ones. Learned LayerNorm applies $\gamma\odot\hat x+\beta$, where $\odot$ multiplies matching coordinates.

**Why it exists / intuition.** LayerNorm removes the mean direction and rescales; RMSNorm only rescales. Neither generally produces unit-length vectors.

```text
LayerNorm: x → subtract its own feature mean → divide by its own spread
RMSNorm:   x → divide by its own root mean square
```

**Theorem (normalized length).** Before learned gains, LayerNorm has squared length $dv/(v+\epsilon)$, because its squared numerator sums to $dv$. RMSNorm similarly has squared length $dm_2/(m_2+\epsilon)$. At zero epsilon and positive denominator each length is $\sqrt d$, not one. Adding $c\mathbf1$ leaves LayerNorm unchanged: the mean also increases by $c$, so centered coordinates agree. Scaling invariance for positive scalars requires zero epsilon; otherwise the fixed epsilon does not scale with the data.

**Worked example, by hand.** For $x=(1,3)$, $\mu=(1+3)/2=2$, centered vector $(-1,1)$, and variance $(1+1)/2=1$. Use zero epsilon only for this nonsingular hand example: LayerNorm gives $(-1,1)$. Mean square is $(1+9)/2=5$, so RMSNorm gives $(1/\sqrt5,3/\sqrt5)$. Both squared lengths are two; only the centered result has mean zero.

**In Python.** Item `normalization`:

```python
x = np.array([1., 3.])  # (2,), one token
centered = x - x.mean()  # (2,)
ln = centered / np.sqrt(np.mean(centered**2))  # (2,), epsilon=0
rms = x / np.sqrt(np.mean(x**2))  # (2,), epsilon=0
print(ln.tolist(), np.round(rms, 6).tolist())
print(round(np.linalg.norm(ln), 6), round(np.linalg.norm(rms), 6))
```

**[run here: actual output]**

```text
[-1.0, 1.0] [0.447214, 1.341641]
1.414214 1.414214
```

**Common mistakes.**

- Centering across tokens rather than across one token's features.
- Calling these unit-length normalizations.
- Using zero epsilon on a constant row and dividing by zero.

**Where you will use this.** Chapters 8.10 and 15.5; paper §3.1 uses LayerNorm. RMSNorm is a later variant, not a claim about the original paper.

**Exercises.**

1. ★ Give the centered vector for $(3,5)$.
2. ★★ Explain why RMSNorm does not generally have mean zero.
3. ★★ What does LayerNorm's normalized part return on a constant row with positive epsilon?
4. ★★★ Prove the length formula and explain what learned $\gamma,\beta$ can change.

<details><summary>Solutions</summary>

1. Its mean is four, so subtracting gives $(-1,1)$, the same centered pattern.
2. No mean is subtracted. Dividing all coordinates by a positive scalar scales the mean; it does not generally make it zero.
3. Centering gives zero and the denominator is positive. The normalized part is zero; after learned affine parameters the output is $\beta$.
4. Sum $\hat x_i^2=(x_i-\mu)^2/(v+\epsilon)$ over coordinates. The numerator total is $dv$, giving the stated ratio. Unequal gains rescale coordinates differently, and offsets translate them, so neither the pre-affine mean nor its length is generally preserved afterward.

</details>

Separate removing a direction from nonlinear rescaling.

<a id="projection"></a>
### 7. Orthogonal projection

**Definition.** The orthogonal projection of $y$ onto a subspace $S$ is the unique $p\in S$ for which $r=y-p$ is perpendicular to every vector in $S$. For $S=\operatorname{span}(a)$ with $a\ne0$, $p=ca$, where $c=(a^\top y)/(a^\top a)$.

**Why it exists / intuition.** A perpendicular shadow is the closest available answer, not an arbitrary stretch toward the target.

```text
      y
      | residual, perpendicular to the line
0-----p------------------ span(a)
```

**Theorem (closest point).** For any $z\in S$, $y-z=r+(p-z)$. Perpendicularity makes the cross term vanish, so $\|y-z\|^2=\|r\|^2+\|p-z\|^2$. Thus $p$ uniquely minimizes distance. For the line formula, $a^\top(y-ca)=0$ gives the coefficient; its denominator is positive. With orthonormal columns $Q$ spanning a general subspace, $p=QQ^\top y$: dotting the residual with each column verifies the defining condition.

**Worked example, by hand.** Adapted from assessment 03, problem 2. For $a=(1,2)$ and $y=(4,1)$, $a^\top y=4+2=6$, $a^\top a=1+4=5$, so $c=6/5$. Then $p=(6/5,12/5)$ and $r=(14/5,-7/5)$. Check $a^\top r=14/5-14/5=0$. Squared residual is $(196+49)/25=49/5$.

For full-column-rank $A$, least squares minimizes $\|y-A\theta\|^2$. Residual orthogonality gives the **normal equations** $A^\top A\theta=A^\top y$. The solution is unique because $z^\top A^\top Az=\|Az\|^2>0$ for nonzero $z$. Numerically we will prefer QR or SVD over explicitly forming an inverse.

**In Python.** Item `projection`:

```python
a = np.array([1., 2.])  # (2,)
y = np.array([4., 1.])  # (2,)
c = (a @ y)/(a @ a)
p = c*a  # (2,)
r = y-p  # (2,)
print(c, p.tolist(), np.round(r, 6).tolist())
print(round(a @ r, 6), round(r @ r, 6))
```

**[run here: actual output]**

```text
1.2 [1.2, 2.4] [2.8, -1.4]
0.0 9.8
```

**Common mistakes.**

- Confusing coefficient $c$ with projected vector $ca$.
- Omitting $a^\top a$ when the direction is not unit length.
- Calling any learned “projection” matrix an orthogonal projector.

**Where you will use this.** Chapter 17.7 describes what a head reads. Paper Eq. 1 produces a weighted value combination, generally neither perpendicular nor idempotent. LoRA likewise learns read/write directions rather than requiring an orthogonal projection.

**Exercises.**

1. ★ Project $(4,1)$ onto the horizontal axis.
2. ★★ Replace $a$ by $2a$. What changes?
3. ★★ Explain why an attention matrix need not satisfy $P^2=P$.
4. ★★★ Prove $P^2=P$ and $P^\top=P$ for $P=QQ^\top$, assuming $Q^\top Q=I$.

<details><summary>Solutions</summary>

1. The horizontal component is four, so projection is $(4,0)$ and residual $(0,1)$.
2. The numerator doubles and denominator quadruples, so the coefficient halves. Multiplication by the doubled direction restores the same projected vector.
3. Positive rows summing to one specify averaging, not idempotence. Applying an average again can mix information further; item 27 supplies a concrete counterexample.
4. Transposing gives $(QQ^\top)^\top=QQ^\top$. Multiplication gives $P^2=Q(Q^\top Q)Q^\top=QIQ^\top=P$. The middle identity is essential; arbitrary learned columns need not obey it.

</details>

<a id="chapter-b"></a>
## Chapter B: matrices as maps

> **Mental model.** A matrix has two useful faces: a table of coefficients and a machine that combines input coordinates into output coordinates. Rows specify output measurements; columns specify output contributions. Products connect machines. Solving asks which inputs can produce a requested output.

<a id="matrices"></a>
### 8. Matrices and linearity

**Definition.** An $m\times n$ real matrix $A$ is a rectangular array of entries $A_{ij}$, with $m$ rows and $n$ columns. A map $T$ is linear if $T(au+bv)=aT(u)+bT(v)$ for every allowed $u,v,a,b$. Relative to coordinate bases, matrices represent linear maps from $\mathbb R^n$ to $\mathbb R^m$.

**Why it exists / intuition.** A coefficient table becomes a map when multiplying inputs. Axis meanings determine which interpretation applies.

```text
n input coordinates -- A, shape (m,n) --> m output coordinates
```

**Theorem (matrix representation).** A linear map is determined by its action on the standard basis vectors $e_j$, each containing a single one. Since $x=\sum_jx_je_j$, linearity gives $T(x)=\sum_jx_jT(e_j)$. Put $T(e_j)$ in column $j$ of $A$; then this is exactly $Ax$. Conversely distributing the coordinate sums proves that every matrix map is linear.

**Worked example, by hand.** Let $A=[[1,2,0],[-1,0,3]]$. It has two rows and three columns; $A_{23}=3$ and its second column is $(2,0)$. With $u=(2,-1,4)$ and $v=(1,0,1)$, $Au=(0,10)$ and $Av=(1,2)$. Their sum is $(1,12)$. Applying $A$ to $u+v=(3,-1,5)$ gives $(3-2,-3+15)=(1,12)$, checking additivity in this case.

A fixed bias $b$ makes $Ax+b$ affine, linear only when $b=0$. ReLU, $\max(0,x_i)$ coordinatewise, is nonlinear: it discards negatives. Thus neural networks with activations cannot generally collapse into one matrix.

**In Python.** Item `matrices`:

```python
A = np.array([[1, 2, 0], [-1, 0, 3]])  # (2,3)
u = np.array([2, -1, 4])  # (3,)
v = np.array([1, 0, 1])  # (3,)
print(A.shape, A[1, 2], A[:, 1].tolist())
print((A @ (u+v)).tolist(), (A@u + A@v).tolist())
```

**[run here: actual output]**

```text
(2, 3) 3 [2, 0]
[1, 12] [1, 12]
```

**Common mistakes.**

- Reading the column index before the row index.
- Inferring linearity merely because zero maps to zero.
- Forgetting biases when combining neural-network layers.

**Where you will use this.** Chapters 2.4 and 15.4; paper Eq. 2 is affine → ReLU → affine, not one linear map.

**Exercises.**

1. ★ State the domain and output space of the worked $A$.
2. ★★ Why is $x\mapsto Ax+(1,1)$ not linear?
3. ★★ Give a nonlinear scalar function that maps zero to zero.
4. ★★★ Prove that composing two linear maps is linear; derive the bias of a composition of two affine maps.

<details><summary>Solutions</summary>

1. Three input coordinates give domain $\mathbb R^3$; two output coordinates give codomain $\mathbb R^2$.
2. At zero it returns $(1,1)$. Linearity requires $T(0)=T(0x)=0T(x)=0$.
3. Squaring works: $0^2=0$, but $(1+1)^2$ differs from $1^2+1^2$.
4. Apply linearity first to the inner map and then to the outer map to distribute arbitrary coefficients. For affine maps $F(x)=Ax+b$ and $G(y)=Cy+d$, substitution gives $G(F(x))=CAx+Cb+d$; the composed bias is $Cb+d$.

</details>

Now calculate that action rowwise and columnwise.

<a id="matvec"></a>
### 9. Matrix–vector multiplication

**Definition.** If $A\in\mathbb R^{m\times n}$ and $x\in\mathbb R^n$, then $y=Ax\in\mathbb R^m$ has entries $y_i=\sum_{j=1}^nA_{ij}x_j$. Equivalently, $Ax=\sum_jx_jA_{:j}$, where $A_{:j}$ is column $j$.

**Why it exists / intuition.** Rows describe output measurements; columns describe input contributions. Both read the same sum.

```text
rows:    [one output's weights] dot [all inputs] → one output
columns: input1 × column1 + input2 × column2 + ... → full output
```

**Theorem (column expansion).** Coordinate $i$ of $\sum_jx_jA_{:j}$ is $\sum_jx_jA_{ij}$, the defining coordinate of $Ax$. Thus the column view holds for every compatible input, not just for a diagram.

**Worked example, by hand.** Keep $A=[[1,2,0],[-1,0,3]]$ and $x=(2,-1,4)$. Row one gives $1(2)+2(-1)+0(4)=0$. Row two gives $-1(2)+0(-1)+3(4)=10$. Column expansion gives $2(1,-1)-(2,0)+4(0,3)=(2,-2)+(-2,0)+(0,12)=(0,10)$. Each route has inspected every input coordinate, even where a coefficient is zero.

Row-vector storage uses $x^\top A^\top=(Ax)^\top$: identical sums, transposed notation. Check one indexed entry to identify a program's convention.

**In Python.** Item `matvec`:

```python
A = np.array([[1, 2, 0], [-1, 0, 3]])  # (2,3)
x = np.array([2, -1, 4])  # (3,)
y = A @ x  # (2,)
columns = sum(x[j]*A[:, j] for j in range(3))  # (2,)
print(y.tolist(), columns.tolist())
```

**[run here: actual output]**

```text
[0, 10] [0, 10]
```

**Common mistakes.**

- Matching the input length to rows instead of columns.
- Multiplying corresponding entries and returning an array of unsummed products.
- Assuming row-vector storage changes the underlying linear map.

**Where you will use this.** Chapter 2.5, Chapter 15.4's dense layer, and each token's query/key/value construction in paper §3.2.2.

**Exercises.**

1. ★ What is $Ae_2$ for the example?
2. ★★ What happens to the output if only the third input increases by $t$?
3. ★★ Explain why $Ax=0$ does not necessarily imply $x=0$ for this shape.
4. ★★★ Prove that if $Ax=Bx$ for every $x$ in the same input space, then $A=B$.

<details><summary>Solutions</summary>

1. Only the second coefficient in the column combination survives, giving $(2,0)$.
2. The output change is $tA_{:3}=(0,3t)$, because all other contributions stay fixed.
3. A map with three input coordinates and only two output constraints can lose an input direction. Here $(-2,1,-2/3)$ gives first output $-2+2=0$ and second output $2-2=0$ despite being nonzero.
4. Evaluate the equality at each $e_j$. Then $Ae_j=Be_j$ says that column $j$ agrees. Every column agrees, hence every entry agrees, which is matrix equality.

</details>

Apply the map to several columns next.

<a id="matmul"></a>
### 10. Matrix–matrix multiplication and cost

**Definition.** For $A\in\mathbb R^{m\times k}$ and $B\in\mathbb R^{k\times n}$, $C=AB\in\mathbb R^{m\times n}$ is defined by $C_{ij}=\sum_{\ell=1}^kA_{i\ell}B_{\ell j}$. The shared dimension is contracted; the outer dimensions remain.

**Why it exists / intuition.** The three views agree: row–column dot products, combinations of columns, and composition with the rightmost map acting first.

```text
R^n -- B --> R^k -- A --> R^m
       right factor acts first
```

**Theorem (composition and associativity).** Expanding $A(Bx)$ gives $\sum_\ell A_{i\ell}\sum_jB_{\ell j}x_j$. Interchanging finite sums gives $\sum_j(\sum_\ell A_{i\ell}B_{\ell j})x_j=(ABx)_i$. Applying this identity to three maps proves $(AB)C=A(BC)$, or one can expand their matching double sums.

**Worked example, by hand.** Adapted from assessment 03, problem 3:
$A=[[1,2,0],[0,1,-1]]$, $B=[[1,0],[0,1],[2,3]]$.
The four dot products are $1+0+0=1$, $0+2+0=2$, $0+0-2=-2$, and $0+1-3=-2$. Hence $AB=[[1,2],[-2,-2]]$. The opposite product exists but is three by three, so cannot equal this two by two result.

There are $mn$ outputs, each requiring $k$ multiplications and $k-1$ additions in a direct evaluation: $mn(2k-1)$ arithmetic operations. The conventional leading FLOP count is $2mnk$, counting a multiply-add as two floating-point operations. Here those counts are twenty and twenty-four. They describe classical dense multiplication, not every possible algorithm or actual elapsed time.

**In Python.** Item `matmul`:

```python
A = np.array([[1, 2, 0], [0, 1, -1]])  # (2,3)
B = np.array([[1, 0], [0, 1], [2, 3]])  # (3,2)
C = A @ B  # (2,2)
print(C.tolist(), (B@A).tolist())
print(2*2*3*2, 2*2*(2*3-1))
```

**[run here: actual output]**

```text
[[1, 2], [-2, -2]] [[1, 2, 0], [0, 1, -1], [2, 7, -3]]
24 20
```

Read the second printed line as the answer to a question: how much arithmetic does a product need? `24` and `20` are exact counts for this algorithm, and they rule out the intuition of one operation per output entry. They do not say how many *seconds* a product takes. The [🔬 Do block](#do) tests whether a time model built from this count, $t=cn^3$, predicts sizes it was not fitted on.

**Common mistakes.**

- Treating $AB$ as entrywise multiplication, written $A\odot B$.
- Assuming commutativity because scalar multiplication commutes.
- Converting FLOPs to seconds without measured throughput.

**Where you will use this.** Chapters 2.6 and 8.13–8.14; paper Eq. 1 has two matmuls, and Table 1 compares their growth with sequence length.

**Exercises.**

1. ★ State the shape of $(5\times3)(3\times7)$.
2. ★★ Which map acts first in $ABCx$?
3. ★★ Explain why doubling all three dimensions multiplies the leading work by eight.
4. ★★★ Derive the row–column rule from composition, keeping free and summed indices distinct.

<details><summary>Solutions</summary>

1. The shared dimension three disappears; the result has shape five by seven.
2. $C$ acts first, then $B$, then $A$. Parentheses may choose an evaluation strategy but cannot exchange these maps.
3. The leading product is $2mnk$. Replacing each dimension by twice itself contributes three factors of two, hence a factor eight.
4. Write $z_\ell=\sum_jB_{\ell j}x_j$ and $y_i=\sum_\ell A_{i\ell}z_\ell$. Substitution and finite-sum regrouping give $y_i=\sum_j[\sum_\ell A_{i\ell}B_{\ell j}]x_j$. The bracket is the coefficient from input $j$ to output $i$, defining $(AB)_{ij}$. Indices $i,j$ survive; $\ell$ is summed.

</details>

Reversing addresses gives another useful operation.

<a id="transpose"></a>
### 11. Transpose and adjoint identity

**Definition.** The transpose of $A\in\mathbb R^{m\times n}$ is $A^\top\in\mathbb R^{n\times m}$ with $(A^\top)_{ji}=A_{ij}$. It exchanges row and column addresses without changing entry values.

**Why it exists / intuition.** Transpose moves an output-side dot-product measurement back to input coordinates, anticipating reverse-mode differentiation.

```text
A:       input vector → output vector
A.T:     output-side measurement → input-side measurement
```

**Theorem (adjoint identity).** $(Ax)^\top y=x^\top A^\top y$. Expand the left side as $\sum_i\sum_jA_{ij}x_jy_i$, then regroup by $j$. The result is $\sum_jx_j\sum_iA_{ij}y_i$, the right side. Also $(AB)^\top=B^\top A^\top$: entry $(j,i)$ on either side is $\sum_\ell A_{i\ell}B_{\ell j}$. The order reversal is forced by addresses and shapes.

**Worked example, by hand.** Let $A=[[1,2,3],[4,5,6]]$, $x=(1,0,-1)$, $y=(2,3)$. Then $Ax=(-2,-2)$, so $(Ax)\cdot y=-4-6=-10$. Meanwhile $A^\top y=(2+12,4+15,6+18)=(14,19,24)$ and $x\cdot(A^\top y)=14-24=-10$.

Transposing the table gives rows $(1,4),(2,5),(3,6)$. Reshaping its row-wise sequence gives $(1,2),(3,4),(5,6)$ instead. Shape equality cannot certify that the addresses were transformed correctly; distinct entries reveal the difference.

**In Python.** Item `transpose`:

```python
A = np.array([[1, 2, 3], [4, 5, 6]])  # (2,3)
x = np.array([1, 0, -1])  # (3,)
y = np.array([2, 3])  # (2,)
print(A.T.tolist(), A.reshape(3, 2).tolist())
print((A@x)@y, x@(A.T@y))
```

**[run here: actual output]**

```text
[[1, 4], [2, 5], [3, 6]] [[1, 2], [3, 4], [5, 6]]
-10 -10
```

**Common mistakes.**

- Replacing transpose by reshape because the target shape fits.
- Forgetting to reverse factor order in a transposed product.
- Treating transpose as inverse for a general matrix.

**Where you will use this.** Paper Eq. 1 forms $QK^\top$; Chapter 15.4 uses transposes to send gradient measurements backward.

**Exercises.**

1. ★ State $(A^\top)^\top$ and its shape.
2. ★★ Why does $QK^\top$ compare query rows with key rows?
3. ★★ Can a transpose exist when an inverse does not?
4. ★★★ Prove $(A+B)^\top=A^\top+B^\top$ for equal-shaped matrices.

<details><summary>Solutions</summary>

1. Transposing twice restores each address, so the result is $A$, shape two by three here.
2. Column $j$ of $K^\top$ is row $j$ of $K$ written vertically. Row $i$ of $Q$ dots with it, producing the query–key comparison at $(i,j)$.
3. Yes. Every rectangular matrix has a transpose, while a two-sided inverse is defined only for square invertible maps in this setting.
4. At address $(j,i)$ the left side is $(A+B)_{ij}=A_{ij}+B_{ij}$. The right side has that same sum at the same address. Since all entries agree, the matrices agree.

</details>

Reversal requires a map that changes nothing.

<a id="identity"></a>
### 12. Identity, diagonal, and permutation matrices

**Definition.** The identity $I_n$ has entries $\delta_{ij}$, where the **Kronecker delta** is one if $i=j$ and zero otherwise. A diagonal matrix $\operatorname{diag}(s_1,\ldots,s_n)$ has those entries on its main diagonal and zero elsewhere. A permutation matrix has exactly one one per row and column and zeros elsewhere.

**Why it exists / intuition.** These maps preserve, scale, or reorder coordinates. The all-ones vector and identity matrix are different objects.

```text
identity:    (a,b,c) → (a,b,c)
diagonal:    (a,b,c) → (s1*a,s2*b,s3*c)
permutation: (a,b,c) → (c,a,b), for one chosen ordering
```

**Theorem.** $I_mA=A=AI_n$ for $A\in\mathbb R^{m\times n}$. In $(AI_n)_{ij}=\sum_kA_{ik}\delta_{kj}$, only $k=j$ survives. The other identity is proved by selecting $k=i$. For a permutation matrix $P$, $P^\top P=I$: its columns are distinct standard basis vectors, with dot product one with themselves and zero with each other.

**Worked example, by hand.** With $x=(2,-1,4)$, multiplying by $I_3$ returns each coordinate. Choose rows of $P$ as $(0,0,1),(1,0,0),(0,1,0)$. Row dot products give $Px=(4,2,-1)$. Applying $P^\top$ restores $(2,-1,4)$, because its reordering reverses the first. Separately $\operatorname{diag}(2,3)$ means $[[2,0],[0,3]]$.

The **trace** $\operatorname{tr}(A)=\sum_iA_{ii}$ adds a square matrix's diagonal entries. It is a scalar, unlike `diag`, which can construct a matrix or extract its diagonal in code. Keep these operations distinct when reading covariance and projection formulas.

**In Python.** Item `identity`:

```python
I = np.eye(3, dtype=int)  # (3,3)
x = np.array([2, -1, 4])  # (3,)
P = I[[2, 0, 1]]  # (3,3), reorder rows
print((I@x).tolist(), (P@x).tolist())
print((P.T@P).tolist(), np.diag([2, 3]).tolist())
```

**[run here: actual output]**

```text
[2, -1, 4] [4, 2, -1]
[[1, 0, 0], [0, 1, 0], [0, 0, 1]] [[2, 0], [0, 3]]
```

**Common mistakes.**

- Substituting an all-ones matrix for $I$.
- Writing the same-sized identity on both sides of a rectangular matrix.
- Treating a permutation as a numerical change in feature values.

**Where you will use this.** Chapter 8.3's $\operatorname{diag}(p)-pp^\top$ and 8.6's permutation-equivariance proof; paper Eq. 1 supplies the attention map whose symmetry is analyzed there.

**Exercises.**

1. ★ What does $I_3$ do to zero?
2. ★★ Explain why a row permutation preserves Euclidean length.
3. ★★ Distinguish $\operatorname{diag}(p)$ and $pp^\top$.
4. ★★★ Prove $P^\top P=I$ by computing its individual entries.

<details><summary>Solutions</summary>

1. It returns the same three-coordinate zero vector.
2. Reordering changes neither the list of squared entries nor their sum. Taking its square root therefore gives the same length.
3. The diagonal construction places $p_i$ only at address $(i,i)$. The outer product places $p_ip_j$ at every address $(i,j)$; it generally includes nonzero off-diagonal entries.
4. Entry $(i,j)$ is the dot product of columns $i,j$. Each has one one. When $i=j$ they overlap once, giving one; when $i\ne j$ the ones occur in different rows, giving zero. These are precisely identity entries.

</details>

Some maps can be undone; others cannot.

<a id="inverse"></a>
### 13. Inverses and their limits

**Definition.** A square matrix $A\in\mathbb R^{n\times n}$ is invertible if a matrix $B$ satisfies $AB=BA=I_n$. That matrix is denoted $A^{-1}$. A square matrix without an inverse is singular.

**Why it exists / intuition.** An inverse reverses every output uniquely. Collapsing distinct inputs prevents unique reversal.

```text
x -- A --> y -- inverse A --> x
collapse two inputs to one output → no unique reverse journey
```

**Theorem (uniqueness).** If $B$ and $C$ are both inverses, $B=B(AC)=(BA)C=C$. If $Av=0$ for nonzero $v$, no inverse exists, because multiplying by it would imply $v=A^{-1}Av=0$. A square matrix is invertible exactly when elimination finds a pivot in every column; the next item explains that construction.

**Worked example, by hand.** Take $A=[[1,2],[3,7]]$ and candidate $B=[[7,-2],[-3,1]]$. Then $AB$ has entries $7-6=1$, $-2+2=0$, $21-21=0$, $-6+7=1$. In the reverse order, entries are $7-6=1$, $14-14=0$, $-3+3=0$, $-6+7=1$. Thus both products equal identity. To solve $Ax=(5,17)$, calculate $B(5,17)=(35-34,-15+17)=(1,2)$ and substitute: $(1+4,3+14)=(5,17)$.

Use `solve(A,b)` for a right-hand side; constructing the entire inverse is unnecessary. Rectangular maps can have one-sided inverses under rank assumptions, distinct from this two-sided definition.

**In Python.** Item `inverse`:

```python
A = np.array([[1., 2.], [3., 7.]])  # (2,2)
B = np.array([[7., -2.], [-3., 1.]])  # (2,2)
b = np.array([5., 17.])  # (2,)
print((A@B).tolist(), (B@A).tolist())
print(np.linalg.solve(A, b).round(6).tolist())
```

**[run here: actual output]**

```text
[[1.0, 0.0], [0.0, 1.0]] [[1.0, 0.0], [0.0, 1.0]]
[1.0, 2.0]
```

**Common mistakes.**

- Taking reciprocal entries instead of a matrix inverse.
- Assuming nonzero entries guarantee invertibility.
- Inferring numerical reliability merely from exact invertibility.

**Where you will use this.** Chapter 17.7's projection derivations and 17.8's conditioning; inverses are supporting mathematics, not an explicit step in paper Eq. 1.

**Exercises.**

1. ★ Find the inverse of $I$.
2. ★★ Explain why $[[1,2],[2,4]]$ has no inverse.
3. ★★ Does a matrix containing zero entries have to be singular?
4. ★★★ Derive $(AB)^{-1}=B^{-1}A^{-1}$ for invertible square factors.

<details><summary>Solutions</summary>

1. $I$ itself satisfies both required products.
2. Its product with $(-2,1)$ is zero. The nonzero null vector contradicts the existence of an inverse by the theorem above.
3. No. Identity has off-diagonal zeros and is its own inverse. Singularity concerns a loss of independent directions, not individual entries.
4. Multiply: $(AB)(B^{-1}A^{-1})=A(BB^{-1})A^{-1}=I$. The reverse product is $B^{-1}(A^{-1}A)B=I$. These two checks establish the inverse; the order reversal undoes the last-applied map first.

</details>

Reversal begins with rewriting equations equivalently.

<a id="elimination"></a>
### 14. Elimination and systems

**Definition.** A linear system is $Ax=b$. Its augmented matrix $[A\mid b]$ records coefficient rows and right-hand sides. Gaussian elimination uses reversible row swaps, nonzero row scalings, and addition of multiples of other rows to expose pivots, the leading nonzero coefficients. Variables without pivots are free.

**Why it exists / intuition.** Elimination removes unknowns while preserving constraints. Always transform the right-hand side too.

```text
full constraints → triangular staircase → back substitution
zero coefficients | nonzero right side → contradiction
zero coefficients | zero right side    → redundant equation
```

**Theorem (solution preservation).** Each allowed operation has an inverse: swap again, divide by the nonzero scale, or subtract the added multiple. A candidate solves the old equations if and only if it solves the new ones. Multiplication by zero fails this reversibility test.

**Worked example, by hand.** Adapted from lesson 024. Solve
$x+y+z=6$, $2x+3y+z=11$, $x-y+2z=5$.
Subtract twice row one from row two to get $y-z=-1$. Subtract row one from row three to get $-2y+z=-1$. Add twice the new row two to row three: $-z=-3$. Therefore $z=3$, then $y=2$, then $x=1$. Substitution gives $6,11,5$ in the original rows.

For a deficient example, $x+2y+z=4$ and $2x+4y+2z=8$ reduce to one constraint. Set $y=s,z=t$; then every solution is $(4-2s-t,s,t)$. Replacing the second right-hand side by nine gives $0=1$, so no solution exists. A free variable matters only after consistency is established.

**In Python.** Item `elimination`:

```python
M = np.array([[1., 1., 1., 6.], [2., 3., 1., 11.], [1., -1., 2., 5.]])  # (3,4)
M[1] -= 2*M[0]; M[2] -= M[0]
M[2] += 2*M[1]
z = M[2, 3]/M[2, 2]
y = M[1, 3] + z
x = M[0, 3] - y - z
print(M.tolist(), [x, y, z])
```

**[run here: actual output]**

```text
[[1.0, 1.0, 1.0, 6.0], [0.0, 1.0, -1.0, -1.0], [0.0, 0.0, -1.0, -3.0]] [np.float64(1.0), np.float64(2.0), np.float64(3.0)]
```

**Common mistakes.**

- Dividing by a zero pivot instead of searching another row.
- Declaring every zero row a contradiction.
- Checking the reduced equations but forgetting the originals.

**Where you will use this.** Chapter 17.2's nullspace analysis; least-squares supporting calculations for Chapters 17–18. Paper Eq. 1 itself requires multiplication, not solving a linear system.

**Exercises.**

1. ★ Verify the worked solution in the second original equation.
2. ★★ Explain why $y=2$, $x+y=5$ remains solvable despite its first x coefficient being zero.
3. ★★ Describe the effect of changing eight to nine in the deficient example.
4. ★★★ Prove that reducing $[A\mid I]$ to $[I\mid E]$ produces an inverse.

<details><summary>Solutions</summary>

1. Substitute to get $2(1)+3(2)+3=2+6+3=11$.
2. Swap the equations to expose an x pivot; $y=2$ then gives $x=3$. One zero candidate says nothing about the existence of another pivot.
3. Subtracting twice the first equation leaves zero coefficients with right side one. No values of the unknowns satisfy that row, so the entire system is inconsistent.
4. Each row operation is an invertible matrix acting on the left. Their product $E$ is invertible. The left block says $EA=I$, hence $A=E^{-1}$ and therefore $AE=I$. The right block began as $I$ and became $E$, giving both inverse identities.

</details>

Pivots and free variables describe visible and invisible directions.

<a id="spaces_rank"></a>
### 15. Column space, nullspace, and rank

**Definition.** For $A\in\mathbb R^{m\times n}$, its column space is $\operatorname{col}(A)=\{Ax:x\in\mathbb R^n\}$; its nullspace is $\ker A=\{x:Ax=0\}$. Rank is the dimension of the column space, and nullity is the dimension of the nullspace. Dimension counts independent directions in a basis, developed in the next item.

**Why it exists / intuition.** Column space describes reachable outputs; nullspace describes invisible inputs. They occupy different spaces.

```text
input: visible choices + invisible changes -- A --> reachable outputs
```

**Theorem (rank–nullity).** $\operatorname{rank}(A)+\dim\ker A=n$. If elimination has $r$ pivots, its pivot columns form an independent spanning set of columns. Row operations preserve column relations because they are invertible. There are $n-r$ free variables. Set one free variable to one and the others to zero, solving the pivot variables each time. The resulting homogeneous solutions are independent because of their free coordinates and span every homogeneous solution. Thus nullity is $n-r$.

**Worked example, by hand.** For $A=[[1,0,1],[0,1,1]]$, $Ax=(x_1+x_3,x_2+x_3)$. Its first two columns reach every vector in $\mathbb R^2$, so rank is two. Solving $Ax=0$ gives $x_1=-t,x_2=-t,x_3=t$: nullspace basis $(-1,-1,1)$, nullity one. A particular solution for $(2,3)$ is $p=(2,3,0)$. With $t=4$, $p+4(-1,-1,1)=(-2,-1,4)$, still mapped to $(2,3)$.

**Theorem (all solutions).** If $Ap=b$, then $Ax=b$ exactly when $A(x-p)=0$. Hence the solution set is $p+\ker A$. Existence depends on $b$ belonging to the column space; uniqueness depends on a zero nullspace.

**In Python.** Item `spaces_rank`:

```python
A = np.array([[1, 0, 1], [0, 1, 1]])  # (2,3)
n = np.array([-1, -1, 1])  # (3,)
p = np.array([2, 3, 0])  # (3,)
print((A@n).tolist(), (A@(p+4*n)).tolist())
print(int(np.linalg.matrix_rank(A)), 3-int(np.linalg.matrix_rank(A)))
```

**[run here: actual output]**

```text
[0, 0] [2, 3]
2 1
```

**Common mistakes.**

- Subtracting rank from output height instead of input width for nullity.
- Using reduced columns as a basis for the original column space.
- Treating numerical rank from a tolerance as exact algebraic rank.

**Where you will use this.** Chapters 17.2–17.3 and 17.9; paper §3.2.2's narrow head maps impose rank bounds.

**Exercises.**

1. ★ Name the spaces containing the example's outputs and null vectors.
2. ★★ Can a linear map from three coordinates to two be injective?
3. ★★ Why does a nullspace direction preserve predictions of a linear model?
4. ★★★ Prove $\operatorname{rank}(AB)\le\min(\operatorname{rank}A,\operatorname{rank}B)$.

<details><summary>Solutions</summary>

1. Outputs lie in $\mathbb R^2$; null vectors lie in $\mathbb R^3$, the domain.
2. No. Rank is at most two, so rank–nullity gives nullity at least one. Distinct inputs differing by a null vector share an output.
3. If $Xv=0$, then $X(\theta+v)=X\theta+Xv=X\theta$. Predictions on these rows cannot distinguish the parameters.
4. Each column of $AB$ is an output of $A$, giving the bound by rank of $A$. Also $\operatorname{col}(AB)=A(\operatorname{col}B)$. A basis of $\operatorname{col}B$ with $r$ members maps to a spanning list with at most $r$ independent members. Therefore the image's dimension cannot exceed rank of $B$.

</details>

Define independence to justify unique coordinates.

<a id="basis"></a>
### 16. Independence and bases

**Definition.** Vectors $v_1,\ldots,v_r$ are linearly independent if $\sum_i c_iv_i=0$ implies all $c_i=0$. A basis of a space is an independent spanning list. The dimension of a finite-dimensional space is its basis length.

**Why it exists / intuition.** Spanning supplies enough directions; independence removes redundancy. Together they guarantee unique coordinates.

```text
spanning: every destination can be reached
independent: no nontrivial combination returns to zero
basis: every destination has exactly one coefficient list
```

**Theorem (unique coordinates).** If two coefficient lists describe the same vector, subtract their expansions. Independence forces every coefficient difference to vanish. Conversely, a nontrivial zero combination would give two coordinate lists for zero, so uniqueness requires independence.

**Theorem (dimension is well-defined).** Any independent list has at most as many members as any spanning list of the same space. Successively express each independent vector in the spanning list and replace a still-unused spanning vector with nonzero coefficient. Such a vector must exist, or the new independent vector would lie in the span of its predecessors. Each reversible replacement preserves spanning. The supply of spanning vectors limits the process. Applying this inequality both ways to two bases proves their lengths agree.

**Worked example, by hand.** For basis candidates $p=(1,1)$ and $q=(1,-1)$, the equation $ap+bq=0$ gives $a+b=0$, $a-b=0$, hence $a=b=0$. To represent $x=(5,1)$ solve $a+b=5$, $a-b=1$. Adding gives $2a=6$, so $a=3,b=2$. Check $3p+2q=(3+2,3-2)=(5,1)$.

**In Python.** Item `basis`:

```python
P = np.array([[1., 1.], [1., -1.]])  # (2,2)
x = np.array([5., 1.])  # (2,)
c = np.linalg.solve(P, x)  # (2,)
print(c.tolist(), (P@c).tolist())
```

**[run here: actual output]**

```text
[3.0, 2.0] [5.0, 1.0]
```

**Common mistakes.**

- Assuming a list of $r$ vectors spans an $r$-dimensional space.
- Including zero in an independent list.
- Confusing ambient coordinates with basis coefficients.

**Where you will use this.** Chapter 17.7 constructs bases for head subspaces; paper §3.2.2's learned coordinates need not be orthogonal bases.

**Exercises.**

1. ★ Give a dependence relation for $(1,2),(2,4)$.
2. ★★ Why does a list containing zero fail independence?
3. ★★ Give the coordinates of $p$ itself in the worked basis.
4. ★★★ Prove that appending a vector outside an independent list's span preserves independence.

<details><summary>Solutions</summary>

1. Twice the first minus the second equals zero, with nonzero coefficients. That suffices to prove dependence.
2. Put coefficient one on zero and zero on all other vectors. The combination vanishes without all coefficients vanishing.
3. Coefficients $(1,0)$ reproduce $p$; uniqueness excludes another list.
4. Suppose $\sum c_iv_i+aw=0$. If $a\ne0$, rearranging expresses $w$ as a combination of the old vectors, contradicting its selection. Thus $a=0$, and independence of the old list forces all $c_i=0$. This is the basis-extension step used later to complete orthonormal directions.

</details>

Changing a basis changes the description of a map.

<a id="change_basis"></a>
### 17. Change of basis

**Definition.** Let the invertible matrix $P$ contain a basis as its columns. A vector's coordinates $c$ in that basis satisfy $x=Pc$, hence $c=P^{-1}x$. If $A$ maps the space to itself, its matrix in the new basis is $C=P^{-1}AP$; such matrices are called similar.

**Why it exists / intuition.** New coordinates describe the same map. Convert both input and output address systems.

```text
new coordinates c -- P --> old coordinates x -- A --> old output
new output        <-- P^-1 --------------------------'
```

**Theorem (similarity formula).** Starting from $x=Pc$, applying $A$ gives $APc$. Convert that output back by multiplying by $P^{-1}$, giving $P^{-1}APc$. Since the formula holds for every $c$, this is the new matrix. Merely multiplying on one side changes only one address system.

**Worked example, by hand.** Let $A=[[2,1],[1,2]]$, $P=[[1,1],[1,-1]]$. Since $P^2=2I$, $P^{-1}=P/2$. The first column of $AP$ is $(3,3)$, the second $(1,-1)$. Multiplying by $P/2$ gives $C=\operatorname{diag}(3,1)$. For $x=(4,2)$, $c=((4+2)/2,(4-2)/2)=(3,1)$. Applying the map twice in these coordinates gives $(3^2\cdot3,1^2\cdot1)=(27,1)$; converting back gives $(28,26)$. Direct application gives first $(10,8)$, then $(28,26)$.

General basis changes need not preserve coordinate lengths or angles. These columns are perpendicular but nonunit; orthonormal bases avoid the scale discrepancy.

**In Python.** Item `change_basis`:

```python
P = np.array([[1., 1.], [1., -1.]])  # (2,2)
A = np.array([[2., 1.], [1., 2.]])  # (2,2)
C = np.linalg.solve(P, A@P)  # (2,2)
x = np.array([4., 2.])  # (2,)
print(C.tolist(), np.linalg.solve(P, x).tolist())
print((A@A@x).tolist())
```

**[run here: actual output]**

```text
[[3.0, 0.0], [-0.0, 1.0]] [3.0, 1.0]
[28.0, 26.0]
```

**Common mistakes.**

- Using $PAP^{-1}$ with the opposite coordinate convention.
- Assuming every basis change preserves coordinate norms.
- Reordering basis columns without also reordering coordinates.

**Where you will use this.** Chapters 17.4–17.6; paper §3.5's sinusoidal position shifts become simple rotations in paired coordinates.

**Exercises.**

1. ★ Recover $x$ from the worked coordinate vector $(3,1)$.
2. ★★ Why is $P^{-1}$ defined for a basis matrix?
3. ★★ What does the diagonal $C$ tell you about each basis direction?
4. ★★★ Prove $A^k=PC^kP^{-1}$ for nonnegative integers $k$.

<details><summary>Solutions</summary>

1. $3(1,1)+(1,-1)=(4,2)$.
2. Its independent columns give a trivial nullspace and, being a full basis, reach every output. Elimination therefore has a pivot in every column and constructs the inverse.
3. The first basis vector is scaled by three and the second by one. Neither is mixed into the other in these coordinates.
4. For $k=0$, both sides are identity. If the formula holds for $k$, multiply by $A=PCP^{-1}$: $PC^kP^{-1}PCP^{-1}=PC^{k+1}P^{-1}$. The middle inverse and basis cancel, establishing induction.

</details>

<a id="chapter-c"></a>
## Chapter C: geometry of a map

> **Mental model.** A matrix may rotate, stretch, shear, or collapse directions. Decompositions reveal those actions in useful coordinates. Verify reconstruction and geometry separately.

<a id="orthogonal_qr"></a>
### 18. Orthogonality, rotations, and QR

**Definition.** Vectors are orthonormal when their mutual dot products are zero and each has length one. A square orthogonal matrix satisfies $Q^\top Q=I$, hence $Q^{-1}=Q^\top$. A thin QR factorization of a full-column-rank $m\times n$ matrix, $m\ge n$, is $A=QR$ with $Q\in\mathbb R^{m\times n}$ having orthonormal columns and $R\in\mathbb R^{n\times n}$ upper triangular.

**Why it exists / intuition.** Perpendicular unit directions preserve geometry. QR constructs them while recording original-column coefficients in a triangular table.

```text
new column → subtract earlier shadows → normalize remainder
original columns = orthonormal directions × triangular coefficients
```

**Theorem (geometry preservation).** $(Qx)^\top(Qy)=x^\top Q^\top Qy=x^\top y$ whenever $Q^\top Q=I$. Thus lengths and angles are preserved. The planar rotation $R(\theta)=[[\cos\theta,-\sin\theta],[\sin\theta,\cos\theta]]$ satisfies this by $\cos^2\theta+\sin^2\theta=1$. Orthogonal matrices also include reflections; they need not all be rotations.

**Worked example, by hand.** Adapted from lesson 027. Let $a_1=(1,1,0)$, $a_2=(1,0,1)$. Gram–Schmidt gives $q_1=a_1/\sqrt2$. Its dot product with $a_2$ is $1/\sqrt2$. Remove that shadow: $u_2=a_2-(1/\sqrt2)q_1=(1/2,-1/2,1)$. Its squared norm is $1/4+1/4+1=3/2$, so $q_2=(1,-1,2)/\sqrt6$. Therefore
$$R=\begin{bmatrix}\sqrt2&1/\sqrt2\\0&\sqrt{3/2}\end{bmatrix}.$$
Column one reconstructs as $\sqrt2q_1=a_1$; column two as $q_1/\sqrt2+\sqrt{3/2}q_2=a_2$. The residual is nonzero because the original columns are independent. Repeating this subtraction constructs QR by induction.

Least squares solves $R\theta=Q^\top y$. Numerical Householder QR uses $H=I-2ww^\top$ with unit $w$; expansion gives $H^\top H=I$. Lesson 067 derives reflector signs and numerical error checks.

**In Python.** Item `orthogonal_qr`:

```python
A = np.array([[1., 1.], [1., 0.], [0., 1.]])  # (3,2)
q1 = A[:, 0]/np.linalg.norm(A[:, 0])  # (3,)
u2 = A[:, 1] - q1*(q1@A[:, 1])  # (3,)
Q = np.column_stack([q1, u2/np.linalg.norm(u2)])  # (3,2)
R = Q.T@A  # (2,2)
print(np.round(Q, 6).tolist(), np.round(R, 6).tolist())
print(np.allclose(Q.T@Q, np.eye(2)), np.allclose(Q@R, A))
```

**[run here: actual output]**

```text
[[0.707107, 0.408248], [0.707107, -0.408248], [0.0, 0.816497]] [[1.414214, 0.707107], [0.0, 1.224745]]
True True
```

For two subspaces with orthonormal basis matrices $U,V$, their **principal angles** are defined by $\theta_i=\arccos\sigma_i(U^\top V)$. These cosines generalize the unit-vector dot product used in Chapter 17.7. They lie in $[0,1]$: orthogonal projection cannot increase length, so $\|U^\top Vx\|\le\|Vx\|=\|x\|$.

**Common mistakes.**

- Treating rectangular $QQ^\top$ as identity.
- Normalizing a zero Gram–Schmidt remainder.
- Rejecting a QR solely because paired column/row signs differ.

**Where you will use this.** Chapter 17.4's RoPE proof and 17.7's subspaces; paper §3.5's positional rotations. Here $Q$ means a QR factor, not an attention query matrix.

**Exercises.**

1. ★ Verify $q_1^\top q_2=0$ symbolically.
2. ★★ Explain the failure if $a_2=2a_1$.
3. ★★ For tall $Q$, what does $QQ^\top$ do?
4. ★★★ Prove that nonzero mutually orthogonal vectors are independent.

<details><summary>Solutions</summary>

1. The numerator is $1-1+0=0$, with nonzero denominator $\sqrt{12}$.
2. Subtracting the entire projection leaves zero. No additional independent direction remains, and division by its norm is invalid.
3. It projects onto the column space of $Q$: it keeps components along its columns and removes perpendicular components. It is identity only if those columns span the whole output space.
4. Dot $\sum_i c_iv_i=0$ with $v_j$. All cross terms vanish, leaving $c_j\|v_j\|^2=0$. Nonzero $v_j$ has positive squared norm, so $c_j=0$ for each $j$.

</details>

Determinants summarize another geometric property.

<a id="determinant"></a>
### 19. Determinants and volume

**Definition.** The determinant of a square matrix is the normalized alternating multilinear function of its columns: linear in each column separately, zero when two columns coincide, and one on identity. For $[[a,b],[c,d]]$, it is $ad-bc$.

**Why it exists / intuition.** Transformed unit edges enclose a region. Its volume change and orientation reveal expansion or collapse.

```text
unit square -- A --> parallelogram
absolute determinant: area multiplier; sign: orientation
```

**Theorem (determinant facts).** The determinant exists uniquely; $\det(AB)=\det A\det B$, $\det A^\top=\det A$, and $\det A\ne0$ exactly when $A$ is invertible. Its absolute value is the volume multiplier. **[from docs]** These general statements are proved in [Axler, Linear Algebra Done Right, §§9C and 7F](https://linear.axler.net/LADR4e.pdf). [Lesson 065](../prereq/lessons/08_deeper_linear_algebra/065_determinants_from_multilinearity.md) supplies a full local construction from permutation signs, cofactors, and elimination; that proof is deeper than our geometric introduction.

Column addition preserves determinant: expand the changed slot $a_j+ta_k$; the extra term repeats column $k$ and vanishes. Swapping columns negates it: expand a determinant with $u+v$ in both slots; the equal-column terms vanish, leaving the two swapped terms as negatives. These arguments explain rules rather than relying on a sign mnemonic.

**Worked example, by hand.** For $A=[[2,1],[0,3]]$, determinant is $2(3)-1(0)=6$. The transformed edges $(2,0),(1,3)$ enclose base two times height three. Swapping rows gives $[[0,3],[2,1]]$ with determinant $0-6=-6$. Scaling the whole matrix by two gives determinant $(4)(6)-(2)(0)=24$: both edges were doubled, so area quadruples. Its trace is $2+3=5$, a different scalar summary.

**In Python.** Item `determinant`:

```python
A = np.array([[2., 1.], [0., 3.]])  # (2,2)
S = A[[1, 0]]  # (2,2), one row swap
print(round(np.linalg.det(A), 6), round(np.linalg.det(S), 6))
print(round(np.linalg.det(2*A), 6), np.trace(A))
```

**[run here: actual output]**

```text
6.0 -6.0
24.0 5.0
```

**Common mistakes.**

- Calling negative determinant negative geometric volume.
- Applying determinant to a nonsquare matrix.
- Using determinant magnitude as a condition number.

**Where you will use this.** Chapter 17.5's characteristic equation and geometric interpretation of singularity. Determinants support the analysis, not paper Eq. 1's implementation.

**Exercises.**

1. ★ What is the determinant after swapping the same rows again?
2. ★★ What does zero determinant mean geometrically?
3. ★★ Why can a tiny determinant coexist with balanced directional scaling?
4. ★★★ Derive $\det(cA)=c^n\det A$ from multilinearity.

<details><summary>Solutions</summary>

1. Another sign reversal restores six, as does restoring the original matrix.
2. At least one independent direction is lost, so a full-dimensional region collapses to lower dimension and has zero volume in the original dimension.
3. The matrix $\epsilon I$ scales every direction equally by positive $\epsilon$, yet its determinant is $\epsilon^n$. The product of scales can be tiny while their ratio is one.
4. Scaling $A$ scales each of its $n$ columns. Pull scalar $c$ out of each slot separately. Their product is $c^n$, leaving the original determinant. This includes $c=0$ and shows why determinant is not linear in the whole matrix.

</details>

Eigenvectors expose individual preserved directions.

<a id="eigen"></a>
### 20. Eigenvalues and power iteration

**Definition.** A nonzero vector $v$ is an eigenvector of square $A$ with eigenvalue $\lambda$ if $Av=\lambda v$. Its eigenspace is $\ker(A-\lambda I)$. Eigenvalues solve $\det(\lambda I-A)=0$, the characteristic equation.

**Why it exists / intuition.** An eigenvector stays on its line; its eigenvalue gives stretching, reversal, or annihilation.

```text
v -- A --> lambda*v       (same line, possibly reversed)
```

**Worked example, by hand.** For $A=[[2,1],[1,2]]$, the characteristic determinant is $(\lambda-2)^2-1=(\lambda-3)(\lambda-1)$. The roots are three and one. At three, $(A-3I)v=0$ requires $v_2=v_1$, giving $(1,1)$; at one it requires $v_2=-v_1$, giving $(1,-1)$. Direct products give $(3,3)$ and $(1,-1)$.

**Power iteration** repeatedly applies $A$ and normalizes. Starting with $(1,0)$, unnormalized successive vectors are $(2,1),(5,4),(14,13),(41,40)$. The last normalized vector is $(41,40)/\sqrt{3281}$. Its Rayleigh quotient $x^\top Ax/(x^\top x)$ is $9842/3281$, approaching three.

**Theorem (scoped convergence).** If a real matrix has an eigenbasis, a unique eigenvalue of largest absolute magnitude, and the starting vector has a nonzero coefficient in its direction, power iteration approaches that eigenvector's line. Write $x=\sum_i c_iv_i$. Then $A^kx=\lambda_1^k[c_1v_1+\sum_{i>1}c_i(\lambda_i/\lambda_1)^kv_i]$. The ratios tend to zero. Normalization removes the common magnitude; a negative dominant eigenvalue can alternate signs. Ties or missing starting components invalidate this conclusion.

Not every real matrix has real eigenvectors: a quarter-turn has characteristic polynomial $\lambda^2+1$, with complex roots $\pm i$, where $i^2=-1$. Not every matrix has an eigenbasis: $[[1,1],[0,1]]$ has only the eigendirection $(1,0)$. [Lesson 066](../prereq/lessons/08_deeper_linear_algebra/066_complex_roots_factorization_and_eigenvalues.md) proves the complex-root existence theorem, beyond our scope.

**In Python.** Item `eigen`:

```python
A = np.array([[2., 1.], [1., 2.]])  # (2,2)
x = np.array([1., 0.])  # (2,)
for _ in range(4):
    x = A@x; x /= np.linalg.norm(x)  # (2,)
print(np.round(x, 6).tolist(), round(x@A@x, 6))
print((A@np.array([1, 1])).tolist(), (A@np.array([1, -1])).tolist())
```

**[run here: actual output]**

```text
[0.715782, 0.698324] 2.999695
[3.0, 3.0] [1.0, -1.0]
```

**Common mistakes.**

- Allowing zero as an eigenvector.
- Assuming invertibility implies diagonalizability.
- Claiming power iteration converges without its hypotheses.

**Where you will use this.** Chapters 17.5 and 18.2; Hessian eigenvalues describe curvature. This is supporting optimization mathematics, not a separate paper equation.

**Exercises.**

1. ★ What does a negative eigenvalue do to its direction?
2. ★★ Can zero be an eigenvalue of a nonzero matrix?
3. ★★ What if power iteration starts at $(1,-1)$ in the example?
4. ★★★ Prove that eigenvectors for two distinct eigenvalues are independent.

<details><summary>Solutions</summary>

1. It reverses direction as well as scaling length by the absolute value.
2. Yes: $\operatorname{diag}(1,0)$ kills a nonzero second-coordinate vector. The eigenvector must be nonzero; its eigenvalue may be zero.
3. That vector already has eigenvalue one. Every normalized iterate stays on its line, because the dominant eigendirection's starting coefficient is zero.
4. Suppose $au+bv=0$, with eigenvalues $\lambda\ne\mu$. Apply $A$, then subtract $\mu$ times the original equation: $a(\lambda-\mu)u=0$. Since $u\ne0$ and eigenvalues differ, $a=0$, then $b=0$ since $v\ne0$.

</details>

Symmetry guarantees an eigenbasis.

<a id="symmetric"></a>
### 21. Symmetry, quadratic forms, spectral theorem

**Definition.** A real matrix $S$ is symmetric if $S^\top=S$. Its quadratic form is $x^\top Sx$. It is positive semidefinite (PSD) when this is nonnegative for every $x$, positive definite (PD) when positive for every nonzero $x$, and indefinite when it takes both signs.

**Why it exists / intuition.** Quadratic forms assign costs to displacements. Symmetry permits perpendicular coordinates with separate scalar contributions.

```text
x → orthogonal eigen-coordinates z → sum of lambda_i * z_i²
```

**Theorem (real spectral theorem).** Every real symmetric matrix has an orthonormal eigenbasis, so $S=Q\Lambda Q^\top$ for orthogonal $Q$ and real diagonal $\Lambda$. **[from docs]** For the existence proof see [Axler §7B](https://linear.axler.net/LADR4e.pdf), or the local [lesson 047](../prereq/lessons/05_calculus/047_hessians_extrema_and_the_spectral_theorem.md), after learning compactness and differentiation. We use this stated theorem rather than silently assuming those analysis prerequisites.

Two consequences have short proofs. Distinct eigenvalues have orthogonal eigenvectors, because $\lambda u^\top v=(Su)^\top v=u^\top Sv=\mu u^\top v$. Also $x=Qz$ gives $x^\top Sx=\sum_i\lambda_i z_i^2$. Thus PSD is equivalent to nonnegative eigenvalues and PD to positive ones: sufficiency follows termwise; necessity follows by testing one eigenvector.

**Worked example, by hand.** For $S=[[2,1],[1,2]]$, take columns of $Q$ as $(1,1)/\sqrt2$ and $(1,-1)/\sqrt2$, with $\Lambda=\operatorname{diag}(3,1)$. Multiplying $Q\Lambda Q^\top$ reconstructs $S$. At $x=(2,-1)$, the form is $2(4)+2(2)(-1)+2(1)=8-4+2=6$. In eigen-coordinates $z=(1/\sqrt2,3/\sqrt2)$, it is $3/2+9/2=6$.

The **Hessian** $H$ is the matrix of second partial derivatives of a scalar loss. For a twice continuously differentiable loss it is symmetric (the equality-of-mixed-partials theorem is taught in part 3). Near a stationary point, the quadratic term is $\tfrac12\Delta x^\top H\Delta x$. Its eigenvalues measure curvature along unit eigenvectors; a negative value exposes a decreasing quadratic direction.

**In Python.** Item `symmetric`:

```python
S = np.array([[2., 1.], [1., 2.]])  # (2,2)
Q = np.array([[1., 1.], [1., -1.]])/np.sqrt(2)  # (2,2)
D = np.diag([3., 1.])  # (2,2)
x = np.array([2., -1.])  # (2,)
print(np.allclose(Q@D@Q.T, S), x@S@x)
print(np.linalg.eigvalsh(S).tolist())
```

**[run here: actual output]**

```text
True 6.0
[1.0, 3.0]
```

**Common mistakes.**

- Calling PSD the same as invertible.
- Forgetting that symmetric off-diagonal entries contribute twice to a quadratic form.
- Assuming a zero Hessian eigenvalue proves a flat loss in all higher orders.

**Where you will use this.** Chapters 17.5–17.6 and 18.2; curvature governs the optimization behind paper §5.3's training recipe.

**Exercises.**

1. ★ Classify $\operatorname{diag}(3,0)$.
2. ★★ Classify $\operatorname{diag}(3,-1)$.
3. ★★ Explain why $A^\top A$ is symmetric.
4. ★★★ Prove $A^\top A$ is PSD and is PD exactly when $A$ has independent columns.

<details><summary>Solutions</summary>

1. PSD but not PD: its form is $3x_1^2$, which vanishes on nonzero vectors with $x_1=0$.
2. Indefinite: test the first coordinate direction for a positive value and the second for a negative value.
3. Transposing reverses factors: $(A^\top A)^\top=A^\top A$.
4. The form is $x^\top A^\top Ax=\|Ax\|_2^2\ge0$. It is positive for every nonzero $x$ exactly when no nonzero $x$ satisfies $Ax=0$. That is precisely independence of the columns, by the definition of a zero linear combination.

</details>

Apply the spectral theorem to $A^\top A$ next.

<a id="svd"></a>
### 22. SVD and pseudoinverse

**Definition.** A singular value decomposition of $A\in\mathbb R^{m\times n}$ is $A=U\Sigma V^\top$, with full orthogonal factors $U$ of shape $(m,m)$, $V$ of shape $(n,n)$, and nonnegative rectangular diagonal $\Sigma$ of shape $(m,n)$. The singular values satisfy $\sigma_1\ge\cdots\ge\sigma_p\ge0$, $p=\min(m,n)$. A compact SVD retains only the $r$ positive values: factors have shapes $(m,r),(r,r),(n,r)$.

**Why it exists / intuition.** For column inputs, read with $V^\top$, stretch with $\Sigma$, write with $U$. Row inputs instead read $U$ directions.

```text
input direction v_i -- A --> sigma_i × output direction u_i
zero sigma_i: input direction disappears
```

**Theorem (SVD existence).** Diagonalize the PSD matrix $A^\top A$. For each positive eigenvalue $\sigma_i^2$, define $u_i=Av_i/\sigma_i$. Then $u_i^\top u_j=v_i^\top A^\top Av_j/(\sigma_i\sigma_j)=\delta_{ij}$. Zero eigenvalues satisfy $\|Av_i\|^2=0$. Expanding any input in the full $v_i$ basis therefore gives $A=\sum_{i=1}^r\sigma_i u_iv_i^\top$. Complete the $u_i$ to an orthonormal output basis using basis extension and Gram–Schmidt. This constructs the full factorization, conditional only on the stated spectral theorem. It never divides by zero.

**Theorem (row rank).** Row space is the span of rows, viewed in the input coordinate space. It has the same dimension as column space: transposing the compact SVD exchanges $U_r,V_r$ and retains exactly the same positive scales, so $A^\top$ also has rank $r$. Its column space is the row space of $A$.

**Worked example, by hand.** For $A=[[1,1],[1,1],[0,0]]$, $A^\top A=[[2,2],[2,2]]$ has eigenvalues four and zero. Thus the singular values are two and zero. Choose $v=(1,1)/\sqrt2$ and $u=(1,1,0)/\sqrt2$; then $A=2uv^\top$. The perpendicular input $(1,-1)$ disappears.

The pseudoinverse is $A^+=V_r\Sigma_r^{-1}U_r^\top$, reciprocating only positive values. For $y=(2,4,5)$ the best reachable output is $(3,3,0)$. All parameters with $\theta_1+\theta_2=3$ give that output; $A^+y=(3/2,3/2)$ is the shortest. Adding $(t,-t)$ adds $2t^2$ to squared parameter length. The residual $(-1,1,5)$ has squared length $1+1+25=27$.

**In Python.** Item `svd`:

```python
A = np.array([[1., 1.], [1., 1.], [0., 0.]])  # (3,2)
u = np.array([1., 1., 0.])/np.sqrt(2)  # (3,)
v = np.array([1., 1.])/np.sqrt(2)  # (2,)
print(np.allclose(2*np.outer(u, v), A))
print(np.linalg.svd(A, compute_uv=False).round(6).tolist())
print((np.linalg.pinv(A)@np.array([2., 4., 5.])).round(6).tolist())
```

**[run here: actual output]**

```text
True
[2.0, 0.0]
[1.5, 1.5]
```

**Common mistakes.**

- Calling singular values signed eigenvalues of $A$.
- Dividing by a zero singular value.
- Comparing singular-vector signs instead of reconstruction and subspaces.

**Where you will use this.** Chapter 17.6; paper §3.2.2's rectangular projections are maps described by SVD, although training does not explicitly factor them.

**Exercises.**

1. ★ Give the compact shapes for the example.
2. ★★ What happens if both $u$ and $v$ change sign?
3. ★★ What are the singular values of $\operatorname{diag}(-3,2)$?
4. ★★★ Derive why the pseudoinverse selects the minimum-norm least-squares solution.

<details><summary>Solutions</summary>

1. Rank is one: shapes are three by one, one by one, and two by one for $U_r,\Sigma_r,V_r$.
2. Their outer product is unchanged because the two negative factors cancel. The same map is reconstructed.
3. The Gram matrix has diagonal nine and four. Their nonnegative square roots are three and two.
4. Decompose $y$ along the output singular directions plus their perpendicular complement. Minimizing output error requires $\sigma_i c_i=u_i^\top y$ on each positive mode; the perpendicular remainder is unreachable. Nullspace coordinates of the input do not change this error. Orthogonality makes input squared norm equal to the sum of all coordinate squares, so setting every free nullspace coordinate to zero uniquely minimizes it. Those are exactly $A^+y$'s coordinates.

</details>

Retain selected scales to approximate the map.

<a id="low_rank"></a>
### 23. Low-rank approximation and LoRA

**Definition.** The truncated SVD $A_r=\sum_{i=1}^r\sigma_i u_iv_i^\top$ has rank at most $r$. The Frobenius norm is $\|A\|_F=\sqrt{\sum_{ij}A_{ij}^2}$; the operator or spectral norm is $\|A\|_2=\max_{\|x\|_2=1}\|Ax\|_2=\sigma_1$.

**Why it exists / intuition.** A narrow intermediate representation reduces possible independent changes, potentially saving storage and arithmetic while losing directions.

```text
n inputs → r intermediate coordinates → m outputs
factor storage r(n+m), instead of mn entries
```

**Theorem (Eckart–Young).** Among matrices of rank at most $r<p$, truncated SVD minimizes both norms, with errors $\|A-A_r\|_F^2=\sum_{i>r}\sigma_i^2$ and $\|A-A_r\|_2=\sigma_{r+1}$. Here is a proof in both norms.

For any candidate $B$, project onto its column space with $P$. Columnwise Pythagoras gives $\|A-B\|_F^2\ge\|A\|_F^2-\|PA\|_F^2$. Write $t_i=\|Pu_i\|^2$. Each lies in $[0,1]$, and their sum is at most $r$: expand $P$ in an orthonormal basis of its range and sum squared coordinates. Thus $\|PA\|_F^2=\sum_i\sigma_i^2t_i\le\sum_{i\le r}\sigma_i^2$. To justify the inequality, any weight on a later, smaller scale can move into an unfilled earlier slot without decreasing the sum. Truncation attains the resulting lower error bound because distinct $u_iv_i^\top$ have Frobenius inner product zero.

For operator norm, restrict $B$ to the $(r+1)$-dimensional span of $v_1,\ldots,v_{r+1}$. Rank–nullity supplies a unit $x$ there with $Bx=0$. Then $\|(A-B)x\|=\|Ax\|\ge\sigma_{r+1}$. The truncated residual attains that bound since its largest surviving scale is $\sigma_{r+1}$. If $r$ reaches rank of $A$, both errors become zero. Ties need not yield a unique optimum.

**Worked example, by hand.** For $A=\operatorname{diag}(5,2,1)$, retain only five. The residual diagonal is $(0,2,1)$, so squared Frobenius error is $0+4+1=5$ and operator error is two. For a separate rank-one update, let read row $R=(1,2,0)$ and write column $L=(1,2,-1)^\top$. At $x=(1,1,1)$, first $Rx=3$, then $L(Rx)=(3,6,-3)$. Six factor entries replace nine dense entries.

LoRA uses $W=W_0+(\alpha/r)LR$, freezing $W_0$ and learning a rank-at-most-$r$ update. It assumes useful adaptation can be restricted; it does not assert the pretrained matrix itself has low rank. Extra per-vector work is approximately $2r(n+m)$ FLOPs, and the update can be merged into a dense weight for inference.

**In Python.** Item `low_rank`:

```python
A = np.diag([5., 2., 1.])  # (3,3)
Ar = np.diag([5., 0., 0.])  # (3,3), rank one
print(round(np.linalg.norm(A-Ar, 'fro')**2, 6), np.linalg.norm(A-Ar, 2))
read = np.array([[1., 2., 0.]])  # (1,3)
write = np.array([[1.], [2.], [-1.]])  # (3,1)
x = np.array([1., 1., 1.])  # (3,)
print((write@(read@x)).tolist(), read.size+write.size, A.size)
```

**[run here: actual output]**

```text
5.0 2.0
[3.0, 6.0, -3.0] 6 9
```

**Common mistakes.**

- Equating low reconstruction error with preserved task quality.
- Assuming factor storage is cheaper at every rank.
- Transferring a rank bound through nonlinear softmax without proof.

**Where you will use this.** Chapters 17.6 and 17.9. Paper §3.2.2 provides narrow maps; LoRA is a later adaptation method.

**Exercises.**

1. ★ What is squared Frobenius error retaining two scales in the diagonal example?
2. ★★ Derive the rank threshold at which factor storage beats dense storage.
3. ★★ Why can softmax of a low-rank score matrix have larger rank?
4. ★★★ Prove the LoRA update is a sum of $r$ outer products.

<details><summary>Solutions</summary>

1. Only the final scale one is discarded, so squared error is one.
2. Require $r(m+n)<mn$, hence $r<mn/(m+n)$. This is a storage condition for the factors, without biases or optimizer state.
3. The rank-product theorem applies to linear matrix multiplication. Entrywise exponentiation and row normalization do not preserve linear dependencies in general. For instance scores $[[0,0],[0,1]]$ have rank one, while their softmax rows are unequal probability rows and therefore independent.
4. Entry $(i,j)$ of $LR$ is $\sum_{k=1}^rL_{ik}R_{kj}$. Each term is the corresponding entry of column $k$ of $L$ times row $k$ of $R$. Summing those $r$ outer products reproduces every entry and exposes at most $r$ output directions.

</details>

PCA applies this geometry to centered data.

<a id="pca"></a>
### 24. PCA: fitting coordinates to data

**Definition.** For a table $X\in\mathbb R^{N\times d}$ of observation rows, define feature means $\mu_j=N^{-1}\sum_iX_{ij}$ and centered table $C=X-\mathbf1\mu^\top$. For $N>1$, sample covariance is $S=C^\top C/(N-1)$. PCA selects orthonormal feature directions maximizing projected centered variance; these are right singular vectors of $C$, ordered by decreasing singular value.

**Why it exists / intuition.** PCA learns tilted axes of variation for a squared-reconstruction objective, not automatic predictive relevance.

```text
training table → fitted mean + directions
new row → subtract training mean → project using frozen directions
```

**Theorem (first principal direction).** For unit $v$, projected sample variance is $\|Cv\|^2/(N-1)=v^\top Sv$. Expand $v$ in an orthonormal eigenbasis of $S$. The result is $\sum_i\lambda_i a_i^2\le\lambda_1\sum_i a_i^2=\lambda_1$, attained by a leading eigenvector. Further perpendicular directions follow by restricting the remaining coordinates. This is descriptive variance on the supplied table; population guarantees require probability assumptions.

**Worked example, by hand.** Adapted from assessment 03, problem 13. Rows are $(3,3),(-1,-1),(2,0),(0,2)$. Their mean is $(1,1)$; centered rows are $(2,2),(-2,-2),(1,-1),(-1,1)$. Each diagonal of $C^\top C$ sums $4+4+1+1=10$; the off-diagonal sums $4+4-1-1=6$. Eigenvalues are sixteen and four before dividing by three. The leading unit direction is $(1,1)/\sqrt2$, with scores $(2\sqrt2,-2\sqrt2,0,0)$. Reconstruction keeps the first two centered rows and replaces the other two by zero. Squared error is four; retained squared variation is sixteen out of twenty, ratio $4/5$.

With $V_k$ containing retained directions, $Z=CV_k$ are scores and $\hat X=ZV_k^\top+\mathbf1\mu^\top$ is reconstruction. Freeze $\mu,V_k$ for held-out data. At tied scales, basis vectors are not unique; with zero total variance the explained ratio is undefined. [Lesson 071](../prereq/lessons/08_deeper_linear_algebra/071_general_pca_frozen_transforms_and_bounded_model_uncertainty.md) develops covariance uncertainty and eigengap bounds beyond this finite-table calculation.

**In Python.** Item `pca`:

```python
X = np.array([[3., 3.], [-1., -1.], [2., 0.], [0., 2.]])  # (4,2)
mean = X.mean(axis=0); C = X-mean  # (2,), (4,2)
v = np.array([1., 1.])/np.sqrt(2)  # (2,)
Z = C@v; reconstructed = np.outer(Z, v)+mean  # (4,), (4,2)
print(mean.tolist(), np.round(C.T@C/3, 6).tolist())
print(np.round(Z, 6).tolist(), round(np.sum((X-reconstructed)**2), 6))
print(round(np.sum(Z**2)/np.sum(C**2), 6))
```

**[run here: actual output]**

```text
[1.0, 1.0] [[3.333333, 2.0], [2.0, 3.333333]]
[2.828427, -2.828427, 0.0, 0.0] 4.0
0.8
```

**Common mistakes.**

- Forgetting to center, thereby analyzing variation around the origin.
- Refitting on evaluation data rather than applying the frozen transform.
- Reading explained variance as prediction accuracy.

**Where you will use this.** Chapter 17.6's SVD and compression analysis; Chapter 16.2's variance becomes a matrix of feature relationships here. PCA is supporting analysis, not part of original paper Eq. 1.

**Exercises.**

1. ★ What are the shapes of $Z$ and $\hat X$ when one direction is retained?
2. ★★ What changes when the principal vector's sign flips?
3. ★★ Why does feature rescaling change PCA?
4. ★★★ Prove centering gives $\operatorname{rank}(C)\le\min(d,N-1)$.

<details><summary>Solutions</summary>

1. $Z$ has four rows and one column; reconstruction returns to four by two.
2. Scores also change sign, so $ZV_k^\top$ stays unchanged. Reconstruction is the meaningful comparison, not a chosen sign.
3. Scaling feature $j$ changes its squared deviations and its cross-products with other features. That changes covariance and therefore the variance-maximizing directions. Centering removes offsets, not units or scales.
4. Each centered column sums to zero, so lies in the subspace perpendicular to the nonzero all-ones vector in $\mathbb R^N$. That subspace has dimension $N-1$: one coordinate is determined by the others' sum. Column-space dimension cannot exceed that or the number $d$ of columns, proving the bound.

</details>

<a id="chapter-d"></a>
## Chapter D: tensors, derivatives, and numerics

> **Mental model.** Higher-dimensional arrays are indexed collections, not new multiplication rules. Name the axes; identify which indices survive and which are summed. Then distinguish the exact algebra from its finite-precision execution. Correct shapes, correct values, and a well-designed experiment are separate obligations.

<a id="outer"></a>
### 25. Outer products

**Definition.** For columns $u\in\mathbb R^m,v\in\mathbb R^n$, the outer product $uv^\top$ has shape $(m,n)$ and entries $u_iv_j$. Unlike a dot product, it retains both indices.

**Why it exists / intuition.** An outer product reads one scalar and writes it along one direction:

```text
x → v.T x (one measurement) → u (v.T x) (one output direction)
```

**Theorem.** $(uv^\top)x=u(v^\top x)$, by associativity. If both factors are nonzero, its rank is one: every output lies in span of $u$, and choosing $x=v$ gives nonzero output $u\|v\|^2$. If either factor is zero the rank is zero.

**Worked example, by hand.** Let $u=(1,2)$, $v=(3,-1,2)$, $x=(2,1,0)$. The outer product has rows $(3,-1,2)$ and $(6,-2,4)$. Direct multiplication gives $(6-1+0,12-2+0)=(5,10)$. Alternatively $v^\top x=6-1+0=5$, then $5u=(5,10)$.

The Frobenius inner product $\langle A,B\rangle_F=\sum_{ij}A_{ij}B_{ij}=\operatorname{tr}(A^\top B)$ treats matrices as coordinate vectors. For outer products it factors into $\langle uv^\top,ab^\top\rangle_F=(u^\top a)(v^\top b)$, by separating the two finite sums. This explains the orthogonality used in the SVD error proof.

**In Python.** Item `outer`:

```python
u = np.array([1, 2])  # (2,)
v = np.array([3, -1, 2])  # (3,)
x = np.array([2, 1, 0])  # (3,)
A = np.outer(u, v)  # (2,3)
print(A.tolist(), (A@x).tolist(), (u*(v@x)).tolist())
```

**[run here: actual output]**

```text
[[3, -1, 2], [6, -2, 4]] [5, 10] [5, 10]
```

**Common mistakes.**

- Requiring equal lengths for an outer product.
- Confusing a rank-one map with a scalar output.

**Where you will use this.** Chapter 8.3's $pp^\top$, Chapter 15.4's weight gradients, and Chapter 17.9's LoRA. Paper Eq. 2's linear weights receive sums of such gradient contributions.

**Exercises.**

1. ★ State the shape of $vu^\top$.
2. ★★ Explain why $(uv^\top)^\top=vu^\top$.
3. ★★ Which inputs disappear under the worked map?
4. ★★★ Prove the Frobenius factorization above.

<details><summary>Solutions</summary>

1. Three by two: the factor lengths become output and input dimensions.
2. Entry $(j,i)$ of the transpose is $u_iv_j=v_ju_i$, the corresponding outer-product entry.
3. Exactly inputs satisfying $3x_1-x_2+2x_3=0$, since nonzero $u$ times a scalar vanishes only when the scalar is zero.
4. Expand $\sum_{ij}u_iv_ja_ib_j$. Group as $\sum_i u_ia_i\sum_jv_jb_j$; the independent sums are the two dot products. No assumption of equal lengths between $u$ and $v$ is required.

</details>

Now organize maps into batches.

<a id="batches"></a>
### 26. Batches, broadcasting, and Kronecker products

**Definition.** In ML code, a tensor is a multidimensional numerical array. Shape $(B,T,d)$ means batch, token, feature lengths in that order. Batched matmul applies matrix multiplication on the last two axes. Broadcasting aligns shapes from the right; aligned lengths must be equal or one. The Kronecker product $A\otimes B$ is the block matrix whose block $(i,j)$ is $A_{ij}B$.

**Why it exists / intuition.** Batching shares parameters across examples. Broadcasting reuses values; contraction sums them.

```text
(B,T,d) @ (d,h) → (B,T,h)
(B,T,h) + (h,)  → one shared feature bias at every token
```

**[from docs]** These array rules are specified by [NumPy matmul](https://numpy.org/doc/stable/reference/generated/numpy.matmul.html) and [broadcasting](https://numpy.org/doc/stable/user/basics.broadcasting.html). They describe array conventions; geometric tensors additionally have basis-transformation laws not established by a shape alone.

**Worked example, by hand.** Use rows $(0,1,2),(3,4,5)$ in batch zero and $(6,7,8),(9,10,11)$ in batch one. Let $W=[[1,0],[0,1],[1,1]]$ and bias $(10,-1)$. Every row $(a,b,c)$ becomes $(a+c+10,b+c-1)$, giving $(12,2),(18,8),(24,14),(30,20)$. For two column-vector tokens stacked into one long column, the shared map is $I_2\otimes W^\top$, a four by six block diagonal matrix. It has two copies of $W^\top$ and zero cross-token blocks.

A reshape regroups a fixed traversal; a transpose permutes axes. To split heads, reshape $(B,T,h d_k)$ to $(B,T,h,d_k)$, then transpose to $(B,h,T,d_k)$. Concatenation reverses those steps. A block-diagonal matrix puts named square blocks on the diagonal, as in the paper's paired position rotations.

**In Python.** Item `batches`:

```python
X = np.arange(12).reshape(2, 2, 3)  # (B=2,T=2,d=3)
W = np.array([[1, 0], [0, 1], [1, 1]])  # (3,2)
b = np.array([10, -1])  # (2,)
Y = X@W+b  # (2,2,2)
print(Y.tolist())
print(np.kron(np.eye(2, dtype=int), W.T).tolist())
```

**[run here: actual output]**

```text
[[[12, 2], [18, 8]], [[24, 14], [30, 20]]]
[[1, 0, 1, 0, 0, 0], [0, 1, 1, 0, 0, 0], [0, 0, 0, 1, 0, 1], [0, 0, 0, 0, 1, 1]]
```

**Common mistakes.**

- Calling number of axes matrix rank.
- Adding a per-example offset without explicit singleton token/feature axes.

**Where you will use this.** Chapters 15.8 and 8.8; paper §3.2.2's multi-head concatenation.

**Exercises.**

1. ★ Give the output shape for $(2,5,3)@(3,4)$.
2. ★★ Shape a per-example scalar offset for that output.
3. ★★ Why is `.T` dangerous on a four-axis attention tensor?
4. ★★★ Derive the shared-map identity using $I_B\otimes W$ on stacked column inputs.

<details><summary>Solutions</summary>

1. Shape $(2,5,4)$; only the input feature axis is contracted.
2. Use $(2,1,1)$ so each example's scalar repeats across tokens and output features.
3. NumPy `.T` reverses all axes by default. Swapping only the last two axes needs `swapaxes(-1,-2)` or an explicitly named permutation.
4. Block $(b,c)$ is $\delta_{bc}W$. Multiplying stacked inputs gives output block $b$ equal to $\sum_c\delta_{bc}Wx_c=Wx_b$. Other examples contribute zero; the same $W$ is reused for every block.

</details>

Explicit indices distinguish intended contractions.

<a id="contractions"></a>
### 27. Contractions and the attention equation

**Definition.** A contraction multiplies indexed entries and sums specified indices. Free indices remain in the result. For queries $Q\in\mathbb R^{T\times d_k}$, keys $K\in\mathbb R^{S\times d_k}$, and values $V\in\mathbb R^{S\times d_v}$, attention is
$$L=QK^\top/\sqrt{d_k},\quad A_{ij}=\frac{\exp L_{ij}}{\sum_{s=1}^S\exp L_{is}},\quad O=AV.$$
Here $L,A$ have shape $(T,S)$ and $O$ has shape $(T,d_v)$. Exponential and softmax are taught as scalar functions in parts 1 and 4; the denominator here normalizes each query row.

**Why it exists / intuition.** Attention contracts features to compare tokens, then contracts key positions to collect values.

```text
L_ij = sum_f Q_if K_jf / sqrt(dk)     keep i,j; sum f
O_iv = sum_j A_ij V_jv               keep i,v; sum j
```

`einsum('id,jd->ij', Q, K)` writes the first contraction without its scale. With batches and heads it becomes `'bhtd,bhsd->bhts'`; batch and head labels survive. For output use `'bhts,bhsv->bhtv'`. An explicit output avoids guessing which repeated labels should disappear.

**Worked example, by hand.** Set $Q=K=I_2$, $V=\operatorname{diag}(2,4)$. Then $L=I_2/\sqrt2$. Let $a=\exp(1/\sqrt2)/(\exp(1/\sqrt2)+1)$. The weights are $[[a,1-a],[1-a,a]]$, so $O=[[2a,4(1-a)],[2(1-a),4a]]$. The executed decimals below evaluate these expressions. The weight matrix $A$ is not an orthogonal projector: its eigenvalue on $(1,-1)$ is $2a-1$, strictly between zero and one, whose square differs from itself.

**Theorem (convex output).** Each softmax weight is positive and rows sum to one, so each output row is a convex combination of value rows. Subtracting the row maximum before exponentiation preserves weights because the common exponential factor cancels. A causal mask excludes future keys; at least one key must remain allowed to avoid an undefined empty normalization.

**In Python.** Item `contractions`:

```python
Q = np.array([[1., 0.], [0., 1.]])  # (T=2,dk=2)
K = Q.copy(); V = np.array([[2., 0.], [0., 4.]])  # (2,2), (S=2,dv=2)
L = np.einsum('id,jd->ij', Q, K)/np.sqrt(2)  # (T,S)=(2,2), scores
A = np.exp(L-L.max(axis=-1, keepdims=True))  # (2,2)
A /= A.sum(axis=-1, keepdims=True)
O = np.einsum('ij,jv->iv', A, V)  # (2,2)
print(np.round(L, 6).tolist(), np.round(A, 6).tolist())
print(np.round(O, 6).tolist())
```

**[run here: actual output]**

```text
[[0.707107, 0.0], [0.0, 0.707107]] [[0.669762, 0.330238], [0.330238, 0.669762]]
[[1.339523, 1.320954], [0.660477, 2.679046]]
```

**Common mistakes.**

- Normalizing over queries instead of keys.
- Summing over the batch index accidentally.

**Where you will use this.** Paper §3.2.1, Eq. 1; Chapters 8.5 and 15.7. The $1/\sqrt{d_k}$ scale controls score variance under independence assumptions, proved in part 4; it does not normalize every realized score.

**Exercises.**

1. ★ State the output shape if $T$ and $S$ differ.
2. ★★ Why must key and value token counts agree?
3. ★★ Is attention linear in $V$ with $Q,K$ fixed?
4. ★★★ Prove permutation equivariance for unmasked self-attention when all token rows are permuted together.

<details><summary>Solutions</summary>

1. $(T,d_v)$: there is one output per query, regardless of key count.
2. Weight column $j$ selects value row $j$. The contracted index must refer to the same tokens and have the same range.
3. Yes. Fixed $Q,K$ fix $A$, so $A(aV+bW)=aAV+bAW$. Joint dependence on queries and keys remains nonlinear.
4. For permutation $P$, scores become $PLP^\top$. Row softmax commutes with reordering rows and columns: it reorders the same numerator entries and denominator terms. Thus weights become $PAP^\top$, and output becomes $(PAP^\top)(PV)=PAV$, using $P^\top P=I$. A fixed causal mask need not respect an arbitrary permutation, so it is excluded.

</details>

These contractions also describe weight gradients.

<a id="calculus"></a>
### 28. Matrix calculus preview

**Definition.** For $y=Wx$, the partial derivative $\partial y_i/\partial W_{ab}$ measures the rate of output coordinate $i$ when only entry $(a,b)$ changes. It equals $\delta_{ia}x_b$. The derivative of a vector with respect to a matrix therefore has three indices; it is not generally another matrix of the same shape. For scalar loss $L$, its gradient $\nabla_W L$ does have $W$'s shape.

**Why it exists / intuition.** Each weight connects one input and one output. Loss measurements follow those connections backward.

```text
y = W x
incoming loss gradient g → weight gradient g x.T, input gradient W.T g
```

**Theorem (linear-layer backward rule).** Holding $x$ fixed, a perturbation $E$ changes $y$ by exactly $Ex$. If $g_i=\partial L/\partial y_i$, the first-order loss change is $\sum_{iab}g_i\delta_{ia}x_bE_{ab}=\sum_{ab}g_ax_bE_{ab}$. Thus $\nabla_WL=gx^\top$. Holding $W$ fixed gives $\nabla_xL=W^\top g$ by the adjoint identity. Part 3 develops the differentiability and chain-rule premises.

**Worked example, by hand.** Let $W=[[1,2],[0,-1]]$, $x=(3,4)$, $g=(2,-1)$ and choose scalar $L=g^\top Wx$. Then $Wx=(11,-4)$, $\nabla_WL=[[6,8],[-3,-4]]$, and $\nabla_xL=(2,4+1)=(2,5)$. Perturbing only $W_{12}$ by $h$ changes $y_1$ by $4h$ and loss by $8h$, so the central difference gives eight.

For token rows $Y=XW+b$, the same index argument yields $dW=X^\top dY$, $dX=dYW^\top$, and $db=\sum_{\text{rows}}dY$. Broadcast reuse requires summing all contributions. Here $dY$ denotes an incoming loss gradient, not necessarily a literal finite change.

**In Python.** Item `calculus`:

```python
W = np.array([[1., 2.], [0., -1.]])  # (2,2)
x = np.array([3., 4.]); g = np.array([2., -1.])  # (2,), (2,)
dW = np.outer(g, x); dx = W.T@g  # (2,2), (2,)
E = np.array([[0., 1.], [0., 0.]])  # (2,2)
h = 1e-5
fd = (g@((W+h*E)@x)-g@((W-h*E)@x))/(2*h)
print(dW.tolist(), dx.tolist(), round(fd, 6))
```

**[run here: actual output]**

```text
[[6.0, 8.0], [-3.0, -4.0]] [2.0, 5.0] 8.0
```

**Common mistakes.**

- Calling $\partial(Wx)/\partial W$ simply $x$ without defining its index structure.
- Averaging gradients twice when the loss already includes its averaging factor.

**Where you will use this.** Chapters 15.4 and 8.5 differentiate paper Eqs. 1–2.

**Exercises.**

1. ★ Which outputs change when $W_{21}$ changes?
2. ★★ Why is a bias gradient summed over tokens?
3. ★★ What is the Jacobian $J_{ij}=\partial y_i/\partial x_j$?
4. ★★★ Derive $dQ=dL K/\sqrt{d_k}$ for score matrix $L=QK^\top/\sqrt{d_k}$.

<details><summary>Solutions</summary>

1. Only output two changes, by the weight change times input coordinate one.
2. The same bias entry contributes to every token's corresponding output; the chain rule adds those paths.
3. Differentiating $y_i=\sum_jW_{ij}x_j$ gives $J_{ij}=W_{ij}$, hence $J=W$.
4. Differentiate $L_{ij}=\sum_fQ_{if}K_{jf}/\sqrt{d_k}$. The gradient at $Q_{if}$ is $\sum_j(dL)_{ij}K_{jf}/\sqrt{d_k}$, exactly entry $(i,f)$ of the stated matrix product. Holding $K$ fixed is the partial-derivative convention.

</details>

Separate problem sensitivity from algorithmic error.

<a id="conditioning"></a>
### 29. Conditioning and numerical rank

**Definition.** For invertible square $A$, the two-norm condition number is $\kappa_2(A)=\|A\|_2\|A^{-1}\|_2=\sigma_{\max}/\sigma_{\min}$. A numerical-rank policy counts singular values above a declared threshold, such as $\max(\text{atol},\text{rtol}\,\sigma_{\max})$, rather than exactly nonzero values.

**Why it exists / intuition.** Reversing weakly transmitted directions amplifies errors. A small residual can hide large input error.

```text
strong direction: modest input change → visible output change
weak direction:   large input change  → tiny output change
```

**Theorem (fixed-matrix sensitivity).** If $Ax=b\ne0$ and only $b$ changes by $\Delta b$, then $\Delta x=A^{-1}\Delta b$. Combining $\|\Delta x\|\le\|A^{-1}\|\|\Delta b\|$ with $\|b\|\le\|A\|\|x\|$ yields
$$\frac{\|\Delta x\|}{\|x\|}\le\kappa_2(A)\frac{\|\Delta b\|}{\|b\|}.$$
The operator inequality follows from the maximum-over-unit-input definition. This bound does not cover simultaneous perturbations of $A$ without further reasoning.

**Worked example, by hand.** Adapted from assessment 03, problem 14. Let $A=\operatorname{diag}(1,10^{-5})$, $b=(1,0)$. The solution is $(1,0)$. Add $(0,10^{-5})$ to $b$: the second equation becomes $10^{-5}x_2=10^{-5}$, so solution changes to $(1,1)$. The relative amplification reaches $10^5$. Exact rank is two; with relative cutoff $10^{-4}$ only the first scale survives. The Gram matrix has scales $1,10^{-10}$ and condition number $10^{10}$, illustrating the squared conditioning of normal equations.

**In Python.** Item `conditioning`:

```python
A = np.diag([1., 1e-5])  # (2,2)
b = np.array([1., 0.]); db = np.array([0., 1e-5])  # (2,), (2,)
x = np.linalg.solve(A, b); changed = np.linalg.solve(A, b+db)  # (2,)
s = np.linalg.svd(A, compute_uv=False)  # (2,)
print(round(np.linalg.cond(A)), np.round(changed-x, 6).tolist())
print(int(np.sum(s > 1e-4*s[0])), round(np.linalg.cond(A.T@A)))
```

**[run here: actual output]**

```text
100000 [0.0, 1.0]
1 10000000000
```

**Common mistakes.**

- Saying a tolerance proves a small scale is exactly zero.
- Assuming pivoting repairs intrinsic ill-conditioning.

**Where you will use this.** Chapters 17.8 and 18.2; numerical analysis of the training computations in paper §5.3.

**Exercises.**

1. ★ What is the condition number of $\epsilon I$ for nonzero $\epsilon$?
2. ★★ Define forward error versus residual.
3. ★★ Why prefer QR over explicitly formed normal equations for sensitive least squares?
4. ★★★ Derive $\kappa_2(A^\top A)=\kappa_2(A)^2$ for full-column-rank $A$.

<details><summary>Solutions</summary>

1. Every singular value is $|\epsilon|$, so their ratio is one.
2. Forward error compares the computed solution with the exact solution; residual compares its predicted right-hand side with the supplied one. The map connects them and may strongly attenuate their difference.
3. The Gram construction squares the singular-scale ratio and can round away weak directions in its dot products. QR avoids that construction; it still cannot remove uncertainty intrinsic to the input problem.
4. SVD gives $A^\top A=V\operatorname{diag}(\sigma_i^2)V^\top$. Full column rank makes every listed input scale positive. The largest-to-smallest ratio is $\sigma_{\max}^2/\sigma_{\min}^2$, the square of the original ratio.

</details>

Next, account for finite precision.

<a id="precision"></a>
### 30. Precision and numerical practice

**Definition.** Floating-point arithmetic represents a finite set of numbers and rounds operations into that set. Machine epsilon is the gap from one to the next larger representable value. Forward error measures answer discrepancy; backward error asks how much the supplied problem must change to make the computed answer exact.

**Why it exists / intuition.** Finite storage cannot represent every real number. Float64 improves spacing, not measurement uncertainty or intrinsic conditioning.

```text
intended data → represented data → rounded operations → displayed diagnostic
                   error can enter at every transition
```

**Worked example, by hand.** Float32 has twenty-four binary significant bits. At $2^{24}$ its next larger value is two away. Adding one lands halfway and nearest-even rounding returns $2^{24}$. Subtracting the original therefore returns zero. Float64 represents $2^{24}+1$ exactly, so the same subtraction returns one. The run prints each dtype's epsilon. This is lost low-order information in addition, exposed by later subtraction; changing only the display precision cannot recover it.

**In Python.** Item `precision`:

```python
for dtype in (np.float32, np.float64):
    a = dtype(2**24); b = dtype(1)
    recovered = (a+b)-a
    print(dtype.__name__, float(recovered), float(np.finfo(dtype).eps))
x = np.array([3., 4.], dtype=np.float64)  # (2,)
print(float(x@x), np.isfinite(x).all())
```

**[run here: actual output]**

```text
float32 0.0 1.1920928955078125e-07
float64 1.0 2.220446049250313e-16
25.0 True
```

**Theorem (exact residual bound).** For invertible $A$, exact solution $x$, trial $\hat x$, and exact residual $r=b-A\hat x$, $x-\hat x=A^{-1}r$, hence $\|x-\hat x\|\le\|A^{-1}\|\|r\|$. A rounded diagnostic is only an estimate of that residual. This is why the condition number and arithmetic precision both matter.

Partial pivoting selects the largest available absolute entry in the active elimination column. In exact arithmetic its multipliers have magnitude at most one because each numerator is no larger than the selected divisor. This limits a local source of amplification; it does not guarantee small intermediate growth. Lesson 068 derives the stronger, conditional backward-error statements. Lesson 070 distinguishes finite SVD stopping checks from exact convergence proofs.

Matmul is the computational atom of deep learning because many neurons, tokens, heads, and gradients are collections of shared weighted sums. Dense implementations can reuse loaded blocks for many multiply-adds. Arithmetic count, memory traffic, layout, threads, and dtype jointly determine measured speed; a FLOP formula alone is not a timing model.

That sentence is itself a claim with evidence behind it. The question was whether operation count alone predicts time. The evidence is the measured sweep in the 🔬 block: its fitted log–log slope is below three, and the error of a cubic prediction changes between repeats. Together they rule out "time is proportional to FLOPs" as an exact law on this CPU. They leave open which of the listed factors causes the departure.

**Common mistakes.**

- Using exact equality for arbitrary floating-point decompositions.
- Treating a printed zero residual as an exact certificate.

**Where you will use this.** Chapters 15.10 and 18.9; every numerical realization of paper Eqs. 1–2.

**Exercises.**

1. ★ Why cannot printing more digits recover the lost unit?
2. ★★ Why use float64 for small finite-difference gradient checks?
3. ★★ Does float64 fix uncertain measurements?
4. ★★★ Derive the residual bound and explain its limitation when the residual is computed in floating point.

<details><summary>Solutions</summary>

1. The stored result already equals the larger operand. Formatting does not retain the discarded addition history.
2. Finite differences subtract nearby function values and divide by a small step. Finer spacing reduces the rounding error that this subtraction and division amplify, although choosing the step still requires care.
3. No. It reduces representation and operation error but cannot determine which uncertain input was physically correct.
4. Subtract $A\hat x$ from $Ax=b$ and apply $A^{-1}$, then the operator norm inequality. A computed residual may itself lose small differences; substituting a rounded zero into an exact bound can falsely suggest zero error. Reliable certification would need a bound on diagnostic error too.

</details>

<a id="do"></a>
### 🔬 Do: an experiment, end to end

**Research move: an out-of-sample prediction with a declared tolerance, repeated to separate within-run from between-run variation.** Item 10 counted $2n^3$ floating-point operations for a square product. A count is not a time. The hypothesis here is the simplest timing model that the count suggests, $t(n)=cn^3$, and the test is whether it *predicts* sizes it was not fitted on.

**Question.** If you measure one product size and fit $c$ from it alone, how well does $cn^3$ predict the time at twice and four times that width on the same CPU?

**Prediction: write these in `work/day0/math2/log.md` before running.**

1. Calibrating $c$ at $n=512$, the predicted time at $n=1024$ and at $n=2048$ will be within ±____% of the observed median, in every one of three repeats. Pick your tolerance now (we use 20%).
2. Direction: at $n=2048$ the model will over-predict / under-predict ____ (circle one, and give a reason: cache reuse, threading overhead, memory traffic).
3. Which is larger: the spread of the seven timing groups inside one repeat, or the spread of the medians across the three repeats? ____

**Design.** Independent variable: width $n\in\{512,1024,2048\}$. Fixed: float64, four threads, preallocated output, three untimed warm-up products, seven timed groups per width (each group averages several products). Calibration: $c=\text{median}_{512}/512^3$, recomputed in each repeat, so calibration noise is part of what you measure. Metric: percentage error of the predicted time against the observed median. Variance sources: the seven groups (within-run range) and three complete repeats (between-run range). The seed changes the matrix values, which should not affect dense-product time; treat the repeats as reruns, not as different data.

**[run here]** (about 7 seconds on a laptop CPU; writes `extrapolation.txt` and `.json`):

```bash
mkdir -p work/day0/math2
OMP_NUM_THREADS=4 .venv/bin/python - <<'PY' | tee work/day0/math2/extrapolation.txt
import json, platform, statistics, time
import torch
torch.set_num_threads(4)

def groups(n, seed, k=7):                       # seven timed groups after an untimed warm-up
    torch.manual_seed(seed)
    a, b = torch.randn(n, n, dtype=torch.float64), torch.randn(n, n, dtype=torch.float64)
    c = torch.empty_like(a)
    for _ in range(3):
        torch.mm(a, b, out=c)
    reps, out = max(2, 4096 // n), []
    for _ in range(k):
        t = time.perf_counter()
        for _ in range(reps):
            torch.mm(a, b, out=c)
        out.append((time.perf_counter() - t) / reps)
    return out

rows = []
for repeat in (0, 1, 2):                        # three complete repeats of the whole sweep
    g = {n: groups(n, repeat) for n in (512, 1024, 2048)}
    c = statistics.median(g[512]) / 512**3     # calibrate the cubic model on n = 512 only
    print(f"repeat {repeat}  n  512  calibration median {statistics.median(g[512])*1e3:.3f} ms"
          f"  groups {min(g[512])*1e3:.3f}-{max(g[512])*1e3:.3f} ms")
    for n in (1024, 2048):
        pred, obs = c * n**3, statistics.median(g[n])
        err = 100 * (obs - pred) / pred
        rows.append(dict(repeat=repeat, n=n, predicted_s=pred, observed_median_s=obs,
                         group_min_s=min(g[n]), group_max_s=max(g[n]), error_percent=err))
        print(f"repeat {repeat}  n {n:4d}  predicted {pred*1e3:7.2f} ms  observed {obs*1e3:7.2f} ms"
              f"  groups {min(g[n])*1e3:.2f}-{max(g[n])*1e3:.2f} ms  error {err:+5.1f}%")
for n in (1024, 2048):
    errs = [r['error_percent'] for r in rows if r['n'] == n]
    print(f"n {n}: error range across repeats {min(errs):+.1f}% to {max(errs):+.1f}%")
json.dump({'torch': torch.__version__, 'machine': platform.machine(), 'threads': 4,
           'dtype': 'float64', 'rows': rows}, open('work/day0/math2/extrapolation.json', 'w'), indent=1)
PY
```

**What would change your mind.** The cubic model is falsified *as a predictor at this tolerance* if any repeat misses your tolerance at either width. If misses happen only at $n=1024$ and the calibration median at 512 moves a lot between repeats, the problem is the calibration measurement, not the cubic law. The test of that is to calibrate on a median over several repeats and predict again, written down as a new prediction. If the errors at 2048 have one sign in every repeat, something systematic that the $n^3$ count ignores is growing with $n$. Name a candidate in your log and design the measurement that would isolate it.

**What this does not show.** A good prediction would not prove that arithmetic dominates the time, and a bad one would not refute the operation count: the count is exact for the algorithm, and the timing model is an empirical claim about this machine. Nothing here transfers to the Spark GPU, to float32, or to other thread counts without measuring them.

<details><summary>Author's reference run [run here], x86_64 laptop CPU. Open it after scoring your prediction.</summary>

```text
repeat 0  n  512  calibration median 1.325 ms  groups 1.254-1.484 ms
repeat 0  n 1024  predicted   10.60 ms  observed    9.35 ms  groups 9.15-10.29 ms  error -11.8%
repeat 0  n 2048  predicted   84.79 ms  observed   89.63 ms  groups 89.31-90.50 ms  error  +5.7%
repeat 1  n  512  calibration median 1.265 ms  groups 1.236-1.273 ms
repeat 1  n 1024  predicted   10.12 ms  observed    9.63 ms  groups 9.60-9.66 ms  error  -4.8%
repeat 1  n 2048  predicted   80.94 ms  observed   90.11 ms  groups 89.89-90.81 ms  error +11.3%
repeat 2  n  512  calibration median 1.241 ms  groups 1.225-1.247 ms
repeat 2  n 1024  predicted    9.93 ms  observed    9.66 ms  groups 9.63-9.68 ms  error  -2.6%
repeat 2  n 2048  predicted   79.41 ms  observed   89.92 ms  groups 89.46-90.42 ms  error +13.2%
n 1024: error range across repeats -11.8% to -2.6%
n 2048: error range across repeats +5.7% to +13.2%
```

This invocation met a ±20% tolerance. Three earlier invocations of the same command on the same laptop gave 1024-width errors as low as −28.5%, −32.4% and −18.4%. A ±20% rule therefore failed in two of the four invocations, both times through a slow calibration repeat at 512. Inside one repeat, the seven groups usually agreed within a few percent. That spread is far smaller than the variation between repeats.

The chapter's original four-width sweep, produced by `code/math/math2.py --benchmark` (that command writes into the author's `runs/math/math2/benchmark.json` and the tracked figure, so do not use it for your own record):

| Width | Seconds | Cubic fit, seconds | GFLOP/s |
|---:|---:|---:|---:|
| 128 | 0.00003661 | 0.00001956 | 114.58 |
| 256 | 0.00016633 | 0.00015647 | 201.73 |
| 512 | 0.00119351 | 0.00125177 | 224.91 |
| 1024 | 0.01002123 | 0.01001413 | 214.29 |

Minimizing $\sum_i(t_i-cn_i^3)^2$ gives $c=\sum_i n_i^3t_i/\sum_i n_i^6$. Separately fit $\log t=a+p\log n$ for exponent $p$: logarithms turn products into sums. Neither fit proves a universal timing law. Fitted $c=9.326388e-12$ seconds per $n^3$; log–log slope $p=2.713326$. Environment: x86_64, Python 3.13.5, NumPy 2.5.3, PyTorch 2.14.1+cpu.

![Observed CPU matmul times and a fitted cubic model](figures/math/math2_matmul_timing.png)

The cubic fits larger products more closely. Overhead, cache reuse, throughput and scheduling can affect timing; neither run isolates them.

</details>

**Analysis questions.** Was your tolerance missed at 1024, at 2048, or at neither? In which repeat, and was the 512 calibration median unusual in that repeat? Compute the achieved GFLOP/s, $2n^3/t$, at each width: does throughput rise, plateau or fall, and how does that explain the sign of your 2048 error?

<a id="act"></a>
### 📓 Act: the researcher's log

Keep the entry at `work/day0/math2/log.md` in the [research log format](../code/research/research_log_template.md): date (with timezone); question; prediction (your tolerance, direction and spread answer, written before running); setup (command, torch version and thread count from `extrapolation.json`); result (all nine lines, including any miss); surprise; prediction score; next. Also do one hand check: recompute one predicted time from its calibration median by multiplying by $(n/512)^3$, and confirm that it matches the printed value.

**Score each of the three predictions** as *hit*, *near* (right direction, wrong size: for example, every error had the sign you predicted but one exceeded your tolerance) or *miss*, and give the criterion in one line. Keep a failed repeat in the result even if a rerun passes, because the failure measures how reliable the calibration is.

**Done when** this prints PASS (it fails on a fresh clone; it needs your run and your scored log):

```bash
test -s work/day0/math2/extrapolation.json && grep -Eiq 'prediction score.*(hit|near|miss)' work/day0/math2/log.md && grep -Eq '[0-9]+(\.[0-9]+)? ?ms' work/day0/math2/log.md && echo "math2 done-when: PASS"
```

Open questions this leaves:

- Does the same calibration-at-one-size rule predict float32 times, or does a different dtype change which resource limits speed? [Chapter 31 §31.3](31_cuda_for_pytorch_users.md#313-arithmetic-intensity-and-the-roofline) (arithmetic intensity) gives the model to test.
- Where does a GPU's time per product stop following $n^3$ at small $n$, and why? Measured in [Chapter 28](28_dgx_spark_and_nvidia_platform.md) on the Spark.
- How much of a Transformer layer's time is matmul at the sizes you will train? [Chapter 32](32_profiling_and_optimization.md) profiles it.

**Submit for critique.** Write a 150-word abstract (question, model, tolerance, measured errors, the limitation), then render and paste the fixed prompt with the [rubric](../code/research/rubric.md) attached ([MENTOR.md](../MENTOR.md) step 6):

```bash
.venv/bin/python code/research/render_template.py code/research/critique_prompt.md LOG_ENTRY=work/day0/math2/log.md ABSTRACT=work/day0/math2/abstract.md RESULTS=work/day0/math2/extrapolation.txt RAW=work/day0/math2/extrapolation.json > work/day0/math2/critique_prompt.txt
```

Record the critique and a three-line response (agree / disagree with evidence / next step), then revise your weakest-supported claim. Explain in one sentence why a timing miss neither refutes the operation count nor predicts Spark throughput.

<a id="sources"></a>
## Sources and routes into the prerequisite course

Continue with the [assessment](../prereq/assessments/03_linear_algebra.md), [solutions](../prereq/assessments/03_linear_algebra_solutions.md), and [exact project](../prereq/projects/03_linear_algebra/README.md). The earlier [worksheet](../prereq/exercises/README.md) and [answers](../prereq/solutions/foundations.py) supply the attempt-before-checking protocol. Reused problems name provenance; remaining exercises are authored here.

| Prerequisite lesson | Longer treatment and connection here |
|---|---|
| [021](../prereq/lessons/03_linear_algebra/021_vectors_and_shapes.md) | Coordinate meaning, displacements, and feature units|
| [022](../prereq/lessons/03_linear_algebra/022_dot_products_norms_and_projections.md) | Completed-square projection proof|
| [023](../prereq/lessons/03_linear_algebra/023_matrices_and_linear_maps.md) | Affine composition and table orientation|
| [024](../prereq/lessons/03_linear_algebra/024_elimination_and_linear_systems.md) | Full exact elimination practice|
| [025](../prereq/lessons/03_linear_algebra/025_spaces_bases_rank_and_nullspace.md) | Basis extension and identifiability|
| [026](../prereq/lessons/03_linear_algebra/026_determinants_and_eigenvalues.md) | Defective matrices and multiplicities|
| [027](../prereq/lessons/03_linear_algebra/027_orthogonality_least_squares_and_qr.md) | A complete affine regression fit|
| [028](../prereq/lessons/03_linear_algebra/028_symmetric_matrices_and_svd.md) | Full, compact, and zero-mode SVD|
| [029](../prereq/lessons/03_linear_algebra/029_pca_conditioning_and_numerical_rank.md) | PCA scaling conventions|
| [030](../prereq/lessons/03_linear_algebra/030_tensors_shapes_and_contractions.md) | Axis semantics and dense-layer parameter counts|
| [065](../prereq/lessons/08_deeper_linear_algebra/065_determinants_from_multilinearity.md) | Determinant existence, cofactors, permutation signs|
| [066](../prereq/lessons/08_deeper_linear_algebra/066_complex_roots_factorization_and_eigenvalues.md) | Complex root existence and multiplicities|
| [067](../prereq/lessons/08_deeper_linear_algebra/067_numerical_orthogonality_householder_qr_and_least_squares.md) | Householder construction and orthogonality diagnostics|
| [068](../prereq/lessons/08_deeper_linear_algebra/068_numerical_elimination_pivoting_and_backward_error.md) | Pivot bookkeeping and backward-error proofs|
| [069](../prereq/lessons/08_deeper_linear_algebra/069_singular_value_perturbations_and_uncertainty_aware_rank.md) | Perturbation budgets distinguish effective from true rank|
| [070](../prereq/lessons/08_deeper_linear_algebra/070_bidiagonalization_jacobi_and_numerical_svd.md) | Bidiagonal reduction, Jacobi iteration, finite stopping|
| [071](../prereq/lessons/08_deeper_linear_algebra/071_general_pca_frozen_transforms_and_bounded_model_uncertainty.md) | Frozen transforms, covariance uncertainty, eigengaps|

See the [notation reference](../prereq/references/NOTATION.md), [language guide](../prereq/references/LANGUAGE_AND_MENTAL_MODELS.md), and local [paper text](../paper/README.md). Toy calculations check algebra, not translation performance.

Next: [Math Foundations part 3 →](00_math_foundations_3_calculus_optimization.md)
