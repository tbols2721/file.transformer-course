# 062 Broadcasting reductions and matrix derivatives

<!-- steps-layer: 2026-12-08 -->

This lesson has a step-by-step layer added on 2026-12-08. The original text is unchanged. Each section is followed by a "Step by step" part that slows it down: how to say each formula, how to think about it, the arithmetic by hand with no step skipped, the same thing in Python line by line, and a picture. The original text works with exact fractions and Python lists and dictionaries. The added parts keep those and then show each rule in NumPy, the array library that research code uses, and check every derivative rule by **finite differences**: change one input entry by a tiny amount, measure how much the output changes, and compare with the formula. Run every snippet yourself. Each snippet is a complete program: paste it into a new file, run it, and compare your output with the output printed under it. Before you run a snippet, write down what you expect each line to print.

Four rules of this lesson are used in every neural network, and the added parts derive each one entry by entry: the gradient of a linear layer's loss with respect to its weights (an outer product), with respect to its input, with respect to its bias (a sum over the batch axis, the reverse of broadcasting), and the gradient of softmax with cross-entropy (`p − y`). The last one is not in the original text; it is taught in full inside "Step by step: the gradients of a linear layer".

## Prerequisites

Complete 061, lesson 030's contractions, and 045–046 on total derivatives and reverse mode. Use finite sums, matrix transpose, the real inner product, and ordinary Python functions, tuples, dictionaries, and lists. We work with real logical array entries. No array package or class implementation is required; future library behavior must be checked against its own contract.

## Learning goals

Derive broadcasting from coordinate reuse, including empty axes. Prove that its reverse map sums over all uses of an input entry. Derive sum and mean reductions, inverse-permutation transpose gradients, matrix-product derivatives, and batched affine gradients with their shapes. Distinguish averaging an objective once from accidentally scaling its derivatives again.

## Logical coordinates are the variables being differentiated

For shape d, regard an array as the finite list of its entries indexed by I(d), as defined in 061. Two arrays of the same shape have inner product

```text
⟨U,V⟩ = Σ over i∈I(d) of UᵢVᵢ.
```

For matrices this is the **Frobenius inner product**, the sum of entrywise products. It is not matrix multiplication. Its associated squared norm is the sum of squared entries. An empty shape () contributes one scalar term; a shape with a zero axis contributes the empty sum zero.

For a differentiable scalar objective L, its array gradient G is defined by `ΔL=⟨G,ΔX⟩+r(ΔX)`, where `|r(ΔX)|/‖ΔX‖→0` as a nonzero perturbation tends to zero. Merely requiring the remainder to be smaller than the perturbation norm would be insufficient; the ratio must tend to zero. This treats distinct logical input entries as independent coordinates. If an implementation exposes overlapping writable views of one underlying buffer, its true independent storage coordinates may differ. Gradients to that shared storage require an additional accumulation through the view's address map.

For a linear map B between logical arrays, its **adjoint** B* is characterized by `⟨G,BH⟩=⟨B*G,H⟩` for all input perturbations H and output sensitivities G. Over real coordinates this is the transpose of the map's matrix representation. Reverse mode applies that adjoint. We can derive its action from indices without allocating the full matrix.

### Step by step: an inner product of arrays, a gradient that is an array, and an adjoint

The section above sets up three tools that every later section uses. (1) A way to multiply two arrays of the same shape into one number: the inner product. (2) The definition of the gradient of a number `L` with respect to an array `X`: an array `G` of the same shape as `X`. (3) The adjoint of a linear map: the rule that carries gradients backward through that map. This part takes them one at a time and adds a fourth tool, the finite-difference check, that will test every formula in the lesson.

#### Idea 1: the inner product of two arrays of the same shape

**Say it aloud.** Read `⟨U,V⟩ = Σ over i∈I(d) of UᵢVᵢ` symbol by symbol as "the inner product of U and V equals the sum, over every index i in the index set of shape d, of U at i times V at i". By meaning: "multiply the two arrays entry by entry, then add up all the products; the result is one number." For two matrices call it "the Frobenius inner product". Do not read `⟨U,V⟩` as "U times V": for matrices, "U times V" means the matrix product, which is a different operation with a matrix as its result.

**How to think about it.**

1. *What kind of object is it?* One number, made from two arrays that must have the same shape.
2. *What is the familiar special case?* For two vectors it is the dot product of [lesson 022](../03_linear_algebra/022_dot_products_norms_and_projections.md). For arrays with more axes, read both arrays as flat lines of entries (lesson 061) and take the dot product of the lines.
3. *What is the associated length?* `‖U‖ = sqrt(⟨U,U⟩)`: the square root of the sum of squared entries. For a matrix it is written `‖U‖_F` and read "the Frobenius norm of U".
4. *What are the edge cases?* Shape `()`: one term, the product of the two scalars. A shape with a zero in it: no terms, so the sum is 0 (the **empty sum**: adding nothing leaves 0).
5. *What is it not?* Not the matrix product. `U @ V` in NumPy is the matrix product; the inner product is `np.sum(U * V)`, where `*` multiplies entry by entry.

**By hand, every step.** `U = [[1, 2], [3, 4]]` and `V = [[5, 6], [7, 8]]`.

1. List the index set of shape `(2, 2)`: `(0,0), (0,1), (1,0), (1,1)`.
2. Multiply entry by entry: `1 · 5 = 5`, `2 · 6 = 12`, `3 · 7 = 21`, `4 · 8 = 32`.
3. Add: `5 + 12 = 17`; `17 + 21 = 38`; `38 + 32 = 70`. So `⟨U,V⟩ = 70`.
4. Check by the flat route: flatten both to `[1, 2, 3, 4]` and `[5, 6, 7, 8]`; the dot product is the same four products, 70.
5. For contrast, the matrix product `UV` has entry `(0,0) = 1·5 + 2·7 = 19`: a 2-by-2 matrix `[[19, 22], [43, 50]]`, not a number.

#### Idea 2: the gradient of a number with respect to an array

**Say it aloud.** Read `ΔL = ⟨G,ΔX⟩ + r(ΔX)` symbol by symbol as "delta L equals the inner product of G and delta X, plus r of delta X". The sign `Δ` ("delta") in front of a quantity means "the change in". By meaning: "when the input array changes by a small array delta X, the output number changes by approximately the inner product of the gradient with that change; r is what is left over." Read `|r(ΔX)|/‖ΔX‖ → 0` as "the size of the remainder divided by the size of the change tends to zero": "the leftover shrinks faster than the change does". Do not say "the gradient is the change in L": the gradient is the array of rates; the change in `L` is the gradient's inner product with the change in `X`.

**How to think about it.**

1. *What kind of object is `G`?* An array with exactly the shape of `X`. Entry `Gᵢ` answers: "if only entry `Xᵢ` goes up by a small amount `h`, by about how much does `L` go up, per unit of `h`?" That is the partial derivative `∂L/∂Xᵢ` of [lesson 045](../05_calculus/045_multivariable_derivatives_and_jacobians.md).
2. *Why an inner product?* Changes to different entries each contribute `Gᵢ · ΔXᵢ`, and for small changes the contributions add. The sum of `Gᵢ · ΔXᵢ` over all entries is the inner product.
3. *First shape rule of the lesson.* The gradient with respect to an array has the same shape as that array. Always. If a formula produces a different shape, the formula is wrong.
4. *What does the remainder condition exclude?* A leftover that is as large as the change itself. For `L(x) = |x|` at `x = 0` no number `G` works: the leftover is as big as the change.
5. *What is fixed and what varies?* `X` is the point where the gradient is taken; it is fixed. `ΔX` varies and is made small.

**By hand, every step.** Take `L(X) = ½ Σᵢ Xᵢ²`, half the sum of squared entries, at `X = [[1, 2], [3, 4]]`. Claim: `G = X`.

1. `L(X) = ½ (1 + 4 + 9 + 16) = ½ · 30 = 15`.
2. Choose a change `ΔX = [[1/10, 0], [0, −1/5]]`.
3. New input: `X + ΔX = [[11/10, 2], [3, 19/5]]`.
4. New squares: `121/100`, `4`, `9`, `361/25 = 1444/100`. Their sum: `121/100 + 400/100 + 900/100 + 1444/100 = 2865/100`.
5. `L(X + ΔX) = ½ · 2865/100 = 2865/200 = 573/40`. In decimals, `14.325`.
6. `ΔL = 573/40 − 15 = 573/40 − 600/40 = −27/40`. In decimals, `−0.675`.
7. Prediction from the claimed gradient: `⟨G,ΔX⟩ = 1 · 1/10 + 2 · 0 + 3 · 0 + 4 · (−1/5) = 1/10 − 4/5 = −7/10`. In decimals, `−0.7`.
8. Remainder: `r = ΔL − ⟨G,ΔX⟩ = −27/40 + 28/40 = 1/40`. In decimals, `0.025`.
9. Where the remainder comes from: `½(x + δ)² − ½x² = xδ + ½δ²` for each entry (expand the square). The `xδ` parts add up to `⟨X,ΔX⟩`; the `½δ²` parts add up to `½‖ΔX‖²`. Check: `½ (1/100 + 1/25) = ½ · 5/100 = 1/40`. It matches step 8.
10. The remainder is `½‖ΔX‖²`, so `r/‖ΔX‖ = ½‖ΔX‖`, which tends to 0 as the change shrinks. That is the definition satisfied, so `G = X` is the gradient.

#### Idea 3: checking a gradient by finite differences

A **finite-difference check** estimates one entry of the gradient directly from the definition: raise one entry of `X` by a small step `h`, lower it by `h`, and divide the difference of the two outputs by `2h`. This is the **central difference** of lesson 045:

```text
Gᵢ ≈ [ L(X with entry i raised by h) − L(X with entry i lowered by h) ] / (2h).
```

**Say it aloud.** "The central difference at entry i: L at X plus h in entry i, minus L at X minus h in entry i, all over two h." By meaning: "the slope of L along entry i, measured across a small interval centred on the current value."

**How to think about it.**

1. *What is it for?* It is an independent second route to every gradient formula. The formula comes from algebra; the finite difference comes from running the function. If they agree to many digits, the formula and its code are very probably right. If they disagree, check both implementations, the step size and whether the function is differentiable at the test point.
2. *What does it cost?* Two evaluations of `L` per entry of `X`. That is far too slow for training and fine for a test on a tiny example.
3. *How big should `h` be?* Not too big (the slope over a wide interval is not the slope at the point; this **truncation error** shrinks like `h²`), and not too small (the two outputs then agree in almost all their digits, and their difference is dominated by **rounding error**, which grows like `1/h`). With 64-bit floating-point numbers `h = 1e-5` is the usual choice. Lesson 063 studies rounding.
4. *What counts as agreement?* For smooth functions in 64-bit arithmetic, a difference of about `1e-9` or less between formula and estimate, on numbers of ordinary size.

**In Python, line by line.** Plain Python and exact fractions first, for Ideas 1 and 2.

<!-- run:062-01 -->
```python
from fractions import Fraction as F

U = [[1, 2], [3, 4]]
V = [[5, 6], [7, 8]]
products = [U[i][j] * V[i][j] for i in range(2) for j in range(2)]
print("entrywise products:", products, "| inner product:", sum(products))
matrix_product = [[sum(U[i][k] * V[k][j] for k in range(2)) for j in range(2)] for i in range(2)]
print("matrix product (a different thing):", matrix_product)

def loss(X):
    return F(1, 2) * sum(v * v for row in X for v in row)

def inner(A, B):
    return sum(a * b for ra, rb in zip(A, B) for a, b in zip(ra, rb))

X = [[F(1), F(2)], [F(3), F(4)]]
G = X
D = [[F(1, 10), F(0)], [F(0), F(-1, 5)]]
for scale in [F(1), F(1, 10), F(1, 100)]:
    dX = [[scale * v for v in row] for row in D]
    moved = [[x + d for x, d in zip(rx, rd)] for rx, rd in zip(X, dX)]
    dL = loss(moved) - loss(X)
    predicted = inner(G, dX)
    remainder = dL - predicted
    size_squared = inner(dX, dX)
    print(f"scale {str(scale):5s} dL = {str(dL):12s} <G,dX> = {str(predicted):7s} remainder = {str(remainder):9s}"
          f" remainder / |dX|^2 = {remainder / size_squared}")
```

<!-- out:062-01 -->
```text
entrywise products: [5, 12, 21, 32] | inner product: 70
matrix product (a different thing): [[19, 22], [43, 50]]
scale 1     dL = -27/40       <G,dX> = -7/10   remainder = 1/40      remainder / |dX|^2 = 1/2
scale 1/10  dL = -279/4000    <G,dX> = -7/100  remainder = 1/4000    remainder / |dX|^2 = 1/2
scale 1/100 dL = -2799/400000 <G,dX> = -7/1000 remainder = 1/400000  remainder / |dX|^2 = 1/2
```

- `products` lists the four entrywise products in row-major order; `sum(products)` is the inner product, 70. `matrix_product` is computed for contrast: a 2-by-2 list.
- `loss` returns half the sum of squares as an exact fraction. `inner` is the inner product for lists of lists: `zip(A, B)` pairs up rows, the inner `zip` pairs up entries.
- The loop uses the change `D` of the hand calculation at full size, then one tenth and one hundredth of it. The first printed line is the hand calculation: `dL = -27/40`, prediction `-7/10`, remainder `1/40`.
- Read down the remainder column: each time the change shrinks by 10, the remainder shrinks by 100. The last column, remainder divided by the squared size of the change, stays exactly `1/2`. A remainder proportional to the square of the change is what "smaller than first order" looks like.

Now NumPy, and the finite-difference check that the rest of the lesson reuses.

<!-- run:062-02 -->
```python
import numpy as np

def numeric_grad(f, X, h=1e-5):
    G = np.zeros_like(X)
    for index in np.ndindex(X.shape):
        old = X[index]
        X[index] = old + h
        up = f(X)
        X[index] = old - h
        down = f(X)
        X[index] = old
        G[index] = (up - down) / (2 * h)
    return G

U = np.array([[1.0, 2.0], [3.0, 4.0]])
V = np.array([[5.0, 6.0], [7.0, 8.0]])
print("np.sum(U * V) =", np.sum(U * V), "| U @ V =", (U @ V).tolist())

loss = lambda X: 0.5 * np.sum(X * X)
X = np.array([[1.0, 2.0], [3.0, 4.0]])
G_formula = X.copy()
G_numeric = numeric_grad(loss, X)
print("formula:\n", G_formula, sep="")
print("finite differences:\n", np.round(G_numeric, 6), sep="")
print("largest difference:", f"{np.max(np.abs(G_formula - G_numeric)):.1e}")
print("X unchanged by the check:", X.tolist())
```

<!-- out:062-02 -->
```text
np.sum(U * V) = 70.0 | U @ V = [[19.0, 22.0], [43.0, 50.0]]
formula:
[[1. 2.]
 [3. 4.]]
finite differences:
[[1. 2.]
 [3. 4.]]
largest difference: 6.4e-11
X unchanged by the check: [[1.0, 2.0], [3.0, 4.0]]
```

- `numeric_grad(f, X, h)` is the finite-difference check. `np.zeros_like(X)` makes an array of zeros with the shape of `X`: the gradient has the shape of the input. `np.ndindex(X.shape)` yields every index of that shape in row-major order, the index set of lesson 061.
- For each index: remember the old value, raise the entry by `h` and evaluate, lower it by `h` and evaluate, put the old value back, and store the central difference. The entry is modified in place and restored, so `X` must be an array of floating-point numbers, and `f` must not keep a reference to an old `X`. Say the key line as "G at index is up minus down, over two h".
- `np.sum(U * V)` is the inner product, 70.0; `U @ V` is the matrix product.
- `loss` is written with `lambda`, a one-line function: `lambda X: expression` means "the function that takes X and returns the expression".
- The formula `G = X` and the finite-difference estimate agree; the largest difference is at the level of rounding. The last line confirms the check restored `X`.

**Picture.** The plot shows what happens to a finite-difference check as the step `h` changes. It is drawn for the softmax cross-entropy loss that appears later in this lesson, where the exact gradient is known. The horizontal axis is `h` on a logarithmic scale, large steps at the right. The vertical axis is the error of the estimate, also logarithmic. Look first at the right side: as `h` shrinks from `1e-1` to `1e-4`, the points follow the dashed line, falling by a factor of 100 for every factor of 10 in `h`. That is the truncation error, proportional to `h²`. Then look at the left side: for `h` smaller than about `1e-5` the error rises again as `h` shrinks, roughly along the dotted line `2.2e-16 / h`. That is rounding error. The annotated lowest point is near `h = 1e-5`. Conclude: a finite-difference check has a best step; smaller is not better; and the smallest measured error in this sweep is about `1e-11`. This is a result for this loss, point, formula and set of steps, not a universal accuracy limit. The quadratic loss in snippet 062-04 has no central-difference truncation error and reaches `5.3e-15` at `h = 1e-1`. In general, the error depends on the scales of the loss and its derivatives as well as the arithmetic.

![Log-log plot of finite-difference error against step size: the error falls along a line of slope two from h equal to 0.1 down to about 0.00001, then rises again as h shrinks further](../../figures/062_fd_error.png)

#### Idea 4: the adjoint of a linear map

A map `B` from arrays to arrays is **linear** when `B(H + K) = BH + BK` and `B(cH) = c·BH` for all arrays `H`, `K` and numbers `c` ([lesson 023](../03_linear_algebra/023_matrices_and_linear_maps.md)). Broadcasting, summing over an axis, transposing and reshaping are all linear maps.

**Say it aloud.** Read `⟨G,BH⟩ = ⟨B*G,H⟩` symbol by symbol as "the inner product of G with B H equals the inner product of B star G with H". Read `B*` as "B star" or "the adjoint of B". By meaning: "measuring the output change `BH` against the output sensitivity `G` gives the same number as measuring the input change `H` against the pulled-back sensitivity `B*G`." So `B*G` is the gradient with respect to the input when `G` is the gradient with respect to the output. Do not say "the inverse of B": the adjoint exists for every linear map, including maps that lose information and have no inverse.

**How to think about it.**

1. *Which way does each map go?* `B` goes forward: input shape to output shape. `B*` goes backward: output shape to input shape. `G` has the output's shape; `B*G` has the input's shape.
2. *Why is this the backward rule?* If `Y = BX` and `G = ∂L/∂Y`, changing `X` by `H` changes `Y` by `BH`, exactly. Differentiability of `L` gives `ΔL = ⟨G,BH⟩ + r(BH) = ⟨B*G,H⟩ + r(BH)`. A finite-dimensional linear map has a constant `c` with `‖BH‖ ≤ c‖H‖`: represent it by a finite matrix and apply Cauchy–Schwarz to each row. When `BH ≠ 0`, `|r(BH)|/‖H‖ ≤ c |r(BH)|/‖BH‖ → 0`; when `BH = 0`, the remainder is `r(0) = 0`. Thus `B*G` satisfies the input-gradient definition. It is unique: if another gradient `A` satisfied it, subtract the two expansions, put `H = t eᵢ` (only entry `i` equals `t`), divide by nonzero `t`, and let `t → 0`. The remainder terms vanish, giving `Aᵢ = (B*G)ᵢ` for each entry. This is reverse mode from [lesson 046](../05_calculus/046_multivariable_chain_rule_and_reverse_mode.md), stated for arrays.
3. *What is it as a matrix?* Write the input and the output as flat vectors. Then `B` is a matrix and `B*` is its transpose.
4. *What is the smallest example?* The map that uses one input twice, worked next.
5. *How to find `B*` in practice?* Write `⟨G,BH⟩` as a sum, and regroup the sum so that each input entry `Hᵢ` appears once with a coefficient. The coefficient is `(B*G)ᵢ`. Every derivation in this lesson is that one move.

**By hand, every step.** Let `B` take a vector `(h₀, h₁)` to `(h₀, h₀, h₁)`: the first input is used twice.

1. Write the left side: `⟨G,BH⟩ = g₀·h₀ + g₁·h₀ + g₂·h₁`. (Definition of the inner product on the output shape `(3,)`.)
2. Collect the terms that contain `h₀`: `(g₀ + g₁)·h₀ + g₂·h₁`. (Distributive law.)
3. Compare with `⟨B*G,H⟩ = (B*G)₀·h₀ + (B*G)₁·h₁`. This must hold for every `h₀` and `h₁`.
4. Read off the coefficients: `(B*G)₀ = g₀ + g₁` and `(B*G)₁ = g₂`.
5. With numbers: `G = (1, 2, 3)`, `H = (10, 100)`. `BH = (10, 10, 100)`. Left side: `1·10 + 2·10 + 3·100 = 330`. `B*G = (3, 3)`. Right side: `3·10 + 3·100 = 330`. Equal.
6. As matrices: `B = [[1, 0], [1, 0], [0, 1]]` (three rows, two columns) and `B* = [[1, 1, 0], [0, 0, 1]]`, its transpose.

The input that was used twice receives the sum of the two sensitivities. That one observation is the whole of reverse broadcasting, three sections below.

<!-- run:062-03 -->
```python
import numpy as np

B = np.array([[1, 0],
              [1, 0],
              [0, 1]])
G = np.array([1, 2, 3])
H = np.array([10, 100])
print("B H =", B @ H, "| <G, B H> =", int(G @ (B @ H)))
print("B* G = B.T @ G =", B.T @ G, "| <B* G, H> =", int((B.T @ G) @ H))

rng = np.random.default_rng(0)
same = 0
for trial in range(1000):
    G = rng.integers(-9, 10, size=3)
    H = rng.integers(-9, 10, size=2)
    same += int(G @ (B @ H) == (B.T @ G) @ H)
print("identity holds in", same, "of 1000 random integer trials")
```

<!-- out:062-03 -->
```text
B H = [ 10  10 100] | <G, B H> = 330
B* G = B.T @ G = [3 3] | <B* G, H> = 330
identity holds in 1000 of 1000 random integer trials
```

- `B` is the 3-by-2 matrix of step 6. `B @ H` applies the map; `G @ (B @ H)` is the left side. For two one-axis arrays `@` is the dot product.
- `B.T @ G` is the adjoint applied to `G`: `[3, 3]`. Its dot product with `H` is the right side. Both sides print 330.
- `np.random.default_rng(0)` creates a random-number generator with the fixed seed 0, so the run is the same every time. `rng.integers(-9, 10, size=3)` draws three whole numbers from −9 to 9. The loop tests the identity on 1000 random pairs with exact integer arithmetic. A thousand agreements do not prove the identity; steps 1 to 4 do. The test would catch a wrong `B*`.

**Common mistake.** Shrinking the finite-difference step "to be more accurate".

<!-- run:062-04 -->
```python
import numpy as np

loss = lambda X: 0.5 * np.sum(X * X)
X = np.array([[1.0, 2.0], [3.0, 4.0]])
for h in [1e-1, 1e-5, 1e-11, 1e-15]:
    index = (1, 1)
    old = X[index]
    X[index] = old + h
    up = loss(X)
    X[index] = old - h
    down = loss(X)
    X[index] = old
    estimate = (up - down) / (2 * h)
    print(f"h = {h:.0e}: estimate of dL/dX[1,1] = {estimate:.10f} | error = {abs(estimate - 4.0):.1e}")
```

<!-- out:062-04 -->
```text
h = 1e-01: estimate of dL/dX[1,1] = 4.0000000000 | error = 5.3e-15
h = 1e-05: estimate of dL/dX[1,1] = 3.9999999999 | error = 6.3e-11
h = 1e-11: estimate of dL/dX[1,1] = 4.0000003310 | error = 3.3e-07
h = 1e-15: estimate of dL/dX[1,1] = 3.5527136788 | error = 4.5e-01
```

The true value is 4. With `h = 1e-1` and `h = 1e-5` the estimate is right to many digits (this loss is quadratic, so the central difference has no truncation error at all and only rounding remains). With `h = 1e-11` the error has grown by several orders of magnitude, and with `h = 1e-15` the estimate is wrong in its leading digits: `up` and `down` are two numbers near 15 that differ only around the sixteenth digit, which is as many digits as a 64-bit float holds, so their difference is mostly rounding noise, and dividing by a tiny `2h` magnifies it. How to notice: the estimate changes erratically when `h` changes by a factor of ten. The repair: use `h` near `1e-5` with 64-bit floats, and if in doubt print the estimate for three values of `h` and look for the range where it is stable.

**Why a researcher cares.** Every hand-written backward pass in this repository is tested by exactly this check. [code/09_transformer_numpy_backprop.py](../../../code/09_transformer_numpy_backprop.py), line 457, defines `numerical_gradient(loss_fn, x, eps=1e-5)`, and line 469 is the central difference `g[idx] = (fp - fm) / (2 * eps)`. [Chapter 15, section 15.10](../../../tutorial/15_backprop_by_hand.md), "Gradient checking as a discipline", explains the choice of step, why 64-bit floats are needed, and what the error should be. A new layer, a custom loss or a modified attention mechanism written without a gradient check can train for days with a wrong gradient: the loss often still goes down, only more slowly or to a worse value, and nothing reports the bug.

## Broadcasting aligns trailing axes

For two shapes, first pad the shorter one on the left with lengths one so that both have r axes. On each aligned axis with lengths a,b, define compatibility and output length by these cases:

```text
if a=b: use a;
else if a=1: use b;
else if b=1: use a;
otherwise: incompatible.
```

“Trailing” means the final, rightmost axes are paired first. An absent leading axis acts like a singleton axis, whose sole coordinate is zero. These rules are the broadcasting convention of this lesson; they specify a mathematical operation before an implementation is chosen.

For (2,1,3) and (4,3), pad the second shape to (1,4,3). The result is (2,4,3). Shape (2,3) and shape (2,) are incompatible, since the trailing lengths three and two disagree and neither is one. A per-row operand of shape (2,1) is compatible and gives the intended row indexing.

Do not replace the rule by “take the maximum length.” Lengths zero and one combine to zero, not one. Thus (0,3) and (1,3) produce an empty shape (0,3). Lengths zero and two are incompatible. A scalar shape () can broadcast to any shape, including an empty one. Several operands are compatible when, at each padded axis, all lengths other than one agree. Apply the two-shape rule successively to obtain that same output.

### Step by step: the broadcasting rule as an algorithm, applied to ten shape pairs

**Broadcasting** is the rule that decides what `a + b` means when `a` and `b` are arrays of different shapes (the same rule serves `−`, `*`, `/`, comparisons and every other entry-by-entry operation). The section above states it in four lines. This part turns it into a procedure you can run with a pencil, runs it on ten pairs of shapes including ones that fail, and then runs NumPy on the same ten.

**Say it aloud.** State the rule as two sentences: "Line the two shapes up at their right-hand ends. Each pair of lengths must be equal, or one of them must be one." Then the result: "where the lengths are equal, keep that length; where one is one, take the other." Say "shape two-three with shape three: aligned from the right, three with three is equal, two with nothing is two; result two-three." Do not say "the shapes must match" (they need not), and do not say "the smaller array is copied to match the bigger one": nothing needs to be copied, either operand can be the one that is stretched, and both can be stretched on different axes at once.

**How to think about it.**

1. *What kind of object is the rule?* A function from two shapes to either one shape or a failure. It never looks at the numbers in the arrays.
2. *Why "from the right"?* By convention the last axes are the ones that are paired first. A missing axis on the left is treated as length 1. So a shape `(3,)` array is a row to be reused along any leading axes; it is never treated as a column unless you give it the shape `(3, 1)`.
3. *What does a length of 1 mean?* "I have one entry along this axis; use it at every position of the other array's axis." The original text's next section makes that precise.
4. *What is fixed and what varies?* The rule is fixed. The risk is in which of your axes happens to sit at the right.
5. *What is the rule not?* Not "take the larger length". Length 0 with length 1 gives 0, which is the smaller one; length 0 with length 2 fails; length 2 with length 3 fails.
6. *What does it not check?* Meaning. Two shapes can be compatible and the operation can still be the wrong one for your problem. The last section of this lesson is about that.

The NumPy manual ([Broadcasting](https://numpy.org/doc/stable/user/basics.broadcasting.html), v2.5) states the same rule: "When operating on two arrays, NumPy compares their shapes element-wise. It starts with the trailing (i.e. rightmost) dimension and works its way left. Two dimensions are compatible when 1. they are equal, or 2. one of them is 1." And: "Note that missing dimensions are assumed to have size one." (NumPy says "dimension" where this lesson says "axis".)

**The algorithm.**

1. Write the two shapes one under the other, **right-aligned**.
2. Fill each blank on the left with 1. (Padding.)
3. For each column, from right to left, compare the two lengths `a` and `b`:
   - `a = b`: the result length is `a`;
   - `a = 1`: the result length is `b`;
   - `b = 1`: the result length is `a`;
   - otherwise: stop. The shapes are incompatible.
4. If no column stopped, the result shape is the tuple of result lengths.

**By hand, every step.** One pair in full, then the table. Pair: `(2, 1, 3)` with `(4, 3)`.

1. Right-align:

```text
   2  1  3
      4  3
```

2. Pad the blank with 1: the second shape becomes `(1, 4, 3)`.
3. Rightmost column: 3 and 3. Equal. Result 3.
4. Middle column: 1 and 4. The first is 1. Result 4.
5. Left column: 2 and 1. The second is 1. Result 2.
6. Result shape: `(2, 4, 3)`. The number of entries is `2 · 4 · 3 = 24`, although the operands hold 6 and 12.

Now ten pairs. Cover the last two columns and fill them in yourself first.

| # | Shape A | Shape B | Right-aligned and padded | Column by column, right to left | Result |
|---|---|---|---|---|---|
| 1 | `(2, 3)` | `(3,)` | `(2, 3)` / `(1, 3)` | 3=3 → 3; 2 with 1 → 2 | `(2, 3)` |
| 2 | `(2, 3)` | `(2,)` | `(2, 3)` / `(1, 2)` | 3 with 2: not equal, neither is 1 | **fails** |
| 3 | `(2, 3)` | `(2, 1)` | `(2, 3)` / `(2, 1)` | 3 with 1 → 3; 2=2 → 2 | `(2, 3)` |
| 4 | `(2, 1, 3)` | `(4, 3)` | `(2, 1, 3)` / `(1, 4, 3)` | 3=3 → 3; 1 with 4 → 4; 2 with 1 → 2 | `(2, 4, 3)` |
| 5 | `(3, 1)` | `(1, 4)` | `(3, 1)` / `(1, 4)` | 1 with 4 → 4; 3 with 1 → 3 | `(3, 4)` |
| 6 | `(5,)` | `()` | `(5,)` / `(1,)` | 5 with 1 → 5 | `(5,)` |
| 7 | `(0, 3)` | `(1, 3)` | `(0, 3)` / `(1, 3)` | 3=3 → 3; 0 with 1 → 0 | `(0, 3)` |
| 8 | `(0, 3)` | `(2, 3)` | `(0, 3)` / `(2, 3)` | 3=3 → 3; 0 with 2: not equal, neither is 1 | **fails** |
| 9 | `(8, 1, 6, 1)` | `(7, 1, 5)` | `(8, 1, 6, 1)` / `(1, 7, 1, 5)` | 1 with 5 → 5; 6 with 1 → 6; 1 with 7 → 7; 8 with 1 → 8 | `(8, 7, 6, 5)` |
| 10 | `(2, 3, 4)` | `(2, 3)` | `(2, 3, 4)` / `(1, 2, 3)` | 4 with 3: not equal, neither is 1 | **fails** |

What each row teaches. Row 1: a per-column vector (one number per feature) combines with a table. Row 2: a per-row vector of shape `(2,)` does not; it is lined up against the columns, 3 against 2. Row 3: the same per-row numbers with shape `(2, 1)` do combine. Row 5: both operands are stretched, on different axes. Row 6: a scalar goes with anything. Rows 7 and 8: zero is not special to the rule; 0 with 1 gives 0 by the "one of them is 1" case, and 0 with 2 fails like any unequal pair. Row 9: four axes, alternating. Row 10: the shapes agree at the *left* (`2, 3`), which is not where the rule looks.

**In Python, line by line.** The procedure in plain Python, printing its work, then NumPy on the same ten pairs.

<!-- run:062-05 -->
```python
def broadcast_shape(a, b, show=False):
    size = max(len(a), len(b))
    pa = (1,) * (size - len(a)) + tuple(a)
    pb = (1,) * (size - len(b)) + tuple(b)
    if show:
        print("  padded:", pa, "and", pb)
    result = []
    for axis in range(size - 1, -1, -1):
        x, y = pa[axis], pb[axis]
        if x == y:
            out, why = x, "equal"
        elif x == 1:
            out, why = y, "first is 1"
        elif y == 1:
            out, why = x, "second is 1"
        else:
            if show:
                print(f"  axis {axis}: {x} with {y} -> incompatible")
            return None
        if show:
            print(f"  axis {axis}: {x} with {y} -> {out} ({why})")
        result.insert(0, out)
    return tuple(result)

print("(2, 1, 3) with (4, 3):")
print("  result:", broadcast_shape((2, 1, 3), (4, 3), show=True))
print("(2, 3) with (2,):")
print("  result:", broadcast_shape((2, 3), (2,), show=True))
```

<!-- out:062-05 -->
```text
(2, 1, 3) with (4, 3):
  padded: (2, 1, 3) and (1, 4, 3)
  axis 2: 3 with 3 -> 3 (equal)
  axis 1: 1 with 4 -> 4 (first is 1)
  axis 0: 2 with 1 -> 2 (second is 1)
  result: (2, 4, 3)
(2, 3) with (2,):
  padded: (2, 3) and (1, 2)
  axis 1: 3 with 2 -> incompatible
  result: None
```

- `size` is the larger number of axes. `(1,) * (size - len(a))` is a tuple of that many ones; adding it in front of `a` pads on the left. Say: "p a is ones, then a".
- The loop runs over the axes from the last to the first, the direction the rule is stated in. The four branches are the four cases of the algorithm. `result.insert(0, out)` puts each result length at the front, so the finished list is in left-to-right order.
- On incompatible lengths the function returns `None` at once; no result shape exists.
- The printed trace for the first pair is the hand calculation above, line for line. The second pair stops at the rightmost axis.

<!-- run:062-06 -->
```python
import numpy as np

pairs = [((2, 3), (3,)), ((2, 3), (2,)), ((2, 3), (2, 1)), ((2, 1, 3), (4, 3)), ((3, 1), (1, 4)),
         ((5,), ()), ((0, 3), (1, 3)), ((0, 3), (2, 3)), ((8, 1, 6, 1), (7, 1, 5)), ((2, 3, 4), (2, 3))]
for number, (a, b) in enumerate(pairs, start=1):
    try:
        result = (np.zeros(a) + np.zeros(b)).shape
        print(f"{number:2d}. {str(a):13s} + {str(b):10s} -> {result}")
    except ValueError as e:
        print(f"{number:2d}. {str(a):13s} + {str(b):10s} -> {type(e).__name__}: {e}")

print("np.broadcast_shapes((2, 1, 3), (4, 3)) =", np.broadcast_shapes((2, 1, 3), (4, 3)))
```

<!-- out:062-06 -->
```text
 1. (2, 3)        + (3,)       -> (2, 3)
 2. (2, 3)        + (2,)       -> ValueError: operands could not be broadcast together with shapes (2,3) (2,) 
 3. (2, 3)        + (2, 1)     -> (2, 3)
 4. (2, 1, 3)     + (4, 3)     -> (2, 4, 3)
 5. (3, 1)        + (1, 4)     -> (3, 4)
 6. (5,)          + ()         -> (5,)
 7. (0, 3)        + (1, 3)     -> (0, 3)
 8. (0, 3)        + (2, 3)     -> ValueError: operands could not be broadcast together with shapes (0,3) (2,3) 
 9. (8, 1, 6, 1)  + (7, 1, 5)  -> (8, 7, 6, 5)
10. (2, 3, 4)     + (2, 3)     -> ValueError: operands could not be broadcast together with shapes (2,3,4) (2,3) 
np.broadcast_shapes((2, 1, 3), (4, 3)) = (2, 4, 3)
```

- `np.zeros(a) + np.zeros(b)` performs a real addition of two arrays of the given shapes; `.shape` of the result is what NumPy's rule produced. `enumerate(pairs, start=1)` numbers the pairs from 1 to match the table.
- Compare the ten lines with the table: seven shapes and three failures, in the same places. The error message names both shapes: "operands could not be broadcast together with shapes (2,3) (2,)".
- Row 7 gives `(0, 3)`. The manual's sentence about the result, "the size of each dimension is the largest size of the corresponding dimension among the input arrays", would suggest 1 here if read literally, because 1 is larger than 0. The actual behaviour, printed above, follows the pairwise rule: 0 with 1 gives 0. This is the original text's warning: do not replace the rule by "take the maximum length".
- [`np.broadcast_shapes`](https://numpy.org/doc/stable/reference/generated/numpy.broadcast_shapes.html) applies the rule to shapes without creating arrays. Use it to test a shape idea.

What the broadcast operation computes, for row 5:

<!-- run:062-07 -->
```python
import numpy as np

a = np.array([[10], [20], [30]])
b = np.array([[1, 2, 3, 4]])
print("a.shape", a.shape, "| b.shape", b.shape)
total = a + b
print(total)
by_loops = [[int(a[i, 0] + b[0, j]) for j in range(4)] for i in range(3)]
print("same as the double loop:", total.tolist() == by_loops)
```

<!-- out:062-07 -->
```text
a.shape (3, 1) | b.shape (1, 4)
[[11 12 13 14]
 [21 22 23 24]
 [31 32 33 34]]
same as the double loop: True
```

- `a` is a column of three numbers (shape `(3, 1)`); `b` is a row of four (shape `(1, 4)`). Note the brackets: `[[10], [20], [30]]` is three rows of one entry.
- `a + b` has shape `(3, 4)`. Entry `(i, j)` is `a[i, 0] + b[0, j]`: on an axis where an operand has length 1, its index is held at 0. The double loop writes that out and gives the same table.

**Picture.** Read the figure left to right. At the far left are the two stored operands: `a`, an orange column of shape `(3, 1)`, and `b`, a blue row of shape `(1, 4)`; stored entries have a thick border and solid fill. In the middle, each operand is shown as it is used in the addition, at shape `(3, 4)`. The dotted cells are reuses: for `a`, the stored column is read again for columns 1, 2 and 3 (the arrow runs along axis 1, the axis that had length 1); for `b`, the stored row is read again for rows 1 and 2 (the arrow runs along axis 0). At the right is the green result: entry `(i, j)` is `a[i, 0] + b[0, j]`. Conclude that a length-1 axis is a promise to reuse one stored entry, and count the reuses: each entry of `a` is used four times and each entry of `b` three times. Those counts return in the reverse rule two sections below.

![A column of shape (3, 1) and a row of shape (1, 4) are each shown reused to fill a 3 by 4 grid, with reused cells dotted, and their sum shown as a full 3 by 4 grid](../../figures/062_broadcast_align.png)

**Moving picture.** [Broadcasting reuses a column and a row](../../viz/pages/062_broadcasting.html) Watch a = [[10], [20], [30]] and b = [[1, 2, 3, 4]] expand as repeated uses in the picture and add to a (3, 4) grid. NumPy does not copy the operands to fill those uses; removing the singleton axis from a gives incompatible shapes (3,) and (4,). Open the file in a browser (double-click it; it needs no server and no internet). It has 7 steps with a line to say aloud at each, a result-cell slider and a shape-pair choice, 2 questions to answer before you look, and a Python program that prints the same numbers. Align the shapes from the right and calculate total[1, 2] by hand first.

**Common mistake.** Subtracting a per-row quantity from a table without giving it a trailing axis of length 1. In the next snippet, `X.mean(axis=1)` varies the column index (axis 1) and keeps the row index fixed: add the three entries of each row and divide by 3. The column axis disappears, leaving one mean per row, shape `(2,)`. The reductions section below derives this axis rule.

<!-- run:062-08 -->
```python
import numpy as np

X = np.array([[1.0, 2.0, 3.0],
              [10.0, 20.0, 30.0]])
row_means = X.mean(axis=1)
print("row_means", row_means, "shape", row_means.shape)
try:
    X - row_means
except ValueError as e:
    print(type(e).__name__, "->", e)

print("fix 1, X - row_means[:, None]:\n", X - row_means[:, None], sep="")
print("fix 2, X - X.mean(axis=1, keepdims=True):\n", X - X.mean(axis=1, keepdims=True), sep="")

S = np.array([[1.0, 2.0, 3.0],
              [10.0, 20.0, 30.0],
              [100.0, 200.0, 300.0]])
silent = S - S.mean(axis=1)
print("square table, no error, wrong answer; row sums of the 'centred' table:", silent.sum(axis=1))
print("with keepdims the row sums are:", (S - S.mean(axis=1, keepdims=True)).sum(axis=1))
```

<!-- out:062-08 -->
```text
row_means [ 2. 20.] shape (2,)
ValueError -> operands could not be broadcast together with shapes (2,3) (2,) 
fix 1, X - row_means[:, None]:
[[ -1.   0.   1.]
 [-10.   0.  10.]]
fix 2, X - X.mean(axis=1, keepdims=True):
[[ -1.   0.   1.]
 [-10.   0.  10.]]
square table, no error, wrong answer; row sums of the 'centred' table: [-216. -162.  378.]
with keepdims the row sums are: [0. 0. 0.]
```

`X.mean(axis=1)` is the mean of each row: two numbers, shape `(2,)`. Subtracting it from the `(2, 3)` table is row 2 of the table above: 3 against 2, an error. That error is the lucky case. Two repairs: `row_means[:, None]` inserts a new axis of length 1 at the end (`None` inside an index means "new axis here"), giving shape `(2, 1)`; or ask for the mean with `keepdims=True`, which leaves the reduced axis in place with length 1 (the reductions section below). Now the unlucky case: when the table is square, `(3, 3)` with `(3,)` is compatible, so the subtraction runs, and it subtracts row 0's mean from column 0, row 1's mean from column 1, and so on. Each row of a correctly centred table sums to 0; the printed row sums of the silent version are not 0. How to notice: test on a table that is not square; check a property the result must have (centred rows sum to zero). The repair: `keepdims=True` whenever a reduction's result is combined with its input.

**Why a researcher cares.** Almost every line of a model's forward pass broadcasts, and most use `keepdims=True` or an inserted axis to make the alignment explicit. In [code/09_transformer_numpy_backprop.py](../../../code/09_transformer_numpy_backprop.py): line 120, `x + self.params["W"][: self.T][None]`, adds a `(1, T, D)` table of positions to a `(B, T, D)` batch (the `[None]` adds the leading axis of length 1); line 145, `y = y + self.params["b"]`, adds a bias of shape `(D_out,)` to an output of shape `(..., D_out)`, which is row 1 of the table; lines 185 and 186 compute LayerNorm's mean and variance with `keepdims=True`; line 209 subtracts each row's maximum with `s.max(axis=-1, keepdims=True)`. [Chapter 15](../../../tutorial/15_backprop_by_hand.md), sections 15.3 to 15.6, walks through these lines. The silent square case above is a real research hazard: a model whose batch size happens to equal its sequence length or its feature width can run a wrong broadcast for months and fail only when someone changes the batch size.

## A source-index map specifies every repeated use

Fix a source shape d and a compatible target shape e of at least as many axes, where each padded source axis equals the target length or is one. For each target index j, define its **source index** ρ(j): on a padded singleton source axis use zero; on every other axis retain j's coordinate; finally remove the leading coordinates introduced by padding. Then

```text
(BX)ⱼ = X_{ρ(j)}.
```

This is broadcasting to e. It is a linear map: each output selects one input coordinate, so it preserves sums and scalar multiples. It does not sum anything in the forward direction. For a source of shape (3,1) broadcast to (2,3,4), target index (1,2,3) selects source index (2,0). That input entry is used at eight target positions, one for each combination of the first and last coordinates.

If the target index set is empty, ρ has empty domain. There is no attempted read from a nonexistent coordinate. A singleton input broadcast to length zero is simply unused. The source-index description is a value rule; an implementation may represent it by zero strides or may materialize repeated values.

### Step by step: which stored entry does each output position read?

The previous part decided the *shape* of a broadcast result. The section above says what *value* sits at each position of it, by a rule that sends every index of the big (target) shape back to an index of the small (source) shape. This part works that rule by hand and counts how many times each stored entry is used, because that count is what the gradient rule in the next section adds over.

**Say it aloud.** Read `(BX)ⱼ = X_{ρ(j)}` symbol by symbol as "B X at j equals X at rho of j". `ρ` is the Greek letter rho. By meaning: "the broadcast array at target index j reads the source array at the source index that j maps to." Read `ρ(j)` as "the source index of j". State the rule for `ρ` in words: "drop the leading numbers the source has no axis for; on a source axis of length one use zero; on every other axis keep j's number." Do not say "broadcasting copies X": `B` is a rule for reading `X`, and whether anything is copied is an implementation choice.

**How to think about it.**

1. *What kind of object is `ρ`?* A function from target indices to source indices. Many target indices can map to one source index. It is defined by the two shapes alone.
2. *What kind of object is `B`?* A linear map from arrays of the source shape to arrays of the target shape: each output entry is one input entry, so sums and scalar multiples pass through unchanged. Because it is linear, it has an adjoint (Idea 4 of the first part).
3. *What is fixed and what varies?* The source and target shapes are fixed. The target index `j` varies over the target's index set.
4. *How many target indices share one source index?* The product of the target lengths on every axis that was padded or stretched: those are the axes along which `j` can move without changing `ρ(j)`.
5. *What happens with an empty target?* There are no target indices, so `ρ` is never evaluated and no entry of the source is read. Each source entry is used zero times.

**By hand, every step.** Source shape `(3, 1)`, target shape `(2, 3, 4)`. Find `ρ(1, 2, 3)` and the number of target indices that share it. This is Exercise 2.

1. Check compatibility and pad: right-align `(3, 1)` under `(2, 3, 4)` and pad to `(1, 3, 1)`. Columns right to left: 1 with 4 → 4; 3 with 3 → 3; 1 with 2 → 2. The broadcast shape is `(2, 3, 4)`, equal to the target. Compatible.
2. Target index `j = (1, 2, 3)`. Against the padded source `(1, 3, 1)`: first position is a padded axis; second is a source axis of length 3; third is a source axis of length 1.
3. Padded axis: this number will be dropped. Source axis of length 3: keep `j`'s number, 2. Source axis of length 1: use 0.
4. Before dropping: `(·, 2, 0)`. Drop the leading padded position: `ρ(1, 2, 3) = (2, 0)`.
5. So the target entry at `(1, 2, 3)` is `X[2, 0]`.
6. Which target indices share source index `(2, 0)`? Those of the form `(a, 2, c)` with `a` in `{0, 1}` and `c` in `{0, 1, 2, 3}`. (The middle number is forced to 2; the other two are free.)
7. Count: `2 · 4 = 8`. The stored entry `X[2, 0]` is used at eight target positions.
8. Check by total count: the source has `3 · 1 = 3` entries, each used 8 times: `3 · 8 = 24` uses. The target has `2 · 3 · 4 = 24` positions, each reading exactly one source entry. The totals agree.

**In Python, line by line.**

<!-- run:062-09 -->
```python
from itertools import product

import numpy as np

def source_index(source_shape, target_index):
    leading = len(target_index) - len(source_shape)
    return tuple(0 if d == 1 else target_index[leading + axis]
                 for axis, d in enumerate(source_shape))

source_shape, target_shape = (3, 1), (2, 3, 4)
print("rho(1, 2, 3) =", source_index(source_shape, (1, 2, 3)))

uses = {}
for j in product(*(range(d) for d in target_shape)):
    uses.setdefault(source_index(source_shape, j), []).append(j)
for i, targets in uses.items():
    print("source", i, "is read by", len(targets), "targets; first three:", targets[:3])

X = np.array([[10], [20], [30]])
big = np.broadcast_to(X, target_shape)
agree = all(big[j] == X[source_index(source_shape, j)] for j in product(*(range(d) for d in target_shape)))
print("np.broadcast_to agrees with the source-index rule at all", big.size, "positions:", agree)
print("big[1, 2, 3] =", int(big[1, 2, 3]), "= X[2, 0] =", int(X[2, 0]))
```

<!-- out:062-09 -->
```text
rho(1, 2, 3) = (2, 0)
source (0, 0) is read by 8 targets; first three: [(0, 0, 0), (0, 0, 1), (0, 0, 2)]
source (1, 0) is read by 8 targets; first three: [(0, 1, 0), (0, 1, 1), (0, 1, 2)]
source (2, 0) is read by 8 targets; first three: [(0, 2, 0), (0, 2, 1), (0, 2, 2)]
np.broadcast_to agrees with the source-index rule at all 24 positions: True
big[1, 2, 3] = 30 = X[2, 0] = 30
```

- `source_index` is the rule `ρ`. `leading` is the number of padded positions: the difference in the number of axes. For each source axis (with its length `d`) the expression gives 0 when `d` is 1 and otherwise the target's number at the matching position, `target_index[leading + axis]`. Say: "zero if d is one, else the target index at leading plus axis". This is the same expression used later in the "Translation practice" function `broadcast_pullback`.
- The loop visits all 24 target indices and files each under its source index. `uses.setdefault(key, [])` returns the list stored under `key`, creating an empty list first if there is none. Three source entries, eight targets each.
- `np.broadcast_to(X, target_shape)` is NumPy's version of `B`: it presents `X` at the target shape (as a read-only view with a zero stride, as lesson 061 showed). The `all(...)` line compares it with the rule at every position.

**Common mistake.** Believing that a shape `(3,)` array "is a column" and will be matched to a length-3 axis wherever that axis is. The source-index rule has no such freedom: axes are matched by position counted from the right. Source `(3,)` against target `(3, 4)` is right-aligned as `(1, 3)` against `(3, 4)`: 3 against 4, which fails, even though the target does have an axis of length 3. And against target `(3, 3)` it succeeds and is matched to the *last* axis: `ρ(i, j) = (j,)`, a row reused down the rows, never a column. Snippet 062-08 showed both outcomes (the error, and the silent wrong answer on a square table). How to notice: compute `ρ` for one target index by hand and ask whether that is the entry you meant. The repair: give the source an explicit axis of length 1 wherever it should be reused, `v[:, None]` for a column.

**Why a researcher cares.** The count of uses is the reason parameter sharing works the way it does. A bias of shape `(D_out,)` added to an output of shape `(B, T, D_out)` is one stored number per output feature, read at `B · T` positions. A positional table of shape `(T, D)` added to `(B, T, D)` is read `B` times per entry: [code/09_transformer_numpy_backprop.py](../../../code/09_transformer_numpy_backprop.py), line 120, and [Chapter 15, section 15.3](../../../tutorial/15_backprop_by_hand.md): "Row t of P was added to position t of every batch element". When you read a paper's equation `h = Wx + b` and the code applies it to a whole batch, the source-index map is the unstated step between them, and the number of uses of each parameter is what decides the size of its gradient.

## Reverse broadcasting adds all preimage contributions

For a source index i, the **preimage**, or fiber, of i is the set of target indices j satisfying ρ(j)=i. Expand the adjoint identity and regroup a finite sum:

```text
⟨G,BH⟩ = Σⱼ Gⱼ H_{ρ(j)}
         = Σᵢ [Σ over j with ρ(j)=i of Gⱼ] Hᵢ.
```

Therefore

```text
(B*G)ᵢ = Σ over j with ρ(j)=i of Gⱼ.
```

The reverse operation sums rather than averages. Reusing one input in five places produces five contributions to that input's gradient. An empty fiber contributes zero. In particular, broadcasting shape (1,3) to (0,3) has a zero reverse gradient of shape (1,3), even though it has nonempty input storage.

Operationally, sum over inserted leading axes and over source singleton axes that were expanded, retaining singleton axes long enough to restore the exact source shape. Expansion may be from one to zero, so a rule that sums only when the output length is greater than one misses an edge case. The preimage formula handles it directly.

For a broadcasted addition `Y=B₁X+B₂Z`, reverse gradients are B₁*G and B₂*G. For an elementwise product `Y=(B₁X)(B₂Z)`, the product rule gives B₁*(G·B₂Z) and B₂*(G·B₁X), where the dot here denotes entrywise multiplication. Apply the local derivative before collecting contributions to reused coordinates. These are contributions through this operation; other uses in a larger graph add further terms.

### Step by step: the gradient of a broadcast input is a sum over every place it was used

This is the first derivative rule of the lesson, and the bias gradient of every neural-network layer is an instance of it. The section above proves: if an entry of the small array was read at several positions of the big array, its gradient is the **sum** of the big array's gradients at those positions. This part proves it again slowly on a 2-by-3 example, turns it into two lines of NumPy, and checks it by finite differences.

Word used below: the **preimage** (or **fiber**) of a source index `i` is the set of all target indices `j` with `ρ(j) = i`: all the places where source entry `i` was used.

**Say it aloud.** Read `(B*G)ᵢ = Σ over j with ρ(j)=i of Gⱼ` symbol by symbol as "B star G at i equals the sum, over all j whose source index is i, of G at j". By meaning: "the gradient of a stored entry is the total of the upstream gradients at every position that read it." Short form: "broadcast forward, sum backward." Do not say "average backward", and do not say "reshape backward": the count of uses is not divided out, and a reshape cannot turn six numbers into three.

**How to think about it.**

1. *What kind of objects?* `G` is the upstream gradient: the gradient of the loss with respect to the broadcast result, with the target shape. `B*G` is the gradient with respect to the source, with the source shape.
2. *Why a sum?* Raise one stored entry by `h`. Every target position that reads it rises by `h`. Each such position `j` changes the loss by about `Gⱼ · h`. The total change is `h` times the sum of those `Gⱼ`. The rate is the sum.
3. *Why not an average?* Nothing in step 2 divides by the number of uses. If the loss itself contains an average (a mean over the batch), that division is already inside `G`.
4. *What about an entry that is never used?* Its sum has no terms, so its gradient is 0: changing it changes nothing.
5. *How do I compute it without loops?* Sum `G` over the axes along which the source was reused: the padded leading axes (and remove them), and the axes where the source had length 1 (and keep them as length 1).

**By hand, every step.** Source: a bias `b` of shape `(1, 3)`. Target shape `(2, 3)`. Upstream gradient `G = [[1, 2, 3], [4, 5, 6]]`. Find `B*G`.

1. The source-index map: `ρ(r, c) = (0, c)`. (Axis 0 of the source has length 1, so use 0; axis 1 keeps the number.)
2. Preimage of `(0, 0)`: target indices with `c = 0`: `(0, 0)` and `(1, 0)`. Of `(0, 1)`: `(0, 1)` and `(1, 1)`. Of `(0, 2)`: `(0, 2)` and `(1, 2)`.
3. Write the left side of the adjoint identity for a general change `H = [[h₀, h₁, h₂]]` of the source. `BH = [[h₀, h₁, h₂], [h₀, h₁, h₂]]`. So `⟨G,BH⟩ = 1·h₀ + 2·h₁ + 3·h₂ + 4·h₀ + 5·h₁ + 6·h₂`. (Definition of the inner product, six terms.)
4. Regroup by `h`: `(1 + 4)·h₀ + (2 + 5)·h₁ + (3 + 6)·h₂`. (Commutative and distributive laws; the sum is finite, so any regrouping is allowed.)
5. Add inside each bracket: `5·h₀ + 7·h₁ + 9·h₂`.
6. Compare with `⟨B*G,H⟩ = (B*G)₀₀·h₀ + (B*G)₀₁·h₁ + (B*G)₀₂·h₂`, which must hold for every `H`. Read off: `B*G = [[5, 7, 9]]`.
7. In words: the column sums of `G`, kept with shape `(1, 3)`.
8. Check with one concrete `H`: take `H = [[1, 0, 0]]`. Then `BH = [[1, 0, 0], [1, 0, 0]]` and `⟨G,BH⟩ = 1 + 4 = 5`. And `⟨B*G,H⟩ = 5 · 1 = 5`. Equal.

The same `G` with other sources (Exercise 3):

- A row bias of shape `(2, 1)`: reused along axis 1. Sum each row and keep the axis: `[[1 + 2 + 3], [4 + 5 + 6]] = [[6], [15]]`.
- A scalar of shape `()`: reused everywhere. Sum everything: `1 + 2 + 3 + 4 + 5 + 6 = 21`, shape `()`.
- A feature bias of shape `(3,)`: padded to `(1, 3)`, so the same sums as in the main example, with the padded axis removed: `[5, 7, 9]`, shape `(3,)`.

**The edge case of an empty target.** Source `(1, 3)`, target `(0, 3)`. There are no target indices, so every preimage is empty, every sum has no terms, and `B*G = [[0, 0, 0]]`: shape `(1, 3)`, all zeros. A rule of the form "sum over an axis only when the target is longer than 1 there" would skip this axis, because 0 is not longer than 1, and would return an array of the wrong shape. Summing over every axis where the source has length 1 handles it.

**In Python, line by line.** First the rule in two NumPy steps, then the check.

<!-- run:062-10 -->
```python
import numpy as np

def unbroadcast(G, source_shape):
    leading = G.ndim - len(source_shape)
    G = G.sum(axis=tuple(range(leading)))
    stretched = tuple(axis for axis, d in enumerate(source_shape) if d == 1)
    return G.sum(axis=stretched, keepdims=True)

G = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
for shape in [(1, 3), (3,), (2, 1), (), (2, 3)]:
    result = unbroadcast(G, shape)
    print(f"source shape {str(shape):7s} -> gradient {result.tolist()} with shape {result.shape}")

empty = unbroadcast(np.zeros((0, 3)), (1, 3))
print("target (0, 3), source (1, 3) ->", empty.tolist(), "with shape", empty.shape)
```

<!-- out:062-10 -->
```text
source shape (1, 3)  -> gradient [[5.0, 7.0, 9.0]] with shape (1, 3)
source shape (3,)    -> gradient [5.0, 7.0, 9.0] with shape (3,)
source shape (2, 1)  -> gradient [[6.0], [15.0]] with shape (2, 1)
source shape ()      -> gradient 21.0 with shape ()
source shape (2, 3)  -> gradient [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]] with shape (2, 3)
target (0, 3), source (1, 3) -> [[0.0, 0.0, 0.0]] with shape (1, 3)
```

- `leading = G.ndim - len(source_shape)` counts the padded axes. `G.sum(axis=tuple(range(leading)))` sums over axes `0, …, leading − 1` and removes them. When `leading` is 0 the tuple is empty and the sum does nothing. Say: "sum G over the leading axes".
- `stretched` lists the source axes of length 1. `G.sum(axis=stretched, keepdims=True)` sums over those and keeps each as an axis of length 1, so the result has exactly the source shape. When the source really had length 1 against a target length of 1, this "sums" one number, which changes nothing.
- The five printed lines are the hand results: `[[5, 7, 9]]`, `[5, 7, 9]`, `[[6], [15]]`, `21`, and for source `(2, 3)` (no reuse at all) `G` itself.
- The last line is the empty target: zeros with shape `(1, 3)`, matching the `empty-output gradient [0, 0, 0]` printed later in "Translation practice".

Now check the rule by finite differences. To make `G` an honest upstream gradient, define the loss `L = Σ R ⊙ (X + b)` for a fixed array `R`: then `∂L/∂(X + b) = R` exactly. (`⊙` means entry-by-entry multiplication.)

<!-- run:062-11 -->
```python
import numpy as np

def numeric_grad(f, X, h=1e-5):
    G = np.zeros_like(X)
    for index in np.ndindex(X.shape):
        old = X[index]
        X[index] = old + h
        up = f(X)
        X[index] = old - h
        down = f(X)
        X[index] = old
        G[index] = (up - down) / (2 * h)
    return G

X = np.array([[0.5, -1.0, 2.0], [1.5, 0.0, -0.5]])
R = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])

b = np.array([0.1, 0.2, 0.3])
loss = lambda b: np.sum(R * (X + b))
print("bias (3,):  formula", R.sum(axis=0), "| finite differences", np.round(numeric_grad(loss, b), 6))

r = np.array([[0.1], [0.2]])
loss = lambda r: np.sum(R * (X + r))
print("bias (2,1): formula", R.sum(axis=1, keepdims=True).ravel(), "| finite differences", np.round(numeric_grad(loss, r), 6).ravel())

s = np.array([[0.5], [2.0]])
loss = lambda s: np.sum(R * (X * s))
formula = (R * X).sum(axis=1, keepdims=True)
print("scale (2,1) in a product: formula", formula.ravel(), "| finite differences", np.round(numeric_grad(loss, s), 6).ravel())
```

<!-- out:062-11 -->
```text
bias (3,):  formula [5. 7. 9.] | finite differences [5. 7. 9.]
bias (2,1): formula [ 6. 15.] | finite differences [ 6. 15.]
scale (2,1) in a product: formula [4.5 3. ] | finite differences [4.5 3. ]
```

- The first check is the feature bias: formula `R.sum(axis=0)`, the column sums `[5, 7, 9]`. The finite differences give the same.
- The second is the row bias of shape `(2, 1)`: formula `R.sum(axis=1, keepdims=True)`, `[6, 15]`.
- The third is the product case from the end of the section: `Y = X ⊙ (B s)`. The product rule gives the local derivative first, `R ⊙ X`, and then the sum over the stretched axis: `B*(G · B₁X)` in the original text's notation. "Apply the local derivative before collecting contributions."

**Common mistake.** Skipping the sum, and letting broadcasting hide the wrong shape in the parameter update.

<!-- run:062-12 -->
```python
import numpy as np

X = np.array([[0.5, -1.0, 2.0], [1.5, 0.0, -0.5]])
G = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
b = np.zeros(3)
lr = 0.1

wrong_grad = G
b_wrong = b - lr * wrong_grad
print("BUG  gradient shape", wrong_grad.shape, "-> updated bias shape", b_wrong.shape)
print("BUG  the layer still runs: output shape", (X + b_wrong).shape)
for batch_size in (1, 3):
    try:
        output = np.zeros((batch_size, 3)) + b_wrong
        print("BUG  new batch size", batch_size, "-> output shape", output.shape)
    except ValueError as e:
        print("BUG  new batch size", batch_size, "->", type(e).__name__, "->", e)

mean_grad = G.mean(axis=0)
right_grad = G.sum(axis=0)
print("mean over the batch axis:", mean_grad, "| sum over the batch axis:", right_grad)
b_right = b - lr * right_grad
print("FIX  gradient shape", right_grad.shape, "-> updated bias shape", b_right.shape, "| value", b_right)
assert right_grad.shape == b.shape
```

<!-- out:062-12 -->
```text
BUG  gradient shape (2, 3) -> updated bias shape (2, 3)
BUG  the layer still runs: output shape (2, 3)
BUG  new batch size 1 -> output shape (2, 3)
BUG  new batch size 3 -> ValueError -> operands could not be broadcast together with shapes (3,3) (2,3) 
mean over the batch axis: [2.5 3.5 4.5] | sum over the batch axis: [5. 7. 9.]
FIX  gradient shape (3,) -> updated bias shape (3,) | value [-0.5 -0.7 -0.9]
```

The bug: the upstream gradient `G`, shape `(2, 3)`, is used directly as the bias gradient. `b - lr * wrong_grad` broadcasts `(3,)` against `(2, 3)` and returns a `(2, 3)` array: the bias has silently changed shape, from one number per feature to one number per example and feature. The next forward pass `X + b_wrong` still runs for batch size 2. Batch size 1 also runs: `(1, 3)` with `(2, 3)` broadcasts to `(2, 3)`, silently returning two rows for one example. Any other batch size fails because its length is neither 1 nor 2; the loop shows the failure for size 3. The second wrong version, `G.mean(axis=0)`, has the right shape and the wrong size: it is the sum divided by the batch size, here half of `[5, 7, 9]`. How to notice: assert that every gradient has the shape of its parameter (the last line of the snippet), and check the value by finite differences. The repair: sum over every axis along which the parameter was reused, as `unbroadcast` does.

**Why a researcher cares.** This rule is the bias gradient and the gradient of every shared parameter. In [code/09_transformer_numpy_backprop.py](../../../code/09_transformer_numpy_backprop.py), line 154: `self.grads["b"] += dY.sum(axis=0)  # (D_out,)  db = column sums`; line 124: `self.grads["W"][: self.T] += dout.sum(axis=0)` for the positional table; line 194: LayerNorm's `beta` gradient is `dy.reshape(-1, xhat.shape[-1]).sum(axis=0)`. [Chapter 15, section 15.4](../../../tutorial/15_backprop_by_hand.md): "The bias was added to every row, so its gradient sums over rows." Automatic differentiation libraries apply the same rule for you whenever an operand was broadcast. If you write a backward pass by hand, or reason about why a shared parameter's gradient grows with batch size and sequence length when the loss is a sum (and does not when the loss is a mean), this is the rule you are using.

## Reductions group coordinates instead of copying them

A **reduction over axes R** sums entries whose coordinates agree outside R. Here R is a set of distinct, valid nonnegative axis numbers. Its output shape deletes those axes. With **keepdims**, the output retains all original axis positions but replaces reduced lengths by one. This convention makes later coordinate alignment easier; it does not preserve the original number of entries.

Let π map each input index to its output index by deleting the reduced coordinates, or by replacing them with zero under keepdims. The sum reduction S is

```text
(SX)ⱼ = Σ over i with π(i)=j of Xᵢ.
```

Grouping the inner product gives `⟨G,SH⟩=ΣᵢG_{π(i)}Hᵢ`, so the reverse sum rule is `(S*G)ᵢ=G_{π(i)}`. Restore deleted singleton positions before broadcasting the output sensitivity across the reduced axes. The reverse of a sum replicates its sensitivity; it does not perform another sum.

If R is empty, reduction is the identity and its empty product of reduced lengths is one. Summing all axes without keepdims yields a scalar shape (); with keepdims, it leaves one singleton axis for each original axis. For shape (2,3,4), reducing axes {0,2} yields shape (3,), or (1,3,1) with keepdims. Each output groups 2·4=8 entries.

Zero lengths deserve separate treatment. Sum shape (2,0,3) over the middle axis: the output has shape (2,3), and every output is the empty sum zero. Sum it instead over the first axis: the remaining shape (0,3) has no outputs at all. Both follow the same fiber definition.

For a **mean reduction**, define M=∏ over axes in R of dₐ, and require M>0. Then mean(X)=SX/M, and its reverse distributes G/M. This lesson rejects a mean over zero entries instead of assigning a value to division by zero. We keep that explicit requirement even if another unreduced axis makes the output empty. A future library may choose a warning, a special value, or another behavior; that is an API policy requiring separate inspection.

### Step by step: `axis`, `keepdims`, and the reverse of a sum and of a mean

A **reduction** turns many entries into fewer by combining groups of them: a sum, a mean, a maximum. The section above defines the sum over a chosen set of axes and derives its reverse. This part fixes, slowly, the two things that go wrong in practice: what `axis=k` means (it names the axis that disappears) and what `keepdims` is for (it leaves a length-1 axis so that the result can be broadcast back against the input). Then it derives the reverse rules by hand and checks them.

#### Idea 1: `axis=k` names the axis that is summed away

**Say it aloud.** Read `X.sum(axis=0)` as "X summed over axis zero": "for each choice of the other indices, add up the entries along axis zero; axis zero disappears." Read `(SX)ⱼ = Σ over i with π(i)=j of Xᵢ` symbol by symbol as "S X at j equals the sum, over every input index i that pi sends to j, of X at i". `π` is the Greek letter pi, used here as the name of a function, not the number 3.14. By meaning: "each output entry is the total of the group of input entries that share its remaining coordinates." Do not say "sum axis zero gives the row sums" for a table: summing *over* axis 0 (the row index) adds *down* the rows and leaves one number per column.

**How to think about it.**

1. *What kind of object is a reduction over axes R?* A linear map from the input shape to a smaller shape. Compare with broadcasting: broadcasting reads one entry at many places; a reduction adds many entries into one place.
2. *What does `axis` choose?* The index that the sum runs over. That index is consumed. The axes that are *not* named survive, and the result has one entry for each combination of surviving indices.
3. *What is the output shape?* Delete the named axes from the shape. With `keepdims=True`, replace each named length by 1 instead of deleting it.
4. *How many inputs feed one output?* The product of the lengths of the named axes.
5. *What is the smallest example?* A 2-by-3 table, below.
6. *What does `keepdims` not do?* It does not keep the data. The result has as few entries as without it; it only has extra axes of length 1 in the original positions.

The NumPy manual, for [`numpy.sum`](https://numpy.org/doc/stable/reference/generated/numpy.sum.html) (v2.5): "Axis or axes along which a sum is performed. The default, axis=None, will sum all of the elements of the input array. If axis is negative it counts from the last to the first axis." And for `keepdims`: "If this is set to True, the axes which are reduced are left in the result as dimensions with size one. With this option, the result will broadcast correctly against the input array."

**By hand, every step.** `X = [[1, 2, 3], [4, 5, 6]]`, shape `(2, 3)`: axis 0 is the row index `r`, axis 1 is the column index `c`.

1. `X.sum(axis=0)`: the sum runs over `r`; `c` survives. Output shape: delete axis 0 from `(2, 3)`, leaving `(3,)`.
2. Output entry `c = 0`: `X[0,0] + X[1,0] = 1 + 4 = 5`. Entry `c = 1`: `2 + 5 = 7`. Entry `c = 2`: `3 + 6 = 9`. Result `[5, 7, 9]`.
3. `X.sum(axis=1)`: the sum runs over `c`; `r` survives. Output shape `(2,)`.
4. Output entry `r = 0`: `1 + 2 + 3 = 6`. Entry `r = 1`: `4 + 5 + 6 = 15`. Result `[6, 15]`.
5. `X.sum(axis=0, keepdims=True)`: same numbers as step 2, shape `(1, 3)`: `[[5, 7, 9]]`.
6. `X.sum(axis=1, keepdims=True)`: same numbers as step 4, shape `(2, 1)`: `[[6], [15]]`.
7. `X.sum()` (all axes): `1 + 2 + 3 + 4 + 5 + 6 = 21`, shape `()`. With `keepdims=True`: `[[21]]`, shape `(1, 1)`.
8. Check: the total of the column sums is `5 + 7 + 9 = 21`, and the total of the row sums is `6 + 15 = 21`. Both equal the sum of everything, as they must: each groups the same six numbers.

Three axes: shape `(2, 3, 4)` reduced over axes `{0, 2}`.

1. Delete axes 0 and 2 from `(2, 3, 4)`: output shape `(3,)`. With keepdims: `(1, 3, 1)`.
2. Each output entry adds the inputs with a given middle index: `2 · 4 = 8` inputs each.
3. Check the counts: 3 outputs times 8 inputs each is 24, the number of input entries.

**Picture.** Two panels, each showing the table `[[1, 2, 3], [4, 5, 6]]`. Left panel, `axis=0`: the solid arrows run *down*, along axis 0. Each arrow collapses one column into one number: 5, 7, 9. Axis 0 is gone; the result has shape `(3,)`, or `(1, 3)` with `keepdims`. Right panel, `axis=1`: the dashed arrows run *across*, along axis 1. Each arrow collapses one row into one number: 6 and 15. Axis 1 is gone; the result has shape `(2,)`, or `(2, 1)` with `keepdims`. Look at the direction of the arrows: they point along the axis that is named. Conclude: `axis=k` is the direction of travel of the sum, and that direction is the one that disappears.

![A 2 by 3 table shown twice: arrows down the columns collapse it to the row 5, 7, 9 for axis 0, and arrows across the rows collapse it to the column 6, 15 for axis 1, with the keepdims shapes written beside each](../../figures/062_reductions.png)

**In Python, line by line.**

<!-- run:062-13 -->
```python
import numpy as np

X = [[1, 2, 3], [4, 5, 6]]
over_axis0 = [sum(X[r][c] for r in range(2)) for c in range(3)]
over_axis1 = [sum(X[r][c] for c in range(3)) for r in range(2)]
print("plain loops: over axis 0 ->", over_axis0, "| over axis 1 ->", over_axis1)

A = np.array(X)
for kwargs in [dict(axis=0), dict(axis=1), dict(axis=0, keepdims=True), dict(axis=1, keepdims=True),
               dict(), dict(keepdims=True), dict(axis=-1)]:
    result = A.sum(**kwargs)
    print(f"A.sum({', '.join(f'{k}={v}' for k, v in kwargs.items()):22s}) -> {str(result.tolist()):16s} shape {result.shape}")

T = np.arange(24).reshape(2, 3, 4)
print("(2, 3, 4) over axes (0, 2):", T.sum(axis=(0, 2)).shape, "| keepdims:", T.sum(axis=(0, 2), keepdims=True).shape,
      "| values:", T.sum(axis=(0, 2)).tolist())
print("entries per output:", T.size // T.sum(axis=(0, 2)).size)
```

<!-- out:062-13 -->
```text
plain loops: over axis 0 -> [5, 7, 9] | over axis 1 -> [6, 15]
A.sum(axis=0                ) -> [5, 7, 9]        shape (3,)
A.sum(axis=1                ) -> [6, 15]          shape (2,)
A.sum(axis=0, keepdims=True ) -> [[5, 7, 9]]      shape (1, 3)
A.sum(axis=1, keepdims=True ) -> [[6], [15]]      shape (2, 1)
A.sum(                      ) -> 21               shape ()
A.sum(keepdims=True         ) -> [[21]]           shape (1, 1)
A.sum(axis=-1               ) -> [6, 15]          shape (2,)
(2, 3, 4) over axes (0, 2): (3,) | keepdims: (1, 3, 1) | values: [60, 92, 124]
entries per output: 8
```

- The two list comprehensions are the hand calculation. In `over_axis0` the inner `sum` runs over `r` and the outer comprehension over `c`: the summed index is on the inside. Say: "for each c, the sum over r of X at r, c".
- The loop calls `A.sum` with seven settings. `**kwargs` passes a dictionary as named arguments: `A.sum(**dict(axis=0))` is `A.sum(axis=0)`. Compare each printed shape with the hand results. `axis=-1` is the last axis, here axis 1.
- For the three-axis array, `axis=(0, 2)` names two axes at once. The output has shape `(3,)`, or `(1, 3, 1)` with `keepdims`, and each output is the sum of 8 entries.

#### Idea 2: the reverse of a sum copies; the reverse of a mean copies and divides

**Say it aloud.** Read `(S*G)ᵢ = G_{π(i)}` symbol by symbol as "S star G at i equals G at pi of i". By meaning: "every input entry receives the gradient of the one output it was added into." Short form: "sum forward, broadcast backward." For a mean over `M` entries: "every input receives the output's gradient divided by M." Do not say "the reverse of a sum is a sum".

**How to think about it.**

1. *Why a copy?* Raise one input entry by `h`. The one output that contains it rises by `h`. The loss changes by that output's gradient times `h`. So the input's gradient equals that output's gradient. Every input in the same group gets the same value.
2. *The pairing.* With reduced axes kept at length 1 (`keepdims=True`), a sum reduction and broadcasting along those axes are each other's adjoints. Without `keepdims`, the reverse of a sum first restores the deleted axes at length 1. For example, a row sum maps `(2, 3)` to `(2,)`; its gradient must become `(2, 1)` before broadcasting to `(2, 3)`. In reverse broadcasting, remove padded leading axes but retain the source's singleton axes: `(1, 3)` broadcast to `(2, 4, 3)` returns by `G.sum(axis=0).sum(axis=0, keepdims=True)`, shape `(1, 3)`.
3. *How to compute it?* If the sum was taken without `keepdims`, put the deleted axes back as length 1, then let broadcasting stretch the gradient to the input's shape.
4. *The mean.* `mean = sum / M`, where `M` is the number of entries averaged per output. Dividing by a constant passes through to the gradient: each input gets `G / M`.
5. *What breaks?* `M = 0`: a mean over no entries divides by zero. The original text refuses to define it. NumPy returns `nan` ("not a number") and emits a warning; the snippet below shows it.

**By hand, every step.** `X` of shape `(2, 3)`, `Y = X.sum(axis=0)` of shape `(3,)`, upstream gradient `G = [10, 20, 30]`.

1. `π(r, c) = (c,)`: input `(r, c)` is added into output `c`.
2. `⟨G,SH⟩ = 10·(h₀₀ + h₁₀) + 20·(h₀₁ + h₁₁) + 30·(h₀₂ + h₁₂)`. (Each output of `SH` is a column sum of `H`.)
3. Distribute: `10·h₀₀ + 10·h₁₀ + 20·h₀₁ + 20·h₁₁ + 30·h₀₂ + 30·h₁₂`.
4. Read off the coefficient of each `h`: `S*G = [[10, 20, 30], [10, 20, 30]]`.
5. That is `G` with a length-1 axis put back in front, `[[10, 20, 30]]`, broadcast to `(2, 3)`.
6. For the mean over axis 0 instead: `M = 2`, so every entry is halved: `[[5, 10, 15], [5, 10, 15]]`.
7. Exercise 5, by the same rule: mean of shape `(2, 3, 4)` over axes `{0, 2}`, `M = 8`, upstream `[8, 16, 24]`. Input `(i, j, k)` receives `G[j] / 8`: 1, 2 or 3 according to `j`.

<!-- run:062-14 -->
```python
import warnings

import numpy as np

def numeric_grad(f, X, h=1e-5):
    G = np.zeros_like(X)
    for index in np.ndindex(X.shape):
        old = X[index]
        X[index] = old + h
        up = f(X)
        X[index] = old - h
        down = f(X)
        X[index] = old
        G[index] = (up - down) / (2 * h)
    return G

X = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
G = np.array([10.0, 20.0, 30.0])

sum_back = np.broadcast_to(G[None, :], X.shape)
print("reverse of sum over axis 0:\n", sum_back, sep="")
print("finite differences agree:", np.allclose(sum_back, numeric_grad(lambda X: np.sum(G * X.sum(axis=0)), X)))

mean_back = np.broadcast_to(G[None, :] / X.shape[0], X.shape)
print("reverse of mean over axis 0:\n", mean_back, sep="")
print("finite differences agree:", np.allclose(mean_back, numeric_grad(lambda X: np.sum(G * X.mean(axis=0)), X)))

E = np.zeros((2, 0, 3))
print("sum of (2, 0, 3) over axis 1:", E.sum(axis=1).tolist(), "| over axis 0: shape", E.sum(axis=0).shape)
with warnings.catch_warnings(record=True) as caught:
    warnings.simplefilter("always")
    m = E.mean(axis=1)
print("mean of (2, 0, 3) over axis 1:", m.tolist(), "| warning:", caught[0].category.__name__, "-", caught[0].message)
```

<!-- out:062-14 -->
```text
reverse of sum over axis 0:
[[10. 20. 30.]
 [10. 20. 30.]]
finite differences agree: True
reverse of mean over axis 0:
[[ 5. 10. 15.]
 [ 5. 10. 15.]]
finite differences agree: True
sum of (2, 0, 3) over axis 1: [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]] | over axis 0: shape (0, 3)
mean of (2, 0, 3) over axis 1: [[nan, nan, nan], [nan, nan, nan]] | warning: RuntimeWarning - Mean of empty slice
```

- `G[None, :]` puts back the deleted axis: shape `(3,)` becomes `(1, 3)`. `np.broadcast_to(..., X.shape)` stretches it to `(2, 3)`. That is the reverse of the sum.
- The check defines `L = Σ G ⊙ sum(X, axis 0)`, whose gradient with respect to the sum is `G`, and compares with finite differences. `np.allclose(a, b)` is `True` when every pair of entries agrees to within a small tolerance.
- The mean's reverse divides by `X.shape[0]`, the number of entries averaged per output, here 2.
- `E` has shape `(2, 0, 3)`. Summing over the empty axis gives a `(2, 3)` array of zeros (empty sums). Summing over axis 0 gives shape `(0, 3)`: no outputs. The mean over the empty axis is `nan` in every entry, with a `RuntimeWarning`; `warnings.catch_warnings(record=True)` collects the warning so that it can be printed instead of appearing on the error stream. This lesson treats that mean as undefined.

**Common mistake.** Dividing by a reduction without `keepdims`: normalising each row of a table by its row sum.

<!-- run:062-15 -->
```python
import numpy as np

counts = np.array([[1.0, 1.0, 2.0],
                   [10.0, 30.0, 60.0],
                   [5.0, 0.0, 5.0]])
wrong = counts / counts.sum(axis=1)
right = counts / counts.sum(axis=1, keepdims=True)
print("without keepdims, row sums:", wrong.sum(axis=1))
print("with keepdims, row sums:   ", right.sum(axis=1))
print("row sums of the input:", counts.sum(axis=1), "| shape without keepdims", counts.sum(axis=1).shape,
      "| with keepdims", counts.sum(axis=1, keepdims=True).shape)
```

<!-- out:062-15 -->
```text
without keepdims, row sums: [0.46 8.8  1.75]
with keepdims, row sums:    [1. 1. 1.]
row sums of the input: [  4. 100.  10.] | shape without keepdims (3,) | with keepdims (3, 1)
```

The goal: divide every row by its own sum so that each row becomes a set of probabilities adding to 1. `counts.sum(axis=1)` has shape `(3,)`, which broadcasts against the `(3, 3)` table along the *last* axis: column `c` is divided by the sum of row `c`. No error, because the table is square. The rows of the result do not sum to 1. With `keepdims=True` the sums have shape `(3, 1)`, one per row, and each row is divided by its own sum. How to notice: check the property the result must have (each row sums to 1); test with a table that is not square, where the wrong version raises an error. The repair: `keepdims=True` on every reduction whose result is used against the array it came from. This is the point of the manual's sentence on `keepdims` ([`numpy.sum`](https://numpy.org/doc/stable/reference/generated/numpy.sum.html)): "With this option, the result will broadcast correctly against the input array."

**Why a researcher cares.** Softmax, LayerNorm and every loss are reductions, and they are written with `keepdims=True` for exactly the reason above. In [code/09_transformer_numpy_backprop.py](../../../code/09_transformer_numpy_backprop.py): line 211, `self.p = e / e.sum(axis=-1, keepdims=True)`, is softmax's normalisation; lines 185 and 186 are LayerNorm's mean and variance over the feature axis; line 372, `return nll[counted].sum() / self.n_counted`, is the loss, a mean over counted tokens. Their backward passes use the reverse rules of this part: line 217, `p * (dp - (dp * p).sum(axis=-1, keepdims=True))`, and lines 198 and 199. [Chapter 15, sections 15.5 and 15.6](../../../tutorial/15_backprop_by_hand.md) derive them. Which axis a normalisation runs over is also what separates LayerNorm (over features, per token) from BatchNorm (over the batch, per feature): the same line of code with a different `axis`.

## The adjoint of a permutation is its inverse

An axis permutation is a bijection between input and output indices. In `⟨G,PH⟩`, every input coordinate appears once, so changing the summation index restores G by the inverse permutation. Thus P*=P⁻¹. For p=(2,0,1), apply inverse permutation (1,2,0) to the output sensitivity, with its correspondingly permuted shape.

A reshape with a fixed traversal is also a coordinate bijection between equal-size arrays. Its adjoint reshapes the sensitivity back using that same traversal. These are statements about logical numerical values. Whether forward reshape allocated storage does not alter the derivative of that value map. Conversely, mutations through aliases introduce dependencies that must be modeled rather than ignored.

### Step by step: transpose and reshape move gradients back to where the values came from

A transpose and a reshape do not combine or repeat entries; they give each entry a new index. The section above concludes that the reverse of such a map sends each gradient back along the same pairing: no sum, no division. This part shows it on a small case and checks it.

**Say it aloud.** Read `P* = P⁻¹` as "P star equals P inverse": "the adjoint of an axis permutation is the inverse permutation." By meaning: "the gradient of the input is the gradient of the output with its axes moved back." Do not say "transpose the gradient by the same permutation": for more than two axes the inverse of a permutation is generally a different permutation. (For two axes, swapping twice restores the order, so there the same swap works.)

**How to think about it.**

1. *What kind of map?* A bijection on indices (lesson 061): every input entry appears at exactly one output position.
2. *Why no sum?* The sum in the reverse of broadcasting came from one entry being used several times. Here each entry is used once. A sum with one term is that term.
3. *What is the rule?* If `Y = X.transpose(p)` and `G` is the gradient of `Y`, then the gradient of `X` is `G.transpose(q)` with `q` the inverse permutation. If `Y = X.reshape(new_shape)`, the gradient of `X` is `G.reshape(X.shape)`.
4. *What must not be confused?* A reshape after a transpose may share storage or copy the data, depending on the strides and requested shape. Neither changes the reverse rule for the same logical value map. The rule is about which value went to which index. NumPy's [`reshape`](https://numpy.org/doc/stable/reference/generated/numpy.reshape.html) returns a view when possible and a copy otherwise.

**By hand, every step.** `X` has shape `(2, 3)`. `Y = Xᵀ` has shape `(3, 2)` with `Y[c, r] = X[r, c]`. Upstream gradient `G = [[1, 2], [3, 4], [5, 6]]`, shape `(3, 2)`.

1. `⟨G,PH⟩ = Σ over (c, r) of G[c, r] · (PH)[c, r]`. (Definition of the inner product on the output shape.)
2. Substitute `(PH)[c, r] = H[r, c]`: `Σ over (c, r) of G[c, r] · H[r, c]`. (Definition of the transpose.)
3. Each `H[r, c]` appears exactly once, with coefficient `G[c, r]`. So `(P*G)[r, c] = G[c, r]`.
4. That is `P*G = Gᵀ = [[1, 3, 5], [2, 4, 6]]`, shape `(2, 3)`, the shape of `X`.
5. Check one entry directly: `X[0, 2]` went to `Y[2, 0]`. The gradient of `Y[2, 0]` is `G[2, 0] = 5`. And `(P*G)[0, 2] = 5`.

For three axes with `p = (2, 0, 1)`: the inverse is `q = (1, 2, 0)` (lesson 061). `G` has the output's shape `(4, 2, 3)`; `G.transpose(1, 2, 0)` has shape `(2, 3, 4)`, the input's shape. Transposing `G` by `p` again instead would give shape `(3, 4, 2)`: the wrong shape, which is how the mistake is usually caught.

<!-- run:062-16 -->
```python
import numpy as np

def numeric_grad(f, X, h=1e-5):
    G = np.zeros_like(X)
    for index in np.ndindex(X.shape):
        old = X[index]
        X[index] = old + h
        up = f(X)
        X[index] = old - h
        down = f(X)
        X[index] = old
        G[index] = (up - down) / (2 * h)
    return G

rng = np.random.default_rng(1)
X = rng.normal(size=(2, 3, 4))
p = (2, 0, 1)
q = tuple(int(v) for v in np.argsort(p))
G = rng.normal(size=X.transpose(p).shape)

back = G.transpose(q)
numeric = numeric_grad(lambda X: np.sum(G * X.transpose(p)), X)
print("p =", p, "| inverse q =", q, "| G shape", G.shape, "| gradient shape", back.shape)
print("inverse permutation agrees with finite differences:", np.allclose(back, numeric))
print("same permutation again has shape", G.transpose(p).shape, "(not the input's shape", X.shape, ")")

G2 = rng.normal(size=(6, 4))
back2 = G2.reshape(X.shape)
numeric2 = numeric_grad(lambda X: np.sum(G2 * X.reshape(6, 4)), X)
print("reshape back agrees with finite differences:", np.allclose(back2, numeric2))

V = np.arange(24).reshape(2, 3, 4)
T = V.transpose(1, 2, 0)
print("transposed shape", T.shape, "| element strides", tuple(s // T.itemsize for s in T.strides))
for shape in [(12, 2), (6, 4)]:
    R = T.reshape(shape)
    print("reshape to", shape, "| shares storage with V:", np.shares_memory(V, R))
```

<!-- out:062-16 -->
```text
p = (2, 0, 1) | inverse q = (1, 2, 0) | G shape (4, 2, 3) | gradient shape (2, 3, 4)
inverse permutation agrees with finite differences: True
same permutation again has shape (3, 4, 2) (not the input's shape (2, 3, 4) )
reshape back agrees with finite differences: True
transposed shape (3, 4, 2) | element strides (4, 1, 12)
reshape to (12, 2) | shares storage with V: True
reshape to (6, 4) | shares storage with V: False
```

- `rng.normal(size=(2, 3, 4))` draws an array of that shape from the **standard normal distribution**: the bell-shaped normal law with mean 0 and standard deviation 1 ([lesson 057](../06_probability/057_continuous_laws_densities_and_transformations.md)). These are properties of the distribution; a finite sample need not have exactly those statistics. They are the defaults `loc=0.0`, `scale=1.0` of NumPy's [`Generator.normal`](https://numpy.org/doc/stable/reference/random/generated/numpy.random.Generator.normal.html). The fixed seed makes the sample repeatable; random values reduce the chance that accidental symmetry hides a mistake.
- `q = np.argsort(p)` is the inverse permutation, as in lesson 061.
- The loss `Σ G ⊙ X.transpose(p)` has gradient `G` with respect to the transposed array. The formula `G.transpose(q)` agrees with finite differences.
- Transposing by `p` again gives shape `(3, 4, 2)`, not `(2, 3, 4)`.
- `back2` and `numeric2` do the same for a reshape from `(2, 3, 4)` to `(6, 4)`: the gradient is reshaped back.
- The final loop checks storage separately. `T` has shape `(3, 4, 2)` and element strides `(4, 1, 12)`. Its first two axes can merge: four steps of stride 1 fill each step of stride 4. Thus `T.reshape(12, 2)` shares storage with `V`. Reshaping this same `T` to `(6, 4)` copies instead. `np.shares_memory` checks whether the two arrays share storage; it does not check their derivatives.

**Common mistake.** For two axes the inverse of the swap is the swap, so "transpose the gradient the same way" works, and the habit is then carried to three or more axes, where it does not. With `p = (2, 0, 1)` the shapes differ and the error is visible. With a cube, shape `(n, n, n)`, the wrong permutation has the right shape and nothing fails. How to notice: a finite-difference check on an array whose axis lengths are all different. The repair: compute the inverse permutation (`np.argsort(p)`) and use it.

**Why a researcher cares.** [Chapter 15, section 15.8](../../../tutorial/15_backprop_by_hand.md) uses exactly this: "the backward of `split_heads` is `merge_heads`, and vice versa. That is the whole derivation." The two functions are at lines 264 to 271 of [code/09_transformer_numpy_backprop.py](../../../code/09_transformer_numpy_backprop.py); `transpose(0, 2, 1, 3)` swaps two axes and so is its own inverse. The loss's backward pass ends with `(dloss * dL).reshape(self.shape)` at line 378: the gradient, computed on flattened class scores of shape `(N, V)`, is reshaped back to `(B, T, V)`. These scores are called **logits**: one real number per class before conversion to probabilities. Here `V` is the number of classes, `B` the batch size, `T` the sequence length and `N = B · T` the number of token positions. The linear-layer section below explains that conversion.

## Derive the two-dimensional matrix-product gradients

Let A have shape (m,k), B shape (k,n), and C=AB shape (m,n), with real entries. The definition is `Cᵢⱼ=ΣₗAᵢₗBₗⱼ`. Perturbing both inputs gives

```text
(A+H)(B+K)−AB = HB+AK+HK.
```

The last term is second order. Indeed Cauchy–Schwarz applied to each entry gives `‖HK‖_F≤‖H‖_F‖K‖_F`: sum the entrywise bounds `(ΣₗHᵢₗKₗⱼ)²≤(ΣₗHᵢₗ²)(ΣₗKₗⱼ²)` over i,j. With joint perturbation norm `η=sqrt(‖H‖_F²+‖K‖_F²)`, the product is at most η²/2, using 2uv≤u²+v². Dividing the remainder bound by η therefore gives a quantity tending to zero. The total derivative is HB+AK.

For upstream sensitivity G of shape (m,n), expand and collect the coefficient of each independent entry:

```text
⟨G,HB⟩ = Σᵢ,ₗ [Σⱼ Gᵢⱼ Bₗⱼ] Hᵢₗ,
⟨G,AK⟩ = Σₗ,ⱼ [Σᵢ Aᵢₗ Gᵢⱼ] Kₗⱼ.
```

Consequently the reverse gradients are

```text
gradient_A = G Bᵀ,       shape (m,k),
gradient_B = Aᵀ G,       shape (k,n).
```

This is ordinary two-dimensional multiplication, with no hidden broadcasting of matrix axes. The proof also covers zero dimensions using empty sums. If k=0 and m,n are positive, C is an m-by-n zero array and both input arrays have no coordinates. If m=0, G has no rows and the contribution to B is a zero array of B's shape. A later mean loss can still impose an additional nonempty-batch requirement.

### Step by step: the gradient of a matrix product, one entry at a time

The section above derives the two formulas that every backward pass through a matrix product uses: `gradient_A = G Bᵀ` and `gradient_B = Aᵀ G`. It does so with whole-matrix algebra. This part derives the same formulas one entry at a time with the chain rule, on 2-by-2 numbers, so that you can see where each transpose comes from, and then checks them by finite differences.

Setting: `A` has shape `(m, k)`, `B` has shape `(k, n)`, `C = AB` has shape `(m, n)`, and some later computation turns `C` into a number `L`. `G` is the gradient of `L` with respect to `C`, with `C`'s shape: `Gᵢⱼ = ∂L/∂Cᵢⱼ`. It is called the **upstream gradient** because it arrives from the part of the computation that comes after `C`.

**Say it aloud.** Read `Cᵢⱼ = Σₗ AᵢₗBₗⱼ` symbol by symbol as "C i j equals the sum over l of A i l times B l j". By meaning: "entry i, j of the product is the dot product of row i of A with column j of B." Read `gradient_A = G Bᵀ` as "the gradient with respect to A is G times B transpose", and `gradient_B = Aᵀ G` as "the gradient with respect to B is A transpose times G". A way to say both: "replace the factor being differentiated by the upstream gradient; keep the other factor on its own side and transpose it: G B-transpose for A, A-transpose G for B." Do not say "the derivative of A B with respect to A is B": that is the one-variable rule, and for matrices it leaves out the transpose and the order.

**How to think about it.**

1. *What kind of object is each thing?* `A`, `B`, `C` are matrices. `L` is one number. `G`, `gradient_A`, `gradient_B` are matrices with the shapes of `C`, `A`, `B`.
2. *Which entries of `C` does one entry of `A` touch?* `A[i, l]` appears in `C[i, j]` for every `j`: the whole of row `i` of `C`, and nothing else. So its gradient is a sum over `j`.
3. *Which entries of `C` does one entry of `B` touch?* `B[l, j]` appears in `C[i, j]` for every `i`: the whole of column `j`. So its gradient is a sum over `i`.
4. *The shape check.* `gradient_A` must have shape `(m, k)`. From `G` of shape `(m, n)` and `B` of shape `(k, n)`, the only matrix product with that shape is `G Bᵀ`: `(m, n)` times `(n, k)`. Likewise `gradient_B` must be `(k, n)`, and `Aᵀ G` is `(k, m)` times `(m, n)`. When `m`, `k` and `n` are all different, the shapes alone force the formula. When they are equal, the shapes do not help, and only the derivation or a finite-difference check will.
5. *What is the remainder term doing in the original text?* `(A + H)(B + K) − AB = HB + AK + HK`. The first two terms are first order in the changes; `HK` is a product of two small things and is second order. It is the matrix-valued remainder of the product map `C(A, B) = AB`. The scalar loss `L(C)` can have its own remainder too; `HK` is not the scalar remainder in the gradient definition.

**The remainder bound, step by step.** Keep `H` and `K` for the two input changes here.

1. For each output entry, Cauchy–Schwarz gives `(Σₗ Hᵢₗ Kₗⱼ)² ≤ (Σₗ Hᵢₗ²)(Σ_q K_qⱼ²)`. The distinct dummy index `q` avoids confusing the two sums on the right.
2. Sum over `i` and `j`: `‖HK‖_F² ≤ Σᵢ Σⱼ (Σₗ Hᵢₗ²)(Σ_q K_qⱼ²)`.
3. The first factor does not depend on `j` and the second does not depend on `i`. Distribute the finite sums: the right side equals `(Σᵢ Σₗ Hᵢₗ²)(Σⱼ Σ_q K_qⱼ²) = ‖H‖_F² ‖K‖_F²`.
4. Take nonnegative square roots: `‖HK‖_F ≤ ‖H‖_F ‖K‖_F`.
5. Put `u = ‖H‖_F` and `v = ‖K‖_F`. Since `(u − v)² ≥ 0`, expansion gives `2uv ≤ u² + v² = η²`. Thus `‖HK‖_F ≤ η²/2`.
6. For `η > 0`, divide by `η`: `‖HK‖_F/η ≤ η/2 → 0`. The remainder shrinks faster than the joint change, as the derivative definition requires. Empty index sets give zero sums and satisfy the same bound.

**From the product's remainder to the loss's remainder.** Write `ΔC = HB + AK + HK`. Differentiability of the scalar loss at `C` gives

```text
ΔL = ⟨G, ΔC⟩ + r_L(ΔC)
   = ⟨G, HB + AK⟩ + ⟨G, HK⟩ + r_L(HB + AK + HK).
```

Read this as: "the loss change is its linear prediction through the product, plus the product's remainder measured against G, plus the loss's own remainder." Both final terms must shrink faster than `η`. First, Cauchy–Schwarz gives `|⟨G, HK⟩|/η ≤ ‖G‖_F η/2 → 0`. Second, the same product bound gives `‖ΔC‖_F ≤ (‖B‖_F + ‖A‖_F)η + η²/2`. Thus `‖ΔC‖_F/η` stays bounded as `η → 0`. When `ΔC ≠ 0`, multiply that bounded ratio by `|r_L(ΔC)|/‖ΔC‖_F → 0` to get `|r_L(ΔC)|/η → 0`. When `ΔC = 0`, `r_L(0) = 0`. This justifies keeping `⟨G, HB + AK⟩` as the linear part of the scalar loss change.

A scalar example separates the two remainders. Let `A = B = 1`, `H = 1/10`, `K = 0`, and `L(C) = C²/2`. Then `HK = 0`, but `ΔL = (11/10)²/2 − 1/2 = 121/200 − 100/200 = 21/200`. Since `G = C = 1`, the linear prediction is `1 · (1/10) = 20/200`. The scalar remainder is `21/200 − 20/200 = 1/200`, not zero.

**By hand, every step.** `A = [[1, 2], [3, 4]]`, `B = [[2, 0], [−1, 1]]`, `G = [[1, 2], [3, 4]]`. (Exercise 8.)

Forward, to have `C` in view:

1. `C₀₀ = A₀₀B₀₀ + A₀₁B₁₀ = 1·2 + 2·(−1) = 0`.
2. `C₀₁ = A₀₀B₀₁ + A₀₁B₁₁ = 1·0 + 2·1 = 2`.
3. `C₁₀ = A₁₀B₀₀ + A₁₁B₁₀ = 3·2 + 4·(−1) = 2`.
4. `C₁₁ = A₁₀B₀₁ + A₁₁B₁₁ = 3·0 + 4·1 = 4`.

The gradient with respect to one entry, `A₀₁`:

5. Where does `A₀₁` appear? In `C₀₀` (multiplied by `B₁₀`) and in `C₀₁` (multiplied by `B₁₁`). Not in row 1 of `C`.
6. Partial derivatives: `∂C₀₀/∂A₀₁ = B₁₀ = −1` and `∂C₀₁/∂A₀₁ = B₁₁ = 1`. (Derivative of `c·x` with respect to `x` is `c`.)
7. Chain rule: `∂L/∂A₀₁ = G₀₀·∂C₀₀/∂A₀₁ + G₀₁·∂C₀₁/∂A₀₁ = 1·(−1) + 2·1 = 1`. (Multivariable chain rule, lesson 046: add, over every output that the input touches, the output's gradient times the local derivative.)

The general entry:

8. `A[i, l]` appears in `C[i, j]` with coefficient `B[l, j]`, for each `j`. So `∂L/∂A[i, l] = Σⱼ G[i, j] · B[l, j]`.
9. Recognise a matrix product. `(Bᵀ)[j, l] = B[l, j]` by the definition of the transpose. So the sum is `Σⱼ G[i, j] · (Bᵀ)[j, l]`, which is the `(i, l)` entry of `G Bᵀ`. The transpose appears because the summed index `j` is the *second* index of `B`, and a matrix product needs it as a *first* index.
10. All four entries: `∂L/∂A₀₀ = 1·2 + 2·0 = 2`; `∂L/∂A₀₁ = 1` (step 7); `∂L/∂A₁₀ = 3·2 + 4·0 = 6`; `∂L/∂A₁₁ = 3·(−1) + 4·1 = 1`. So `gradient_A = [[2, 1], [6, 1]]`.
11. The same for `B`: `B[l, j]` appears in `C[i, j]` with coefficient `A[i, l]`, for each `i`. So `∂L/∂B[l, j] = Σᵢ A[i, l] · G[i, j] = Σᵢ (Aᵀ)[l, i] · G[i, j]`, the `(l, j)` entry of `Aᵀ G`.
12. Entries: `∂L/∂B₀₀ = 1·1 + 3·3 = 10`; `∂L/∂B₀₁ = 1·2 + 3·4 = 14`; `∂L/∂B₁₀ = 2·1 + 4·3 = 14`; `∂L/∂B₁₁ = 2·2 + 4·4 = 20`. So `gradient_B = [[10, 14], [14, 20]]`.
13. Check by a different route (the second half of Exercise 8). Use the direction `H = [[1, 1], [1, 1]]` and leave `B` alone. The gradient predicts a directional derivative `⟨gradient_A, H⟩ = 2 + 1 + 6 + 1 = 10`. Directly: `HB = [[1·2 + 1·(−1), 1·0 + 1·1], [the same]] = [[1, 1], [1, 1]]`, and `⟨G, HB⟩ = 1 + 2 + 3 + 4 = 10`. Equal. For a step `tH`, this predicts a loss change of `10t` to first order; a nonlinear loss can leave a remainder.

**In Python, line by line.** Exact integers with loops first, then NumPy with a finite-difference check.

<!-- run:062-17 -->
```python
A = [[1, 2], [3, 4]]
B = [[2, 0], [-1, 1]]
G = [[1, 2], [3, 4]]
m, k, n = 2, 2, 2

C = [[sum(A[i][l] * B[l][j] for l in range(k)) for j in range(n)] for i in range(m)]
print("C =", C)

grad_A = [[0] * k for _ in range(m)]
grad_B = [[0] * n for _ in range(k)]
for i in range(m):
    for j in range(n):
        for l in range(k):
            grad_A[i][l] += G[i][j] * B[l][j]
            grad_B[l][j] += G[i][j] * A[i][l]
print("grad_A =", grad_A)
print("grad_B =", grad_B)

H = [[1, 1], [1, 1]]
HB = [[sum(H[i][l] * B[l][j] for l in range(k)) for j in range(n)] for i in range(m)]
print("<grad_A, H> =", sum(grad_A[i][l] * H[i][l] for i in range(m) for l in range(k)),
      "| <G, HB> =", sum(G[i][j] * HB[i][j] for i in range(m) for j in range(n)))

from fractions import Fraction as F

a = b = F(1)
h, k = F(1, 10), F(0)
c = a * b
dc = (a + h) * (b + k) - c
loss_change = (c + dc) ** 2 / 2 - c ** 2 / 2
linear = c * (h * b + a * k)
print("scalar example: h*k =", h * k, "| loss change =", loss_change,
      "| linear prediction =", linear, "| scalar remainder =", loss_change - linear)
```

<!-- out:062-17 -->
```text
C = [[0, 2], [2, 4]]
grad_A = [[2, 1], [6, 1]]
grad_B = [[10, 14], [14, 20]]
<grad_A, H> = 10 | <G, HB> = 10
scalar example: h*k = 0 | loss change = 21/200 | linear prediction = 1/10 | scalar remainder = 1/200
```

- `C` is built by the definition: for each `i` and `j`, the sum over `l`.
- The triple loop is the chain rule written out. Each term `A[i][l] * B[l][j]` of the forward sum contributes to two gradients: `G[i][j] * B[l][j]` goes to `grad_A[i][l]` (the gradient of `C[i][j]` times the factor that multiplied `A[i][l]`), and `G[i][j] * A[i][l]` goes to `grad_B[l][j]`. `+=` because one entry of `A` receives contributions from several `j`. Say: "grad A at i, l gets G at i, j times B at l, j".
- The two inner products check step 13: both routes give 10. The final block uses exact `Fraction` arithmetic for the scalar counterexample above: the product's remainder `h*k` is zero, while the loss's remainder is `1/200`.

<!-- run:062-18 -->
```python
import numpy as np

def numeric_grad(f, X, h=1e-5):
    G = np.zeros_like(X)
    for index in np.ndindex(X.shape):
        old = X[index]
        X[index] = old + h
        up = f(X)
        X[index] = old - h
        down = f(X)
        X[index] = old
        G[index] = (up - down) / (2 * h)
    return G

rng = np.random.default_rng(2)
A = rng.normal(size=(2, 3))
B = rng.normal(size=(3, 4))
G = rng.normal(size=(2, 4))
loss_A = lambda A: np.sum(G * (A @ B))
loss_B = lambda B: np.sum(G * (A @ B))

grad_A, grad_B = G @ B.T, A.T @ G
print("shapes: A", A.shape, "B", B.shape, "G", G.shape, "-> grad_A", grad_A.shape, "grad_B", grad_B.shape)
print("G @ B.T agrees with finite differences:", np.allclose(grad_A, numeric_grad(loss_A, A)))
print("A.T @ G agrees with finite differences:", np.allclose(grad_B, numeric_grad(loss_B, B)))

for scale in [1.0, 0.1, 0.01]:
    H, K = scale * rng.normal(size=A.shape), scale * rng.normal(size=B.shape)
    exact_change = (A + H) @ (B + K) - A @ B
    first_order = H @ B + A @ K
    remainder = np.linalg.norm(exact_change - first_order)
    eta = np.sqrt(np.linalg.norm(H) ** 2 + np.linalg.norm(K) ** 2)
    print(f"scale {scale:4}: remainder {remainder:.2e} <= |H||K| = {np.linalg.norm(H) * np.linalg.norm(K):.2e}"
          f" | remainder / eta = {remainder / eta:.2e}")
```

<!-- out:062-18 -->
```text
shapes: A (2, 3) B (3, 4) G (2, 4) -> grad_A (2, 3) grad_B (3, 4)
G @ B.T agrees with finite differences: True
A.T @ G agrees with finite differences: True
scale  1.0: remainder 6.50e+00 <= |H||K| = 1.08e+01 | remainder / eta = 1.39e+00
scale  0.1: remainder 6.61e-02 <= |H||K| = 9.88e-02 | remainder / eta = 1.47e-01
scale 0.01: remainder 6.20e-04 <= |H||K| = 1.01e-03 | remainder / eta = 1.38e-02
```

- The shapes are chosen all different, `(2, 3)`, `(3, 4)`, `(2, 4)`, so that a formula with the wrong order or a missing transpose would fail with a shape error instead of passing by accident.
- `A @ B` is the matrix product. The NumPy manual ([`numpy.matmul`](https://numpy.org/doc/stable/reference/generated/numpy.matmul.html), v2.5): "If both arguments are 2-D they are multiplied like conventional matrices", and "The `@` operator can be used as a shorthand for `np.matmul` on ndarrays." `B.T` is the transpose.
- The loss `Σ G ⊙ (A @ B)` makes `G` the upstream gradient. Both formulas agree with finite differences.
- The last loop tests the remainder. `np.linalg.norm` of a matrix is its Frobenius norm. For each scale, the remainder `HK` is at most `‖H‖‖K‖`, and the last column, remainder divided by the joint size `η` of the change, shrinks by about ten when the change shrinks by ten. That ratio tending to zero is the definition of the derivative being `HB + AK`.

**Common mistake.** Putting the factors in the wrong order, or transposing the wrong one, on square matrices where every order has the right shape.

<!-- run:062-19 -->
```python
import numpy as np

A = np.array([[1.0, 2.0], [3.0, 4.0]])
B = np.array([[2.0, 0.0], [-1.0, 1.0]])
G = np.array([[1.0, 2.0], [3.0, 4.0]])
candidates = {"G @ B.T (correct)": G @ B.T, "B.T @ G": B.T @ G, "G @ B": G @ B, "B @ G.T": B @ G.T}
h = 1e-5
numeric = np.zeros_like(A)
for index in np.ndindex(A.shape):
    up, down = A.copy(), A.copy()
    up[index] += h
    down[index] -= h
    numeric[index] = (np.sum(G * (up @ B)) - np.sum(G * (down @ B))) / (2 * h)
for name, value in candidates.items():
    print(f"{name:18s} {str(value.tolist()):30s} shape {value.shape} | max difference from finite differences: "
          f"{np.max(np.abs(value - numeric)):.1e}")
```

<!-- out:062-19 -->
```text
G @ B.T (correct)  [[2.0, 1.0], [6.0, 1.0]]       shape (2, 2) | max difference from finite differences: 1.3e-10
B.T @ G            [[-1.0, 0.0], [3.0, 4.0]]      shape (2, 2) | max difference from finite differences: 3.0e+00
G @ B              [[0.0, 2.0], [2.0, 4.0]]       shape (2, 2) | max difference from finite differences: 4.0e+00
B @ G.T            [[2.0, 6.0], [1.0, 1.0]]       shape (2, 2) | max difference from finite differences: 5.0e+00
```

All four candidates have shape `(2, 2)`, the shape of `A`. Only the first equals the finite-difference gradient `[[2, 1], [6, 1]]`; the others differ from it by whole numbers. How to notice: nothing in the shapes tells you; a finite-difference check does, at once. Better still, test with `m`, `k`, `n` all different, as in snippet 062-18, so that wrong orders cannot even be multiplied. The repair: derive the entry formula (`Σⱼ G[i, j] B[l, j]`) and match its indices to a product, or use the shape rule: the gradient has the shape of the thing it is the gradient of, and `G` takes the side of the factor being differentiated: left for `A`, right for `B`.

**Why a researcher cares.** Attention is two matrix products, and its backward pass is these two formulas used four times. In [code/09_transformer_numpy_backprop.py](../../../code/09_transformer_numpy_backprop.py), lines 249 and 250: `dV = A.swapaxes(-1, -2) @ dO  # dV = A^T dO` and `dA = dO @ V.swapaxes(-1, -2)  # dA = dO V^T`, for the product `O = A V` (`swapaxes(-1, -2)` transposes the last two axes, so the formulas apply to a whole batch of matrices at once). Line 255 does the same for the scores `S = Q Kᵀ / sqrt(dk)`. [Chapter 15, section 15.7](../../../tutorial/15_backprop_by_hand.md) derives them with a worked example, and the same file's lines 660 to 662 list deliberately wrong versions, "wrong transpose: dK = dS Q (not dS^T Q)", to show that the gradient check catches each one. A transposed gradient in a square attention matrix is the kind of bug that leaves the loss decreasing and the model quietly worse.

## Shared affine parameters collect batch contributions

Store N examples in rows of X, shape (N,D). Let W have shape (H,D), one output unit's weights per row, and b have shape (H,). Define

```text
Y = X Wᵀ + b,             shape (N,H),
Yᵢⱼ = Σₖ Xᵢₖ Wⱼₖ + bⱼ.
```

The matrix-product adjoint, the inverse transpose, and the bias broadcast adjoint give, for G=∂L/∂Y,

```text
gradient_X = G W,         shape (N,D),
gradient_W = Gᵀ X,        shape (H,D),
gradient_bⱼ = Σᵢ Gᵢⱼ,   shape (H,).
```

The batch coordinate disappears from each parameter gradient because the same parameter contributes to every example. Averaging is determined by L, not by the name “batch.” For N≥1, H≥1, and target T of shape (N,H), choose the mean per-example half-squared error

```text
L = (1/(2N)) Σᵢ Σⱼ (Yᵢⱼ−Tᵢⱼ)².
```

Then G=(Y−T)/N. The formulas above already differentiate the mean objective; dividing their results by N again is incorrect. If instead the intended objective averages individual entries, `L_entry=(1/(2NH))Σᵢⱼ(Yᵢⱼ−Tᵢⱼ)²`, its gradient is smaller by H. Name the denominator before implementing the derivative.

With N=2, X=[[1,2],[3,4]], W=[[2,−1]], b=[1], and T=[[0],[1]], predictions are [[1],[3]], residuals [[1],[2]], and L=5/4. The upstream gradient is [[1/2],[1]]. It gives weight gradient [[7/2,5]], bias gradient [3/2], and input gradient [[1,−1/2],[2,−1]]. These rational values provide a small independent reference for a later implementation.

### Step by step: the gradients of a linear layer

A **linear layer** (also called a dense, fully connected or affine layer) computes `y = W x + b`: multiply an input vector by a weight matrix, add a bias vector. It is the most used building block in deep learning; a Transformer contains dozens. The section above gives its three gradients for a whole batch. This part builds them up in four ideas: (1) one example, entry by entry, where the weight gradient is an outer product; (2) a batch, where the per-example gradients add and the bias gradient is a sum over the batch axis; (3) where the `1/N` of a mean loss lives; (4) where the upstream gradient `G` comes from in a classifier: softmax with cross-entropy gives `p − y`. Every formula is checked by finite differences.

Notation for this part. `D` is the number of input features, `H` the number of output units, `N` the number of examples in a batch. `W` has shape `(H, D)`: row `j` holds the weights of output unit `j`. `b` has shape `(H,)`.

#### Idea 1: one example, entry by entry: the weight gradient is an outer product

**Column vectors and NumPy arrays.** In the mathematical product `g xᵀ`, regard `g` and `x` as columns: shapes `(H, 1)` and `(D, 1)`. Then `xᵀ` is a row of shape `(1, D)`, so the product has shape `(H, D)`. In NumPy we store these vectors as one-axis arrays, shapes `(H,)` and `(D,)`. A one-axis array's `.T` leaves its shape unchanged: there is no second axis to swap. Use `np.outer(g, x)`, or insert axes explicitly with `g[:, None] @ x[None, :]`. The expression `g @ x.T` on one-axis arrays is a dot product when their lengths agree, and raises an error when they differ; it does not form the weight-gradient matrix.

**Say it aloud.** Read `yⱼ = Σₖ Wⱼₖ xₖ + bⱼ` symbol by symbol as "y j equals the sum over k of W j k times x k, plus b j". By meaning: "output unit j is the dot product of its row of weights with the input, plus its bias." Read `∂L/∂Wⱼₖ = gⱼ xₖ` as "the partial derivative of L with respect to W j k equals g j times x k": "the gradient of a weight is the gradient of the output it feeds times the input it multiplies." Read `g xᵀ` as "g x transpose" or "the outer product of g and x". Do not say "the gradient of W is x": that is the local derivative of `y` with respect to `W`, before the upstream gradient `g` is applied, and it has the wrong shape.

**How to think about it.**

1. *What kind of object is each thing?* `x`: a vector, shape `(D,)`. `y`, `b`, and `g = ∂L/∂y`: vectors, shape `(H,)`. `W` and `∂L/∂W`: matrices, shape `(H, D)`. `∂L/∂x`: a vector, shape `(D,)`.
2. *Which outputs does `W[j, k]` touch?* Only `y[j]`, where it is multiplied by `x[k]`. One output, one factor. So its gradient is one product: `g[j] · x[k]`. No sum.
3. *Which outputs does `x[k]` touch?* Every `y[j]`, where it is multiplied by `W[j, k]`. So its gradient is a sum over `j`: `Σⱼ g[j] · W[j, k]`.
4. *Which outputs does `b[j]` touch?* Only `y[j]`, with coefficient 1. So its gradient is `g[j]`.
5. *What is an outer product?* From two vectors `g` (length `H`) and `x` (length `D`), the `H`-by-`D` matrix whose `(j, k)` entry is `g[j] · x[k]`: every entry of one times every entry of the other. The NumPy manual ([`numpy.outer`](https://numpy.org/doc/stable/reference/generated/numpy.outer.html), v2.5) gives it as `out[i, j] = a[i] * b[j]`. Compare the dot product, which needs equal lengths and gives one number.
6. *What does the outer-product form tell a researcher?* Recall **matrix rank** from [lesson 025](../03_linear_algebra/025_spaces_bases_rank_and_nullspace.md): the number of independent column directions, equivalently the number of independent row directions. Vectors are independent when a weighted sum of them can be zero only if every coefficient is zero. This differs from the number of array axes, as lesson 061 explains. For one example, the weight gradient has rank at most one: every row is a multiple of `x`. It has rank one when both `g` and `x` are nonzero, and rank zero when either is the zero vector, because every product `g[j] · x[k]` is then zero. A weight attached to an input that is 0 gets gradient 0, whatever the loss.

**By hand, every step.** `H = 2`, `D = 3`. `W = [[1, 0, 2], [−1, 3, 1]]`, `x = [1, 2, 3]`, `b = [1/2, −1/2]`, and suppose the rest of the computation gives upstream gradient `g = [10, −1]`.

1. Forward: `y₀ = 1·1 + 0·2 + 2·3 + 1/2 = 7 + 1/2 = 15/2`. `y₁ = (−1)·1 + 3·2 + 1·3 − 1/2 = 8 − 1/2 = 15/2`.
2. Gradient of `W₀₂`. It appears only in `y₀`, as the term `W₀₂ · x₂`. `∂y₀/∂W₀₂ = x₂ = 3`. Chain rule: `∂L/∂W₀₂ = g₀ · 3 = 10 · 3 = 30`.
3. Gradient of `W₁₀`. It appears only in `y₁`, as `W₁₀ · x₀`. `∂L/∂W₁₀ = g₁ · x₀ = (−1) · 1 = −1`.
4. All six, by the same rule `gⱼ · xₖ`: row 0 is `10 · [1, 2, 3] = [10, 20, 30]`; row 1 is `(−1) · [1, 2, 3] = [−1, −2, −3]`. So `∂L/∂W = [[10, 20, 30], [−1, −2, −3]]`. Shape `(2, 3)`, the shape of `W`.
5. Gradient of `x₀`. It appears in `y₀` with coefficient `W₀₀ = 1` and in `y₁` with coefficient `W₁₀ = −1`. `∂L/∂x₀ = g₀·1 + g₁·(−1) = 10 + 1 = 11`.
6. `∂L/∂x₁ = g₀·W₀₁ + g₁·W₁₁ = 10·0 + (−1)·3 = −3`. `∂L/∂x₂ = g₀·W₀₂ + g₁·W₁₂ = 10·2 + (−1)·1 = 19`. So `∂L/∂x = [11, −3, 19] = Wᵀ g`. Shape `(3,)`, the shape of `x`.
7. Gradient of `b`: `∂L/∂b = g = [10, −1]`.
8. Check one entry by its meaning. Raise `W₀₂` from 2 to `2 + h`. Then `y₀` rises by `h · x₂ = 3h`, `y₁` does not move, and `L` changes by about `g₀ · 3h = 30h`. Rate 30, as in step 2.

**Picture.** The orange column at the left is `g`, one number per output unit. The blue row at the top is `x`, one number per input. The green grid is the weight gradient: the cell in row `j`, column `k` is `g[j] · x[k]`, with the multiplication written inside it. Follow one solid arrow from `g` into a row and one dashed arrow from `x` into a column: where they meet is that product. Conclude that the weight gradient of one example needs no matrix algebra: every weight gets (the gradient of the output it feeds) times (the input it multiplied).

![A column vector g with entries 10 and minus 1, a row vector x with entries 1, 2, 3, and a 2 by 3 grid whose cells are the products of the matching g and x entries](../../figures/062_outer_product.png)

**In Python, line by line.**

<!-- run:062-20 -->
```python
from fractions import Fraction as F

import numpy as np

W = [[1, 0, 2], [-1, 3, 1]]
x = [1, 2, 3]
b = [F(1, 2), F(-1, 2)]
g = [10, -1]
H, D = 2, 3

y = [sum(W[j][k] * x[k] for k in range(D)) + b[j] for j in range(H)]
dW = [[g[j] * x[k] for k in range(D)] for j in range(H)]
dx = [sum(g[j] * W[j][k] for j in range(H)) for k in range(D)]
db = list(g)
print("y  =", [str(v) for v in y])
print("dW =", dW)
print("dx =", dx)
print("db =", db)

Wn, xn, gn = np.array(W), np.array(x), np.array(g)
print("np.outer(g, x) =", np.outer(gn, xn).tolist(), "| W.T @ g =", (Wn.T @ gn).tolist())
print("rank of dW:", int(np.linalg.matrix_rank(np.outer(gn, xn))))
print("one-axis shapes: g", gn.shape, "x", xn.shape, "x.T", xn.T.shape)
print("explicit column @ row equals outer:", np.array_equal(gn[:, None] @ xn[None, :], np.outer(gn, xn)))
try:
    gn @ xn.T
except ValueError as e:
    print("g @ x.T with these different lengths ->", type(e).__name__)
```

<!-- out:062-20 -->
```text
y  = ['15/2', '15/2']
dW = [[10, 20, 30], [-1, -2, -3]]
dx = [11, -3, 19]
db = [10, -1]
np.outer(g, x) = [[10, 20, 30], [-1, -2, -3]] | W.T @ g = [11, -3, 19]
rank of dW: 1
one-axis shapes: g (2,) x (3,) x.T (3,)
explicit column @ row equals outer: True
g @ x.T with these different lengths -> ValueError
```

- `y` is the forward pass by the entry formula, in exact fractions: both outputs are `15/2`.
- `dW` is the outer product written as a nested comprehension: for each `j`, the row `g[j] * x[k]` over `k`. `dx` sums over `j` for each `k`. `db` is a copy of `g`. These are steps 4, 6 and 7.
- `np.outer(g, x)` is NumPy's outer product; `W.T @ g` is the input gradient. They match the loops.
- In this example the rank of the weight gradient is 1: both rows are multiples of the nonzero vector `x`, and `g` is nonzero.
- More explicitly, the second row is `−1/10` times the first: `−(1/10)[10, 20, 30] = [−1, −2, −3]`. The first row is nonzero, so it supplies one independent direction. The final lines check the shape bridge: `xn.T` still has shape `(3,)`, while the explicit column-by-row multiplication produces the outer product.

#### Idea 2: a batch: per-example gradients add, and the bias gradient sums over the batch axis

Now stack `N` examples as the rows of `X`, shape `(N, D)`. The layer applies the same `W` and the same `b` to every row: `Y = X Wᵀ + b`, shape `(N, H)`, with `Y[i, j] = Σₖ X[i, k] W[j, k] + b[j]`. The upstream gradient `G = ∂L/∂Y` has shape `(N, H)`: row `i` is the `g` of example `i`.

**Say it aloud.** Read `Y = X Wᵀ + b` as "Y equals X times W transpose, plus b". Read `gradient_W = Gᵀ X` as "the gradient with respect to W is G transpose times X": "the sum over examples of the outer product of that example's output gradient with that example's input." Read `gradient_X = G W` as "G times W": "row i is W transpose applied to example i's output gradient." Read `gradient_bⱼ = Σᵢ Gᵢⱼ` as "the gradient of b j is the sum over i of G i j": "the column sums of G; the sum over the batch axis." Do not say "the bias gradient is G": `G` has shape `(N, H)` and `b` has shape `(H,)`.

**How to think about it.**

1. *Why does `Wᵀ` appear in the forward pass?* `W` has one row per output unit, shape `(H, D)`; `X` has one row per example, shape `(N, D)`. For a matrix product the inner lengths must match: `(N, D)` times `(D, H)`. `Wᵀ` has shape `(D, H)`.
2. *Which outputs does `W[j, k]` touch now?* `Y[i, j]` for every example `i`, each time multiplied by `X[i, k]`. So its gradient is a sum over the batch: `Σᵢ G[i, j] · X[i, k]`. That is the sum over examples of the one-example outer products, and as a matrix product it is `Gᵀ X`: `(H, N)` times `(N, D)` gives `(H, D)`.
3. *Which outputs does `X[i, k]` touch?* Only row `i` of `Y`: example `i`'s input does not affect any other example's output. The index `j` below ranges over output units, not examples. So `gradient_X[i, k] = Σⱼ G[i, j] · W[j, k]`, the `(i, k)` entry of `G W`. No sum over the batch.
4. *Which outputs does `b[j]` touch?* `Y[i, j]` for every `i`, with coefficient 1. The bias of shape `(H,)` was **broadcast** to shape `(N, H)`: one stored number read at `N` positions. Its gradient is therefore the reverse of that broadcast: the sum of `G` over the axis along which it was reused, the batch axis. `gradient_b = G.sum(axis=0)`.
5. *The pattern.* A parameter that is shared across the batch gets a gradient summed across the batch. A quantity that belongs to one example (a row of `X`) gets that example's gradient only. The batch axis disappears from the parameter gradients and survives in the input gradient.
6. *The two layouts of `W`.* This lesson stores `W` as `(H, D)` and writes `Y = X Wᵀ + b`. The main tutorial's NumPy Transformer stores it as `(D_in, D_out)` and writes `Y = X W + b`, with `dW = Xᵀ dY`. One `W` is the transpose of the other, and so is its gradient: `(Gᵀ X)ᵀ = Xᵀ G`. The formulas say the same thing. Always check which layout a codebase uses before reading its gradient lines.

**By hand, every step.** The lesson's numbers: `N = 2`, `D = 2`, `H = 1`. `X = [[1, 2], [3, 4]]`, `W = [[2, −1]]`, `b = [1]`, targets `T = [[0], [1]]`, loss `L = (1/(2N)) Σ (Y − T)²`.

1. Forward, example 0: `Y₀₀ = 1·2 + 2·(−1) + 1 = 1`. Example 1: `Y₁₀ = 3·2 + 4·(−1) + 1 = 3`. So `Y = [[1], [3]]`.
2. Residuals `Y − T = [[1 − 0], [3 − 1]] = [[1], [2]]`.
3. Loss: `L = (1/(2·2)) · (1² + 2²) = (1/4) · 5 = 5/4`.
4. Upstream gradient: `∂L/∂Y[i, j] = (1/(2N)) · 2 · (Y[i, j] − T[i, j]) = (Y[i, j] − T[i, j]) / N`. (Power rule and chain rule; the 2 from the square cancels the 2 in the denominator.) With `N = 2`: `G = [[1/2], [1]]`.
5. Weight gradient as a sum of outer products. Example 0: `g = [1/2]`, `x = [1, 2]`: outer product `[[1/2, 1]]`. Example 1: `g = [1]`, `x = [3, 4]`: outer product `[[3, 4]]`.
6. Add them: `[[1/2 + 3, 1 + 4]] = [[7/2, 5]]`. That is `Gᵀ X`. Shape `(1, 2)`, the shape of `W`.
7. Bias gradient: sum `G` over the batch axis: `1/2 + 1 = 3/2`. So `gradient_b = [3/2]`. Shape `(1,)`.
8. Input gradient `G W`: row 0 is `(1/2) · [2, −1] = [1, −1/2]`; row 1 is `1 · [2, −1] = [2, −1]`. Shape `(2, 2)`, the shape of `X`.
9. These are the values in the original text: `[[7/2, 5]]`, `[3/2]`, `[[1, −1/2], [2, −1]]`.

<!-- run:062-21 -->
```python
import numpy as np

def numeric_grad(f, X, h=1e-5):
    G = np.zeros_like(X)
    for index in np.ndindex(X.shape):
        old = X[index]
        X[index] = old + h
        up = f(X)
        X[index] = old - h
        down = f(X)
        X[index] = old
        G[index] = (up - down) / (2 * h)
    return G

X = np.array([[1.0, 2.0], [3.0, 4.0]])
W = np.array([[2.0, -1.0]])
b = np.array([1.0])
T = np.array([[0.0], [1.0]])
N = X.shape[0]

def loss(X, W, b):
    Y = X @ W.T + b
    return np.sum((Y - T) ** 2) / (2 * N)

Y = X @ W.T + b
G = (Y - T) / N
print("Y =", Y.ravel(), "| loss =", loss(X, W, b), "| G =", G.ravel())
outer_sum = sum(np.outer(G[i], X[i]) for i in range(N))
print("sum of per-example outer products:", outer_sum.tolist())
dW, db, dX = G.T @ X, G.sum(axis=0), G @ W
print("dW = G.T @ X      =", dW.tolist(), "| finite differences:", np.round(numeric_grad(lambda W: loss(X, W, b), W), 6).tolist())
print("db = G.sum(axis=0) =", db.tolist(), "| finite differences:", np.round(numeric_grad(lambda b: loss(X, W, b), b), 6).tolist())
print("dX = G @ W        =", dX.tolist(), "| finite differences:", np.round(numeric_grad(lambda X: loss(X, W, b), X), 6).tolist())
print("shapes match their parameters:", dW.shape == W.shape, db.shape == b.shape, dX.shape == X.shape)

dW_other = X.T @ G
print("other layout, W (D, H): dW = X.T @ G =", dW_other.tolist(), "= transpose of the above:", np.allclose(dW_other, dW.T))
```

<!-- out:062-21 -->
```text
Y = [1. 3.] | loss = 1.25 | G = [0.5 1. ]
sum of per-example outer products: [[3.5, 5.0]]
dW = G.T @ X      = [[3.5, 5.0]] | finite differences: [[3.5, 5.0]]
db = G.sum(axis=0) = [1.5] | finite differences: [1.5]
dX = G @ W        = [[1.0, -0.5], [2.0, -1.0]] | finite differences: [[1.0, -0.5], [2.0, -1.0]]
shapes match their parameters: True True True
other layout, W (D, H): dW = X.T @ G = [[3.5], [5.0]] = transpose of the above: True
```

- `loss` is the mean per-example half-squared error. `X @ W.T + b` is the forward pass; adding `b`, shape `(1,)`, to the `(2, 1)` product is a broadcast.
- `G = (Y - T) / N` is step 4. The `/ N` belongs to the loss and appears here once.
- `outer_sum` adds the per-example outer products of step 5; it equals `G.T @ X`.
- The three gradient lines print each formula beside its finite-difference estimate: `[[3.5, 5.0]]`, `[1.5]`, `[[1.0, -0.5], [2.0, -1.0]]`. They agree.
- The last block stores the weights the other way round, shape `(D, H)`, as the main tutorial's code does. Its gradient `X.T @ G` is the transpose of `G.T @ X`.

#### Idea 3: the denominator of the loss appears once

**Say it aloud.** "The loss is a mean over examples, so its gradient with respect to the predictions already contains one over N. The parameter gradients are sums over the batch of things that already contain that one over N." Do not say "the gradient is averaged over the batch" as an extra step applied to `G.T @ X`.

**How to think about it.** Ask one question: what, exactly, is `L`? If `L = (1/(2N)) Σᵢⱼ (Y − T)²` then `G = (Y − T)/N` and `Gᵀ X`, `G.sum(axis=0)` are the gradients of that `L`. If instead `L_entry = (1/(2NH)) Σᵢⱼ (Y − T)²`, then `G = (Y − T)/(NH)` and every gradient is `H` times smaller. If `L_sum = ½ Σᵢⱼ (Y − T)²`, then `G = Y − T` and every gradient is `N` times larger. The matrix formulas are identical in the three cases; only `G` differs. The denominator lives in `G` and nowhere else.

**Common mistake.** Computing `G = (Y − T) / N` and then also dividing the accumulated gradients by `N`, or taking `G.mean(axis=0)` for the bias "because it is a batch".

<!-- run:062-22 -->
```python
import numpy as np

X = np.array([[1.0, 2.0], [3.0, 4.0]])
W = np.array([[2.0, -1.0]])
b = np.array([1.0])
T = np.array([[0.0], [1.0]])
N = X.shape[0]
loss = lambda b: np.sum((X @ W.T + b - T) ** 2) / (2 * N)

h = 1e-5
truth = (loss(b + h) - loss(b - h)) / (2 * h)
G = (X @ W.T + b - T) / N
print("finite-difference bias gradient:", round(float(truth), 6))
print("G.sum(axis=0)                  :", G.sum(axis=0).tolist(), "(correct)")
print("G.mean(axis=0)                 :", G.mean(axis=0).tolist(), "(divided by N twice)")
print("G.sum(axis=0) / N              :", (G.sum(axis=0) / N).tolist(), "(divided by N twice)")
print("ratio wrong / right            :", float(G.mean(axis=0)[0] / G.sum(axis=0)[0]), "= 1 / N")
```

<!-- out:062-22 -->
```text
finite-difference bias gradient: 1.5
G.sum(axis=0)                  : [1.5] (correct)
G.mean(axis=0)                 : [0.75] (divided by N twice)
G.sum(axis=0) / N              : [0.75] (divided by N twice)
ratio wrong / right            : 0.5 = 1 / N
```

The finite-difference value is 1.5. `G.sum(axis=0)` is 1.5. The two wrong versions give 0.75: too small by the factor `1/N`. With a doubly divided gradient the model still learns, as if the learning rate were `N` times smaller, and the effective learning rate changes whenever the batch size changes. That makes results impossible to compare across batch sizes, and the cause is invisible in the loss curve. How to notice: a finite-difference check against the actual loss function, with `N > 1`. The repair: write down `L` with its denominator, differentiate once to get `G`, and after that only sum.

#### Idea 4: where `G` comes from in a classifier: softmax with cross-entropy gives `p − y`

The squared-error example chose `G = (Y − T)/N`. In a classifier, and in every language model, the loss is **cross-entropy** applied to a **softmax**, and its `G` is as short. The original text does not cover it; lesson 073 treats softmax in depth. Here is what is needed, from the beginning.

Definitions. A classifier produces, for one example, a vector of `K` real numbers `z = (z₀, …, z_{K−1})`, one per class, called **scores** or **logits**. Larger means "more likely this class", but they are not probabilities: they can be negative and do not add to 1.

- **Softmax** turns scores into probabilities: `pₖ = e^{zₖ} / S`, where `S = Σₘ e^{zₘ}`. Here `e^{z}` is the exponential function of [lesson 014](../02_algebra/014_exponentials_and_logarithms.md), which is positive for every `z`; dividing by the total `S` makes the `pₖ` add to 1.
- The **target** is the index `c` of the correct class. Its **one-hot** vector `y` has `y_c = 1` and every other entry 0.
- **Cross-entropy** for this example is `L = −log p_c`: minus the natural logarithm of the probability the model gave to the correct class. If `p_c = 1` the loss is 0; as `p_c` falls toward 0 the loss grows without bound. Written with `y`: `L = −Σₖ yₖ log pₖ`, which is the same thing, because only the term `k = c` has `yₖ ≠ 0`.

**Say it aloud.** Read `pₖ = e^{zₖ} / Σₘ e^{zₘ}` symbol by symbol as "p k equals e to the z k, over the sum over m of e to the z m". By meaning: "exponentiate every score, then divide each by the total." Read `L = −log p_c` as "L equals minus log of p c": "the negative log-probability of the correct class". Read `∂L/∂zₖ = pₖ − yₖ` as "the partial derivative of L with respect to z k equals p k minus y k": "the gradient with respect to the scores is the predicted probabilities minus the one-hot target." Do not say "the gradient is the error" without saying of what: it is the gradient with respect to the scores `z`, not with respect to the probabilities and not with respect to the weights.

**How to think about it.**

1. *What kind of objects?* `z`, `p`, `y` and the gradient are vectors of length `K`. `L` is a number.
2. *What does the result say?* For the correct class, `p_c − 1` is negative: raising that score lowers the loss. For every wrong class, `pₖ − 0 = pₖ` is positive: raising that score raises the loss, in proportion to how much probability the model put there. The entries add to `Σ pₖ − Σ yₖ = 1 − 1 = 0`.
3. *When is the gradient zero?* Algebraically, exactly when `p = y`. For `K ≥ 2` and finite real scores this never occurs: `S = e^{z_c} + Σ_{k≠c} e^{zₖ} > e^{z_c}`, so `p_c < 1` and `p_c − 1 < 0`. The gradient only approaches zero as every gap `z_c − zₖ` for `k ≠ c` tends to positive infinity. For the degenerate case `K = 1`, `p = y = (1)` and the gradient is zero. Floating-point rounding can also produce a computed zero; that does not create a finite stationary point of the exact multi-class loss.
4. *What is fixed and what varies?* The target `c` is fixed data. The scores vary.
5. *Why does it come out so short?* The logarithm in the loss undoes the exponential in the softmax. Step 2 of the derivation below is where it happens.

**By hand, every step.** First the derivation in symbols, then numbers.

*What is to be shown:* `∂L/∂zₖ = pₖ − yₖ` for every `k`. *What may be used:* the derivative of `e^z` is `e^z`, the derivative of `log u` is `1/u`, and the chain rule ([lessons 040](../05_calculus/040_product_quotient_and_chain_rules.md) and [041](../05_calculus/041_elementary_and_inverse_derivatives.md)).

1. Substitute the softmax into the loss: `L = −log(e^{z_c} / S)`. (Definitions of `L` and `p_c`.)
2. Use `log(a/b) = log a − log b` and `log(e^{z_c}) = z_c`: `L = −(z_c − log S) = −z_c + log S`. (Laws of logarithms; the logarithm undoes the exponential.)
3. Differentiate the first term with respect to `zₖ`: `∂(−z_c)/∂zₖ` is `−1` when `k = c` and `0` otherwise. That is exactly `−yₖ`. (Definition of the one-hot vector.)
4. Differentiate `S = Σₘ e^{zₘ}` with respect to `zₖ`: only the term `m = k` contains `zₖ`, and its derivative is `e^{zₖ}`. So `∂S/∂zₖ = e^{zₖ}`.
5. Differentiate `log S` by the chain rule: `∂(log S)/∂zₖ = (1/S) · ∂S/∂zₖ = e^{zₖ}/S`. That is exactly `pₖ`. (Definition of softmax.)
6. Add steps 3 and 5: `∂L/∂zₖ = −yₖ + pₖ = pₖ − yₖ`.

Numbers: `z = (2, 1, 0)`, correct class `c = 0`. (To six decimal places; the snippet below prints them.)

1. Exponentials: `e² ≈ 7.389056`, `e¹ ≈ 2.718282`, `e⁰ = 1`.
2. Total: `S ≈ 7.389056 + 2.718282 + 1 = 11.107338`.
3. Probabilities: `p₀ ≈ 7.389056 / 11.107338 ≈ 0.665241`; `p₁ ≈ 2.718282 / 11.107338 ≈ 0.244728`; `p₂ ≈ 1 / 11.107338 ≈ 0.090031`. They add to 1.
4. Loss: `L = −log p₀ ≈ −log(0.665241) ≈ 0.407606`, with six decimal places kept. The first approximation replaces `p₀` by its rounded value.
5. One-hot target: `y = (1, 0, 0)`.
6. Gradient: `p − y ≈ (0.665241 − 1, 0.244728 − 0, 0.090031 − 0) = (−0.334759, 0.244728, 0.090031)`.
7. Check: the entries add to `−0.334759 + 0.244728 + 0.090031 = 0`.

For a batch of `N` examples with the mean loss `L = (1/N) Σᵢ −log p[i, cᵢ]`, each row is the case above divided by `N` (Idea 3): `G = (P − Y)/N`, shape `(N, K)`. If the scores came from a linear layer, `Z = X Wᵀ + b`, then Idea 2 finishes the job: `dW = Gᵀ X`, `db = G.sum(axis=0)`, `dX = G W`.

**Picture.** Three bar charts for `z = (2, 1, 0)` with correct class 0. Left: the probabilities `p`, from softmax. Middle: the one-hot target `y`. Right: their difference `p − y`, the gradient with respect to the scores. Look at the right panel: the bar for the correct class is below zero (raise that score), the bars for the wrong classes are above zero (lower those scores), each wrong class in proportion to the probability it was given, and the three bars add to zero. Conclude that the gradient is the gap between what the model predicted and what was true, class by class.

![Three bar charts: softmax probabilities 0.6652, 0.2447, 0.0900; a one-hot target with a single bar of height 1 at class 0; and their difference with bars minus 0.3348, plus 0.2447 and plus 0.0900](../../figures/062_softmax_bars.png)

**In Python, line by line.** Plain Python with the `math` module for one example, then NumPy for a batch feeding a linear layer, checked by finite differences.

<!-- run:062-23 -->
```python
import math

z = [2.0, 1.0, 0.0]
c = 0
exps = [math.exp(v) for v in z]
S = sum(exps)
p = [e / S for e in exps]
L = -math.log(p[c])
y = [1.0 if k == c else 0.0 for k in range(len(z))]
grad = [pk - yk for pk, yk in zip(p, y)]
print("exps:", [round(e, 6) for e in exps], "| S:", round(S, 6))
print("p:", [round(v, 6) for v in p], "| sum:", round(sum(p), 12))
print("L = -log p[c]:", round(L, 6), "| also -z[c] + log S:", round(-z[c] + math.log(S), 6))
print("p - y:", [round(v, 6) for v in grad], "| sum:", round(sum(grad), 12))

def loss(z):
    return -z[c] + math.log(sum(math.exp(v) for v in z))

h = 1e-5
numeric = []
for k in range(len(z)):
    up, down = list(z), list(z)
    up[k] += h
    down[k] -= h
    numeric.append((loss(up) - loss(down)) / (2 * h))
print("finite differences:", [round(v, 6) for v in numeric])
print("largest difference:", f"{max(abs(a - n) for a, n in zip(grad, numeric)):.1e}")
```

<!-- out:062-23 -->
```text
exps: [7.389056, 2.718282, 1.0] | S: 11.107338
p: [0.665241, 0.244728, 0.090031] | sum: 1.0
L = -log p[c]: 0.407606 | also -z[c] + log S: 0.407606
p - y: [-0.334759, 0.244728, 0.090031] | sum: 0.0
finite differences: [-0.334759, 0.244728, 0.090031]
largest difference: 1.5e-11
```

- `exps`, `S`, `p` are steps 1 to 3 of the numbers. `math.exp(v)` is `e` to the power `v`.
- `L = -math.log(p[c])`; `math.log` is the natural logarithm. The same line prints the rearranged form `−z_c + log S` of derivation step 2; the two agree.
- `y` is the one-hot vector, built with a conditional expression: 1.0 where `k == c`, else 0.0. `grad` is `p − y`.
- The loop is the finite-difference check: for each class, nudge that one score up and down. The estimates match `p − y`. These are the numbers of the worked example in [Chapter 15, section 15.9](../../../tutorial/15_backprop_by_hand.md): `p = [0.6652, 0.2447, 0.0900]`, loss `0.4076`, gradient `[-0.3348, 0.2447, 0.09]`.

<!-- run:062-24 -->
```python
import numpy as np

def numeric_grad(f, X, h=1e-5):
    G = np.zeros_like(X)
    for index in np.ndindex(X.shape):
        old = X[index]
        X[index] = old + h
        up = f(X)
        X[index] = old - h
        down = f(X)
        X[index] = old
        G[index] = (up - down) / (2 * h)
    return G

rng = np.random.default_rng(3)
N, D, K = 4, 3, 5
X = rng.normal(size=(N, D))
W = rng.normal(size=(K, D))
b = rng.normal(size=K)
targets = np.array([0, 2, 2, 4])

def forward(X, W, b):
    Z = X @ W.T + b
    Z = Z - Z.max(axis=1, keepdims=True)
    P = np.exp(Z) / np.exp(Z).sum(axis=1, keepdims=True)
    return P

def loss(X, W, b):
    P = forward(X, W, b)
    return -np.mean(np.log(P[np.arange(N), targets]))

P = forward(X, W, b)
Y = np.zeros((N, K))
Y[np.arange(N), targets] = 1.0
G = (P - Y) / N
dW, db, dX = G.T @ X, G.sum(axis=0), G @ W

print("loss:", round(float(loss(X, W, b)), 6), "| rows of P sum to", P.sum(axis=1).round(12).tolist())
print("rows of G sum to", np.abs(G.sum(axis=1)).max().round(15), "(zero up to rounding)")
for name, formula, numeric in [("dW", dW, numeric_grad(lambda W: loss(X, W, b), W)),
                               ("db", db, numeric_grad(lambda b: loss(X, W, b), b)),
                               ("dX", dX, numeric_grad(lambda X: loss(X, W, b), X))]:
    print(f"{name}: shape {str(formula.shape):6s} | largest difference from finite differences: {np.max(np.abs(formula - numeric)):.1e}")
```

<!-- out:062-24 -->
```text
loss: 3.362416 | rows of P sum to [1.0, 1.0, 1.0, 1.0]
rows of G sum to 0.0 (zero up to rounding)
dW: shape (5, 3) | largest difference from finite differences: 3.5e-11
db: shape (5,)   | largest difference from finite differences: 1.1e-11
dX: shape (4, 3) | largest difference from finite differences: 3.1e-11
```

- Shapes: 4 examples, 3 input features, 5 classes. `targets` holds the correct class of each example.
- `forward` computes the scores `Z`, then the softmax row by row. The line `Z = Z - Z.max(axis=1, keepdims=True)` subtracts each row's largest score from that row. It does not change the probabilities (multiplying numerator and denominator by the same positive number `e^{−max}`) and it keeps `np.exp` from overflowing on large scores; lesson 073 explains it. Both reductions use `keepdims=True`, as the reductions part of this lesson requires.
- `P[np.arange(N), targets]` is paired integer-array indexing (lesson 061): the probability of the correct class in each row. `-np.mean(np.log(...))` is the mean cross-entropy.
- `Y[np.arange(N), targets] = 1.0` builds the one-hot rows by assignment through paired integer arrays.
- `G = (P - Y) / N`: Idea 4 for each row, and the `1/N` of the mean, once. Then the three formulas of Idea 2.
- All three gradients agree with finite differences to about `1e-10` or better. This is a complete softmax classifier's backward pass, in four lines, verified.

**Why a researcher cares.** These four lines are the last layer of every classifier and of every language model, and the main tutorial builds them by hand. [code/09_transformer_numpy_backprop.py](../../../code/09_transformer_numpy_backprop.py), lines 150 to 155, is the linear layer's backward pass in the `(D_in, D_out)` layout: `self.grads["W"] += X.T @ dY`, `self.grads["b"] += dY.sum(axis=0)`, `return dy @ self.params["W"].T`. Lines 375 to 377 are the loss: `dL = self.p.copy()`, then `dL[np.arange(len(self.safe_t)), self.safe_t] -= 1.0  # p - onehot(target)`, then `dL *= self.counted[:, None] / self.n_counted`, which is the division by the number of counted tokens, once. [Chapter 15](../../../tutorial/15_backprop_by_hand.md), section 15.4, states `dX = dY Wᵀ, dW = Xᵀ dY, db = Σ_rows dY`, and section 15.9 states the `(p − onehot)/N_counted` rule; [Chapter 8, section 8.4](../../../tutorial/08_math_deep_dive.md) proves `p − y` for one position, and [Chapter 3, section 3.8](../../../tutorial/03_neural_networks_from_zero.md) does a whole backward pass with every number. What goes wrong when these are misunderstood: a transposed weight gradient on a square layer, a bias gradient averaged instead of summed, or a `1/N` applied twice each leave training "working" with a silently wrong step size or direction. The first sign is usually that a result cannot be reproduced when the batch size changes.

## A target can broadcast successfully into the wrong objective

Predictions of shape (N,1) and targets of shape (N,) do not describe aligned scalar examples under trailing-axis broadcasting. The target pads to (1,N), producing residual shape (N,N), with entry `Rᵢⱼ=predictionᵢ−targetⱼ`. This compares every prediction with every target. The intended residual has one entry per example, obtained by matching (N,1) with (N,1), or (N,) with (N,).

For predictions and targets both numerically [1,2,3], the intended mean squared error is zero. With the mismatched shapes, the nine squared pairwise differences sum to twelve, so their entrywise mean is 4/3. Every subtraction is valid arithmetic and every broadcast axis is compatible. Neither fact establishes that the computed objective matches the statistical question.

### Step by step: a broadcast that runs and computes the wrong loss

The section above describes a broadcasting bug in machine learning: predictions of shape `(N, 1)` minus targets of shape `(N,)`. Every rule of this lesson is obeyed, no error is raised, and the loss that comes out is the loss of a different problem. This part works the three-example case by hand, runs it, and optimizes the prediction values directly to show where that loss drives them.

**Say it aloud.** "Predictions N by one, targets N: right-aligned, one with N gives N, N with one gives N: the residual is N by N. Entry i, j is prediction i minus target j: every prediction compared with every target." The intended residual: "N numbers: prediction i minus target i." Do not say "the shapes are basically the same": `(N, 1)` and `(N,)` differ by an axis, and the broadcasting rule treats that axis as a licence to pair everything with everything.

**How to think about it.**

1. *What kind of objects?* Predictions: a column, one number per example, with an extra axis of length 1 (a layer with one output unit produces shape `(N, 1)`). Targets: a flat array, shape `(N,)` (how labels usually arrive from a file).
2. *What does the rule do with them?* Table row 5 of the broadcasting part: `(N, 1)` with `(1, N)` gives `(N, N)`. By the source-index map, `R[i, j] = prediction[i, 0] − target[j]`.
3. *What was meant?* `r[i] = prediction[i] − target[i]`: the diagonal of that matrix, and nothing else.
4. *How large is the error?* The mean over `N²` entries includes `N² − N` off-diagonal comparisons between unrelated examples.
5. *What should have been checked?* That the residual has `N` entries. A loss is a number either way, so the loss's shape cannot tell you.

**By hand, every step.** Predictions `[[1], [2], [3]]`, shape `(3, 1)`; targets `[1, 2, 3]`, shape `(3,)`. The predictions are perfect.

1. Intended residuals: `1 − 1 = 0`, `2 − 2 = 0`, `3 − 3 = 0`. Intended mean squared error: 0.
2. Broadcast shape: right-align `(3, 1)` and `(3,)`, pad the second to `(1, 3)`. Columns: 1 with 3 → 3; 3 with 1 → 3. Result `(3, 3)`.
3. Row 0 (prediction 1 against targets 1, 2, 3): `1 − 1 = 0`, `1 − 2 = −1`, `1 − 3 = −2`.
4. Row 1 (prediction 2): `2 − 1 = 1`, `0`, `−1`.
5. Row 2 (prediction 3): `2`, `1`, `0`.
6. Residual matrix: `[[0, −1, −2], [1, 0, −1], [2, 1, 0]]`.
7. Squares: `[[0, 1, 4], [1, 0, 1], [4, 1, 0]]`. Their sum: `0 + 1 + 4 + 1 + 0 + 1 + 4 + 1 + 0 = 12`.
8. Mean over the nine entries: `12/9 = 4/3`. The code reports a loss of `4/3` for perfect predictions.
9. Write the buggy loss with both indices: `L = (1/9) Σᵣ Σⱼ (predictions[r, 0] − targets[j])²`. Differentiate with respect to `predictions[i, 0]`. Terms with `r ≠ i` do not contain that variable, so their derivatives are zero. For row `i`, the power and chain rules give `∂(predictions[i, 0] − targets[j])²/∂predictions[i, 0] = 2(predictions[i, 0] − targets[j]) · 1`. Thus `∂L/∂predictions[i, 0] = (2/9) Σⱼ (predictions[i, 0] − targets[j])`.
10. For prediction 0: `(2/9)(0 − 1 − 2) = −2/3`. For prediction 1: `(2/9)(1 + 0 − 1) = 0`. For prediction 2: `(2/9)(2 + 1 + 0) = 2/3`. The gradient is `[[−2/3], [0], [2/3]]`, shape `(3, 1)`, matching `predictions`. Each entry is zero only when its prediction equals 2, the mean target. Gradient descent raises the 1 and lowers the 3. The buggy loss is minimised when every prediction equals the mean target.

**In Python, line by line.**

<!-- run:062-25 -->
```python
import numpy as np

predictions = np.array([[1.0], [2.0], [3.0]])
targets = np.array([1.0, 2.0, 3.0])
print("shapes:", predictions.shape, targets.shape)

residual = predictions - targets
print("residual shape:", residual.shape)
print(residual)
print("BUG  mean squared error:", np.mean(residual ** 2), "(should be 0)")

print("FIX 1, targets[:, None]:          ", np.mean((predictions - targets[:, None]) ** 2))
print("FIX 2, predictions[:, 0]:         ", np.mean((predictions[:, 0] - targets) ** 2))
print("FIX 3, predictions.reshape(-1):   ", np.mean((predictions.reshape(-1) - targets) ** 2))

p = predictions.copy()
for step in range(200):
    grad = (2 / residual.size) * (p - targets).sum(axis=1, keepdims=True)
    p -= 0.5 * grad
print("after 200 gradient steps on the buggy loss, predictions are:", p.ravel().round(6),
      "| mean target:", targets.mean())

def mse(predictions, targets):
    assert predictions.shape == targets.shape, f"shape mismatch: {predictions.shape} against {targets.shape}"
    return np.mean((predictions - targets) ** 2)

try:
    mse(predictions, targets)
except AssertionError as e:
    print("guarded loss ->", type(e).__name__, "->", e)
```

<!-- out:062-25 -->
```text
shapes: (3, 1) (3,)
residual shape: (3, 3)
[[ 0. -1. -2.]
 [ 1.  0. -1.]
 [ 2.  1.  0.]]
BUG  mean squared error: 1.1234567890053333 (should be 0)
FIX 1, targets[:, None]:           0.0
FIX 2, predictions[:, 0]:          0.0
FIX 3, predictions.reshape(-1):    0.0
after 200 gradient steps on the buggy loss, predictions are: [2. 2. 2.] | mean target: 2.0
guarded loss -> AssertionError -> shape mismatch: (3, 1) against (3,)
```

- `predictions - targets` broadcasts `(3, 1)` against `(3,)` and gives the 3-by-3 matrix of step 6. Its mean square prints `1.3333…`, the `4/3` of step 8.
- Three repairs, each making the two shapes equal before subtracting: give the targets a trailing axis (`targets[:, None]`, shape `(3, 1)`); take column 0 of the predictions (`predictions[:, 0]`, shape `(3,)`); or flatten the predictions. All three print 0.
- The loop runs gradient descent on the buggy loss, starting from the perfect predictions. `(p - targets)` is the `(3, 3)` matrix; summing it over axis 1 with `keepdims=True` gives each prediction's total, shape `(3, 1)`; multiplying by `2 / residual.size` gives the gradient derived in step 9 and evaluated in step 10. `p -= 0.5 * grad` is an in-place update. After 200 steps all three predictions round to 2 at six decimal places, the mean target. This demonstrates convergence toward the buggy loss's minimizer in prediction space. The loop has no input data or model parameters, so it does not test a trained model's dependence on its inputs.
- `mse` is the guard: an `assert` that the two shapes are equal, with a message that names them. The call raises `AssertionError` instead of returning a wrong number.

The update also has an exact explanation. For one prediction `pᵢ`, the gradient is `(2/9)(3pᵢ − 6) = (2/3)(pᵢ − 2)`. With learning rate `1/2`, subtracting that gradient gives `pᵢ(new) − 2 = (2/3)(pᵢ(old) − 2)`. Starting at `(1, 2, 3)`, after `t` steps exact arithmetic gives `(2 − (2/3)ᵗ, 2, 2 + (2/3)ᵗ)`. The outer two approach 2 without reaching it in finitely many exact steps; floating-point rounding and the printed precision can hide the remaining gap.

**Common mistake.** The mistake is the whole section; the usual way it enters code is worth naming. A model's last layer has one output unit, so predictions have shape `(N, 1)`. Labels are read from a file as a flat array, shape `(N,)`. The loss line subtracts them. Nothing fails. For this fixed batch, the buggy objective is minimized in prediction space by giving every example the mean target; its minimum is the variance of those targets. Whether training a parameterized model reaches that result depends on what the model can represent and how it is optimized. A plateau near the target variance or nearly constant predictions can therefore be symptoms, but neither is guaranteed. How to notice: inspect whether the residual has `N²` entries instead of `N`. The repair: assert equal shapes in the loss function, as `mse` does, and print the shape of the residual once when you first write a training loop.

**Why a researcher cares.** A loss that broadcasts to the wrong shape still returns a single number and can decrease during training, so the bug can survive review. The habit that removes this mismatch is an explicit shape check: the loss function checks that predictions and targets have the same shape before it subtracts them. The main tutorial's cross-entropy pairs targets with logits rows: [code/09_transformer_numpy_backprop.py](../../../code/09_transformer_numpy_backprop.py), lines 362–363, flattens logits to `(N, V)` and targets to `(N,)`. With one valid target per row, line 368 computes `nll = -shifted[np.arange(len(t)), safe_t] + np.log(np.exp(shifted).sum(-1))`. The paired indices select each row's correct-class **shifted score**. For a row of shifted scores `s`, the identity is `−log(exp(s_c) / Σₖ exp(sₖ)) = −s_c + log(Σₖ exp(sₖ))`. Thus the code computes negative log-probabilities without first selecting probabilities from `p`. `safe_t` substitutes class 0 for ignored targets; line 372 then averages only the counted rows. The paired selection avoids the all-pairs residual in this example; input shapes and target indices still need their own contracts. When you write a regression loss, a contrastive loss or a custom metric, check that each result uses the intended example's target.

## Mental model

Follow an input coordinate through the output index map. A forward broadcast reuses it; reverse mode adds all those uses. A forward sum groups coordinates; reverse mode sends the group's sensitivity to each member. Permutations undo coordinate changes. The model describes exact finite real arithmetic, while storage aliasing, floating-point errors, and library policies require additional checks.

## Speaking the language

Read B*G as “the adjoint of broadcast applied to the output sensitivity.” Explain it as “sum G over every output position that used this input.” Say “reduce axes zero and two,” “retain reduced axes at length one,” “gradient with respect to each logical entry,” and “mean over examples, with one division by N.” Repair “broadcasting backward just reshapes”: coordinate reuse generally requires addition.

## Translation practice

The following code implements the broadcast preimage sum explicitly, then calculates the small dense-layer example with exact rational arithmetic. `product` enumerates tuple indices; dictionaries hold logical entries without a storage-layout policy. Predict the empty-output gradient and every fraction before running it.

A **dictionary comprehension** has the form `{key_expression: value_expression for item in source}`: it traverses the source and inserts the computed key/value pairs. Here `{index: 0 for index in indices(source_shape)}` creates an exact zero for each source coordinate before accumulation. With several `for` clauses, loop order follows their written order from left to right: `for i in range(2) for j in range(3)` means an outer i loop and an inner j loop. Thus the upstream comprehension inserts `(0,0),(0,1),(0,2),(1,0),(1,1),(1,2)` in that order. The nested list comprehensions for matrices use an inner comprehension to construct one row and an outer comprehension to collect rows. Starred argument unpacking in indices has the meaning established in 061.

```python
from fractions import Fraction as F
from itertools import product

def indices(shape):
    return product(*(range(d) for d in shape))

def broadcast_shape(a, b):
    size = max(len(a), len(b))
    a = (1,) * (size - len(a)) + a
    b = (1,) * (size - len(b)) + b
    result = []
    for x, y in zip(a, b):
        if x == y:
            result.append(x)
        elif x == 1:
            result.append(y)
        elif y == 1:
            result.append(x)
        else:
            raise ValueError("incompatible axes")
    return tuple(result)

def broadcast_pullback(source_shape, target_shape, upstream):
    if broadcast_shape(source_shape, target_shape) != target_shape:
        raise ValueError("target is not a broadcast of source")
    leading = len(target_shape) - len(source_shape)
    result = {index: 0 for index in indices(source_shape)}
    for target_index in indices(target_shape):
        source_index = tuple(0 if d == 1 else target_index[leading + axis]
                             for axis, d in enumerate(source_shape))
        result[source_index] += upstream[target_index]
    return result

upstream = {(i, j): 1 + 3*i + j for i in range(2) for j in range(3)}
bias_gradient = broadcast_pullback((1, 3), (2, 3), upstream)
print("broadcast shape", broadcast_shape((2, 1, 3), (4, 3)))
print("broadcast gradient", list(bias_gradient.values()))
empty_gradient = broadcast_pullback((1, 3), (0, 3), {})
print("empty-output gradient", list(empty_gradient.values()))
X = [[1, 2], [3, 4]]
W = [[2, -1]]
bias = [1]
target = [[0], [1]]
prediction = [[sum(X[i][k] * W[j][k] for k in range(2)) + bias[j]
               for j in range(1)] for i in range(2)]
residual = [[prediction[i][j] - target[i][j] for j in range(1)]
            for i in range(2)]
loss = F(sum(value**2 for row in residual for value in row), 4)
G = [[F(value, 2) for value in row] for row in residual]
grad_w = [[sum(G[i][j] * X[i][k] for i in range(2))
           for k in range(2)] for j in range(1)]
grad_b = [sum(G[i][j] for i in range(2)) for j in range(1)]
grad_x = [[sum(G[i][j] * W[j][k] for j in range(1))
           for k in range(2)] for i in range(2)]
print("prediction", prediction, "loss", loss)
print("weight gradient", [[str(v) for v in row] for row in grad_w])
print("bias gradient", [str(v) for v in grad_b])
print("input gradient", [[str(v) for v in row] for row in grad_x])
```

Expected output:

```text
broadcast shape (2, 4, 3)
broadcast gradient [5, 7, 9]
empty-output gradient [0, 0, 0]
prediction [[1], [3]] loss 5/4
weight gradient [['7/2', '5']]
bias gradient ['3/2']
input gradient [['1', '-1/2'], ['2', '-1']]
```

The helper assumes shapes are tuples of nonnegative integers and that upstream contains exactly the target entries; a production interface would validate those contracts. Dictionary insertion follows row-major enumeration, giving the displayed order. The dense loops deliberately use the declared fixed dimensions. Explain which loop sums examples and why `G` already carries the objective's denominator. The example verifies these concrete values; the finite-sum proofs establish the general rules.

## Exercises

1. Broadcast (3,1,5) with (4,5). Also combine (0,3) with (1,3), and decide whether (0,3) with (2,3) is valid. Why does taking axiswise maxima fail?
2. Broadcast shape (3,1) to (2,3,4). Which source entry feeds output (1,2,3), and how many outputs use that source entry?
3. Let G have rows [1,2,3] and [4,5,6]. Derive the reverse gradients for a feature bias of shape (3,), a row bias of shape (2,1), and a scalar added to shape (2,3).
4. Explain the reverse gradient of a shape-(1,3) input broadcast to shape (0,3). Prove the answer from the adjoint identity.
5. Reduce shape (2,3,4) over axes {0,2}. Give output shapes with and without keepdims. If the mean's upstream sensitivity is [8,16,24], give each input coordinate's sensitivity.
6. Sum shape (2,0,3) over axis one, then separately over axis zero. Give shapes and values. Which corresponding mean is rejected by this lesson's denominator rule?
7. A transpose uses p=(2,0,1). Give its reverse permutation and explain why transpose backward neither sums nor averages logical coordinates.
8. Let A=[[1,2],[3,4]], B=[[2,0],[−1,1]], and G=[[1,2],[3,4]]. Compute both matrix-product reverse gradients. Check the loss derivative for an all-ones perturbation of A and zero perturbation of B in two ways.
9. Multiply shapes (2,0) and (0,3). What are the output values and input-gradient shapes? Separately, if A has shape (0,2) and B shape (2,3), what is B's gradient contribution?
10. For X=[[1],[2]], W=[[3],[−1]], b=[0,2], and G=[[2,1],[−1,4]], compute predictions and all three affine gradients.
11. With N=2 and H=3, compare the gradients of `(1/(2N))Σ residual²` and `(1/(2NH))Σ residual²`. If G already differentiates the first objective, what scaling error comes from dividing the accumulated gradients by N again?
12. Predictions of shape (3,1) contain 1,2,3; targets of shape (3,) contain the same numbers. Derive the mistakenly broadcast residual matrix and its mean squared value. Give two shape corrections that yield the intended zero error.

## Worked solutions

1. Pad to (3,1,5) and (1,4,5), giving (3,4,5). The zero/singleton case yields (0,3). Zero and two are incompatible. A maximum would incorrectly turn a compatible zero/one axis into length one rather than zero.
2. The source index is (2,0). The leading coordinate has two choices and the expanded last coordinate four choices, so its fiber has eight elements.
3. Feature sums are [5,7,9]; row sums are [[6],[15]]; the scalar gradient is 21. Each result adds exactly those entries of G whose forward operation used that source coordinate, as the preimage proof requires.
4. The gradient is [[0,0,0]]. For every source perturbation H, BH is empty and ⟨G,BH⟩=0. Its representation as an inner product with every H therefore has zero coefficient at each of the three source coordinates.
5. Shapes (3,) and (1,3,1). Each fiber has eight inputs, so the mean sends sensitivity Gⱼ/8 to input (i,j,k): values one, two, and three for j=0,1,2 respectively, independently of i,k.
6. Reducing axis one gives shape (2,3), all zeros from empty fibers. Reducing axis zero gives shape (0,3), with no entries. The first mean has M=0 and is rejected. The second has M=2 and yields an empty result without division by zero.
7. The inverse is (1,2,0). The forward map uses each logical input exactly once, so each reverse coordinate receives exactly one sensitivity; no multiple-use accumulation or objective scaling occurs.
8. `GBᵀ=[[2,1],[6,1]]` and `AᵀG=[[10,14],[14,20]]`. The gradient inner product with an all-ones A perturbation is 2+1+6+1=10. Directly HB has both rows [1,1], so ⟨G,HB⟩=1+2+3+4=10 as well.
9. The output has shape (2,3) and all entries zero because the contraction index is empty. Gradients have shapes (2,0) and (0,3), each empty. In the separate case, AᵀG is a shape-(2,3) zero array because the summed row index is empty.
10. Predictions are [[3,1],[6,0]]. `GᵀX=[[0],[9]]`, the bias gradient is [1,5], and `GW=[[5],[−7]]`. G is already the supplied objective sensitivity; no extra mean is specified.
11. The entry-averaged objective is one third of the example-averaged objective, so all its derivatives are one third as large. An additional division by N=2 would halve gradients that already correspond to the first objective, changing their scale without changing that declared objective.
12. The residual is [[0,−1,−2],[1,0,−1],[2,1,0]], whose squared entries sum to twelve and whose mean is 12/9=4/3. Match both shapes to (3,1), or both to (3,), to subtract each example's own target and obtain zero residuals.

## Checkpoint

For a shape operation, state its index map and derive its reverse action from an inner product. Include an empty output, a singleton axis, and a scalar input. Then derive a dense layer's gradients, label all free and summed axes, and locate the loss denominator exactly once. A future numerical-array implementation must reproduce these logical values and satisfy separately checked storage and dtype contracts.

[Previous lesson](061_array_storage_shapes_strides_and_indexing.md) · [Course map](../../COURSE_MAP.md)

## Thinking like a researcher

### Questions to ask every time

Use this list, in this order, whenever two arrays are combined, an axis is reduced, or a gradient is written by hand.

1. **What are the shapes, and what does each axis mean?** Write them beside the line of code: `(N, D)`, `(H, D)`, `(H,)`.
2. **Do they broadcast, and to what?** Right-align, pad with ones, compare column by column. Do not guess.
3. **Is that the pairing I meant?** For one result index, which entry of each operand is read? If a `(N, 1)` meets a `(N,)`, stop.
4. **Which axis does this reduction remove, and is the result used against its input?** If yes, `keepdims=True`.
5. **For a gradient: what is `L`, exactly, including its denominator?** Differentiate that once to get the upstream gradient `G`. The denominator appears there and nowhere else.
6. **Where was each quantity used?** Used once: its gradient is one product. Used at many positions (broadcast, shared across the batch): its gradient is the sum over those positions. Many entries summed into one: each receives that one's gradient.
7. **Does every gradient have the shape of its variable?** Assert it.
8. **Does a finite-difference check agree?** Float64, `h` near `1e-5`, small shapes with all axis lengths different, random values.

### Where this lives in real systems

Each pointer below was checked by opening the file.

- **The linear layer's three gradients.** [code/09_transformer_numpy_backprop.py](../../../code/09_transformer_numpy_backprop.py), lines 150 to 155: `self.grads["W"] += X.T @ dY`, `self.grads["b"] += dY.sum(axis=0)`, `return dy @ self.params["W"].T`. Layout `(D_in, D_out)`, the transpose of this lesson's. [Chapter 15, section 15.4](../../../tutorial/15_backprop_by_hand.md).
- **Softmax with cross-entropy.** Same file, lines 375 to 377: `p - onehot(target)`, then one division by the number of counted tokens. [Chapter 15, section 15.9](../../../tutorial/15_backprop_by_hand.md); proof for one position in [Chapter 8, section 8.4](../../../tutorial/08_math_deep_dive.md); the three matrix formulas and "a gradient always has the same shape as the thing it's the gradient of" in [Chapter 3, section 3.8](../../../tutorial/03_neural_networks_from_zero.md).
- **Reverse of a broadcast.** Same file, line 124: `self.grads["W"][: self.T] += dout.sum(axis=0)` (a positional table shared across the batch); line 194 (LayerNorm's `beta`).
- **Reductions with `keepdims`.** Same file, lines 185, 186, 209, 211, and their reverses at lines 198, 199 and 217. [Chapter 15, sections 15.5 and 15.6](../../../tutorial/15_backprop_by_hand.md).
- **Matrix-product gradients.** Same file, lines 249, 250 and 255 (attention). [Chapter 15, section 15.7](../../../tutorial/15_backprop_by_hand.md).
- **Permutation adjoints.** Same file, lines 264 to 271 and line 378. [Chapter 15, section 15.8](../../../tutorial/15_backprop_by_hand.md).
- **The finite-difference check.** Same file, lines 457 to 469 (`numerical_gradient`) and 473 (`rel_error`). [Chapter 15, section 15.10](../../../tutorial/15_backprop_by_hand.md).

### A small investigation

**Question.** How does the error of a central-difference gradient check depend on the step `h`, and what is the best `h`?

**Prediction, written before running.** Theory (the Taylor expansion of lesson 042): the central difference has truncation error proportional to `h²`. Rounding: the two loss values are each accurate to about `1e-16` times their size, and their difference is divided by `2h`, giving an error of roughly `1e-16 / h`. So on log-log axes the error should fall with slope 2 as `h` shrinks, reach a minimum where the two effects are equal (`h³` about `1e-16`, so `h` near `1e-5`), and then rise with slope −1. At the best `h` the error should be around `1e-11`.

**Method.** The loss is softmax cross-entropy at `z = (2, 1, 0)` with correct class 0, where the exact gradient `p − y` is known. For `h = 1e-1, 1e-2, …, 1e-13`, compute the central-difference gradient and record the largest absolute error over the three entries. Fit a straight line to log(error) against log(h) over the four largest steps.

**Criterion, decided before running.** The prediction stands if (a) the fitted slope over `h = 1e-1` to `1e-4` is between 1.9 and 2.1; (b) the smallest error occurs for `h` between `1e-6` and `1e-4`; (c) the error at `h = 1e-13` is at least 10,000 times the smallest error. Any one failing rejects it.

<!-- run:062-26 -->
```python
import math

z, c = [2.0, 1.0, 0.0], 0

def loss(v):
    return -v[c] + math.log(sum(math.exp(u) for u in v))

S = sum(math.exp(u) for u in z)
exact = [math.exp(u) / S - (1.0 if k == c else 0.0) for k, u in enumerate(z)]

steps, errors = [], []
for e in range(1, 14):
    h = 10.0 ** (-e)
    worst = 0.0
    for k in range(3):
        up, down = list(z), list(z)
        up[k] += h
        down[k] -= h
        worst = max(worst, abs((loss(up) - loss(down)) / (2 * h) - exact[k]))
    steps.append(h)
    errors.append(worst)
    print(f"h = 1e-{e:02d}  error = {worst:.1e}")

xs = [math.log10(h) for h in steps[:4]]
ys = [math.log10(err) for err in errors[:4]]
mx, my = sum(xs) / 4, sum(ys) / 4
slope = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sum((x - mx) ** 2 for x in xs)
best = min(range(len(steps)), key=lambda i: errors[i])
print("slope over h = 1e-1 .. 1e-4:", round(slope, 3))
print("smallest error at h =", f"{steps[best]:.0e}")
print("error at 1e-13 is at least 10,000 times the smallest error:", errors[-1] / errors[best] >= 1e4)
```

<!-- out:062-26 -->
```text
h = 1e-01  error = 1.6e-04
h = 1e-02  error = 1.6e-06
h = 1e-03  error = 1.6e-08
h = 1e-04  error = 1.6e-10
h = 1e-05  error = 1.5e-11
h = 1e-06  error = 1.7e-10
h = 1e-07  error = 1.3e-09
h = 1e-08  error = 1.1e-08
h = 1e-09  error = 7.6e-08
h = 1e-10  error = 2.0e-06
h = 1e-11  error = 1.3e-05
h = 1e-12  error = 1.9e-04
h = 1e-13  error = 1.0e-03
slope over h = 1e-1 .. 1e-4: 1.999
smallest error at h = 1e-05
error at 1e-13 is at least 10,000 times the smallest error: True
```

**How the slope calculation works.** `steps` and `errors` collect the measured pairs. `steps[:4]` and `errors[:4]` select the four largest steps, before rounding dominates. `xs` and `ys` take base-10 logarithms. If `error = C hᵃ`, then `log10(error) = log10(C) + a log10(h)`, so the slope on these axes is the exponent `a`. `mx` and `my` are the means of the four log coordinates.

To derive the fitted slope, minimise `Q(a, b) = Σᵢ (yᵢ − a xᵢ − b)²`. Setting its derivative with respect to `b` to zero gives `b = my − a mx`. Substitute this into the residual: `(yᵢ − my) − a(xᵢ − mx)`. Setting the derivative with respect to `a` to zero gives `Σᵢ (xᵢ − mx)(yᵢ − my) = a Σᵢ (xᵢ − mx)²`. Divide by the positive sum of squared centred x values (the steps are distinct). This is the numerator and denominator in the code's `slope` line. `best` selects the index of the smallest measured error, and the last print tests criterion (c).

**Result.** All three criteria hold: the slope over the large steps is 2 to three figures, the smallest error is at `h = 1e-5` and is of order `1e-11`, and at `h = 1e-13` the error is more than 10,000 times larger. The figure in "Step by step: an inner product of arrays, a gradient that is an array, and an adjoint" plots the same experiment. **What would have changed my mind:** a slope near 1 (that would mean the difference was one-sided, not central), a minimum at a much smaller `h` (that would mean rounding was smaller than assumed), or an error that kept falling as `h` shrank. **What this does not show:** one smooth function at one point with values of ordinary size. For 32-bit floats the rounding level is about `1e-7` instead of `1e-16`, the best `h` is much larger and the best achievable error much worse; [Chapter 15, section 15.10](../../../tutorial/15_backprop_by_hand.md) says a float32 check is "useless" for this reason. At a kink, such as `|x|` or `ReLU(x) = max(0, x)` at 0, there is no ordinary derivative to estimate. A central difference can return a stable number without establishing differentiability. Away from the kink, choose a step whose interval does not cross it.

### Say it in one minute

"Broadcasting lines two shapes up from the right; each pair of lengths must be equal or one of them must be one, and a length of one means that entry is reused along that axis. A reduction over an axis adds along that axis and removes it; keepdims leaves it with length one so the result broadcasts back against the input. For gradients I use one principle: the gradient of a variable is the sum, over every place the variable was used, of the upstream gradient there times the local factor. So an entry that was broadcast gets the sum of the gradients at all the positions that read it, and an entry that was summed into an output gets that output's gradient. For a matrix product C equals A B, the gradients are G B-transpose and A-transpose G. For a linear layer on a batch, the weight gradient is the sum over examples of the outer product of the output gradient with the input, G-transpose X; the input gradient is G W; and the bias gradient is the sum of G over the batch axis, because the bias was broadcast over the batch. For softmax with cross-entropy the gradient with respect to the scores is p minus y, divided once by the batch size if the loss is a mean. Every gradient has the shape of its variable, the loss's denominator appears exactly once, and I check all of it by central finite differences with h about ten to the minus five in float64."

## More practice, fully worked

### Problem 1 (routine, by hand)

Apply the broadcasting algorithm to: (a) `(4, 1, 5)` with `(3, 1)`; (b) `(6,)` with `(2, 1, 1)`; (c) `(3, 2)` with `(3,)`.

**Solution.**

1. (a) Right-align and pad: `(4, 1, 5)` and `(1, 3, 1)`.
2. Rightmost: 5 with 1 → 5. Middle: 1 with 3 → 3. Left: 4 with 1 → 4. Result `(4, 3, 5)`.
3. (b) Right-align and pad: `(1, 1, 6)` and `(2, 1, 1)`.
4. Rightmost: 6 with 1 → 6. Middle: 1 with 1 → 1 (equal). Left: 1 with 2 → 2. Result `(2, 1, 6)`.
5. (c) Right-align and pad: `(3, 2)` and `(1, 3)`.
6. Rightmost: 2 with 3: not equal, neither is 1. Incompatible. (The 3s that "match" are in different columns: one is the first length of A, the other the last length of B.)
7. Check with `np.broadcast_shapes`: Problem 5's snippet prints all three.

### Problem 2 (by hand: a linear layer's gradients)

`X = [[1, 0], [2, 1]]` (two examples, two features), `W = [[1, 2], [0, −1]]` (two output units), `b = [0, 1]`, and upstream gradient `G = [[1, −1], [2, 0]]`. Compute `Y = X Wᵀ + b` and the three gradients.

**Solution.**

1. `Y[0, 0] = X[0]·W[0] + b[0] = 1·1 + 0·2 + 0 = 1`. `Y[0, 1] = X[0]·W[1] + b[1] = 1·0 + 0·(−1) + 1 = 1`.
2. `Y[1, 0] = 2·1 + 1·2 + 0 = 4`. `Y[1, 1] = 2·0 + 1·(−1) + 1 = 0`. So `Y = [[1, 1], [4, 0]]`.
3. Weight gradient as a sum of outer products. Example 0: `g = [1, −1]`, `x = [1, 0]`: `[[1·1, 1·0], [−1·1, −1·0]] = [[1, 0], [−1, 0]]`.
4. Example 1: `g = [2, 0]`, `x = [2, 1]`: `[[4, 2], [0, 0]]`.
5. Sum: `dW = [[1 + 4, 0 + 2], [−1 + 0, 0 + 0]] = [[5, 2], [−1, 0]]`. Shape `(2, 2)`, the shape of `W`.
6. Bias gradient: sum `G` over the batch axis (down the columns): `[1 + 2, −1 + 0] = [3, −1]`.
7. Input gradient `G W`: row 0 is `1·[1, 2] + (−1)·[0, −1] = [1, 3]`. Row 1 is `2·[1, 2] + 0·[0, −1] = [2, 4]`. So `dX = [[1, 3], [2, 4]]`.
8. Check by the matrix formula for `dW`: `Gᵀ = [[1, 2], [−1, 0]]`, and `Gᵀ X = [[1·1 + 2·2, 1·0 + 2·1], [−1·1 + 0·2, −1·0 + 0·1]] = [[5, 2], [−1, 0]]`. Same as step 5.

<!-- run:062-27 -->
```python
import numpy as np

X = np.array([[1, 0], [2, 1]])
W = np.array([[1, 2], [0, -1]])
b = np.array([0, 1])
G = np.array([[1, -1], [2, 0]])
print("Y  =", (X @ W.T + b).tolist())
print("dW =", (G.T @ X).tolist(), "| db =", G.sum(axis=0).tolist(), "| dX =", (G @ W).tolist())
```

<!-- out:062-27 -->
```text
Y  = [[1, 1], [4, 0]]
dW = [[5, 2], [-1, 0]] | db = [3, -1] | dX = [[1, 3], [2, 4]]
```

### Problem 3 (find and repair the error)

A backward pass for softmax cross-entropy is written as below. The loss is the mean over `N = 4` examples with `K = 3` classes. Find the error, show that a finite-difference check exposes it, and repair it.

```text
G = P.copy()
G[targets] -= 1.0
G /= N
```

**Solution.** The second line is meant to subtract 1 at the target class of each row: at positions `(0, targets[0])`, `(1, targets[1])`, and so on. `G[targets]` with a single integer array indexes axis 0 only (lesson 061): it selects whole *rows* numbered by the target values, and subtracts 1 from every entry of those rows. With `targets = [2, 0, 2, 1]` it subtracts 1 from all of rows 2, 0 and 1 (row 2 once, despite appearing twice, because of the repeated-index rule) and leaves row 3 alone. The shapes are fine, because class numbers happen to be valid row numbers when `K ≤ N`. The repair is paired integer indexing: `G[np.arange(N), targets] -= 1.0`.

<!-- run:062-28 -->
```python
import numpy as np

rng = np.random.default_rng(4)
N, K = 4, 3
Z = rng.normal(size=(N, K))
targets = np.array([2, 0, 2, 1])

def softmax(Z):
    E = np.exp(Z - Z.max(axis=1, keepdims=True))
    return E / E.sum(axis=1, keepdims=True)

def loss(Z):
    return -np.mean(np.log(softmax(Z)[np.arange(N), targets]))

h = 1e-5
numeric = np.zeros_like(Z)
for index in np.ndindex(Z.shape):
    up, down = Z.copy(), Z.copy()
    up[index] += h
    down[index] -= h
    numeric[index] = (loss(up) - loss(down)) / (2 * h)

P = softmax(Z)
wrong = P.copy()
wrong[targets] -= 1.0
wrong /= N
right = P.copy()
right[np.arange(N), targets] -= 1.0
right /= N
print("wrong: largest difference from finite differences:", f"{np.max(np.abs(wrong - numeric)):.2e}")
print("right: largest difference from finite differences:", f"{np.max(np.abs(right - numeric)):.2e}")
print("row sums of wrong:", wrong.sum(axis=1).round(6).tolist(), "| of right:", np.abs(right.sum(axis=1)).round(6).tolist())
```

<!-- out:062-28 -->
```text
wrong: largest difference from finite differences: 2.50e-01
right: largest difference from finite differences: 1.17e-11
row sums of wrong: [-0.5, -0.5, -0.5, 0.25] | of right: [0.0, 0.0, 0.0, 0.0]
```

The wrong version differs from the finite-difference gradient by about `1/N = 0.25` in some entries; the right version agrees to rounding. A second symptom needs no finite differences: each row of `(P − Y)/N` must sum to 0. Before division by `N`, the wrong rows sum to `1 − 3 = −2` for rows 0–2 and to 1 for the untouched row 3. After division by `N = 4`, their sums are `−2/4 = −0.5` and `1/4 = 0.25`, which are the values printed for `wrong`.

### Problem 4 (explain aloud)

Explain to a colleague, in under a minute and without writing anything, why the bias gradient of a linear layer is the sum of the output gradient over the batch axis, and why it is a sum and not a mean.

**Model answer.** "The bias has one number per output unit, shape H. The layer's output has shape N by H. When the bias is added, broadcasting reads the same stored bias entry once for every example: bias j goes into output i, j for all N values of i. Now ask what happens if I raise bias j by a small h. Every one of those N outputs rises by h. Output i, j changes the loss at the rate G i j, so the loss changes by h times the sum over i of G i j. The rate is that sum: the column sum of G. It is a sum because the effects of the N uses add up; nothing in that argument divides by N. If the loss is a mean over examples, the one over N is already inside G, because G is the gradient of that mean loss. Dividing again would count it twice, and a finite-difference check would show a gradient too small by a factor of N."

### Problem 5 (coding)

Write `unbroadcast(G, source_shape)` with NumPy reductions and test it against the lesson's loop-based `broadcast_pullback` on every compatible pair from a list of shapes, including an empty target.

**Solution.** The loop version visits every target index, computes its source index, and adds. The NumPy version sums over the padded leading axes and then, with `keepdims=True`, over the source axes of length 1. Distinct integers expose many grouping errors, but different groups can have equal sums: `[[1, 2, 3], [4, 5, 6]]` and the wrongly regrouped `[[2, 1, 4], [3, 6, 5]]` both have column sums `[5, 7, 9]`. So the test also uses each **coordinate basis array**: one entry is 1 and all others are 0. Its result reveals where that one contribution goes. Every array is a weighted sum of these arrays; for fixed shapes, agreement on all of them determines a linear map. This argument depends on linearity and does not cover an arbitrary nonlinear implementation or shapes outside the tested list.

<!-- run:062-29 -->
```python
from itertools import product

import numpy as np

def pullback_loops(source_shape, target_shape, G):
    leading = len(target_shape) - len(source_shape)
    result = np.zeros(source_shape, dtype=G.dtype)
    for j in product(*(range(d) for d in target_shape)):
        i = tuple(0 if d == 1 else j[leading + axis] for axis, d in enumerate(source_shape))
        result[i] += G[j]
    return result

def unbroadcast(G, source_shape):
    leading = G.ndim - len(source_shape)
    G = G.sum(axis=tuple(range(leading)))
    stretched = tuple(axis for axis, d in enumerate(source_shape) if d == 1)
    return G.sum(axis=stretched, keepdims=True)

for a, b in [((4, 1, 5), (3, 1)), ((6,), (2, 1, 1)), ((3, 2), (3,))]:
    try:
        print(a, b, "->", np.broadcast_shapes(a, b))
    except ValueError:
        print(a, b, "-> incompatible")

sources = [(), (3,), (1, 3), (2, 1), (2, 3), (1, 1), (4, 1, 3), (1,)]
targets = [(2, 3), (4, 2, 3), (0, 3), (5, 2, 3), (1, 3)]
tested = 0
basis_tested = 0
for s in sources:
    for t in targets:
        try:
            if np.broadcast_shapes(s, t) != t:
                continue
        except ValueError:
            continue
        G = np.arange(1, int(np.prod(t)) + 1).reshape(t)
        expected, got = pullback_loops(s, t, G), unbroadcast(G, s)
        assert got.shape == s and (got == expected).all(), (s, t)
        for index in np.ndindex(t):
            basis = np.zeros(t, dtype=int)
            basis[index] = 1
            expected = pullback_loops(s, t, basis)
            got = unbroadcast(basis, s)
            assert got.shape == s and np.array_equal(got, expected), (s, t, index)
            basis_tested += 1
        tested += 1
print("pairs tested:", tested, "| all agree with the loop version")
print("coordinate basis arrays tested:", basis_tested, "| all agree")
print("source (1, 3), target (0, 3):", unbroadcast(np.zeros((0, 3), dtype=int), (1, 3)).tolist())
```

<!-- out:062-29 -->
```text
(4, 1, 5) (3, 1) -> (4, 3, 5)
(6,) (2, 1, 1) -> (2, 1, 6)
(3, 2) (3,) -> incompatible
pairs tested: 32 | all agree with the loop version
coordinate basis arrays tested: 459 | all agree
source (1, 3), target (0, 3): [[0, 0, 0]]
```

The first three lines are Problem 1's answers from NumPy. The double loop keeps the pairs where the target is a broadcast of the source (`np.broadcast_shapes(s, t) == t`) and compares the two implementations entry by entry and by shape. The inner loop makes one basis array per target index with `basis[index] = 1`. An empty target has no basis arrays, but the preceding distinct-integer test then checks its only possible input: the empty array. The last line prints its result for source `(1, 3)`: three zeros in shape `(1, 3)`, the answer of Exercise 4.

### Problem 6 (connects to machine learning)

Train a softmax classifier with one linear layer on a tiny dataset by gradient descent, using only the formulas of this lesson for the backward pass: `G = (P − Y)/N`, `dW = Gᵀ X`, `db = G.sum(axis=0)`. Show the loss at steps 0, 1, 10, 100 and 1000, and the accuracy at the end.

**Solution.** Six points in the plane, three classes, two points per class, placed so that straight lines can separate them. Weights start at zero, so every class starts with probability `1/3` and the initial loss must be `−log(1/3) = log 3 ≈ 1.098612`. That number is a check on the forward pass before any training. **Gradient descent** repeats one move: subtract the learning rate times the gradient from each parameter ([lesson 048](../05_calculus/048_convexity_smoothness_and_gradient_descent.md)).

<!-- run:062-30 -->
```python
import math

import numpy as np

X = np.array([[2.0, 0.0], [3.0, 1.0], [0.0, 2.0], [1.0, 3.0], [-2.0, -1.0], [-3.0, -2.0]])
targets = np.array([0, 0, 1, 1, 2, 2])
N, D, K = X.shape[0], X.shape[1], 3
W, b = np.zeros((K, D)), np.zeros(K)
Y = np.zeros((N, K))
Y[np.arange(N), targets] = 1.0

def forward(W, b):
    Z = X @ W.T + b
    E = np.exp(Z - Z.max(axis=1, keepdims=True))
    return E / E.sum(axis=1, keepdims=True)

def loss_of(P):
    return float(-np.mean(np.log(P[np.arange(N), targets])))

print("log 3 =", round(math.log(3), 6))
lr = 0.5
for step in range(1001):
    P = forward(W, b)
    if step in (0, 1, 10, 100, 1000):
        accuracy = float(np.mean(P.argmax(axis=1) == targets))
        print(f"step {step:4d}  loss {loss_of(P):.6f}  accuracy {accuracy:.2f}")
    G = (P - Y) / N
    dW, db = G.T @ X, G.sum(axis=0)
    assert dW.shape == W.shape and db.shape == b.shape
    W -= lr * dW
    b -= lr * db
print("rank of the last dW:", int(np.linalg.matrix_rank(dW)), "(at most min(K - 1, D) =", min(K - 1, D), ")")
```

<!-- out:062-30 -->
```text
log 3 = 1.098612
step    0  loss 1.098612  accuracy 0.33
step    1  loss 0.400599  accuracy 1.00
step   10  loss 0.071058  accuracy 1.00
step  100  loss 0.007822  accuracy 1.00
step 1000  loss 0.000813  accuracy 1.00
rank of the last dW: 2 (at most min(K - 1, D) = 2 )
```

The loss at step 0 equals `log 3`, as predicted. It then falls at every printed step, and the accuracy reaches 1.00: the hand-written gradients point downhill. `P.argmax(axis=1)` is a reduction over the class axis that returns, for each row, the position of the largest probability: the predicted class. `W -= lr * dW` updates the weights in place, which is intended here.

The last line connects to matrix rank. In exact arithmetic each length-`K` row `r` of `G` sums to zero, so `r[K−1] = −Σ_{j=0}^{K−2} r[j]`: the first `K − 1` entries determine the last. More explicitly, `r = Σ_{j=0}^{K−2} r[j](e_j − e_{K−1})`, where `e_j` has a 1 in position `j` and zeros elsewhere. These `K − 1` vectors are independent, since their first `K − 1` coordinates force every coefficient in a zero combination to vanish. Thus all rows of `G` lie in a space of dimension `K − 1`. They are the columns of `Gᵀ`. Column `d` of `Gᵀ X` is `Σᵢ X[i, d] Gᵀ[:, i]`, a linear combination of those columns, so it stays in that space. There are also only `D` columns. Therefore `rank(dW) ≤ min(K − 1, D)`, which is 2 here. For `K = 1`, the zero-sum space is `{0}` and the bound is 0. NumPy's printed rank is a floating-point estimate; the argument establishes the exact bound.

### Problem 7 (hard: the gradient through "subtract the row mean")

Let `Y = X − mean(X over axis 1, keepdims)`, for `X` of shape `(N, D)`: every row has its own mean subtracted. Given the upstream gradient `R = ∂L/∂Y`, derive `∂L/∂X` using the reverse rules for a mean and for a broadcast. Evaluate it for `R = [[1, 2, 3], [4, 5, 6]]`.

**Solution.**

1. Name the steps of the forward computation. (i) `m = mean(X, axis=1, keepdims=True)`, shape `(N, 1)`: a mean reduction with `M = D` entries per output. (ii) `m` is broadcast to shape `(N, D)`. (iii) `Y = X − (broadcast m)`.
2. `X` is used in two places: directly in step (iii), and through `m`. Its gradient is the sum of the two contributions (multivariable chain rule: add over every use).
3. Direct use: `Y = X − …` passes `R` straight through: contribution `R`.
4. Through `m`. The gradient with respect to the broadcast `m` is `−R` (it enters with a minus sign). Reverse of the broadcast (step ii): sum over the stretched axis, axis 1, keeping it: `∂L/∂m = −R.sum(axis=1, keepdims=True)`, shape `(N, 1)`.
5. Reverse of the mean (step i): each of the `D` inputs of a row receives that row's gradient divided by `D`: contribution `−R.sum(axis=1, keepdims=True) / D`, broadcast to `(N, D)`. That is `−mean(R over axis 1, keepdims)`.
6. Add steps 3 and 5: `∂L/∂X = R − mean(R, axis=1, keepdims=True)`. The gradient of "subtract the row mean" is "subtract the row mean" applied to the upstream gradient.
7. Numbers. Row means of `R`: `(1 + 2 + 3)/3 = 2` and `(4 + 5 + 6)/3 = 5`.
8. `∂L/∂X = [[1 − 2, 2 − 2, 3 − 2], [4 − 5, 5 − 5, 6 − 5]] = [[−1, 0, 1], [−1, 0, 1]]`.
9. Check by a property: adding the same constant to every entry of a row of `X` does not change `Y` (the mean absorbs it), so `L` does not change, so the gradient's entries in each row must sum to 0. They do: `−1 + 0 + 1 = 0`.

<!-- run:062-31 -->
```python
import numpy as np

X = np.array([[0.5, -1.0, 2.0], [1.5, 0.0, -0.5]])
R = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
loss = lambda X: np.sum(R * (X - X.mean(axis=1, keepdims=True)))

formula = R - R.mean(axis=1, keepdims=True)
h = 1e-5
numeric = np.zeros_like(X)
for index in np.ndindex(X.shape):
    up, down = X.copy(), X.copy()
    up[index] += h
    down[index] -= h
    numeric[index] = (loss(up) - loss(down)) / (2 * h)
print("formula:\n", formula, sep="")
print("finite differences:\n", numeric.round(6), sep="")
print("row sums of the gradient:", formula.sum(axis=1).tolist())
```

<!-- out:062-31 -->
```text
formula:
[[-1.  0.  1.]
 [-1.  0.  1.]]
finite differences:
[[-1.  0.  1.]
 [-1. -0.  1.]]
row sums of the gradient: [0.0, 0.0]
```

The formula and the finite differences agree. This is the first term of LayerNorm's backward pass: [code/09_transformer_numpy_backprop.py](../../../code/09_transformer_numpy_backprop.py), line 198, begins `rstd * (g - g.mean(axis=-1, keepdims=True) ...`. [Chapter 15, section 15.5](../../../tutorial/15_backprop_by_hand.md) derives the rest.

## Notebook

The companion notebook is [pq062_broadcasting_reductions_and_matrix_derivatives.ipynb](../../../notebooks/prereq_steps/pq062_broadcasting_reductions_and_matrix_derivatives.ipynb). It follows this lesson in order: the inner product and the finite-difference check, the broadcasting algorithm on shape pairs you choose, the source-index map and the count of uses, the reverse of a broadcast, reductions with `axis` and `keepdims` and their reverses, the matrix-product gradients, the linear layer's three gradients, softmax with cross-entropy, and the `(N, 1)` against `(N,)` bug. Each code cell is preceded by what it does, a "Say it aloud" line and a "Predict first" prompt, and is followed by "What to notice". Values you can change are marked `# <- edit me`: the two shapes to broadcast, the column and row of the broadcast picture, the table and axis of a reduction, the vectors of an outer product, the scores and target of a softmax, and the step sizes of a gradient check. It redraws this lesson's five figures from your numbers and ends with five "Try it" exercises with worked answer cells.

## Sources

Every URL below was opened on 2026-12-08, and the cited statement was read on the page. The NumPy pages are the "stable" manual, whose header on that date read "NumPy v2.5 Manual"; the NumPy installed here is 2.5.4.

**Primary sources**

1. NumPy Developers, "Broadcasting", NumPy v2.5 Manual, <https://numpy.org/doc/stable/user/basics.broadcasting.html>, accessed 2026-12-08. States the rule: "When operating on two arrays, NumPy compares their shapes element-wise. It starts with the trailing (i.e. rightmost) dimension and works its way left. Two dimensions are compatible when 1. they are equal, or 2. one of them is 1"; the `ValueError: operands could not be broadcast together` case; and "Note that missing dimensions are assumed to have size one." Used in "Step by step: the broadcasting rule as an algorithm, applied to ten shape pairs". The page's sentence that the result size is "the largest size of the corresponding dimension" does not describe the zero-length case; the lesson shows the actual behaviour in snippet 062-06.
2. NumPy Developers, "`numpy.broadcast_shapes`", NumPy v2.5 Manual, <https://numpy.org/doc/stable/reference/generated/numpy.broadcast_shapes.html>, accessed 2026-12-08. "Broadcast the input shapes into a single shape."; raises `ValueError` "If the shapes are not compatible and cannot be broadcast according to NumPy's broadcasting rules." Used in snippets 062-06 and 062-29.
3. NumPy Developers, "`numpy.sum`", NumPy v2.5 Manual, <https://numpy.org/doc/stable/reference/generated/numpy.sum.html>, accessed 2026-12-08. States the meaning of `axis` (including `None`, negative values and tuples) and of `keepdims`: "the axes which are reduced are left in the result as dimensions with size one. With this option, the result will broadcast correctly against the input array." Used in "Step by step: `axis`, `keepdims`, and the reverse of a sum and of a mean".
4. NumPy Developers, "`numpy.mean`", NumPy v2.5 Manual, <https://numpy.org/doc/stable/reference/generated/numpy.mean.html>, accessed 2026-12-08. "Compute the arithmetic mean along the specified axis."; same `axis` and `keepdims` wording. The page does not document the result for an empty input; the `nan` with `RuntimeWarning: Mean of empty slice` in snippet 062-14 is observed behaviour of NumPy 2.5.4.
5. NumPy Developers, "`numpy.matmul`", NumPy v2.5 Manual, <https://numpy.org/doc/stable/reference/generated/numpy.matmul.html>, accessed 2026-12-08. "If both arguments are 2-D they are multiplied like conventional matrices."; "The `@` operator can be used as a shorthand for `np.matmul` on ndarrays." Used wherever `@` appears.
6. NumPy Developers, "`numpy.outer`", NumPy v2.5 Manual, <https://numpy.org/doc/stable/reference/generated/numpy.outer.html>, accessed 2026-12-08. "Compute the outer product of two vectors."; `out[i, j] = a[i] * b[j]`. Used in "Step by step: the gradients of a linear layer", Idea 1.
7. CS231n "Deep Learning for Computer Vision" course notes (Stanford), page <https://cs231n.github.io/neural-networks-case-study/>, section "Training a Softmax Linear Classifier", subsection "Computing the analytic gradient with backpropagation", accessed 2026-12-08. Gives the per-example loss `L_i = −log(e^{f_{y_i}} / Σ_j e^{f_j})`, the gradient `∂L_i/∂f_k = p_k − 1(y_i = k)`, and the code `dscores[range(num_examples),y] -= 1`, `dscores /= num_examples`, `dW = np.dot(X.T, dscores)`, `db = np.sum(dscores, axis=0, keepdims=True)`. Used for Idea 4 and for the batch formulas (in the `(D, K)` weight layout).
8. CS231n course notes, page <https://cs231n.github.io/optimization-2/>, section "Gradients for vectorized operations", accessed 2026-12-08: `dW = dD.dot(X.T)`, `dX = W.T.dot(dD)` for `D = W.dot(X)`, and "the gradient on the weights `dW` must be of the same size as `W` after it is computed". Used in "Step by step: the gradient of a matrix product, one entry at a time".
9. CS231n course notes, page <https://cs231n.github.io/neural-networks-3/>, section "Gradient Checks", accessed 2026-12-08: recommends the centered formula `(f(x + h) − f(x − h)) / 2h`, states that it "only has error terms on order of O(h^2)", suggests `h` of "approximately 1e-5 or so", and warns that "when h is much smaller, you may start running into numerical precision problems". Used for Idea 3 of the first part and for the investigation.
10. NumPy Developers, [`numpy.reshape`](https://numpy.org/doc/stable/reference/generated/numpy.reshape.html), NumPy v2.5 Manual, accessed 2026-12-08: "This will be a new view object if possible; otherwise, it will be a copy." Supports the storage distinction in the permutation/reshape section; snippet 062-16 demonstrates both outcomes after a transpose.
11. NumPy Developers, [`numpy.transpose`](https://numpy.org/doc/stable/reference/generated/numpy.transpose.html), NumPy v2.5 Manual, accessed 2026-12-08: "For a 1-D array, this returns an unchanged view of the original array". Supports the bridge from mathematical column vectors to one-axis arrays before the outer-product derivation.
12. NumPy Developers, [`Generator.normal`](https://numpy.org/doc/stable/reference/random/generated/numpy.random.Generator.normal.html), NumPy v2.5 Manual, accessed 2026-12-08: signature `normal(loc=0.0, scale=1.0, size=None)`; `loc` is the "Mean" and `scale` the "Standard deviation". Supports the explanation of the random inputs in snippet 062-16.

**Secondary sources to expand with**

- This repository, [Chapter 15, "Backprop by hand"](../../../tutorial/15_backprop_by_hand.md), with [code/09_transformer_numpy_backprop.py](../../../code/09_transformer_numpy_backprop.py): every rule of this lesson used inside a complete Transformer written in NumPy, each one gradient-checked.
- This repository, [Chapter 3, section 3.8](../../../tutorial/03_neural_networks_from_zero.md): a whole backward pass through a small network with every number written out, and the matrix formulas with the shape rule.
- This repository, [Chapter 8, sections 8.3 and 8.4](../../../tutorial/08_math_deep_dive.md): the softmax Jacobian and a second derivation of `p − y` through it.
- Lesson 073 of this course (stable log-sum-exp, softmax and log loss): why the row maximum is subtracted before exponentiating, and what goes wrong numerically without it.

**Unverified**

- The estimate "rounding error of about `1e-16 / h`" in the investigation is an order-of-magnitude argument; the measured errors in snippet 062-26 are the evidence, and lesson 063 treats rounding properly.

[Previous lesson](061_array_storage_shapes_strides_and_indexing.md) · [Course map](../../COURSE_MAP.md)
