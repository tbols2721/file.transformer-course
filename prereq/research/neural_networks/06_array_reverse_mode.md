# 06 Array reverse mode: shapes, adjoints, and a recorded computation

<!-- steps-layer: 2026-12-08 -->

This chapter has a step-by-step layer added on 2026-12-08. The original text is unchanged. After each section there is a "Step by step" part that slows the section down: how to say each idea aloud, which questions to ask about it, the arithmetic by hand with one entry per step, the same thing in Python explained line by line, and a picture. Every reverse rule is first worked out entry by entry on arrays small enough to check with a pencil, and only then written as one line of NumPy. Every Python block marked with a `run:` comment is complete on its own: paste it into a file, run it, and you get the output printed under it. The snippets were run with Python 3.13.5 and NumPy 2.5.4 (the original examples of this chapter report CPython 3.14.8 and NumPy 2.5.3; the printed numbers are the same). The snippets re-type the ideas of the laboratory file `prereq/research/neural_networks/array_autodiff/engine.py` in small pieces and say which lines they mirror; they do not import it. Three operations taught here are not in that engine: reshape, row lookup with repeated indices, and stacked (batched) matrix products. They are marked as additions where they appear. If Python syntax in a snippet is unfamiliar, read [Python for the step-by-step layer](../../references/000_python_for_the_step_by_step_layer.md) first.

## Prerequisites

Complete [the scalar AD chapter](05_building_a_scalar_autodiff_engine.md), [061 on logical arrays and storage](../../lessons/07_scientific_python/061_array_storage_shapes_strides_and_indexing.md), [062 on exact array derivatives](../../lessons/07_scientific_python/062_broadcasting_reductions_and_matrix_derivatives.md), [063 on floating-point error](../../lessons/07_scientific_python/063_floating_point_rounding_and_error.md), and [064 on actual NumPy contracts](../../lessons/07_scientific_python/064_numpy_dtypes_ownership_and_numerical_contracts.md). Use [060](../../lessons/07_scientific_python/060_classes_methods_and_object_contracts.md) for instances and methods. You should already be able to derive a scalar chain rule, explain a node handle, distinguish an elementwise product from a matrix product, and name every axis in an array expression.

This chapter develops the first-order derivative of a computation with finite real logical entries, then implements those rules using float64 NumPy arrays. The mathematical rules apply more broadly than the small [array AD laboratory](array_autodiff/README.md). Its particular shape, dtype, ownership, and failure policies are part of its interface. The two standalone Python examples below require NumPy and were executed with CPython 3.14.8 and NumPy 2.5.3 on the Linux CLI host `example-gpu-host`. They require neither another example's state nor a laboratory import.

## Learning goals

Derive reverse rules by collecting coefficients in a differential. Explain why an output seed specifies a scalar objective, and why a returned contribution must have its parent's exact shape. Implement the reverse of broadcasting and reductions without losing axes. Prove the two nonsquare matrix-product rules, preserve repeated parent occurrences, and distinguish a fresh backward call from accumulated optimizer state. Evaluate correctness evidence without confusing a finite test with a proof or automatic differentiation with exact machine arithmetic.

## Mental model

A forward operation makes particular uses of particular input coordinates. Reverse mode asks how much each use contributes to a selected scalar objective, then adds the contributions belonging to the same input coordinate. Broadcasting creates many uses of one coordinate; a reduction groups many coordinates into one output; matrix multiplication combines reuse and summation. Their reverse rules follow those uses in the opposite direction.

The tape is a receipt for one executed computation at one set of stored values. Replaying its derivative rules does not rerun its forward operations with changed parameters. Nor does it infer which of two equally valued leaves ought to represent the same model parameter. Copying array values preserves a numerical snapshot; reusing a node handle preserves mathematical identity. Both matter, and neither substitutes for the other.

This mental model describes a smooth mathematical value map. A memory address, an ndarray view, a rounded result, and a graph node are different objects. The engine's numerical backward pass evaluates the smooth rules at recorded floating-point values; it does not differentiate the discrete decisions of binary rounding. First-order AD also does not automatically construct the graph needed for second derivatives.

## Speaking the language

An **axis** is a coordinate position in a shape. **Rank** here means the number of axes, not matrix rank. A **scalar array** has shape `()` and one entry; shape `(1,)` has one axis and one entry. **Upstream** describes a sensitivity arriving from uses nearer the selected output. A **parent occurrence** is one argument slot of one operation, even when another slot holds the same node.

| Notation or term | Spoken reading | Meaning in this chapter |
| --- | --- | --- |
| `F: R^(m×k) → R^(m×n)` | “F maps m-by-k real arrays to m-by-n real arrays” | Input and output coordinate spaces are declared separately. |
| `DF(X)[H]` | “the derivative of F at X applied to H” | A linear map sends an input perturbation H to its first-order output change. |
| `dY = DF(X)[dX]` | “d Y equals D F at X applied to d X” | Differential notation for that linear relation, not generally a finite-increment equality. |
| `⟨G,H⟩_F` | “the Frobenius inner product of G and H” | Sum corresponding entrywise products; G and H have the same shape. |
| `DF(X)*[G]` | “the adjoint derivative at X applied to G” | Move an output sensitivity back to input coordinates by the inner-product identity. |
| VJP | “vector-Jacobian product” | Conventional name for this reverse action; with column-coordinate vectors its formula is `J.T @ g`. |
| pullback | “pull the sensitivity back through the operation” | Another name for applying that adjoint derivative. It does not mean inverting the forward function. |
| `bar_X` | “X bar” | Sensitivity of the chosen scalar objective with respect to X's entries. It is not a mean. |
| `axis=(0,2)` | “reduce axes zero and two” | These positions refer to the input shape before either axis is removed. |
| `keepdims=True` | “keep reduced dimensions” | Retain those axis positions with length one, not their former lengths. |

The adjective **adjoint** names a linear map defined relative to inner products. It does not mean “whatever transpose makes the dimensions fit.” Dimensions can reject an equation; the coefficient calculation establishes it.

## From a differential to a reverse request

For an array X of a fixed shape, list its entries in a fixed order and regard them as coordinates in a finite-dimensional real space. For same-shape arrays U,V, define

```text
⟨U,V⟩_F = Σ over every legal coordinate i of U_i V_i
‖U‖_F = sqrt(⟨U,U⟩_F).
```

For matrices these are the Frobenius inner product and norm. We use the same sum-of-products convention for other ranks. **Contraction** means summing over paired indices; this full contraction produces one scalar. It is different from `U @ V`, which generally has a different domain and produces an array. Its NumPy translation is `np.sum(U * V, dtype=np.float64)` after establishing identical shapes.

F is differentiable at X if there is a linear map J such that

```text
F(X+H) = F(X) + J[H] + r(H),
‖r(H)‖_F / ‖H‖_F → 0 as nonzero H → 0.
```

The norm ratio, rather than a claim of small absolute error, defines the first-order approximation. For entrywise squaring, `F(X+H)−F(X)=2X*H+H*H`; its derivative is `J[H]=2X*H`, while the final term is the remainder. Here `*` denotes entrywise multiplication.

Fix an output-shaped array G and the scalar function `phi_G(X)=⟨G,F(X)⟩_F`. Holding G fixed gives

```text
d phi_G = ⟨G,J[dX]⟩_F = ⟨J*[G],dX⟩_F.
```

The last equality defines the adjoint J*. Consequently `J*[G]` is the gradient of this particular scalar function. If an ordinary Jacobian matrix were constructed after flattening the coordinates, it would have one row per output entry and one column per input entry; this action would be `J.T @ g`. We need its action, not that usually much larger matrix. The [AD survey by Baydin and colleagues](https://jmlr.org/papers/v18/17-468.html) places reverse accumulation alongside forward, symbolic, and numerical differentiation; our local rules are derived below.

A **seed** is the G supplied at the requested output. Seed one for a scalar requests that scalar's gradient. An all-ones seed for an array requests the gradient of the sum of its entries. A seed with a single one and all other entries zero selects one output coordinate. Those are different derivative requests. No single array-valued output has “the gradient” without specifying a scalar objective or accepting a full Jacobian as the result.

When a later scalar objective L is already in the graph, its reverse sensitivity `bar_Y` plays the role of G at an intermediate array Y. It is held fixed while applying that operation's first-order reverse rule. It may depend on forward values elsewhere; differentiating the sensitivity itself would be a further derivative problem. The first-order chain rule needs `DF(X)*[bar_Y]` at the current state.

### Step by step: the inner product, the differential, and what a seed asks for

This part slows down four ideas: (1) the Frobenius inner product, which is the only "multiply two arrays and get one number" operation this chapter uses, (2) what a differential is and what "the remainder is small" means in numbers, (3) what the Jacobian of an array operation is, and why reverse mode never builds it, (4) what a seed is and what one backward pass returns.

Four words first. An **array** is a block of numbers with a **shape**, a tuple of axis lengths: shape `(2, 3)` means 2 rows and 3 columns, shape `()` means one number with no axes. A **sensitivity** of an array is another array of the same shape whose entry at each position says how much a chosen scalar changes per unit change of that entry. The chapter writes the sensitivity of `X` as `bar_X` and also calls it the **adjoint** of `X`. A **seed** is the sensitivity that the caller supplies for the output, to start the backward pass.

**Say it aloud.**

- `⟨U,V⟩_F = Σ_i U_i V_i` is read "the Frobenius inner product of U and V equals the sum, over every position i, of U at i times V at i". In NumPy it is `np.sum(U * V)`. The subscript F is read "F" or "Frobenius".
- A note on notation: this layer writes `dF_X[H]` for the map that the table above writes `DF(X)[H]`, and `dF_X*[G]` for `DF(X)*[G]`. The two spellings name the same linear map and the same adjoint; the subscript X, like the X in brackets, says where the derivative is taken.
- `dF_X[H]` is read "the differential of F at X, applied to the direction H". `X` is where you are standing; `H` is a small change of the input, with the same shape as `X`; the result has the shape of the output.
- `F(X+H) = F(X) + dF_X[H] + r(H)` is read "F at X plus H equals F at X, plus the differential applied to H, plus a remainder".
- `‖r(H)‖/‖H‖ → 0` is read "the size of the remainder divided by the size of H goes to zero as H goes to zero". The double bars are read "the norm of".
- `dF_X*[G]` is read "the adjoint of the differential, applied to G". The star is read "adjoint" or "star". This is the **vector–Jacobian product**, shortened to VJP, and also called the **pullback**: it takes a sensitivity for the output and returns a sensitivity for the input.
- `⟨G, dF_X[H]⟩ = ⟨dF_X*[G], H⟩` is read "G paired with the differential applied to H equals the adjoint applied to G, paired with H". This one line is the definition of the reverse rule, and it is called the **adjoint identity**.
- `phi_G(X) = ⟨G, F(X)⟩` is read "phi sub G of X is the inner product of G with F of X". It is the scalar that a backward call with seed `G` differentiates.

**How to think about it.** Ask these questions each time an array operation appears.

1. What is the shape of the input, and what is the shape of the output? The sensitivity of each has the same shape as the value it belongs to. This is the first check on any reverse rule.
2. Which scalar is being differentiated? If the output is one number, it is that number. If the output is an array, there is no gradient until a seed `G` turns it into the one number `sum(G * Y)`.
3. For one input entry: which output entries does it affect, and with what local slope? The reverse rule adds, over those output entries, "the seed at that entry times the local slope".
4. Is my rule tied to the forward operation by the adjoint identity? The test is: for a random `H` and a random `G`, are the two inner products equal?

**By hand, every step.** First the inner product. Take

```text
U = [[1, 2, 3],        V = [[-1,  0, 2],
     [4, 5, 6]]             [ 1, -2, 0]]
```

1. Position (0,0): 1 times −1 is −1. Running total −1.
2. Position (0,1): 2 times 0 is 0. Running total −1.
3. Position (0,2): 3 times 2 is 6. Running total 5.
4. Position (1,0): 4 times 1 is 4. Running total 9.
5. Position (1,1): 5 times −2 is −10. Running total −1.
6. Position (1,2): 6 times 0 is 0. Running total −1.

The inner product is −1. It is one number, whatever the shape of the two arrays, and the two arrays must have the same shape.

Next the differential, for the function that squares every entry, `F(X) = X*X`. For one entry `x` and a change `h`: `(x+h)² = x² + 2xh + h²`. The three pieces are: the old value `x²`, the part that is proportional to `h` (that is `2xh`, the differential), and the remainder `h²`. With `x = 3` and `h = 0.1`: `3.1² = 9.61 = 9 + 0.6 + 0.01`. Make `h` ten times smaller, `h = 0.01`: `3.01² = 9.0601 = 9 + 0.06 + 0.0001`. The differential part shrank ten times; the remainder shrank a hundred times. That is the meaning of "the remainder goes to zero faster than H".

Now the Jacobian and the seed. Take a function with three inputs and two outputs:

```text
y0 = x0 * x1
y1 = x1 + x2 * x2          evaluated at x = (2, 3, -1)
```

1. The **Jacobian** is the table of all local slopes: one row per output, one column per input.
2. Row 0, output `y0 = x0*x1`: slope with respect to `x0` is `x1 = 3`; with respect to `x1` is `x0 = 2`; with respect to `x2` is 0 (it is not used).
3. Row 1, output `y1 = x1 + x2²`: slope with respect to `x0` is 0; with respect to `x1` is 1; with respect to `x2` is `2·x2 = −2`.
4. So `J = [[3, 2, 0], [0, 1, −2]]`: 2 rows, 3 columns.
5. A seed has one entry per output. Take `g = (2, −1)`. The scalar being differentiated is `phi = 2·y0 − 1·y1`.
6. Sensitivity of `x0`: seed 2 times slope 3, plus seed −1 times slope 0. That is 6.
7. Sensitivity of `x1`: 2 times 2, plus −1 times 1. That is 3.
8. Sensitivity of `x2`: 2 times 0, plus −1 times −2. That is 2.
9. The result `(6, 3, 2)` is "each row of J multiplied by its seed entry, then the rows added". In matrix notation that is `Jᵀ g`.

Read step 9 again with seed `(1, 0)`: the result is row 0 of J, the gradient of `y0` alone. With seed `(0, 1)` it is row 1. With seed `(1, 1)` it is the sum of the rows, `(3, 3, −2)`: the gradient of `y0 + y1`. A backward pass returns one weighted sum of rows. It never returns the table.

**In Python, line by line.** The first snippet computes the inner product with loops, then in one line, then shows that it is not a matrix product, then measures the remainder of entrywise squaring.

<!-- run:NN06-01 -->
```python
import numpy as np

U = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
V = np.array([[-1.0, 0.0, 2.0], [1.0, -2.0, 0.0]])

# The Frobenius inner product: multiply matching entries, add everything. Plain loops first.
total = 0.0
for i in range(U.shape[0]):
    for j in range(U.shape[1]):
        product = U[i, j] * V[i, j]
        total = total + product
        print(f"entry ({i},{j}): {U[i, j]:4.1f} * {V[i, j]:4.1f} = {product:5.1f}   running total = {total:5.1f}")
print("loops :", total)
print("NumPy :", np.sum(U * V, dtype=np.float64), "  shape of the result:", np.sum(U * V).shape)

# It is not the matrix product.
try:
    U @ V
except ValueError as error:
    print("U @ V ->", type(error).__name__)
P = U @ V.T
print("U @ V.T has shape", P.shape, "and entries", P.tolist(), "; the sum of its diagonal is", P[0, 0] + P[1, 1])

# The differential of entrywise squaring: F(X+H) - F(X) = 2*X*H + H*H.
X = np.array([[1.0, -2.0], [3.0, 0.5]])
H0 = np.array([[0.3, -0.1], [0.2, 0.4]])
print()
print("    t     ||H||        ||remainder||   ratio")
for t in (1.0, 0.1, 0.01, 0.001):
    H = t * H0
    change = (X + H) * (X + H) - X * X          # the actual change
    linear = 2 * X * H                          # the derivative applied to H
    remainder = change - linear                 # what is left: H*H
    norm_H = np.sqrt(np.sum(H * H))
    norm_r = np.sqrt(np.sum(remainder * remainder))
    print(f"{t:6.3f}  {norm_H:.6f}    {norm_r:.3e}     {norm_r / norm_H:.3e}")
```

<!-- out:NN06-01 -->
```text
entry (0,0):  1.0 * -1.0 =  -1.0   running total =  -1.0
entry (0,1):  2.0 *  0.0 =   0.0   running total =  -1.0
entry (0,2):  3.0 *  2.0 =   6.0   running total =   5.0
entry (1,0):  4.0 *  1.0 =   4.0   running total =   9.0
entry (1,1):  5.0 * -2.0 = -10.0   running total =  -1.0
entry (1,2):  6.0 *  0.0 =   0.0   running total =  -1.0
loops : -1.0
NumPy : -1.0   shape of the result: ()
U @ V -> ValueError
U @ V.T has shape (2, 2) and entries [[5.0, -3.0], [8.0, -6.0]] ; the sum of its diagonal is -1.0

    t     ||H||        ||remainder||   ratio
 1.000  0.547723    1.881e-01     3.435e-01
 0.100  0.054772    1.881e-03     3.435e-02
 0.010  0.005477    1.881e-05     3.435e-03
 0.001  0.000548    1.881e-07     3.435e-04
```

- `for i in range(U.shape[0])` and `for j in range(U.shape[1])` visit every position: `U.shape[0]` is 2 (rows), `U.shape[1]` is 3 (columns).
- `product = U[i, j] * V[i, j]` multiplies the two entries at the same position, and `total = total + product` adds it to the running total. The six printed lines are the six steps done by hand above.
- `np.sum(U * V, dtype=np.float64)`: `U * V` multiplies entry by entry (shape `(2, 3)`), `np.sum` adds all six. The result has shape `()`, printed as empty parentheses: one number with no axes.
- `U @ V` is the matrix product, a different operation. It needs the number of columns of `U` (3) to equal the number of rows of `V` (2), so it raises `ValueError`. The `try` / `except` catches the error so the snippet can keep going.
- `U @ V.T` is allowed (shapes `(2, 3)` and `(3, 2)`), and the sum of its diagonal, 5 + (−6) = −1, is the inner product again. The **trace** of a square matrix is the sum of its diagonal entries (lesson 026). Entry `(i, i)` of `U @ V.T` is row i of U paired with row i of V, `Σ_j U[i, j]·V[i, j]`, so adding the diagonal adds every entrywise product once: `trace(U Vᵀ) = ⟨U,V⟩_F`. The same argument on columns gives `trace(Uᵀ V) = ⟨U,V⟩_F`, the form usually written in papers; both traces equal the inner product. It is a fact to recognise, not a way to compute.
- In the last loop, `change` is the true change of the output, `linear` is the differential `2*X*H`, and `remainder` is what is left. The last column is `‖remainder‖/‖H‖`. Each time `t` is divided by 10, that ratio is divided by 10 as well: it goes to zero, as the definition requires.

The second snippet builds the Jacobian of the three-input example by nudging, then compares "transpose of J times the seed" with a reverse rule that never builds J.

<!-- run:NN06-02 -->
```python
import numpy as np


def F(x):
    """A map from 3 inputs to 2 outputs: y0 = x0*x1, y1 = x1 + x2*x2."""
    return np.array([x[0] * x[1], x[1] + x[2] * x[2]])


x = np.array([2.0, 3.0, -1.0])

# The full Jacobian, one column per input, by nudging one input at a time.
h = 1e-6
J = np.zeros((2, 3))
for column in range(3):
    step = np.zeros(3)
    step[column] = h
    J[:, column] = (F(x + step) - F(x - step)) / (2 * h)
J = np.round(J, 6)
print("Jacobian (rows = outputs, columns = inputs):")
print(J)


def vjp(x, g):
    """The reverse rule, written from the two output formulas. No Jacobian is built."""
    bar = np.zeros(3)
    bar[0] += g[0] * x[1]          # y0 = x0*x1 uses x0 with partial x1
    bar[1] += g[0] * x[0]          # y0 uses x1 with partial x0
    bar[1] += g[1] * 1.0           # y1 = x1 + x2*x2 uses x1 with partial 1
    bar[2] += g[1] * 2.0 * x[2]    # y1 uses x2 with partial 2*x2
    return bar


print()
print("seed g        meaning                         J.T @ g            reverse rule")
for g, meaning in (([1.0, 0.0], "gradient of y0"), ([0.0, 1.0], "gradient of y1"),
                   ([1.0, 1.0], "gradient of y0 + y1"), ([2.0, -1.0], "gradient of 2*y0 - y1")):
    g = np.array(g)
    print(f"{str(g.tolist()):13s} {meaning:30s} {str((J.T @ g).tolist()):18s} {vjp(x, g).tolist()}")

# The example of the chapter's Translation practice: Y = (x, x*x) at x = 3.
x1 = 3.0
jacobian_entries = np.array([1.0, 2.0 * x1])
print()
print("Y = (x, x^2) at x = 3: Jacobian entries", jacobian_entries.tolist(),
      "  all-ones seed returns", float(np.array([1.0, 1.0]) @ jacobian_entries))
```

<!-- out:NN06-02 -->
```text
Jacobian (rows = outputs, columns = inputs):
[[ 3.  2.  0.]
 [ 0.  1. -2.]]

seed g        meaning                         J.T @ g            reverse rule
[1.0, 0.0]    gradient of y0                 [3.0, 2.0, 0.0]    [3.0, 2.0, 0.0]
[0.0, 1.0]    gradient of y1                 [0.0, 1.0, -2.0]   [0.0, 1.0, -2.0]
[1.0, 1.0]    gradient of y0 + y1            [3.0, 3.0, -2.0]   [3.0, 3.0, -2.0]
[2.0, -1.0]   gradient of 2*y0 - y1          [6.0, 3.0, 2.0]    [6.0, 3.0, 2.0]

Y = (x, x^2) at x = 3: Jacobian entries [1.0, 6.0]   all-ones seed returns 7.0
```

- `F(x)` returns the two outputs as an array of shape `(2,)`.
- The loop over `column` moves one input at a time by `h = 1e-6` in both directions and divides the difference of outputs by `2*h`. This fills one column of `J` per pass: three passes for three inputs. `np.round(J, 6)` removes the rounding noise of the nudge so the table prints as whole numbers.
- `vjp(x, g)` is the reverse rule. Each line is one "use" of an input by an output: `bar[0] += g[0] * x[1]` says "output 0 used input 0 with slope `x[1]`, so add seed entry 0 times that slope". The `+=` matters for `bar[1]`, which is used by both outputs and receives two additions.
- In the table, the column `J.T @ g` (the matrix way) and the column `reverse rule` (the way that never builds J) agree for all four seeds.
- The last line is the example from the chapter's Translation practice: the map `Y = (x, x²)` at `x = 3` has Jacobian entries 1 and 6, and the all-ones seed returns 1 + 6 = 7.

**Picture.**

![A seed column with entries 2 and −1 points at the two rows of a 2 by 3 Jacobian; three boxes on the right show the weighted column sums 6, 3 and 2](../../figures/NN06_seed_jacobian.png)

*What to notice: the seed has one entry per output (the rows), and the result has one entry per input (the columns). Each result box multiplies one column of J by the seed and adds. The Jacobian is drawn here only to explain the result; the reverse rule in the snippet computed the same three numbers without it.*

**Common mistake.** Calling the result of one backward pass "the Jacobian". For the map above, one backward pass with the all-ones seed returns `(3, 3, −2)`, which is the sum of the two rows, not the 2 by 3 table. To get the table by reverse mode you need one backward pass per output (seeds `(1, 0)` and `(0, 1)`). A second mistake is to read `np.sum(U * V)` and `U @ V` as the same thing: the snippet shows the second one raising `ValueError` on the same arrays.

**Why a researcher cares.** Every training step asks exactly this request: the output is one loss number, the seed is 1, and the wanted answer is one array per parameter with that parameter's shape. The transformer tutorial states the rule in the same words, "the gradient of a scalar with respect to a tensor has the tensor's shape", in section 8.4 of [the backward-pass walk-through](../../../tutorial/00_transformer_line_by_line_8_backward_pass_part_1.md), and every `backward` method in `code/09_transformer_numpy_backprop.py` takes one argument that is the seed for that module's output: its name varies with the module (`dout` for `Embedding` at line 79, `dy` for `Linear` at line 148, `dp` for `Softmax` at line 214, `dO` for `Attention` at line 246, `dlogits` for the whole model at line 413), and its role is the same. Lesson [046](../../lessons/05_calculus/046_multivariable_chain_rule_and_reverse_mode.md) covers the same two requests in its sections "Forward products propagate a chosen input change" and "Reverse products propagate a chosen output sensitivity".

## Broadcasting has an adjoint because reuse has a count

First align shapes from the right, padding missing leading axes with ones. Aligned lengths must agree or one must be one. With positive lengths, the output uses the non-singleton length. This is NumPy's [broadcasting convention](https://numpy.org/doc/stable/user/basics.broadcasting.html). The lab accepts arbitrary rank for elementwise operations but rejects zero-length axes; [062](../../lessons/07_scientific_python/062_broadcasting_reductions_and_matrix_derivatives.md) also derives the empty-axis cases mathematically.

Fix a source shape s and an output shape t to which it broadcasts. For each output index j, let `rho(j)` be the source index it reads. On a padded or original singleton axis use coordinate zero; on an unchanged axis retain j's coordinate. Drop the padded leading coordinates afterward. Thus the broadcast map B satisfies `(BX)_j=X_rho(j)`. It is linear because it only selects coordinates.

For example, `(2,1,3)` broadcasts to `(2,4,3)` with `rho(i,j,k)=(i,0,k)`. Every source entry has four uses. Source `(1,4,1)` instead has map `(i,j,k)→(0,j,0)` and six uses per entry. Shapes describe different patterns of reuse even though both inputs can participate in the same addition.

To derive the reverse operation, expand the defining inner product and regroup the finite sum:

```text
⟨G,BH⟩_F
  = Σ_j G_j H_rho(j)
  = Σ_i [Σ over j with rho(j)=i of G_j] H_i.
```

Each coefficient of the independent H_i must be the returned sensitivity:

```text
(B*G)_i = Σ over j with rho(j)=i of G_j.
```

The set of output indices mapping to one source index is its **preimage**, also called its fiber. Reverse broadcasting sums over that fiber. It does not average: no denominator occurred in the forward map. Nor does it merely reshape: a reshape preserves entry count, while collecting four or six uses changes it.

An implementation can recover exactly those groups from shapes. Let r be the difference between output rank and source rank. Pad the source with r leading ones. Sum G over every inserted leading axis and every original singleton axis whose output length differs from one, retaining dimensions during the sum. Finally reshape to the original source shape. Unchanged axes retain their coordinates. Each reduced axis removes one freely varying coordinate of a fiber, so the resulting finite sum is precisely B*G. Reducing several such axes at once counts each combination once.

Retaining dimensions prevents index positions from shifting halfway through this procedure. If a source originally had shape `(3,)`, the returned shape must be `(3,)`, not `(1,3)`. If it was scalar `()`, all output axes are collected and the result is rank zero. A source already equal to the output shape needs no summation. These are shape contracts as well as value contracts.

For broadcasted addition `Y=B_A A+B_B B`, the two contributions are `B_A*G` and `B_B*G`. For broadcasted multiplication, apply the product rule before collecting:

```text
Y = (B_A A) * (B_B B)
dY = (B_A dA) * (B_B B) + (B_A A) * (B_B dB)
bar_A contribution = B_A*[G * (B_B B)]
bar_B contribution = B_B*[G * (B_A A)].
```

The multiplier generally varies across output positions. Summing G first and multiplying by an arbitrarily selected operand value loses that information. Subtraction uses a negative contribution for its right argument; negation changes the sensitivity's sign.

### Step by step: one bias used by two rows, and why the gradient is summed

This part slows down three ideas: (1) what broadcasting does to a small array in the forward direction, (2) the reverse rule, derived from a two-row example by counting uses, (3) what goes wrong without it.

**Broadcasting** is NumPy's rule for combining arrays of different shapes. The NumPy manual states it this way: "It starts with the trailing (i.e. rightmost) dimension and works its way left", and two axis lengths are compatible "when 1. they are equal, or 2. one of them is 1", and "missing dimensions are assumed to have size one". The smaller array is not copied in memory, but the arithmetic behaves as if each of its entries were repeated.

**Say it aloud.**

- `Y = X + b` with `X` of shape `(2, 3)` and `b` of shape `(3,)` is read "Y equals X plus b, where b is broadcast over the rows". Say the shapes: "two by three, plus three, gives two by three".
- `rho` (the Greek letter ρ, read "rho") is the **source-index map**: for an output position it names the position of the source entry that was read there. Here "rho of (i, j) is j": output row i, column j, read `b[j]`.
- `B_rho(X)_i = X_{rho(i)}` is read "the broadcast of X, at output position i, equals X at position rho of i".
- `(B_rho* G)_j = Σ_{i: rho(i)=j} G_i` is read "the adjoint of the broadcast applied to G, at source position j, equals the sum of G over every output position i whose source is j". In short: "add up the sensitivities of all the copies".
- `bar_b = G.sum(axis=0)` is read "bar b equals G summed over axis zero".

**How to think about it.**

1. Which array was stretched, and along which axes? Compare the shape of the parent with the shape of the output, lined up from the right.
2. How many output entries read each source entry? That count is the number of terms in each sum.
3. Was anything divided by that count in the forward direction? If not, nothing is divided in the reverse direction. A copy is reversed by a sum, not by a mean.
4. Does the result have the parent's shape? If the parent had an axis of length one, the result must keep that axis.

**By hand, every step.** Two rows, three columns:

```text
X = [[1, 2, 3],      b = [10, 20, 30]      Y = X + b = [[11, 22, 33],
     [4, 5, 6]]                                         [14, 25, 36]]

G = [[1, -1,  2],    (the sensitivity arriving at Y, the same shape as Y)
     [0,  3, -2]]
```

The scalar being differentiated is `phi = sum(G * Y)`. Write out every term that contains `b`:

1. `Y[0,0] = X[0,0] + b[0]`, weighted by `G[0,0] = 1`. So `b[0]` appears with weight 1.
2. `Y[0,1] = X[0,1] + b[1]`, weighted by `G[0,1] = −1`. So `b[1]` appears with weight −1.
3. `Y[0,2] = X[0,2] + b[2]`, weighted by `G[0,2] = 2`. So `b[2]` appears with weight 2.
4. `Y[1,0] = X[1,0] + b[0]`, weighted by `G[1,0] = 0`. So `b[0]` appears a second time, with weight 0.
5. `Y[1,1] = X[1,1] + b[1]`, weighted by `G[1,1] = 3`. `b[1]` a second time, weight 3.
6. `Y[1,2] = X[1,2] + b[2]`, weighted by `G[1,2] = −2`. `b[2]` a second time, weight −2.
7. Collect: `phi` contains `b[0]·(1 + 0) + b[1]·(−1 + 3) + b[2]·(2 + (−2))`.
8. So `bar_b = (1, 2, 0)`: each entry is the sum of one column of `G`.
9. `X` was not stretched: each `X[i,j]` appears once, with weight `G[i,j]`. So `bar_X = G`.

Each entry of `b` was used twice (once per row), and each use added its own weight. That is the whole rule: **sum the gradient over the broadcast axes**. Axis 0 (the rows) is the axis along which `b` was repeated, so the sum is over axis 0.

**In Python, line by line.**

<!-- run:NN06-03 -->
```python
import numpy as np

X = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])      # shape (2, 3): two rows (examples), three columns
b = np.array([10.0, 20.0, 30.0])                      # shape (3,): one bias per column
G = np.array([[1.0, -1.0, 2.0], [0.0, 3.0, -2.0]])    # shape (2, 3): the sensitivity arriving at Y

Y = X + b
print("Y = X + b, shape", Y.shape)
print(Y)

# Reverse rule by loops. Output entry (i, j) read source entry rho(i, j) = j of b.
bar_b = np.zeros(3)
uses = np.zeros(3, dtype=int)
for i in range(2):
    for j in range(3):
        source = j                                   # the index map rho
        bar_b[source] += G[i, j]                     # every use adds its sensitivity
        uses[source] += 1
        print(f"output ({i},{j}) used b[{source}]: add G[{i},{j}] = {G[i, j]:4.1f}   bar_b = {bar_b.tolist()}")
print("uses of each entry of b:", uses.tolist())
print("loops    :", bar_b.tolist())
print("one line :", G.sum(axis=0).tolist(), "  shape", G.sum(axis=0).shape)
print("bar_X    : G itself, shape", G.shape, "(X was not broadcast: each entry is used once)")


# Outside check: the scalar objective is phi(b) = sum(G * (X + b)). Nudge each entry of b.
def phi(b_value):
    return float(np.sum(G * (X + b_value)))


h = 1e-6
nudged = []
for j in range(3):
    step = np.zeros(3)
    step[j] = h
    nudged.append(round((phi(b + step) - phi(b - step)) / (2 * h), 6))
print("nudged   :", nudged)
```

<!-- out:NN06-03 -->
```text
Y = X + b, shape (2, 3)
[[11. 22. 33.]
 [14. 25. 36.]]
output (0,0) used b[0]: add G[0,0] =  1.0   bar_b = [1.0, 0.0, 0.0]
output (0,1) used b[1]: add G[0,1] = -1.0   bar_b = [1.0, -1.0, 0.0]
output (0,2) used b[2]: add G[0,2] =  2.0   bar_b = [1.0, -1.0, 2.0]
output (1,0) used b[0]: add G[1,0] =  0.0   bar_b = [1.0, -1.0, 2.0]
output (1,1) used b[1]: add G[1,1] =  3.0   bar_b = [1.0, 2.0, 2.0]
output (1,2) used b[2]: add G[1,2] = -2.0   bar_b = [1.0, 2.0, 0.0]
uses of each entry of b: [2, 2, 2]
loops    : [1.0, 2.0, 0.0]
one line : [1.0, 2.0, 0.0]   shape (3,)
bar_X    : G itself, shape (2, 3) (X was not broadcast: each entry is used once)
nudged   : [1.0, 2.0, 0.0]
```

- `Y = X + b` broadcasts `b` over the two rows.
- In the double loop, `source = j` is the map rho written as code: the output at row `i`, column `j`, read `b[j]`.
- `bar_b[source] += G[i, j]` adds this use's sensitivity into the entry that was read. The six printed lines are steps 1 to 6 above, with the running value of `bar_b` after each.
- `uses` counts how many outputs read each entry of `b`: 2, 2, 2.
- `G.sum(axis=0)` is the one-line form. `axis=0` means "add along the rows, leaving one number per column". Its shape is `(3,)`, the shape of `b`.
- `phi(b_value)` computes the scalar `sum(G * (X + b))` without using any reverse rule. The last loop moves one entry of `b` by `h` up and down and divides by `2*h`. The nudged answer `[1.0, 2.0, 0.0]` agrees.

Now the same example with the rule left out or done wrongly.

<!-- run:NN06-04 -->
```python
import numpy as np

X = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
b = np.array([10.0, 20.0, 30.0])
G = np.array([[1.0, -1.0, 2.0], [0.0, 3.0, -2.0]])


def phi(b_value):
    return float(np.sum(G * (X + b_value)))


h = 1e-6
truth = np.array([round((phi(b + h * e) - phi(b - h * e)) / (2 * h), 6) for e in np.eye(3)])
print("nudged gradient for b      :", truth.tolist(), " shape", truth.shape)

# Wrong rule 1: forget the reverse of broadcasting and return G for b.
wrong = G
print("wrong rule 1 returns shape :", wrong.shape, "but b has shape", b.shape)
updated = b - 0.1 * wrong
print("b - 0.1 * wrong has shape  :", updated.shape, " <- the parameter silently became a (2, 3) array")
try:
    b_copy = b.copy()
    b_copy -= 0.1 * wrong
except ValueError as error:
    print("in-place update            :", type(error).__name__ + ":", error)

# Wrong rule 2: make the shape fit by keeping one row.
print("wrong rule 2, G[0]         :", G[0].tolist(), " shape", G[0].shape, " (right shape, wrong values)")
# Wrong rule 3: average over the broadcast axis.
print("wrong rule 3, G.mean(0)    :", G.mean(axis=0).tolist(), " (half of the truth: nothing was averaged forward)")
# The rule: sum over the broadcast axis.
print("right rule, G.sum(0)       :", G.sum(axis=0).tolist())
```

<!-- out:NN06-04 -->
```text
nudged gradient for b      : [1.0, 2.0, 0.0]  shape (3,)
wrong rule 1 returns shape : (2, 3) but b has shape (3,)
b - 0.1 * wrong has shape  : (2, 3)  <- the parameter silently became a (2, 3) array
in-place update            : ValueError: non-broadcastable output operand with shape (3,) doesn't match the broadcast shape (2,3)
wrong rule 2, G[0]         : [1.0, -1.0, 2.0]  shape (3,)  (right shape, wrong values)
wrong rule 3, G.mean(0)    : [0.5, 1.0, 0.0]  (half of the truth: nothing was averaged forward)
right rule, G.sum(0)       : [1.0, 2.0, 0.0]
```

- Wrong rule 1 returns `G` itself for `b`. Its shape is `(2, 3)`, and `b` has shape `(3,)`. The line `updated = b - 0.1 * wrong` raises nothing: NumPy broadcasts `b` again and the "updated bias" becomes a `(2, 3)` array. A parameter has changed shape without any message. Only the in-place form `b_copy -= ...` refuses, with the `ValueError` printed.
- Wrong rule 2 keeps one row, `G[0]`. The shape is right and the values `(1, −1, 2)` are wrong: the second row's contributions are lost.
- Wrong rule 3 averages, `G.mean(axis=0)`, giving `(0.5, 1, 0)`: half of the nudged truth, because there are two rows.
- The right rule is the sum.

The engine's helper handles every pattern of stretched axes. This snippet re-types `_unbroadcast` from `prereq/research/neural_networks/array_autodiff/engine.py` (lines 50 to 60) with an added `show` switch that prints each sum.

<!-- run:NN06-05 -->
```python
import numpy as np


def unbroadcast(gradient, shape, show=False):
    """Sum an output-shaped sensitivity down to a parent of the given shape."""
    while gradient.ndim > len(shape):                    # axes that broadcasting added in front
        gradient = np.sum(gradient, axis=0, dtype=np.float64)
        if show:
            print("    summed a leading axis      -> shape", gradient.shape)
    for axis, size in enumerate(shape):                  # axes of length one that were stretched
        if size == 1 and gradient.shape[axis] != 1:
            gradient = np.sum(gradient, axis=axis, keepdims=True, dtype=np.float64)
            if show:
                print(f"    summed stretched axis {axis}    -> shape", gradient.shape)
    return np.array(gradient, dtype=np.float64, copy=True)


G = np.arange(1, 25, dtype=np.float64).reshape(2, 4, 3)
for shape in ((2, 1, 3), (1, 4, 1), (), (3,), (2, 4, 3)):
    print("parent shape", shape)
    result = unbroadcast(G, shape, show=True)
    print("    result shape", result.shape, " values", result.tolist())

# Broadcast multiplication: multiply by the other operand FIRST, then collect.
a = np.array([[2.0], [3.0]])              # shape (2, 1)
b = np.array([[5.0, 7.0, 11.0]])          # shape (1, 3)
G2 = np.array([[1.0, 2.0, 0.0], [-1.0, 3.0, 4.0]])
print()
print("Y = a * b has shape", (a * b).shape)
print("bar_a = unbroadcast(G * b):", unbroadcast(G2 * b, a.shape).tolist())
print("bar_b = unbroadcast(G * a):", unbroadcast(G2 * a, b.shape).tolist())
wrong = unbroadcast(G2, a.shape) * b[0, 0]
print("wrong (collect first, then multiply by b[0,0] = 5):", wrong.tolist())
```

<!-- out:NN06-05 -->
```text
parent shape (2, 1, 3)
    summed stretched axis 1    -> shape (2, 1, 3)
    result shape (2, 1, 3)  values [[[22.0, 26.0, 30.0]], [[70.0, 74.0, 78.0]]]
parent shape (1, 4, 1)
    summed stretched axis 0    -> shape (1, 4, 3)
    summed stretched axis 2    -> shape (1, 4, 1)
    result shape (1, 4, 1)  values [[[48.0], [66.0], [84.0], [102.0]]]
parent shape ()
    summed a leading axis      -> shape (4, 3)
    summed a leading axis      -> shape (3,)
    summed a leading axis      -> shape ()
    result shape ()  values 300.0
parent shape (3,)
    summed a leading axis      -> shape (4, 3)
    summed a leading axis      -> shape (3,)
    result shape (3,)  values [92.0, 100.0, 108.0]
parent shape (2, 4, 3)
    result shape (2, 4, 3)  values [[[1.0, 2.0, 3.0], [4.0, 5.0, 6.0], [7.0, 8.0, 9.0], [10.0, 11.0, 12.0]], [[13.0, 14.0, 15.0], [16.0, 17.0, 18.0], [19.0, 20.0, 21.0], [22.0, 23.0, 24.0]]]

Y = a * b has shape (2, 3)
bar_a = unbroadcast(G * b): [[19.0], [60.0]]
bar_b = unbroadcast(G * a): [[-1.0, 13.0, 12.0]]
wrong (collect first, then multiply by b[0,0] = 5): [[15.0], [30.0]]
```

- `while gradient.ndim > len(shape)`: the output has more axes than the parent, so broadcasting added axes in front. Each pass sums away the leading axis (`axis=0`). `ndim` is the number of axes.
- `for axis, size in enumerate(shape)`: `enumerate` gives the axis number together with the parent's length on that axis. If the parent's length is 1 and the gradient's length is not, that axis was stretched: sum over it, and `keepdims=True` keeps the axis with length 1 so the result has the parent's shape.
- The final `np.array(..., copy=True)` returns storage that belongs to the caller.
- `G` holds 1 to 24 in shape `(2, 4, 3)`, as in the chapter's first worked example. For parent shape `(2, 1, 3)` the first value is 1 + 4 + 7 + 10 = 22. For `(1, 4, 1)` it is 1 + 2 + 3 + 13 + 14 + 15 = 48. For the scalar shape `()` all 24 entries are added: 300. For `(2, 4, 3)` nothing is summed.
- The last part is broadcast multiplication, `Y = a * b` with shapes `(2, 1)` and `(1, 3)`. The rule is "multiply by the other operand first, then collect": `bar_a = unbroadcast(G * b)`. Its first entry is 1·5 + 2·7 + 0·11 = 19. Collecting first and multiplying by one entry of `b` afterwards gives 15: wrong, because each use had a different value of `b`.

**Picture.**

![Four panels: top left, b is copied into two rows; top right, the two rows of G are added down each column to give bar_b; bottom left, a row is added into one number; bottom right, the sensitivity of that number is copied to every member of the row](../../figures/NN06_broadcast_and_reduce.png)

*What to notice (top row): the hatched cells on the left are the two places where `b[1] = 20` was used. On the right, the two hatched cells of `G`, −1 and 3, are added to give `bar_b[1] = 2`. The bottom row belongs to the next section and shows the opposite pairing.*

**Common mistake.** Leaving the rule out and letting a later broadcast hide it. The output above shows the worst form: `b - 0.1 * wrong` has shape `(2, 3)` and no error. The check that catches it is one line after every backward rule: assert that the gradient's shape equals the parameter's shape. The second most common form is the mean in place of the sum, which gives the right shape and an answer too small by the number of rows.

**Why a researcher cares.** Every bias in every layer is broadcast over the batch, so every bias gradient is a sum over the batch axis. In `code/09_transformer_numpy_backprop.py`, `Linear.backward` computes the bias gradient with `dY.sum(axis=0)` (line 154, after the leading axes have been flattened into one), and `LearnedPositionalEncoding.backward` uses `dout.sum(axis=0)` (line 124) because the same position table was added to every sequence of the batch. [Section 8.10 of the walk-through](../../../tutorial/00_transformer_line_by_line_8_backward_pass_part_1.md) derives `db` the same way. Lesson [062](../../lessons/07_scientific_python/062_broadcasting_reductions_and_matrix_derivatives.md) proves the rule in its sections "A source-index map specifies every repeated use" and "Reverse broadcasting adds all preimage contributions".

## A reduction sends its sensitivity back to every member

Let R be a set of distinct input axis positions. A sum reduction maps each input index i to an output index `pi(i)` by deleting those positions. Its output is `(SX)_j=Σ_{i:pi(i)=j} X_i`. With retained dimensions, replace the reduced coordinates by zero instead. Regrouping the contraction gives

```text
⟨G,SH⟩_F = Σ_j G_j Σ_{i:pi(i)=j} H_i
           = Σ_i G_pi(i) H_i.
```

Therefore `(S*G)_i=G_pi(i)`: every member of a sum receives that sum's sensitivity. Restore removed singleton axis positions, then broadcast to the original input shape. The reverse of a forward sum distributes; the reverse of a forward broadcast sums. They are adjoint directions of the same coordinate relationship.

For input `(2,4,3)` reduced over axes `(0,2)`, the output shape without retained dimensions is `(4,)`. Its sensitivity must first become `(1,4,1)`. Reshaping it to `(4,1,1)` attaches the four values to the wrong axis and cannot broadcast to the declared input. Merely prepending ones to `(4,)` gives `(1,1,4)`, also wrong. Restore the positions that this particular forward reduction removed.

For a mean over R, the number of entries per group is `M=product of input lengths on R`. With M positive, `mean_R(X)=sum_R(X)/M`; its reverse is the sum rule applied to `G/M`. For `(2,4,3)` and R=(0,2), M=6, not 24. The four remaining coordinates identify four different means. NumPy's [`sum`](https://numpy.org/doc/stable/reference/generated/numpy.sum.html) accepts a tuple of axes, uses `dtype` for the result and accumulator, and retains reduced axes at length one when `keepdims=True`.

An empty axis tuple `()` requests no reduction: the sum is the identity and M is the empty product one, so the mean is also the identity. Reducing all axes without retained dimensions yields shape `()`. For a scalar there are no axis positions to select, but reducing all of its entries still processes its single entry. The lab normalizes negative axis indices relative to the input rank and rejects duplicate or out-of-range axes rather than silently counting one axis twice.

### Step by step: undoing a sum and a mean over an axis

This part slows down three ideas: (1) the reverse rule of a sum over one axis, entry by entry, (2) the mean and its division by the count, (3) how to put a removed axis back in the right place.

A **reduction** combines many entries into fewer: `X.sum(axis=1)` adds along axis 1 and removes that axis. A **group** is the set of input entries that were added into one output entry.

**Say it aloud.**

- `Y = X.sum(axis=1)` is read "Y equals X summed over axis one". With `X` of shape `(2, 3)`: "two by three, summed over axis one, gives shape two".
- `pi` (the Greek letter π, read "pi", here a name for a map and not the number) is the **group map**: "pi of (i, j) is i" says that input entry (i, j) belongs to output entry i.
- `(S_pi* G)_i = G_{pi(i)}` is read "the adjoint of the sum applied to G, at input position i, equals G at the group of i". In short: "every member receives its group's sensitivity".
- `G_{pi(i)} / m` is read "G at the group of i, divided by m", where m is the number of members of each group. This is the rule for the mean.
- `np.expand_dims(g, 1)` is read "g with a new axis of length one inserted at position one".

**How to think about it.**

1. Which axes were removed, and how many entries were in each group? The count is the product of the lengths of the removed axes.
2. Was it a sum or a mean? A sum passes the sensitivity unchanged to each member. A mean divides it by the count, because each member was multiplied by `1/count` in the forward direction.
3. Where do the removed axes go back? At their original positions, as axes of length one. Then broadcast to the input's shape.
4. Could the wrong placement have the right shape? Yes, when the input is square. Then only a numeric check will tell.

**By hand, every step.** `X = [[1, 2, 3], [4, 5, 6]]`, `Y = X.sum(axis=1) = [6, 15]`, and the sensitivity arriving at `Y` is `g = [10, 20]`. The scalar is `phi = 10·Y[0] + 20·Y[1]`.

1. `Y[0] = X[0,0] + X[0,1] + X[0,2]`. Each of the three appears once, with slope 1.
2. So `phi` contains `10·X[0,0] + 10·X[0,1] + 10·X[0,2]`. The sensitivity of every entry of row 0 is 10.
3. `Y[1] = X[1,0] + X[1,1] + X[1,2]`, weighted by 20. The sensitivity of every entry of row 1 is 20.
4. So `bar_X = [[10, 10, 10], [20, 20, 20]]`, shape `(2, 3)`, the shape of `X`.
5. For the mean, `Y[0] = (X[0,0] + X[0,1] + X[0,2]) / 3`. Each entry has slope 1/3. Row 0 receives 10/3 each and row 1 receives 20/3 each.

Compare with the previous section. Broadcasting copies forward and adds backward. A sum adds forward and copies backward. They are the same relationship between positions, read in the two directions.

**In Python, line by line.** The snippet mirrors `_reduce` in the engine (lines 160 to 177): put each removed axis back with `np.expand_dims`, broadcast to the input's shape, and divide by the count for a mean.

<!-- run:NN06-06 -->
```python
import numpy as np

# Small case by loops: X has shape (2, 3), Y = sum over axis 1 has shape (2,).
X = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
g = np.array([10.0, 20.0])                           # sensitivity of the two row sums
bar_X = np.zeros((2, 3))
for i in range(2):
    for j in range(3):
        group = i                                    # pi(i, j) = i: the sum this entry belongs to
        bar_X[i, j] = g[group]                       # each member receives its sum's sensitivity
print("sum over axis 1, loops:")
print(bar_X)
print("one line: np.broadcast_to(g[:, None], X.shape)")
print(np.broadcast_to(g[:, None], X.shape))

# The chapter's case: shape (2, 4, 3), reduce axes (0, 2).
X3 = np.arange(24, dtype=np.float64).reshape(2, 4, 3)
axes = (0, 2)
Y = X3.sum(axis=axes)
seed = np.array([6.0, 12.0, 18.0, 24.0])
print()
print("input shape", X3.shape, " output shape", Y.shape, " seed shape", seed.shape)
expanded = seed
for a in axes:                                       # put back each removed axis, in increasing order
    expanded = np.expand_dims(expanded, a)
    print("  expand_dims at axis", a, "-> shape", expanded.shape)
full = np.broadcast_to(expanded, X3.shape)
print("  broadcast_to -> shape", full.shape)
count = X3.shape[0] * X3.shape[2]
print("sum  pullback, first plane:", full[0].tolist())
print("mean pullback (divide by", count, "), first plane:", (full / count)[0].tolist())

# Wrong restorations.
for wrong_shape in ((4, 1, 1), (1, 1, 4)):
    try:
        np.broadcast_to(seed.reshape(wrong_shape), X3.shape)
    except ValueError as error:
        print("reshape to", wrong_shape, "->", type(error).__name__)

# A wrong restoration that raises nothing: a square input.
S = np.arange(9, dtype=np.float64).reshape(3, 3)
g3 = np.array([1.0, 2.0, 3.0])                       # sensitivity of S.sum(axis=0), one per column
right = np.broadcast_to(g3[None, :], S.shape)        # restore axis 0
wrong = np.broadcast_to(g3[:, None], S.shape)        # restores axis 1: no error for a square shape
print()
print("square case, right:", right.tolist())
print("square case, wrong:", wrong.tolist())
h = 1e-6
E = np.zeros((3, 3))
E[0, 2] = h
nudged = (np.sum(g3 * (S + E).sum(axis=0)) - np.sum(g3 * (S - E).sum(axis=0))) / (2 * h)
print("nudged sensitivity of entry (0,2):", round(float(nudged), 6), "  right gives", right[0, 2], "  wrong gives", wrong[0, 2])
```

<!-- out:NN06-06 -->
```text
sum over axis 1, loops:
[[10. 10. 10.]
 [20. 20. 20.]]
one line: np.broadcast_to(g[:, None], X.shape)
[[10. 10. 10.]
 [20. 20. 20.]]

input shape (2, 4, 3)  output shape (4,)  seed shape (4,)
  expand_dims at axis 0 -> shape (1, 4)
  expand_dims at axis 2 -> shape (1, 4, 1)
  broadcast_to -> shape (2, 4, 3)
sum  pullback, first plane: [[6.0, 6.0, 6.0], [12.0, 12.0, 12.0], [18.0, 18.0, 18.0], [24.0, 24.0, 24.0]]
mean pullback (divide by 6 ), first plane: [[1.0, 1.0, 1.0], [2.0, 2.0, 2.0], [3.0, 3.0, 3.0], [4.0, 4.0, 4.0]]
reshape to (4, 1, 1) -> ValueError
reshape to (1, 1, 4) -> ValueError

square case, right: [[1.0, 2.0, 3.0], [1.0, 2.0, 3.0], [1.0, 2.0, 3.0]]
square case, wrong: [[1.0, 1.0, 1.0], [2.0, 2.0, 2.0], [3.0, 3.0, 3.0]]
nudged sensitivity of entry (0,2): 3.0   right gives 3.0   wrong gives 1.0
```

- In the loops, `group = i` is the map pi as code, and `bar_X[i, j] = g[group]` gives each member its group's sensitivity. No `+=` is needed: each input entry belongs to exactly one group.
- `g[:, None]` inserts an axis of length one after the first axis, turning shape `(2,)` into `(2, 1)`. `np.broadcast_to(..., X.shape)` then repeats it along the new axis to shape `(2, 3)`.
- The second part uses the chapter's case: input shape `(2, 4, 3)`, reduced over axes `(0, 2)`, so the output and the seed have shape `(4,)`. The loop `for a in axes` inserts the axes back in increasing order: first at position 0, giving `(1, 4)`, then at position 2, giving `(1, 4, 1)`. Broadcasting gives `(2, 4, 3)`.
- `count = X3.shape[0] * X3.shape[2]` is 2 times 3 = 6, the number of entries in each group. The sum's pullback gives every member the seed value (6, 12, 18, 24 along the kept axis); the mean's pullback gives seed/6 (1, 2, 3, 4).
- Reshaping the seed to `(4, 1, 1)` or `(1, 1, 4)` puts the kept axis in the wrong place; broadcasting to `(2, 4, 3)` then raises `ValueError`. Unequal axis lengths made the mistake visible.
- The square case has no such protection. `S` is 3 by 3 and was summed over axis 0, so axis 0 must be restored: `g3[None, :]`. Restoring axis 1 instead, `g3[:, None]`, has the same shape and raises nothing. The nudged check of entry (0, 2) gives 3, the right rule gives 3, and the wrong one gives 1.

**Picture.** The bottom row of the figure in the previous section shows this rule; it is repeated here so that it can be read next to the text.

![The same four-panel figure; the bottom row shows a row being added into one number and the sensitivity of that number being copied back to every member](../../figures/NN06_broadcast_and_reduce.png)

*What to notice (bottom row): the hatched row 4, 5, 6 is added into the hatched 15. Going back, the sensitivity 20 of that one number is copied into all three cells of the row. No cell of `bar_X` is a sum here; every cell is a copy.*

**Common mistake.** Testing a reduction rule only on a square array. The output above shows a wrong axis restoration that returns the right shape, raises nothing, and is wrong in six of nine entries. Use test shapes whose axis lengths are all different, such as `(2, 4, 3)`. A second mistake is forgetting the `/count` of the mean, or applying it twice: once in the loss and again in the bias gradient.

**Why a researcher cares.** The usual loss is a mean over the batch, and its reverse rule is the origin of the factor `1/N` in every gradient. In `code/09_transformer_numpy_backprop.py` the cross-entropy loss divides by the number of counted positions once (line 372 in the forward pass, and the matching line 377 in its backward pass), and no later rule divides again; section 15.9 (j) of [chapter 15](../../../tutorial/15_backprop_by_hand.md) derives it. Lesson [062](../../lessons/07_scientific_python/062_broadcasting_reductions_and_matrix_derivatives.md), section "Reductions group coordinates instead of copying them", gives the same pairing, and its section "A target can broadcast successfully into the wrong objective" shows a loss that changes meaning because of an unplanned broadcast.

## Nonsquare matrix products determine both transposes

Let A have shape `(m,k)`, B shape `(k,n)`, and C=AB shape `(m,n)`. All three lengths are positive in the implementation. The defining entries are `C_ij=Σ_l A_il B_lj`. H and K denote perturbations of A and B, with their respective shapes. Expanding the actual increment gives

```text
(A+H)(B+K) − AB = HB + AK + HK.
```

The linear part is `dC=dA B+A dB`. The term HK is a genuine remainder, not something discarded merely because we call it small. For each entry, Cauchy–Schwarz gives

```text
(Σ_l H_il K_lj)^2 ≤ (Σ_l H_il^2)(Σ_l K_lj^2).
```

Sum this inequality over i,j and take a square root to obtain `‖HK‖_F≤‖H‖_F‖K‖_F`. With joint perturbation norm `eta=sqrt(‖H‖_F²+‖K‖_F²)`, the inequality `2uv≤u²+v²` bounds this product by `eta²/2`. The remainder divided by eta tends to zero. This establishes the total derivative with respect to both inputs.

For any output-shaped G, expand its contraction with that derivative. Finite sums may be reordered:

```text
⟨G,HB+AK⟩_F
 = Σ_i,l [Σ_j G_ij B_lj] H_il
   + Σ_l,j [Σ_i A_il G_ij] K_lj
 = ⟨G B.T,H⟩_F + ⟨A.T G,K⟩_F.
```

The bracketed coefficients give the reverse rules:

```text
bar_A contribution = G @ B.T       (m,n) @ (n,k) → (m,k)
bar_B contribution = A.T @ G       (k,m) @ (m,n) → (k,n).
```

For the A coefficient, l labels A's input-feature coordinate and j is summed; for the B coefficient, i is summed. This explains each transpose. Neither formula requires square matrices, an inverse, a determinant, or full matrix rank. The derivative of an entrywise product would instead use corresponding entries and any required broadcast collection.

The lab's `matmul` accepts exactly two rank-two arrays. NumPy itself also defines vector promotion and broadcasting of stacks of matrices; those additional cases are documented in [`numpy.matmul`](https://numpy.org/doc/stable/reference/generated/numpy.matmul.html). They would need additional shape rules in this engine. Rejecting them makes the current proof match the implemented domain.

For a rank-two transpose Y=X.T, `dY=dX.T`. Relabeling the contraction's two indices gives `⟨G,dX.T⟩_F=⟨G.T,dX⟩_F`, so its pullback transposes again. If a dense layer stores W in hidden-major shape `(H,D)` and computes `X @ W.T`, reverse mode first returns `X.T @ G` to the transpose node, then transposes that contribution to W, producing `G.T @ X` with shape `(H,D)`. This is the manual network equation derived by composing two general operations.

### Step by step: the matrix-product rule entry by entry, then reshape and transpose

This part slows down four ideas: (1) the two reverse rules of `C = A @ B`, derived one entry at a time on a 1 by 2 times 2 by 3 example, (2) how to check the shapes aloud so that the transposes cannot be misplaced, (3) what happens with square matrices, where shapes stop protecting you, (4) the reverse rules of reshape and transpose, which move entries without changing them.

The **matrix product** `C = A @ B` of an `(m, k)` array and a `(k, n)` array has shape `(m, n)`, and its entry at row i, column j is `C[i,j] = Σ_l A[i,l]·B[l,j]`: go along row i of `A` and down column j of `B`, multiply in pairs, add. The NumPy manual says of `numpy.matmul`: "If both arguments are 2-D they are multiplied like conventional matrices", and it raises `ValueError` "If the last dimension of x1 is not the same size as the second-to-last dimension of x2". The `@` operator is its shorthand.

**Say it aloud.**

- `C = A @ B` is read "C equals A matmul B" or "A times B". Say the shapes every time: "m by k, times k by n, gives m by n. The inner sizes k and k match."
- `B.T` is read "B transpose": rows and columns exchanged, so shape `(k, n)` becomes `(n, k)`.
- `bar_A = G @ B.T` is read "bar A equals G times B transpose". Shapes aloud: "m by n, times n by k, gives m by k, which is the shape of A."
- `bar_B = A.T @ G` is read "bar B equals A transpose times G". Shapes aloud: "k by m, times m by n, gives k by n, which is the shape of B."
- `dC = dA B + A dB` is read "the differential of C equals the differential of A times B, plus A times the differential of B". In meaning: this is the linear part of the output change, with the order of the factors kept. The actual finite change also contains the product of the two input changes.

**How to think about it.**

1. What are m, k and n? Write the three shapes next to the three arrays before writing any rule.
2. For one entry `A[i,l]`: which entries of `C` does it affect? All of row i of `C`, because `A[i,l]` multiplies row l of `B`.
3. For one entry `B[l,j]`: which entries of `C` does it affect? All of column j of `C`, because column l of `A` multiplies it.
4. Does each formula have the parent's shape? With unequal m, k and n, only one arrangement of `G`, the other operand and a transpose has the right shape.
5. Are any two of m, k, n equal in my test? If so, a wrong formula may pass the shape check. Change the test.

**By hand, every step.** First finish the remainder proof above. For one-entry matrices `A = B = 1` and changes `H = K = 0.1`, the actual change is `1.1·1.1 − 1 = 0.21`. The differential gives `0.1·1 + 1·0.1 = 0.20`. The missing `0.01` is `HK`; it is not part of the differential.

1. For general arrays, square each entry of `HK` and apply the stated Cauchy–Schwarz inequality: `‖HK‖_F² ≤ Σ_i,j (Σ_l H_il²)(Σ_q K_qj²)`. The letters l and q index two separate sums over the shared dimension.
2. The first factor depends only on i and the second only on j. Distribute the finite sums: `Σ_i,j (Σ_l H_il²)(Σ_q K_qj²) = (Σ_i,l H_il²)(Σ_q,j K_qj²) = ‖H‖_F² ‖K‖_F²`.
3. Both sides are nonnegative, so taking square roots preserves the inequality: `‖HK‖_F ≤ ‖H‖_F ‖K‖_F`.
4. Put `u = ‖H‖_F` and `v = ‖K‖_F`. Since `(u − v)² ≥ 0`, expanding gives `2uv ≤ u² + v² = eta²`. Thus `‖HK‖_F ≤ eta²/2`.
5. For a nonzero joint perturbation, `eta > 0`. Divide to get `0 ≤ ‖HK‖_F/eta ≤ eta/2`. As `(H,K)` tends to zero, eta tends to zero, so this ratio tends to zero. This is the derivative's remainder condition; a small absolute remainder alone would not establish it.

**By hand, every step.** Use m = 1, k = 2, n = 3:

```text
A = [[2, -1]]             shape (1, 2)
B = [[ 1, 0, 2],          shape (2, 3)
     [-1, 3, 1]]
G = [[1, -2, 3]]          shape (1, 3), the shape of C
```

Forward:

1. `C[0,0] = A[0,0]·B[0,0] + A[0,1]·B[1,0] = 2·1 + (−1)·(−1) = 3`.
2. `C[0,1] = A[0,0]·B[0,1] + A[0,1]·B[1,1] = 2·0 + (−1)·3 = −3`.
3. `C[0,2] = A[0,0]·B[0,2] + A[0,1]·B[1,2] = 2·2 + (−1)·1 = 3`.
4. The scalar is `phi = sum(G * C) = 1·3 + (−2)·(−3) + 3·3 = 18`.

Reverse, for `A`. Find every place where `A[0,0]` appears and multiply by the seed at that output:

5. `A[0,0]` appears in `C[0,0]` multiplied by `B[0,0] = 1`, in `C[0,1]` multiplied by `B[0,1] = 0`, in `C[0,2]` multiplied by `B[0,2] = 2`.
6. `bar_A[0,0] = G[0,0]·B[0,0] + G[0,1]·B[0,1] + G[0,2]·B[0,2] = 1·1 + (−2)·0 + 3·2 = 7`.
7. `A[0,1]` appears with `B[1,0] = −1`, `B[1,1] = 3`, `B[1,2] = 1`.
8. `bar_A[0,1] = 1·(−1) + (−2)·3 + 3·1 = −4`.
9. So `bar_A = [[7, −4]]`. Look at the pattern of step 6: row i of `G` paired with row l of `B`, summed over the column index j. "Row of G with row of B" is "row of G with column of B transpose", which is the matrix product `G @ B.T`.

Reverse, for `B`. Find every place where `B[l,j]` appears:

10. `B[0,0]` appears only in `C[0,0]`, multiplied by `A[0,0] = 2`. So `bar_B[0,0] = A[0,0]·G[0,0] = 2·1 = 2`.
11. `B[0,1]`: `A[0,0]·G[0,1] = 2·(−2) = −4`. `B[0,2]`: `2·3 = 6`.
12. `B[1,0]`: `A[0,1]·G[0,0] = (−1)·1 = −1`. `B[1,1]`: `(−1)·(−2) = 2`. `B[1,2]`: `(−1)·3 = −3`.
13. So `bar_B = [[2, −4, 6], [−1, 2, −3]]`. The pattern: column l of `A` paired with column j of `G`, summed over the row index i. That is `A.T @ G`.

The general statement, in the chapter's index letters: `bar_A[i,l] = Σ_j G[i,j]·B[l,j]` and `bar_B[l,j] = Σ_i A[i,l]·G[i,j]`.

**In Python, line by line.**

<!-- run:NN06-07 -->
```python
import numpy as np

A = np.array([[2.0, -1.0]])                           # shape (1, 2):  m = 1, k = 2
B = np.array([[1.0, 0.0, 2.0], [-1.0, 3.0, 1.0]])     # shape (2, 3):  k = 2, n = 3
G = np.array([[1.0, -2.0, 3.0]])                      # shape (1, 3):  the shape of C = A @ B
m, k = A.shape
n = B.shape[1]

C = A @ B
print("C = A @ B:", C.tolist(), " shape", C.shape)
print("phi = sum(G * C) =", float(np.sum(G * C)))

# Entry by entry. C[i, j] = sum over l of A[i, l] * B[l, j].
# The product A[i, l] * B[l, j] reaches phi with weight G[i, j].
bar_A = np.zeros((m, k))
bar_B = np.zeros((k, n))
for i in range(m):
    for l in range(k):
        for j in range(n):
            bar_A[i, l] += G[i, j] * B[l, j]          # coefficient of dA[i, l]
            bar_B[l, j] += A[i, l] * G[i, j]          # coefficient of dB[l, j]
print("loops    bar_A:", bar_A.tolist())
print("loops    bar_B:", bar_B.tolist())

one_A = G @ B.T
one_B = A.T @ G
print("one line bar_A = G @ B.T:", one_A.tolist(), f"  shapes {G.shape} @ {B.T.shape} -> {one_A.shape}")
print("one line bar_B = A.T @ G:", one_B.tolist(), f"  shapes {A.T.shape} @ {G.shape} -> {one_B.shape}")


# Outside check: nudge every entry of A and of B in phi.
def phi(A_value, B_value):
    return float(np.sum(G * (A_value @ B_value)))


h = 1e-6
nudged_A = np.zeros_like(A)
for index in np.ndindex(*A.shape):
    E = np.zeros_like(A)
    E[index] = h
    nudged_A[index] = (phi(A + E, B) - phi(A - E, B)) / (2 * h)
nudged_B = np.zeros_like(B)
for index in np.ndindex(*B.shape):
    E = np.zeros_like(B)
    E[index] = h
    nudged_B[index] = (phi(A, B + E) - phi(A, B - E)) / (2 * h)
print("nudged   bar_A:", np.round(nudged_A, 6).tolist())
print("nudged   bar_B:", np.round(nudged_B, 6).tolist())
```

<!-- out:NN06-07 -->
```text
C = A @ B: [[3.0, -3.0, 3.0]]  shape (1, 3)
phi = sum(G * C) = 18.0
loops    bar_A: [[7.0, -4.0]]
loops    bar_B: [[2.0, -4.0, 6.0], [-1.0, 2.0, -3.0]]
one line bar_A = G @ B.T: [[7.0, -4.0]]   shapes (1, 3) @ (3, 2) -> (1, 2)
one line bar_B = A.T @ G: [[2.0, -4.0, 6.0], [-1.0, 2.0, -3.0]]   shapes (2, 1) @ (1, 3) -> (2, 3)
nudged   bar_A: [[7.0, -4.0]]
nudged   bar_B: [[2.0, -4.0, 6.0], [-1.0, 2.0, -3.0]]
```

- `m, k = A.shape` unpacks the two axis lengths of `A`; `n = B.shape[1]` is the number of columns of `B`.
- The triple loop visits every product `A[i,l]·B[l,j]` that occurs in the forward computation. That one product contributes to `C[i,j]`, which has seed `G[i,j]`. So the coefficient of `A[i,l]` gains `G[i,j]·B[l,j]`, and the coefficient of `B[l,j]` gains `A[i,l]·G[i,j]`. These two `+=` lines are steps 5 to 13 above.
- `one_A = G @ B.T` and `one_B = A.T @ G` are the one-line forms. The printed shapes are the spoken check: `(1, 3) @ (3, 2) -> (1, 2)` and `(2, 1) @ (1, 3) -> (2, 3)`.
- `phi(A_value, B_value)` computes the scalar from the forward operation only. `np.ndindex(*A.shape)` visits every position of `A`; `E` is an array of zeros with `h` at that one position; the difference of `phi` at `A + E` and `A - E`, divided by `2*h`, is the nudged slope. Both nudged arrays agree with both rules.

The engine's `matmul` (lines 191 to 196 of `engine.py`) returns exactly this pair, `(g @ b.T, a.T @ g)`.

Now wrong formulas, first on the same nonsquare arrays, then on square ones.

<!-- run:NN06-08 -->
```python
import numpy as np

A = np.array([[2.0, -1.0]])
B = np.array([[1.0, 0.0, 2.0], [-1.0, 3.0, 1.0]])
G = np.array([[1.0, -2.0, 3.0]])

# Nonsquare shapes refuse most wrong formulas.
for name, attempt in (("B.T @ G", lambda: B.T @ G), ("G @ B", lambda: G @ B), ("G @ A.T", lambda: G @ A.T)):
    try:
        attempt()
        print(f"{name:8s} -> no error")
    except ValueError:
        print(f"{name:8s} -> ValueError: the inner sizes do not match")

# Square shapes refuse nothing. Every formula below has the right shape.
A2 = np.array([[1.0, 2.0], [3.0, 4.0]])
B2 = np.array([[0.0, 1.0], [5.0, -1.0]])
G2 = np.array([[1.0, 0.0], [2.0, -1.0]])


def phi(A_value, B_value):
    return float(np.sum(G2 * (A_value @ B_value)))


h = 1e-6
truth_A = np.zeros((2, 2))
for index in np.ndindex(2, 2):
    E = np.zeros((2, 2))
    E[index] = h
    truth_A[index] = round((phi(A2 + E, B2) - phi(A2 - E, B2)) / (2 * h), 6)
print()
print("nudged bar_A              :", truth_A.tolist())
print("G @ B.T (correct)         :", (G2 @ B2.T).tolist())
print("B.T @ G (wrong order)     :", (B2.T @ G2).tolist())
print("G @ B   (missing transpose):", (G2 @ B2).tolist())
print("G * B   (entrywise)       :", (G2 * B2).tolist())
```

<!-- out:NN06-08 -->
```text
B.T @ G  -> ValueError: the inner sizes do not match
G @ B    -> ValueError: the inner sizes do not match
G @ A.T  -> ValueError: the inner sizes do not match

nudged bar_A              : [[0.0, 5.0], [-1.0, 11.0]]
G @ B.T (correct)         : [[0.0, 5.0], [-1.0, 11.0]]
B.T @ G (wrong order)     : [[10.0, -5.0], [-1.0, 1.0]]
G @ B   (missing transpose): [[0.0, 1.0], [-5.0, 3.0]]
G * B   (entrywise)       : [[0.0, 0.0], [10.0, 1.0]]
```

- On the nonsquare arrays, `B.T @ G`, `G @ B` and `G @ A.T` all raise `ValueError`. Unequal m, k, n let the shapes reject them. `lambda: B.T @ G` wraps the expression in a small function so that it runs inside the `try`.
- On 2 by 2 arrays every formula runs and returns a 2 by 2 result. Only `G @ B.T` equals the nudged answer. Wrong order, a missing transpose, and an entrywise product all return other numbers with no message.

Reshape and transpose move entries to new positions. Their reverse rules move the sensitivities back. The engine has `transpose` for two-axis arrays only (line 185, reverse rule `g.T`) and has no `reshape`; the general forms below are additions.

<!-- run:NN06-09 -->
```python
import numpy as np

# Reshape: the same entries in the same reading order, with a new shape.
X = np.arange(6, dtype=np.float64).reshape(2, 3)
Y = X.reshape(3, 2)
G = np.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]])           # shape of Y
bar_X = G.reshape(X.shape)                                    # reverse: reshape back
print("X      ", X.tolist())
print("Y      ", Y.tolist())
print("bar_X  ", bar_X.tolist())
print("X[0, 2] became Y[1, 0]:", X[0, 2] == Y[1, 0], "  so bar_X[0, 2] must be G[1, 0]:", bar_X[0, 2] == G[1, 0])
print("adjoint identity:", float(np.sum(G * Y)), "=", float(np.sum(bar_X * X)))

# Transpose with an axis order.
T = np.arange(24, dtype=np.float64).reshape(2, 3, 4)
axes = (1, 2, 0)
Z = T.transpose(axes)                                         # Z[j, k, i] = T[i, j, k]
print()
print("T shape", T.shape, " axes", axes, " Z shape", Z.shape)
print("Z[2, 3, 1] == T[1, 2, 3]:", Z[2, 3, 1] == T[1, 2, 3])
inverse = tuple(int(a) for a in np.argsort(axes))
print("inverse permutation np.argsort(axes) =", inverse)
GZ = np.arange(24, dtype=np.float64).reshape(Z.shape) * 0.5   # some sensitivity with Z's shape
bar_T = GZ.transpose(inverse)
print("bar_T shape", bar_T.shape, "  adjoint identity:", float(np.sum(GZ * Z)), "=", float(np.sum(bar_T * T)))
print("applying the SAME axes again gives shape", GZ.transpose(axes).shape, "(not the shape of T)")

# When every axis has the same length, the wrong permutation raises nothing.
C = np.arange(8, dtype=np.float64).reshape(2, 2, 2)
GC = np.array([[[1.0, 0.0], [0.0, 0.0]], [[0.0, 3.0], [0.0, 0.0]]])
ZC = C.transpose(axes)
right, wrong = GC.transpose(inverse), GC.transpose(axes)
print("cube: sum(G*Z) =", float(np.sum(GC * ZC)), "  right:", float(np.sum(right * C)), "  wrong:", float(np.sum(wrong * C)))

# A dense layer that stores W as (H, D) and computes X @ W.T.
Xb = np.array([[1.0, 2.0, -1.0], [3.0, -2.0, 4.0]])           # (N, D) = (2, 3)
W = np.array([[2.0, -1.0, 1.0], [0.0, 1.0, 1.0]])             # (H, D) = (2, 3)
GP = np.array([[1.0, 0.0], [-1.0, 2.0]])                      # (N, H) = (2, 2)
to_transpose_node = Xb.T @ GP                                 # matmul rule for the right operand: (D, H)
bar_W = to_transpose_node.T                                   # transpose rule: (H, D)
print()
print("X.T @ G shape", to_transpose_node.shape, " then .T gives bar_W shape", bar_W.shape)
print("bar_W           :", bar_W.tolist())
print("G.T @ X directly:", (GP.T @ Xb).tolist())
```

<!-- out:NN06-09 -->
```text
X       [[0.0, 1.0, 2.0], [3.0, 4.0, 5.0]]
Y       [[0.0, 1.0], [2.0, 3.0], [4.0, 5.0]]
bar_X   [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]
X[0, 2] became Y[1, 0]: True   so bar_X[0, 2] must be G[1, 0]: True
adjoint identity: 70.0 = 70.0

T shape (2, 3, 4)  axes (1, 2, 0)  Z shape (3, 4, 2)
Z[2, 3, 1] == T[1, 2, 3]: True
inverse permutation np.argsort(axes) = (2, 0, 1)
bar_T shape (2, 3, 4)   adjoint identity: 1909.0 = 1909.0
applying the SAME axes again gives shape (4, 2, 3) (not the shape of T)
cube: sum(G*Z) = 18.0   right: 18.0   wrong: 9.0

X.T @ G shape (3, 2)  then .T gives bar_W shape (2, 3)
bar_W           : [[-2.0, 4.0, -5.0], [6.0, -4.0, 8.0]]
G.T @ X directly: [[-2.0, 4.0, -5.0], [6.0, -4.0, 8.0]]
```

- `X.reshape(3, 2)` keeps the six entries in the same reading order (row by row) and changes where the rows break. `X[0, 2]`, the third entry read, becomes `Y[1, 0]`. The reverse rule is `G.reshape(X.shape)`: the sensitivity of `Y[1, 0]` goes back to `X[0, 2]`.
- The line "adjoint identity: 70.0 = 70.0" compares `sum(G * Y)` with `sum(bar_X * X)`. Reshape is linear, so the identity can be tested with `X` itself as the direction.
- `T.transpose(axes)` with `axes = (1, 2, 0)` builds `Z` whose axis 0 is `T`'s axis 1, whose axis 1 is `T`'s axis 2, and whose axis 2 is `T`'s axis 0. The NumPy manual: "The i-th axis of the returned array will correspond to the axis numbered axes[i] of the input." So shape `(2, 3, 4)` becomes `(3, 4, 2)` and `Z[j, k, i] = T[i, j, k]`.
- The reverse rule uses the inverse permutation, `np.argsort(axes)`, here `(2, 0, 1)`. `argsort` returns the positions that put the entries in sorted order. In `(1, 2, 0)`, the original axis 0 is now at position 2, axis 1 at position 0, and axis 2 at position 1. Selecting the current axes in order `(2, 0, 1)` therefore restores original axis order `(0, 1, 2)`. The manual again: "Use transpose(a, argsort(axes)) to invert the transposition of tensors when using the axes keyword argument."
- Applying the same axes a second time gives shape `(4, 2, 3)`, not the shape of `T`. On a 2 by 2 by 2 cube the shapes cannot tell: the right rule reproduces `sum(G*Z) = 18`, and the wrong one gives 9.
- The last part is a dense layer that stores `W` with shape `(H, D)` and computes `X @ W.T`. Two rules in a row: the matmul rule for the right operand gives `X.T @ G` with shape `(D, H)`, which is the sensitivity of the node `W.T`; the transpose rule turns it into shape `(H, D)`. The result equals `G.T @ X` written directly.

**Picture.**

![Three rows of rectangles drawn to scale: A (2,3) times B (3,4) gives C (2,4); G (2,4) times B transpose (4,3) gives bar_A (2,3); A transpose (3,2) times G (2,4) gives bar_B (3,4)](../../figures/NN06_matmul_shapes.png)

*What to notice: in each row the height of the first rectangle is the height of the result and the width of the second is the width of the result. The width of the first always equals the height of the second: those are the inner sizes. With m = 2, k = 3, n = 4 all different, no other arrangement fits.*

![Four grids: A with one cell hatched, B with row 1 hatched, G with row 0 hatched, and bar_A with the cell at row 0 column 1 hatched and equal to 5](../../figures/NN06_matmul_entries.png)

*What to notice: this is the chapter's second worked example. The hatched cell `A[0,1]` multiplies the hatched row 1 of `B`, and the results land in row 0 of `C`, whose seeds are the hatched row 0 of `G`. Pair the two hatched rows entry by entry and add: 1·0 + (−1)·1 + 2·3 + 0·2 = 5, the hatched cell of `bar_A`.*

**Common mistake.** Checking a matrix-product rule on square matrices. The second half of the output of NN06-08 shows three wrong formulas returning plausible 2 by 2 arrays. A second mistake is to memorise "transpose the other one" without the order. Say the shapes instead: the result must have the parent's shape, and `G` must stand on the side where the parent stood (`A` was on the left, so in `bar_A` the other operand `B.T` goes on the right of `G`; `B` was on the right, so in `bar_B` the other operand `A.T` goes on the left of `G`).

**Why a researcher cares.** These two lines are the backward pass of every linear layer and every attention product. In `code/09_transformer_numpy_backprop.py`, `Linear.backward` has `self.grads["W"] += X.T @ dY` (line 152) and returns `dy @ self.params["W"].T` (line 155). `Attention.backward` applies the same rule to stacked matrices with `swapaxes(-1, -2)` as the transpose of the last two axes: `dV = A.swapaxes(-1,-2) @ dO` (line 249) and `dA = dO @ V.swapaxes(-1,-2)` (line 250). `split_heads` (lines 264 to 266) reshapes and then transposes. `merge_heads` (lines 269 to 271) applies the inverse transpose and then reshapes back. Each is the reverse rule of the other: undo the last operation first. The tutorial derives them in [chapter 15](../../../tutorial/15_backprop_by_hand.md), sections 15.4 (c), 15.7 and 15.8 (h). Lesson [062](../../lessons/07_scientific_python/062_broadcasting_reductions_and_matrix_derivatives.md) has the proof in "Derive the two-dimensional matrix-product gradients" and "The adjoint of a permutation is its inverse".

## Elementwise nonlinearities preserve the coordinate pattern

For an elementwise smooth function f, output entry i depends only on input entry i. Its differential is `dY_i=f'(X_i)dX_i`, so its reverse contribution is `G_i f'(X_i)`. There is no coordinate sum at this step. Exponential uses its recorded output Y as the local derivative; logarithm requires X_i>0 and uses `1/X_i`; tanh uses `1−Y_i²`. These multiply G entrywise and preserve the input shape. Their real derivative identities come from the preceding calculus sequence.

Binary cross-entropy is a smooth logit function `ell(z,y)=ln(1+exp(z))−yz` for a fixed target y. Differentiating the first term gives `exp(z)/(1+exp(z))`; hence `d ell/dz=sigmoid(z)−y`. The stable forward expression is `max(z,0)−yz+log1p(exp(−abs(z)))`, but its local derivative is supplied for the smooth whole function. We do not assign unrelated kink rules to max and absolute value and hope they cancel at zero.

The laboratory's loss primitive requires matching `(N,1)` arrays and binary targets. Targets are copied fixed data, not graph nodes receiving gradients. Its output contains one loss per example; a separate mean operation introduces the factor 1/N into the graph. Every subsequent reverse contribution already contains that factor. Summing bias contributions is required; averaging them again changes the differentiated objective.

### Step by step: rules that touch one entry at a time

This part slows down three ideas: (1) why an entrywise function has a reverse rule with no sum over any axis, (2) the four local slopes used most, (3) how the entrywise rule composes with a mean and with a shared bias without dividing twice.

An **elementwise** (entrywise) function applies the same one-number function to every entry: `Y[i] = f(X[i])`. Output entry i depends on input entry i and on no other.

**Say it aloud.**

- `Y = tanh(X)` is read "Y equals tanh of X, entry by entry". "tanh" is said "tanch" or "hyperbolic tangent".
- `bar_X = G * (1 − Y*Y)` is read "bar X equals G times one minus Y squared, entry by entry". The star here is the entrywise product, not the matrix product.
- `bar_X = G * exp(X)` is read "bar X equals G times e to the X"; `bar_X = G / X` is read "bar X equals G over X" (the rule for the natural logarithm, valid for positive X).
- `sigmoid(z) − y` is read "sigmoid of z minus y": the slope of the binary loss with respect to the logit `z`. A **logit** (chapter 04) is the unconstrained real number that enters a sigmoid: `sigmoid(z) = 1/(1 + e^(−z))` turns it into a probability between 0 and 1.

**How to think about it.**

1. Does each output entry depend on one input entry only? If yes, the reverse rule is "seed times local slope" at each position, and the shapes of `X`, `Y`, `G` and `bar_X` are all equal.
2. What is the local slope, and is it written with the input or with the stored output? For tanh it is `1 − Y²`, which uses the output already computed.
3. Is a sum needed anywhere? Only if a broadcast or a repeated use happened before or after. The entrywise rule itself never sums.

**By hand, every step.** `X = [[0.5, −1], [2, 0]]` and `G = [[1, 2], [−1, 0.5]]`, for `Y = tanh(X)`. Values are shown rounded to six decimal places; each product is computed from the unrounded slope.

1. Entry (1,1): `tanh(0) = 0`. Local slope `1 − 0² = 1`. Seed 0.5. So `bar_X[1,1] = 0.5·1 = 0.5`.
2. Entry (0,0): `tanh(0.5) = 0.462117`. Square: 0.213552. Local slope: `1 − 0.213552 = 0.786448`. Seed 1. So `bar_X[0,0] = 0.786448`.
3. Entry (0,1): `tanh(−1) = −0.761594`. Square: 0.580026. Local slope: 0.419974. Seed 2. So `bar_X[0,1] = 2·0.41997434… = 0.83994868… ≈ 0.839949`. (Doubling the rounded slope 0.419974 would give 0.839948: the rounding of the slope is doubled too.)
4. Entry (1,0): `tanh(2) = 0.964028`. Square: 0.929349. Local slope: 0.070651. Seed −1. So `bar_X[1,0] = −0.070651`.

Four entries, four separate multiplications. No entry's answer used another entry's numbers.

Now a mean of binary losses over N = 3 examples, with logits `z = (2, −1, 0)` and targets `y = (1, 0, 1)`.

5. The mean's reverse rule gives each of the three losses the sensitivity `1/3`.
6. The loss's reverse rule multiplies by `sigmoid(z) − y`, entry by entry. `sigmoid(2) = 0.880797`, minus 1 is −0.119203, times 1/3 is −0.039734.
7. `sigmoid(−1) = 0.268941`, minus 0 is 0.268941, times 1/3 is 0.089647.
8. `sigmoid(0) = 0.5`, minus 1 is −0.5, times 1/3 is −0.166667.
9. If one bias `b` was added to all three logits, its sensitivity is the sum of the three: `−0.039734 + 0.089647 − 0.166667 = −0.116754`. The `1/3` is already inside each term. Taking a mean here would divide by 3 a second time.

**In Python, line by line.**

<!-- run:NN06-10 -->
```python
import numpy as np

X = np.array([[0.5, -1.0], [2.0, 0.0]])
G = np.array([[1.0, 2.0], [-1.0, 0.5]])

Y = np.tanh(X)
bar_X = G * (1.0 - Y * Y)                    # entry by entry: no sum over any axis
print("tanh    bar_X:", np.round(bar_X, 6).tolist(), " shape", bar_X.shape)

h = 1e-6
nudged = np.zeros_like(X)
for index in np.ndindex(*X.shape):
    E = np.zeros_like(X)
    E[index] = h
    nudged[index] = (np.sum(G * np.tanh(X + E)) - np.sum(G * np.tanh(X - E))) / (2 * h)
print("tanh   nudged:", np.round(nudged, 6).tolist())

E_ = np.exp(X)
print("exp     bar_X = G * Y            :", np.round(G * E_, 6).tolist())
positive = np.array([[0.5, 1.0], [2.0, 4.0]])
print("log     bar_X = G / X            :", (G / positive).tolist())
print("relu    bar_X = G * (X > 0)      :", (G * (X > 0)).tolist())

# Binary loss on a column of logits, then a mean over the examples.
z = np.array([[2.0], [-1.0], [0.0]])         # (N, 1) with N = 3
y = np.array([[1.0], [0.0], [1.0]])
losses = np.maximum(z, 0) - z * y + np.log1p(np.exp(-np.abs(z)))
sigmoid = 1.0 / (1.0 + np.exp(-z))
N = z.shape[0]
print()
print("losses       :", np.round(losses.ravel(), 6).tolist(), "  mean", round(float(losses.mean()), 6))
bar_losses = np.full((N, 1), 1.0 / N)        # reverse of the mean: every member gets seed / N
bar_z = bar_losses * (sigmoid - y)           # reverse of the loss primitive: entrywise
print("bar_z        :", np.round(bar_z.ravel(), 6).tolist())

# A shared bias added to every logit: z = s + b with b of shape (1, 1).
s, b = z - 0.25, np.array([[0.25]])


def mean_loss(b_value):
    zz = s + b_value
    return float(np.mean(np.maximum(zz, 0) - zz * y + np.log1p(np.exp(-np.abs(zz)))))


print("bar_b, sum of bar_z      :", round(float(bar_z.sum()), 6))
print("bar_b, averaged AGAIN    :", round(float(bar_z.mean()), 6), " (wrong: divides by N twice)")
print("bar_b, nudged            :", round((mean_loss(b + h) - mean_loss(b - h)) / (2 * h), 6))
```

<!-- out:NN06-10 -->
```text
tanh    bar_X: [[0.786448, 0.839949], [-0.070651, 0.5]]  shape (2, 2)
tanh   nudged: [[0.786448, 0.839949], [-0.070651, 0.5]]
exp     bar_X = G * Y            : [[1.648721, 0.735759], [-7.389056, 0.5]]
log     bar_X = G / X            : [[2.0, 2.0], [-0.5, 0.125]]
relu    bar_X = G * (X > 0)      : [[1.0, 0.0], [-1.0, 0.0]]

losses       : [0.126928, 0.313262, 0.693147]   mean 0.377779
bar_z        : [-0.039734, 0.089647, -0.166667]
bar_b, sum of bar_z      : -0.116754
bar_b, averaged AGAIN    : -0.038918  (wrong: divides by N twice)
bar_b, nudged            : -0.116754
```

- `bar_X = G * (1.0 - Y * Y)` is the whole tanh rule. It mirrors `tanh` in the engine (line 143 of `engine.py`), which stores the output and uses it in the reverse rule.
- The nudging loop checks all four entries against `sum(G * tanh(X))`.
- The next three lines print the rules for `exp` (slope is the output itself), `log` (slope `1/X`, shown on a positive array) and ReLU, `ReLU(x) = max(x, 0)` (defined in chapter 05): slope 1 where `X > 0` and 0 where `X < 0`. `X > 0` is an array of `True`/`False` that multiplies as 1/0. At `X = 0` ReLU has no derivative (slope 0 from the left, 1 from the right), and the mask `X > 0` puts 0 there by **convention**. This `X` has a zero at position (1, 1), so the printed 0.0 in that position is the convention, not a slope: a central difference there gives `((0 + h) − 0)/(2h) = 0.5`, times `G[1, 1] = 0.5`, which is 0.25. The engine has `exp` (line 148) and `log` (line 152); ReLU is in the transformer code, not in this engine.
- `losses` is the stable formula `max(z, 0) − z·y + log1p(exp(−|z|))` for the binary loss on logits, from the engine's `binary_loss` (lines 198 to 209).
- `bar_losses = np.full((N, 1), 1.0 / N)` is the reverse of the mean: an array of shape `(3, 1)` filled with `1/3`.
- `bar_z = bar_losses * (sigmoid - y)` is the entrywise rule; its values are steps 6 to 8.
- The last three lines: the sum of `bar_z` equals the nudged slope of the mean loss with respect to a shared bias. The mean of `bar_z` is three times too small.

**Picture.** This section's picture is a table, because the point is a pattern across rules: which rules add things up and which do not.

| Forward operation | What one input entry affects | Reverse rule | Any sum? |
|---|---|---|---|
| `Y = tanh(X)` | one output entry | `G * (1 − Y*Y)` | no |
| `Y = exp(X)` | one output entry | `G * Y` | no |
| `Y = log(X)` | one output entry | `G / X` | no |
| `Y = X + b`, `b` broadcast | `b[j]` affects a whole column | `G.sum(axis=0)` | yes, over the broadcast axis |
| `Y = X.sum(axis=1)` | `X[i,j]` affects one output | copy `g[i]` to the row | no (a copy) |
| `C = A @ B` | `A[i,l]` affects row i of `C` | `G @ B.T` | yes, inside the product |

*What to notice: a sum appears in a reverse rule exactly when one input entry reached several output entries.*

**Common mistake.** Averaging twice. After `loss = mean(...)`, the factor `1/N` is already in every sensitivity that flows back. A bias gradient written as `bar_z.mean()` gives −0.038918 in the output above, against the nudged −0.116754. The symptom in training is a bias that learns N times too slowly, which no shape check can see.

**Why a researcher cares.** Every activation function in a network uses this rule, and it is the cheapest part of a backward pass: one multiplication per entry. In the transformer code the ReLU rule is a mask of the positions that were positive in the forward pass ([section 8.11 of the walk-through](../../../tutorial/00_transformer_line_by_line_8_backward_pass_part_1.md); section 15.4 (d) of [chapter 15](../../../tutorial/15_backprop_by_hand.md)). Softmax is not elementwise: each output depends on every input of its row, which is why it has its own derivation in section 15.6.

## Shared parents need accumulation after each local pullback

An array-valued node replaces many scalar tape records with one value array and an operation rule. It does not change the chain rule. Each operation records its ordered parent occurrences and enough forward information to apply its pullback. Before propagation, allocate one zero array of each node's own shape. Assign the output seed. Process ancestors in reverse topological order, so every contribution from later uses of a node has arrived before processing that node's rule.

For each parent occurrence, compute its contribution and add it into the parent's buffer. “Topological” means every parent precedes the operation that uses it; reverse order therefore visits children before parents. Discovering each ancestor once avoids duplicate work. It must not remove repeated argument slots inside an operation. In `q=x*x`, both multiplication arguments are x: their contributions are `G*x` and `G*x`, even if an ancestor-discovery set holds x only once.

Now let `L=sum(q+q+x)`. For a vector x, the reverse seed of L is scalar one. The sum distributes ones, and the two uses of q accumulate to two at every coordinate of q. Its two multiplication slots then contribute two copies of `2*x`; the direct x route contributes one. Thus `bar_x=4*x+1`. Replacing accumulation with assignment can lose either repeated slots or an entirely separate route through the graph.

Identity belongs to the node, not to an equality comparison of arrays. Two calls creating leaves from equal arrays create independent variables. Reusing one handle across a batch means one shared parameter receives all examples' contributions. Creating a separate equal-valued weight leaf for every example represents a different parameterization unless those leaves are explicitly tied by another modeled map.

Graph bookkeeping scales with nodes and dependency occurrences, but array kernels also cost work. For an ordinary dense `(m,k) @ (k,n)` calculation, the mathematical summations contain mkn scalar products. Two reverse matrix products have corresponding arithmetic costs. One array node is therefore not a constant-cost computation merely because its graph record is small. The engine avoids materializing the full Jacobian; it still stores forward values and allocates shape-matched adjoints.

### Step by step: adding contributions, looking up rows twice, and counting the cost

This part slows down four ideas: (1) why the adjoint of a node that is used several times is a sum of contributions, on the chapter's fourth example, (2) a small array tape that does this, (3) row lookup with a repeated index, whose reverse rule is called scatter-add, (4) the cost of reverse mode against forward mode when the output is one loss number.

A **tape** is the list of operations in the order they ran. Each record holds the output value, the handles (list positions) of its parents, and a **pullback**: a small function that takes the sensitivity of the output and returns one contribution for each parent. The scalar version was built in [chapter 05](05_building_a_scalar_autodiff_engine.md); here every value is an array.

**Say it aloud.**

- `bar_X += contribution` is read "add the contribution into bar X". `a += b` means "replace a by a plus b".
- "Unbroadcast, then accumulate" is the order for a parent that was both broadcast and shared: first sum one use's sensitivity down to the parent's shape, then add it to what the parent already has.
- `Y = W[ids]` is read "Y equals W indexed by ids": row r of `Y` is row `ids[r]` of `W`. This is a **gather** (row lookup).
- `np.add.at(bar_W, ids, G)` is read "add G into bar W at the rows ids, once per occurrence". This is the **scatter-add**.
- "`O(V + E)`" is read "order V plus E": the graph bookkeeping (visiting each node once and each parent link once) grows in proportion to the number of nodes V plus the number of parent links E. For an array tape this is not the whole work: each node's rule also costs arithmetic that depends on the array sizes, for example `m·k·n` multiplications for an `(m, k) @ (k, n)` product, as the original text says above. Only when every node is a scalar operation, as in chapter 05, is the total work `O(V + E)`.

**How to think about it.**

1. How many times is each node used, and by whom? Each use gives one contribution. Two slots of the same operation (as in `x * x`) are two uses.
2. Has every user of a node been processed before the node's own pullback runs? Walking the tape from the end to the start guarantees it, because a node is always recorded before its users.
3. Does an index appear more than once in a lookup? Then the reverse rule must add once per occurrence.
4. How many numbers do I want derivatives of (outputs), and with respect to how many (inputs)? One output and many inputs is the case reverse mode is built for.

**By hand, every step.** The chapter's fourth example, with `x = (1, −2)`:

```text
node 0: x      = (1, -2)
node 1: q      = x * x    = (1, 4)       both slots are x
node 2: qq     = q + q    = (2, 8)       both slots are q
node 3: total  = qq + x   = (3, 6)       x is used again, directly
node 4: loss   = sum(total) = 9          shape ()
```

Backward, from node 4 down, with seed 1. All adjoints start at zero.

1. Node 4, `loss = sum(total)`: every member receives the seed. `bar_total = (1, 1)`.
2. Node 3, `total = qq + x`: addition passes the sensitivity to both parents. `bar_qq = (1, 1)`. `bar_x = (0, 0) + (1, 1) = (1, 1)`.
3. Node 2, `qq = q + q`: two slots, both `q`. First slot: `bar_q = (0, 0) + (1, 1) = (1, 1)`. Second slot: `bar_q = (1, 1) + (1, 1) = (2, 2)`.
4. Node 1, `q = x * x`: two slots, both `x`. Each slot contributes "sensitivity times the other operand": `(2, 2) * (1, −2) = (2, −4)`. First slot: `bar_x = (1, 1) + (2, −4) = (3, −3)`. Second slot: `bar_x = (3, −3) + (2, −4) = (5, −7)`.
5. Check with ordinary calculus: the loss is the sum over entries of `2x² + x`, with derivative `4x + 1`. At 1 that is 5; at −2 that is −7.

If step 4 had replaced `bar_x` in place of adding, the result would be the last contribution alone, `(2, −4)`. (The `overwrite` control in the snippet below replaces at every node, steps 2 and 3 included, and ends at a different wrong answer, `(1, −2)`; its explanation follows the snippet.)

Row lookup, by hand. `W` has 4 rows of 2 numbers; `ids = (2, 0, 2)`; the sensitivity of `Y = W[ids]` is `G = [[1, 10], [2, 20], [3, 30]]`.

6. Output row 0 read `W[2]`: add `(1, 10)` into `bar_W[2]`.
7. Output row 1 read `W[0]`: add `(2, 20)` into `bar_W[0]`.
8. Output row 2 read `W[2]` again: add `(3, 30)` into `bar_W[2]`, which becomes `(4, 40)`.
9. Rows 1 and 3 were never read: they stay `(0, 0)`.

This is the broadcasting rule of the earlier section once more: the map from output positions to source positions is `rho(r) = ids[r]`, and the reverse rule adds over all outputs that share a source.

**In Python, line by line.** A small array tape, in the style of the engine's `Tape` (`engine.py`, `_append` at line 101, `_binary` at line 117, `backward` at lines 211 to 254). It has only `leaf`, `add`, `mul` and `sum`, and a switch `overwrite` that plants the bug as a control.

<!-- run:NN06-11 -->
```python
import numpy as np


def unbroadcast(gradient, shape):
    while gradient.ndim > len(shape):
        gradient = np.sum(gradient, axis=0)
    for axis, size in enumerate(shape):
        if size == 1 and gradient.shape[axis] != 1:
            gradient = np.sum(gradient, axis=axis, keepdims=True)
    return gradient


class Tape:
    """A small array tape. Each record is (value, parent handles, pullback)."""

    def __init__(self):
        self.records = []

    def _append(self, value, parents=(), pullback=None):
        snapshot = np.array(value, dtype=np.float64)          # an owned copy of the values
        snapshot.flags.writeable = False
        self.records.append((snapshot, parents, pullback))
        return len(self.records) - 1                          # the handle

    def leaf(self, value):
        return self._append(value)

    def value(self, node):
        return self.records[node][0].copy()

    def add(self, left, right):
        a, b = self.records[left][0], self.records[right][0]
        return self._append(a + b, (left, right), lambda g: (unbroadcast(g, a.shape), unbroadcast(g, b.shape)))

    def mul(self, left, right):
        a, b = self.records[left][0], self.records[right][0]
        return self._append(a * b, (left, right),
                            lambda g: (unbroadcast(g * b, a.shape), unbroadcast(g * a, b.shape)))

    def sum(self, node):
        a = self.records[node][0]
        return self._append(a.sum(), (node,), lambda g: (np.broadcast_to(g, a.shape),))

    def backward(self, output, seed=1.0, overwrite=False, show=False):
        adjoints = [np.zeros_like(value) for value, _, _ in self.records]
        adjoints[output] = np.array(seed, dtype=np.float64)
        for index in range(len(self.records) - 1, -1, -1):
            value, parents, pullback = self.records[index]
            if not parents:
                continue
            for parent, contribution in zip(parents, pullback(adjoints[index])):
                if overwrite:
                    adjoints[parent] = np.array(contribution, dtype=np.float64)     # BUG, for the control
                else:
                    adjoints[parent] = adjoints[parent] + contribution              # accumulate
                if show:
                    print(f"  node {index} -> parent {parent}: contribution {np.asarray(contribution).tolist()}"
                          f"   adjoint of {parent} is now {adjoints[parent].tolist()}")
        return adjoints


t = Tape()
source = np.array([1.0, -2.0])
x = t.leaf(source)
q = t.mul(x, x)                      # node 1: both slots are x
qq = t.add(q, q)                     # node 2: both slots are q
total = t.add(qq, x)                 # node 3: a second, direct use of x
loss = t.sum(total)                  # node 4: shape ()
source[:] = 99.0                     # the caller overwrites its own array after recording

print("recorded input", t.value(x).tolist(), "  loss", t.value(loss).item())
first = t.backward(loss, show=True)
second = t.backward(loss, seed=2.0)
print("first gradient ", first[x].tolist())
print("second gradient", second[x].tolist())
first[x][:] = 0.0
print("fresh gradient ", t.backward(loss)[x].tolist())
print("with overwrite ", t.backward(loss, overwrite=True)[x].tolist(), " <- the control: wrong")
```

<!-- out:NN06-11 -->
```text
recorded input [1.0, -2.0]   loss 9.0
  node 4 -> parent 3: contribution [1.0, 1.0]   adjoint of 3 is now [1.0, 1.0]
  node 3 -> parent 2: contribution [1.0, 1.0]   adjoint of 2 is now [1.0, 1.0]
  node 3 -> parent 0: contribution [1.0, 1.0]   adjoint of 0 is now [1.0, 1.0]
  node 2 -> parent 1: contribution [1.0, 1.0]   adjoint of 1 is now [1.0, 1.0]
  node 2 -> parent 1: contribution [1.0, 1.0]   adjoint of 1 is now [2.0, 2.0]
  node 1 -> parent 0: contribution [2.0, -4.0]   adjoint of 0 is now [3.0, -3.0]
  node 1 -> parent 0: contribution [2.0, -4.0]   adjoint of 0 is now [5.0, -7.0]
first gradient  [5.0, -7.0]
second gradient [10.0, -14.0]
fresh gradient  [5.0, -7.0]
with overwrite  [1.0, -2.0]  <- the control: wrong
```

- `self.records = []` is the tape. `_append` makes `snapshot`, a private float64 copy of the value, marks it read-only with `snapshot.flags.writeable = False`, appends the record and returns `len(self.records) - 1`, the handle of the new record.
- `add` and `mul` read the parents' stored values `a` and `b`, record the result, and store a pullback written with `lambda g: (..., ...)`: a function of the output's sensitivity `g` that returns a tuple with one contribution per parent. `unbroadcast` brings each contribution to its parent's shape.
- `sum` records `a.sum()` and a pullback that broadcasts the sensitivity to the shape of `a`. The trailing comma in `(np.broadcast_to(g, a.shape),)` makes a one-item tuple.
- `backward` creates a fresh list of zero adjoints on every call, sets the output's adjoint to the seed, and walks the indices from last to first with `range(len(self.records) - 1, -1, -1)`.
- `if not parents: continue` skips leaves. For each other record, `pullback(adjoints[index])` returns the contributions, and `zip(parents, ...)` pairs each with its parent.
- `adjoints[parent] = adjoints[parent] + contribution` is the accumulation. It builds a new array, so an adjoint never shares memory with a contribution or with any other buffer. Written in place as `adjoints[parent] += contribution` it would also work here, because every adjoint starts as its own writable array from `np.zeros_like` and `+=` only reads the contribution (the run gives the same output). What must not happen is to store a contribution itself as the accumulator, for example `adjoints[parent] = contribution` for the first use: the contribution from `sum` is a read-only view made by `np.broadcast_to`, and a later `+=` into it raises `ValueError: output array is read-only` (the next section shows this error); a writable contribution would be changed in place, together with every array that shares its memory.
- In the run, `source[:] = 99.0` overwrites the caller's own array after recording. The recorded input still prints `[1.0, -2.0]`: the tape owns its copy.
- The seven printed "node ... -> parent ..." lines are steps 1 to 4 above. The first gradient is `(5, −7)`. A second call with seed 2 gives exactly twice that, `(10, −14)`, not three times: calls do not add to each other in this design. After the caller zeroes the returned array, a fresh call still returns `(5, −7)`.
- With `overwrite=True` the result is `(1, −2)`. It is not the last contribution of the correct trace, `(2, −4)`, because the bug acts at every node, not only at x. At node 2 (`qq = q + q`) the second use of q overwrites the first, so `bar_q` stays `(1, 1)` in place of `(2, 2)`. At node 1 (`q = x * x`) each slot then sends `(1, 1) * (1, −2) = (1, −2)`, and each overwrites what x had, including the direct `(1, 1)` from node 3. The final value is that one halved contribution.

Row lookup with a repeated index. The engine has no indexing operation; this is an addition, and it is the rule used by every embedding table.

<!-- run:NN06-12 -->
```python
import numpy as np

W = np.arange(8, dtype=np.float64).reshape(4, 2)       # a table with 4 rows (think: 4 tokens, 2 numbers each)
ids = np.array([2, 0, 2])                              # row 2 is looked up twice
Y = W[ids]                                             # shape (3, 2): Y[r] = W[ids[r]]
G = np.array([[1.0, 10.0], [2.0, 20.0], [3.0, 30.0]])  # sensitivity of Y, shape (3, 2)
print("Y = W[ids]:", Y.tolist())

# Reverse rule by loops: output row r read table row ids[r].
bar_W = np.zeros_like(W)
for r in range(len(ids)):
    bar_W[ids[r]] += G[r]
    print(f"output row {r} used W[{ids[r]}]: add {G[r].tolist()}   bar_W = {bar_W.tolist()}")

scatter = np.zeros_like(W)
np.add.at(scatter, ids, G)                             # scatter-add: one addition per occurrence
print("np.add.at        :", scatter.tolist())

buffered = np.zeros_like(W)
buffered[ids] += G                                     # WRONG for repeated indices
print("bar[ids] += G    :", buffered.tolist(), " <- row 2 received only the last contribution")

one_hot = np.zeros((len(ids), W.shape[0]))
one_hot[np.arange(len(ids)), ids] = 1.0                # Y = one_hot @ W, so bar_W = one_hot.T @ G
print("one_hot.T @ G    :", (one_hot.T @ G).tolist())


def phi(W_value):
    return float(np.sum(G * W_value[ids]))


h = 1e-6
nudged = np.zeros_like(W)
for index in np.ndindex(*W.shape):
    E = np.zeros_like(W)
    E[index] = h
    nudged[index] = (phi(W + E) - phi(W - E)) / (2 * h)
print("nudged           :", np.round(nudged, 6).tolist())
```

<!-- out:NN06-12 -->
```text
Y = W[ids]: [[4.0, 5.0], [0.0, 1.0], [4.0, 5.0]]
output row 0 used W[2]: add [1.0, 10.0]   bar_W = [[0.0, 0.0], [0.0, 0.0], [1.0, 10.0], [0.0, 0.0]]
output row 1 used W[0]: add [2.0, 20.0]   bar_W = [[2.0, 20.0], [0.0, 0.0], [1.0, 10.0], [0.0, 0.0]]
output row 2 used W[2]: add [3.0, 30.0]   bar_W = [[2.0, 20.0], [0.0, 0.0], [4.0, 40.0], [0.0, 0.0]]
np.add.at        : [[2.0, 20.0], [0.0, 0.0], [4.0, 40.0], [0.0, 0.0]]
bar[ids] += G    : [[2.0, 20.0], [0.0, 0.0], [3.0, 30.0], [0.0, 0.0]]  <- row 2 received only the last contribution
one_hot.T @ G    : [[2.0, 20.0], [0.0, 0.0], [4.0, 40.0], [0.0, 0.0]]
nudged           : [[2.0, 20.0], [0.0, 0.0], [4.0, 40.0], [0.0, 0.0]]
```

- `W[ids]` with `ids = np.array([2, 0, 2])` builds a `(3, 2)` array from rows 2, 0 and 2 of `W`.
- The loop is steps 6 to 8: `bar_W[ids[r]] += G[r]` adds one output row's sensitivity into the table row it read.
- `np.add.at(scatter, ids, G)` does the same in one call. The NumPy manual describes `ufunc.at` as an "unbuffered in place operation" and says "results are accumulated for elements that are indexed more than once".
- `buffered[ids] += G` looks the same and is wrong: row 2 holds `(3, 30)`, the last contribution only. The same manual page gives the reason in its own example: "a[[0,0]] += 1 will only increment the first element once because of buffering, whereas add.at(a, [0,0], 1) will increment the first element twice."
- `one_hot` is a `(3, 4)` array with a single 1 in each row, at column `ids[r]`. Then `Y = one_hot @ W`, and the matrix-product rule gives `bar_W = one_hot.T @ G`: the same answer, which shows that scatter-add is the matmul rule in a cheaper form.
- The nudged check agrees with the scatter-add.

Now the cost. The snippet counts scalar multiplications for a two-layer network with a scalar loss, in two ways: reverse mode (one value pass, one backward pass, all gradients) and forward mode (one pass per parameter, each giving one directional derivative).

<!-- run:NN06-13 -->
```python
import numpy as np

count = 0          # scalar multiplications performed, by a simple model of each array operation


def mm(a, b):
    """Matrix product, counting m*k*n scalar multiplications."""
    global count
    count += a.shape[0] * a.shape[1] * b.shape[1]
    return a @ b


def em(a, b):
    """Entrywise product, counting one multiplication per output entry."""
    global count
    out = a * b
    count += out.size
    return out


def forward(X, y, W1, b1, w2, b2):
    P = mm(X, W1.T) + b1                 # (N, H)
    A = np.tanh(P)                       # (N, H)
    z = mm(A, w2) + b2                   # (N, 1)
    r = z - y
    return float(np.sum(em(r, r)) / (2 * len(X))), (P, A, z, r)


def reverse_gradient(X, y, W1, b1, w2, b2):
    """One forward pass, then ONE reverse pass: every parameter gradient."""
    loss, (P, A, z, r) = forward(X, y, W1, b1, w2, b2)
    gz = r / len(X)                      # (N, 1)
    g_w2 = mm(A.T, gz)                   # (H, 1)
    g_b2 = gz.sum(axis=0, keepdims=True)
    gA = mm(gz, w2.T)                    # (N, H)
    gP = em(gA, 1.0 - em(A, A))          # (N, H)
    g_W1 = mm(gP.T, X)                   # (H, D)
    g_b1 = gP.sum(axis=0, keepdims=True)
    return np.concatenate([g_W1.ravel(), g_b1.ravel(), g_w2.ravel(), g_b2.ravel()])


def forward_directional(X, y, W1, b1, w2, b2, dW1, db1, dw2, db2):
    """One forward pass that carries ONE input direction: one number, the directional derivative."""
    loss, (P, A, z, r) = forward(X, y, W1, b1, w2, b2)
    dP = mm(X, dW1.T) + db1
    dA = em(1.0 - em(A, A), dP)
    dz = mm(dA, w2) + mm(A, dw2) + db2
    return float(np.sum(em(r, dz)) / len(X))


def forward_gradient(X, y, W1, b1, w2, b2):
    """The same gradient by forward mode: one directional pass per parameter."""
    shapes = [W1.shape, b1.shape, w2.shape, b2.shape]
    sizes = [int(np.prod(s)) for s in shapes]
    P = sum(sizes)
    gradient = np.zeros(P)
    for index in range(P):
        basis = np.zeros(P)
        basis[index] = 1.0
        parts, start = [], 0
        for shape, size in zip(shapes, sizes):
            parts.append(basis[start:start + size].reshape(shape))
            start += size
        gradient[index] = forward_directional(X, y, W1, b1, w2, b2, *parts)
    return gradient


rng = np.random.default_rng(0)
print("   D    H    N   parameters   one value pass   reverse (all gradients)   forward mode (all gradients)   ratio")
for D, H, N in ((3, 4, 5), (3, 16, 5), (3, 64, 5), (10, 64, 5)):
    X, y = rng.standard_normal((N, D)), rng.standard_normal((N, 1))
    W1, b1 = rng.standard_normal((H, D)), rng.standard_normal((1, H))
    w2, b2 = rng.standard_normal((H, 1)), rng.standard_normal((1, 1))
    count = 0
    forward(X, y, W1, b1, w2, b2)
    value_cost = count
    count = 0
    g_reverse = reverse_gradient(X, y, W1, b1, w2, b2)
    reverse_cost = count
    count = 0
    g_forward = forward_gradient(X, y, W1, b1, w2, b2)
    forward_cost = count
    assert np.allclose(g_reverse, g_forward, rtol=1e-12, atol=1e-12)
    P = g_reverse.size
    print(f"{D:4d} {H:4d} {N:4d} {P:12d} {value_cost:16d} {reverse_cost:25d} {forward_cost:30d} {forward_cost / reverse_cost:7.1f}")
print("the two gradients agreed in every row (checked with np.allclose at 1e-12)")
```

<!-- out:NN06-13 -->
```text
   D    H    N   parameters   one value pass   reverse (all gradients)   forward mode (all gradients)   ratio
   3    4    5           21               85                       225                           4830    21.5
   3   16    5           81              325                       885                          72090    81.5
   3   64    5          321             1285                      3525                        1133130   321.5
  10   64    5          769             3525                      8005                        6159690   769.5
the two gradients agreed in every row (checked with np.allclose at 1e-12)
```

- `mm(a, b)` performs `a @ b` and adds `m·k·n` to the global counter `count`: an `(m, k)` times `(k, n)` product does k multiplications for each of its m·n entries. `em(a, b)` performs an entrywise product and adds one per output entry. Additions, `tanh` and the bias sums are not counted; the model counts multiplications only.
- `forward` is the value pass. For D = 3, H = 4, N = 5 it costs `N·D·H` (60) for `X @ W1.T`, `N·H` (20) for `A @ w2` and N (5) for `r*r`: 85.
- `reverse_gradient` runs `forward` once and then five counted operations: `A.T @ gz` (20), `gz @ w2.T` (20), `A*A` (20), the product with `gA` (20), and `gP.T @ X` (60): 140 more, 225 in total, and it returns all 21 parameter derivatives.
- `forward_directional` runs `forward` and then carries one input direction through: 145 more multiplications, 230 in total, and it returns one number.
- `forward_gradient` calls it once per parameter, with a direction that is 1 at that parameter and 0 elsewhere: 21 times 230 = 4830.
- The `assert` confirms that both methods computed the same gradient. The last column is the ratio of the two costs: it grows with the number of parameters (21.5, 81.5, 321.5, 769.5), while reverse mode stays under three value passes in every row (225/85 ≈ 2.6, rounded to one decimal place).

The general statement is in the survey by Baydin and co-authors (section 3.2): for a function from n inputs to m outputs, "the time it takes to calculate the m × n Jacobian by the forward mode is n c ops(f), whereas the same computation can be done via reverse mode in m c ops(f), where c is a constant guaranteed to be c < 6 and typically c ∼ [2, 3]". `ops(f)`, read "operations of f", counts the operations needed to evaluate f once without derivatives. The factor c accounts for the extra work of propagating derivatives per directional or reverse pass; n and m count the passes needed for all Jacobian entries. A loss has m = 1. The price of reverse mode is memory: the same survey says the storage grows "(in the worst case) in proportion to the number of operations in the evaluated function", because the forward values must be kept for the backward pass.

**Picture.**

![Left: a 4-row table W with row 2 hatched, read twice into a 3-row output Y. Right: the 3-row sensitivity G, with rows 0 and 2 both pointing into row 2 of bar_W, which holds 4 and 40](../../figures/NN06_scatter_add.png)

*What to notice: on the left two arrows leave row 2 of `W`. On the right two arrows arrive at row 2 of `bar_W`, and their values are added: (1, 10) + (3, 30) = (4, 40). Rows of `W` that were never read keep a zero gradient.*

![A log-log plot with three lines against the number of parameters: one value pass (lowest), reverse mode (a little above it, approximately parallel) and forward mode (far above, steeper)](../../figures/NN06_forward_vs_reverse.png)

*What to notice: with D = 3 and N = 5 fixed, the reverse-mode line is approximately parallel to the value-pass line. Its cost stays a small multiple of the value cost, but the ratio is not constant: the count is `(55H + 5)/(20H + 5)`, about 2.64706 at H = 4 and 2.74319 at H = 64, approaching 2.75 as H grows. The forward-mode line is steeper: every added parameter adds another pass. At 321 parameters the gap is already a factor of about 320.*

**Common mistake.** Writing `bar[ids] += G` for a lookup with repeated indices. The output of NN06-12 shows it keeping only the last contribution for the repeated row, with no error. The same mistake at the level of a whole graph is assignment in place of `+=` for a node with two users: the `overwrite` control above returns `(1, −2)` in place of `(5, −7)`.

**Why a researcher cares.** In `code/09_transformer_numpy_backprop.py`, `Embedding.backward` is one line, `np.add.at(self.grads["W"], self.ids, dout)` (line 83): a token that occurs five times in a batch receives five contributions. The module docstring (lines 32 to 35) states the contract "backward() must ADD into self.grads", and the tied output layer shares the embedding matrix (line 418), so that matrix collects from two places in the graph. The query, key and value projections share one input, so `MultiHeadSelfAttention.backward` adds their three input gradients (lines 295 to 298). Residual connections combine a direct contribution with a branch contribution in `Block.backward` (lines 342 and 344). Both require addition, but the graph routes differ. See sections 15.2, 15.3 (a) and 15.8 (i) of [chapter 15](../../../tutorial/15_backprop_by_hand.md) and [section 8.8 of the walk-through](../../../tutorial/00_transformer_line_by_line_8_backward_pass_part_1.md). The cost count is the reason training uses reverse mode at all: lesson [046](../../lessons/05_calculus/046_multivariable_chain_rule_and_reverse_mode.md), section "Work and storage depend on the requested derivative", and [the automatic-differentiation document](../../documents/01_automatic_differentiation/TUTORIAL.md), sections "JVPs and VJPs answer different questions" and "Count work and storage under an explicit model".

## Stored values, seeds, and backward calls have separate ownership

The [engine](array_autodiff/engine.py) exposes `Tape()`. A tape instance owns its nodes; a handle from another tape is an error. `t.leaf(array)` accepts a plain finite float64 ndarray and copies its values. `t.value(node)` returns a fresh writable copy for inspection. The graph's recorded values are internal snapshots. Caller input arrays may be noncontiguous or read-only because neither property changes their logical values. Ordinary graph operations receive node handles in their argument slots: to add the constant one, first create a scalar leaf containing one. The fixed target array supplied to `binary_loss` is the explicitly documented exception, because it is data outside the differentiated inputs.

This copying policy matters for multiplication. If x was recorded as two, `q=x*x` was evaluated as four and its local rule must use two. A later caller write changing the original input to seven must not turn that old backward result into fourteen. Updating a parameter means constructing a new computation at the updated value. There is no in-place parameter-update operation that refreshes descendants in the old tape.

Internal read-only arrays are a useful guard against accidental writes, but the public ownership promise depends on copying and on keeping internal storage private. NumPy's [`writeable` flag](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.flags.html) does not make all other aliases immutable. Likewise, [`broadcast_to`](https://numpy.org/doc/stable/reference/generated/numpy.broadcast_to.html) returns a read-only view that can reuse the same memory location for several logical entries. A reverse accumulator needs its own writable storage, not a broadcast view into somebody else's seed.

`t.backward(output, seed=None)` returns a fresh dictionary mapping tape node handles to fresh gradient arrays. Disconnected nodes have zero gradients. Omitting the seed is allowed only for shape `()`. A nonscalar output requires an exact-shape finite float64 array seed; it is not broadcast into the requested output shape. A scalar seed can instead be a finite nonboolean Python `int` or `float`, provided its conversion is representable. Shape `(1,)` still requires an array seed despite having only one entry.

Each call starts again from zeros. Calling backward twice with seed one returns two independent versions of the same mathematical result, subject to the same deterministic computation. A second seed of two doubles the mathematical sensitivities; it does not add that request onto the first result. Mutating a returned value or gradient array must not change a later call. Optimizer gradient accumulation across batches, if wanted, belongs to a separate caller-owned state with its own denominator policy.

The tape accepts finite real float64 arrays, not arbitrary dtypes, lists, Boolean arrays, complex arrays, or automatic casts. Nonfinite forward values, local-rule results, or accumulated contributions are failures. Finite inputs alone cannot guarantee representable outputs: exp can overflow, and log at a tiny positive representable argument can have an unrepresentably large reciprocal. These are representation limits; they do not refute the real derivative formulas. The public interface deliberately excludes zero-length axes, arbitrary indexing, mutable graph editing, batched matmul, and higher-order differentiation.

### Step by step: who owns which array, and what a seed may look like

This part slows down three ideas: (1) why a recorded value must be a private copy, (2) why an accumulator must own its storage, (3) the exact contract for the seed.

Two arrays **share memory** (one is an **alias** or a **view** of the other) when writing into one changes the other. A **copy** has its own memory. To **own** an array means that no other part of the program can change it.

**Say it aloud.**

- "The tape keeps a snapshot" means: at recording time the values are copied, and the copy is marked read-only.
- `np.broadcast_to(seed, (2, 3))` is read "seed broadcast to shape two by three". The NumPy manual says it returns "A readonly view on the original array" and warns that "more than one element of a broadcasted array may refer to a single memory location".
- `backward(output, seed)` is read "run backward from output with this seed". For a scalar output, "backward with no seed" means seed 1.
- "Fresh adjoints per call" means: each backward call starts all its accumulators at zero and returns new arrays.

**How to think about it.**

1. Could anyone change this array after I recorded it? If yes, copy it at recording time.
2. Is this accumulator a view of something else? If it might be, copy before adding into it.
3. What is the shape of the output I am calling backward on? If it is not `()`, which seed do I mean, and does it have exactly the output's shape?
4. Do I want this call's gradients added to an earlier call's? In this engine the answer is always no. PyTorch adds into leaf `.grad` arrays, so reset them before a request that should stand alone. Graph reuse is a separate issue: backward normally frees saved forward values. Repeating backward on the same graph can then fail. Rebuild the forward computation, or use `retain_graph=True` on the earlier call if reuse is deliberate. Clearing `.grad` does not restore freed values, and retaining the graph does not clear `.grad`.

**By hand, every step.** Record `q = x * x` at `x = 2`. The reverse rule is `bar_x = g·x + g·x` (two slots). With seed `g = 1`:

1. With the value recorded at the time, `x = 2`: `1·2 + 1·2 = 4`. This is the derivative of `x²` at 2.
2. Suppose the tape kept only a reference to the caller's array, and the caller then wrote 7 into it. The rule now computes `1·7 + 1·7 = 14`: the derivative at a point where the forward pass never ran.
3. With a private copy the rule still computes 4.

Seeds, for `Y = X * X` with `X = [[2], [3]]` (shape `(2, 1)`); each output entry depends on its own input entry with slope `2x`, so the slopes are 4 and 6.

4. Seed `[[1], [−2]]`: `bar_X = [[1·4], [−2·6]] = [[4], [−12]]`.
5. Seed all ones: `[[4], [6]]`, the gradient of `Y[0] + Y[1]`.
6. Seed `[[1], [0]]`: `[[4], [0]]`, the gradient of `Y[0]` alone.
7. Seed `[[0], [1]]`: `[[0], [6]]`, the gradient of `Y[1]` alone.
8. No seed at all: there is no single answer, because steps 4 to 7 are four different correct answers to four different questions.

**In Python, line by line.**

<!-- run:NN06-14 -->
```python
import numpy as np

# 1. A recorded value must be a private copy.
source = np.array([2.0])
alias = source                                   # NOT a copy: the same memory
snapshot = np.array(source, dtype=np.float64)    # a copy
snapshot.flags.writeable = False
source[:] = 7.0                                  # the caller reuses its array
g = np.array([1.0])
print("q = x*x recorded at x = 2. After the caller wrote 7 into its own array:")
print("  rule that kept an alias   : g*x + g*x =", (g * alias + g * alias).tolist(), " (wrong: uses 7)")
print("  rule that kept a snapshot : g*x + g*x =", (g * snapshot + g * snapshot).tolist())
try:
    snapshot[0] = 5.0
except ValueError as error:
    print("  writing into the snapshot ->", type(error).__name__ + ":", error)

# 2. broadcast_to returns a read-only view in which several entries share one memory location.
seed = np.array([1.0, 2.0, 3.0])
view = np.broadcast_to(seed, (2, 3))
print()
print("broadcast_to view: writeable =", view.flags.writeable, "  shares memory with the seed =", np.shares_memory(view, seed))
try:
    view += 1.0
except ValueError as error:
    print("  view += 1.0 ->", type(error).__name__ + ":", error)
buffer = np.array(view, dtype=np.float64)        # the accumulator owns its storage
buffer += 1.0
print("  an owned copy can accumulate:", buffer.tolist(), "  and the seed is untouched:", seed.tolist())


# 3. The shape-and-type part of the seed contract of the lab's backward (engine.py lines 212 to 225), re-typed.
def check_seed(output_shape, seed):
    if seed is None:
        if output_shape != ():
            raise ValueError("non-scalar output requires an exact-shape seed")
        return np.array(1.0)
    if output_shape == () and type(seed) in (int, float):
        return np.array(seed, dtype=np.float64)
    if type(seed) is not np.ndarray or seed.dtype != np.float64 or seed.shape != output_shape:
        raise ValueError(f"seed requires shape {output_shape}")
    return seed.copy()


print()
for shape, candidate in (((), None), ((), 2.0), ((2, 1), None), ((2, 1), np.ones(2)), ((2, 1), np.ones((2, 1))),
                         ((1,), 1.0), ((1,), np.ones(1))):
    described = "None" if candidate is None else (repr(candidate) if not isinstance(candidate, np.ndarray)
                                                  else f"array of shape {candidate.shape}")
    try:
        print(f"output shape {str(shape):6s} seed {described:22s} -> accepted, seed shape {check_seed(shape, candidate).shape}")
    except ValueError as error:
        print(f"output shape {str(shape):6s} seed {described:22s} -> ValueError: {error}")

# 4. What different seeds ask for: Y = X*X with X of shape (2, 1). The reverse rule is 2*G*X.
X = np.array([[2.0], [3.0]])
print()
for name, G in (("G = [[1],[-2]]", np.array([[1.0], [-2.0]])), ("all ones", np.ones((2, 1))),
                ("select entry 0", np.array([[1.0], [0.0]])), ("select entry 1", np.array([[0.0], [1.0]]))):
    print(f"seed {name:15s} -> bar_X = {(2 * G * X).tolist()}")
```

<!-- out:NN06-14 -->
```text
q = x*x recorded at x = 2. After the caller wrote 7 into its own array:
  rule that kept an alias   : g*x + g*x = [14.0]  (wrong: uses 7)
  rule that kept a snapshot : g*x + g*x = [4.0]
  writing into the snapshot -> ValueError: assignment destination is read-only

broadcast_to view: writeable = False   shares memory with the seed = True
  view += 1.0 -> ValueError: output array is read-only
  an owned copy can accumulate: [[2.0, 3.0, 4.0], [2.0, 3.0, 4.0]]   and the seed is untouched: [1.0, 2.0, 3.0]

output shape ()     seed None                   -> accepted, seed shape ()
output shape ()     seed 2.0                    -> accepted, seed shape ()
output shape (2, 1) seed None                   -> ValueError: non-scalar output requires an exact-shape seed
output shape (2, 1) seed array of shape (2,)    -> ValueError: seed requires shape (2, 1)
output shape (2, 1) seed array of shape (2, 1)  -> accepted, seed shape (2, 1)
output shape (1,)   seed 1.0                    -> ValueError: seed requires shape (1,)
output shape (1,)   seed array of shape (1,)    -> accepted, seed shape (1,)

seed G = [[1],[-2]]  -> bar_X = [[4.0], [-12.0]]
seed all ones        -> bar_X = [[4.0], [6.0]]
seed select entry 0  -> bar_X = [[4.0], [0.0]]
seed select entry 1  -> bar_X = [[0.0], [6.0]]
```

- `alias = source` does not copy: both names refer to the same memory. `snapshot = np.array(source, dtype=np.float64)` copies. This mirrors `_owned` in the engine (line 34 of `engine.py`).
- After `source[:] = 7.0`, the rule computed through the alias gives 14 and the rule computed through the snapshot gives 4: steps 2 and 3.
- `snapshot.flags.writeable = False` makes later writes fail: the attempt `snapshot[0] = 5.0` raises `ValueError: assignment destination is read-only`.
- `view = np.broadcast_to(seed, (2, 3))` is a read-only view that shares memory with `seed`. `view += 1.0` is refused. The two rows refer to the same three storage locations. An in-place update is not a scatter-add and does not promise one accumulated increment per logical occurrence. For this seed, forcing the view writable and running `view += 1.0` changes the seed to `[2.0, 3.0, 4.0]`, not `[3.0, 4.0, 5.0]`. Copy the view before using it as an independent accumulator. `buffer = np.array(view, dtype=np.float64)` makes an owned copy, and adding into it leaves the seed untouched.
- The table of seven lines re-types the shape-and-type part of the seed rules of `backward` (lines 212 to 225 of `engine.py`; lines 226 onward are the ancestor search). It leaves out the value checks that the engine also makes: a scalar seed must be finite and representable (lines 218 to 223), and `_require_array` (lines 23 to 31, called at line 224) refuses a seed with an empty axis or a non-finite entry. So `check_seed` would accept `float("nan")` or an array holding `inf`, which the engine refuses. The rules it does re-type: a scalar output (shape `()`) accepts no seed (meaning 1) or a number; any other output shape requires an array of exactly that shape. A missing seed, a seed of shape `(2,)` for an output of shape `(2, 1)`, and a plain number for an output of shape `(1,)` are all refused with a message.
- The last four lines are steps 4 to 7.

**Picture.** This section's picture is a table of who owns what.

| Array | Created when | Owned by | May the caller change it? |
|---|---|---|---|
| the caller's input array | before recording | the caller | yes; the tape is not affected |
| the recorded value (snapshot) | at recording | the tape | no; it is read-only |
| the seed passed to `backward` | before the call | the caller | yes; the engine works on a copy |
| the accumulators (adjoints) | at the start of each `backward` call | that call | not visible to the caller |
| the returned gradients | at the end of the call | the caller | yes; later calls are not affected |

*What to notice: every boundary between the caller and the tape is crossed by a copy, in both directions.*

**Common mistake.** Calling backward on a non-scalar output and expecting "the gradient". PyTorch also refuses a missing seed for an output with more than one entry, with one difference from this engine: it accepts an output of shape `(1,)` without a seed (with torch 2.15.0, `torch.tensor([3.0], requires_grad=True)` doubled and then `.backward()` runs and gives `.grad` equal to `tensor([2.])`), where this engine requires an array seed for shape `(1,)`. Its documentation for `torch.Tensor.backward` says: "If the tensor is non-scalar (i.e. its data has more than one element) and requires gradient, the function additionally requires specifying a gradient. It should be a tensor of matching type and shape". The second mistake is forgetting that PyTorch's default differs from this engine on repeated calls. The same page: "This function accumulates gradients in the leaves - you might need to zero .grad attributes or set them to None before calling it." This concerns the gradient buffers; a second traversal of the same graph also needs its saved forward values, as explained above.

**Why a researcher cares.** The training loop in `code/03_train_tiny_gpt.py` calls `zero_grad` before `backward` (lines 141 to 142) for exactly this reason, and the NumPy implementation in `code/09_transformer_numpy_backprop.py` has gradient arrays that every `backward` adds into, a `zero_grad` method that sets them to zero (line 57), and a training loop that calls `model.zero_grad()` before `model.backward(...)` (lines 740 to 741). When a gradient looks twice as large as expected, the first question is whether two backward calls were added together.

## Translation practice

Translate “each of four positions reused this value” into a reverse sum of four contributions, not a division by four. Translate “take a mean over axes zero and two of a `(2,4,3)` array” into a six-entry mean for each of four remaining positions. Translate “differentiate the third output entry” into an output-shaped seed selecting that coordinate. State both the words and the shape before writing code.

Repair the sentence “backward with ones gives all derivatives.” It gives the input gradient of the sum of output entries. For example, with `Y=(x,x²)` at x=3, an all-ones seed returns seven, whereas the two Jacobian entries are one and six. Separate coordinate-selecting seeds recover those entries individually. A VJP combines outputs with chosen weights; it does not reveal which weights you intended.

Repair “the broadcast succeeded, so the targets align.” Logits of shape `(N,1)` and targets of shape `(N,)` can produce an `(N,N)` pairwise expression. A correct AD engine can then compute the exact derivative rules of the wrong modeled objective. The loss primitive rejects that mismatch; general addition or subtraction cannot know your statistical intention.

## Worked examples

### 1. Collect broadcast uses and restore reduction axes

Take sensitivities 1 through 24 arranged in shape `(2,4,3)`, in C index order. For the left source shape `(2,1,3)`, coordinate `(0,0,0)` collects 1+4+7+10=22. For the right source `(1,4,1)`, coordinate `(0,0,0)` collects 1+2+3+13+14+15=48. A scalar source collects every entry, giving `24·25/2=300`.

The helper below implements the derived grouping for these plain float64 fixtures. Its preconditions are positive integer shape lengths and finite numerical sensitivities; it checks shape compatibility but is not the laboratory's complete dtype/domain validator. `enumerate` supplies an axis number with each aligned pair, and the tuple comprehension records the axes to sum. With no axes to collect, `axis=()` leaves values unchanged. The final copy provides independent result storage.

```python
import numpy as np

def collect_broadcast(G, source_shape):
    leading = G.ndim - len(source_shape)
    if leading < 0:
        raise ValueError("source rank exceeds output rank")
    padded = (1,) * leading + source_shape
    if any(s != t and s != 1 for s, t in zip(padded, G.shape)):
        raise ValueError("source cannot broadcast to output shape")
    axes = tuple(i for i, (s, t) in enumerate(zip(padded, G.shape))
                 if i < leading or (s == 1 and t != 1))
    return np.sum(G, axis=axes, keepdims=True, dtype=np.float64).reshape(source_shape).copy()

G = np.arange(1, 25, dtype=np.float64).reshape(2, 4, 3)
print("left contribution", collect_broadcast(G, (2, 1, 3)).tolist())
print("right contribution", collect_broadcast(G, (1, 4, 1)).tolist())
print("scalar contribution", collect_broadcast(G, ()).item())
seed = np.array([6, 12, 18, 24], dtype=np.float64)
mean_gradient = np.broadcast_to(seed.reshape(1, 4, 1) / 6, (2, 4, 3)).copy()
print("mean gradient shape", mean_gradient.shape)
print("mean gradient first plane", mean_gradient[0].tolist())
try:
    collect_broadcast(G, (2, 3, 1))
except ValueError:
    print("incompatible source rejected")
```

Expected output:

```text
left contribution [[[22.0, 26.0, 30.0]], [[70.0, 74.0, 78.0]]]
right contribution [[[48.0], [66.0], [84.0], [102.0]]]
scalar contribution 300.0
mean gradient shape (2, 4, 3)
mean gradient first plane [[1.0, 1.0, 1.0], [2.0, 2.0, 2.0], [3.0, 3.0, 3.0], [4.0, 4.0, 4.0]]
incompatible source rejected
```

The last forward operation represented here is a mean over axes `(0,2)`, not a mean over all 24 entries. Its four output sensitivities are divided by six and restored to `(1,4,1)` before distribution. `np.arange(1,25)` supplies 1 through 24 because its upper bound is excluded. Reshape preserves that C-order coordinate traversal; it does not transpose the data. The sum identities establish why these values should occur; their observed stdout checks this translation on these inputs.

### 2. A weighted nonsquare product and its adjoint identity

Use A of shape `(2,3)`, B of shape `(3,4)`, and a nonconstant seed G of shape `(2,4)`. The scalar request is `phi=⟨G,A B⟩_F`. From the entries in the program, output row zero is `[-1,2,-1,-2]` and row one is `[2,5,3,0]`. Their weighted sums are −5 and 9, so phi=4.

For one A derivative, the coefficient of `dA[0,1]` is `Σ_j G[0,j]B[1,j]=1·0+(−1)·1+2·3+0·2=5`. For one B derivative, the coefficient of `dB[0,1]` is `Σ_i A[i,0]G[i,1]=1·(−1)+2·3=5`. These are different contractions that happen to give the same selected value. Compute the remaining entries before running:

```python
import numpy as np

A = np.array([[1, 0, -1], [2, 1, 0]], dtype=np.float64)
B = np.array([[1, 2, 0, -1], [0, 1, 3, 2], [2, 0, 1, 1]], dtype=np.float64)
G = np.array([[1, -1, 2, 0], [0, 3, -2, 1]], dtype=np.float64)
H = np.array([[1, 0, 0], [0, -1, 0]], dtype=np.float64)
K = np.array([[0, 1, 0, 0], [0, 0, 0, 0], [0, 0, 2, 0]], dtype=np.float64)
C = A @ B
grad_A, grad_B = G @ B.T, A.T @ G
left = np.sum(G * (H @ B + A @ K), dtype=np.float64)
right = np.sum(grad_A * H, dtype=np.float64) + np.sum(grad_B * K, dtype=np.float64)
print("output", C.tolist())
print("weighted output", float(np.sum(G * C, dtype=np.float64)))
print("gradient A", grad_A.tolist())
print("gradient B", grad_B.tolist())
print("adjoint identity", float(left), float(right))
```

Expected output:

```text
output [[-1.0, 2.0, -1.0, -2.0], [2.0, 5.0, 3.0, 0.0]]
weighted output 4.0
gradient A [[-1.0, 5.0, 4.0], [5.0, -1.0, -1.0]]
gradient B [[1.0, 5.0, -2.0, 2.0], [0.0, 3.0, -2.0, 1.0], [-1.0, 1.0, -2.0, 0.0]]
adjoint identity 1.0 1.0
```

The final line evaluates the same first-order scalar change in two ways: contract the output perturbation with G, or contract both input perturbations with their returned gradients and add. It does not claim the finite change at `(A+H,B+K)` equals one; that finite change also contains `⟨G,HK⟩_F`. These small integer operations are exactly representable in float64. General numerical fixtures require a declared error allowance.

### 3. Compose an affine layer with the objective's denominator

Let X have shape `(N,D)`, W shape `(H,D)`, and b shape `(1,H)`. Set `P=X@W.T+b`, `R=P−T`, and `L=(1/(2N))Σ_i,h R_ih²`, requiring target T to match P exactly. The loss averages per-example sums across H coordinates. It does not average over all NH entries.

Squaring contributes 2R, multiplication by `1/(2N)` gives `G=R/N`, and the sum seeds every residual coordinate. Addition gives G to the matrix product and `sum(G,axis=0,keepdims=True)` to b. The matrix-product and transpose rules give `bar_W=G.T@X` and `bar_X=G@W`. Every result has its parameter's or input's original shape.

For N=2,D=3,H=1, take X rows `(1,2,−1)` and `(3,−2,4)`, W=`(2,−1,1)`, b=`(1)`, and target column `(0,1)`. Predictions are zero and thirteen; residuals are zero and twelve. Then L=36, G has entries zero and six, `bar_W=(18,−12,24)`, `bar_b=(6)`, and `bar_X` has rows `(0,0,0)` and `(12,−6,6)`. These values follow from the declared 1/(2N), not from a convention named merely “MSE.”

If one represents this objective with a mean over all entries of `R*R`, the factor needed outside the mean is H/2, since that mean divides by NH. For H=1 it reduces to one half. A test using only H=1 cannot distinguish these two averaging policies when the factor is mistakenly left at one half. Objective definitions, including which axes are averaged, must precede coding.

### 4. Read an actual graph as a mathematical request

The laboratory uses method calls instead of overloading Python operators. `t.mul(x,x)` records the two uses; `t.sum(...)` creates a scalar node; `t.backward(...)` requests sensitivities without updating any parameters. From the repository root, the following dependent recipe imports the project implementation:

```console
.venv/bin/python -B - <<'PY'
import numpy as np
from research.neural_networks.array_autodiff.engine import Tape

t = Tape()
source = np.array([1.0, -2.0], dtype=np.float64)
x = t.leaf(source)
q = t.mul(x, x)
loss = t.sum(t.add(t.add(q, q), x))
source[:] = 99.0
first = t.backward(loss)
second = t.backward(loss, seed=2.0)
print("recorded input", t.value(x).tolist())
print("loss", t.value(loss).item())
print("first gradient", first[x].tolist())
print("second gradient", second[x].tolist())
first[x][:] = 0.0
print("fresh gradient", t.backward(loss)[x].tolist())
PY
```

The expected values are recorded input `[1.0, -2.0]`, loss `9.0`, first gradient `[5.0, -7.0]`, second gradient `[10.0, -14.0]`, and fresh gradient `[5.0, -7.0]`. At x=(1,−2), the loss is `2(1²+(−2)²)+1−2=9`. Each gradient request uses the snapshot, and each owns a separate result. This recipe requires the neighboring implementation and repository-root import context; the standalone examples above do not.

### Step by step: the affine layer with shapes on every edge, then a whole small network

**A correction to the text above.** The repository-root recipe above omits the import-path setting. The `research` package is under `prereq/`, so the command as printed raises `ModuleNotFoundError: No module named 'research'` in a shell without that path configured. Replace only its opening command line with:

```console
OMP_NUM_THREADS=4 PYTHONPATH=prereq .venv/bin/python -B - <<'PY'
```

Keep the Python body and closing `PY` as printed above. `PYTHONPATH=prereq` makes Python search that folder for `research`; `-B` prevents bytecode files from being written. With this setting the recipe prints:

```text
recorded input [1.0, -2.0]
loss 9.0
first gradient [5.0, -7.0]
second gradient [10.0, -14.0]
fresh gradient [5.0, -7.0]
```

This part slows down two things: (1) the chapter's third worked example, one operation per line forward and one rule per line backward, with the shape said at each line, (2) a small array tape that runs a two-layer network and is compared with PyTorch autograd and with nudging.

A **computation graph** is a drawing of the tape: one box per recorded value, one arrow from each parent to the value computed from it. Going forward, each arrow carries a value. Going backward, each arrow carries a sensitivity, and that sensitivity has the shape of the value at the arrow's tail.

**Say it aloud.**

- `P = X @ W.T + b` is read "P equals X times W transpose, plus b". Shapes: "N by D, times D by H, gives N by H; plus one by H, broadcast over the N rows".
- `L = (1/(2N)) Σ R²` is read "L equals one over two N, times the sum of the squared residuals". A **residual** is a prediction minus its target.
- `G = R/N` is read "G equals R over N": the sensitivity of the predictions.
- `bar_W = G.T @ X` is read "bar W equals G transpose times X". Shapes: "H by N, times N by D, gives H by D, the shape of W".
- `bar_X = G @ W` is read "bar X equals G times W". Shapes: "N by H, times H by D, gives N by D, the shape of X".

**How to think about it.**

1. Write the forward pass as a list with one operation per line and the shape after each line.
2. Read the list from the bottom. For each line ask: which rule is this (sum, entrywise, addition with or without broadcast, matmul, transpose), and which parents receive a contribution?
3. After each backward line, say the shape and compare it with the shape of the value it belongs to.
4. Where is the denominator of the loss? It enters once, at the first backward line.

**By hand, every step.** N = 2, D = 3, H = 1. `X` has rows `(1, 2, −1)` and `(3, −2, 4)`; `W = (2, −1, 1)` with shape `(1, 3)`; `b = (1)` with shape `(1, 1)`; target column `T = (0, 1)`.

Forward:

1. `M = X @ W.T`, shape `(2, 1)`. Row 0: `1·2 + 2·(−1) + (−1)·1 = −1`. Row 1: `3·2 + (−2)·(−1) + 4·1 = 12`.
2. `P = M + b`, shape `(2, 1)`: `−1 + 1 = 0` and `12 + 1 = 13`. The one bias was used by both rows.
3. `R = P − T`, shape `(2, 1)`: `0 − 0 = 0` and `13 − 1 = 12`.
4. `L = (0² + 12²) / (2·2) = 144 / 4 = 36`, shape `()`.

Backward, with seed 1:

5. `bar_R = R/N`, shape `(2, 1)`. Where it comes from: the sum gives every squared entry the seed; the factor `1/(2N)` scales it; squaring has slope `2R`. Together `2R/(2N) = R/N`: `0/2 = 0` and `12/2 = 6`. Call this `G`.
6. `bar_P = bar_R` (subtraction of a constant target has slope 1): `(0, 6)`.
7. `bar_M = bar_P` (addition; `M` was not broadcast): `(0, 6)`.
8. `bar_b` = sum of `bar_P` over the rows (addition; `b` was broadcast over axis 0): `0 + 6 = 6`, kept in shape `(1, 1)`.
9. `bar_W = G.T @ X`, shape `(1, 3)`: `0·(1, 2, −1) + 6·(3, −2, 4) = (18, −12, 24)`.
10. `bar_X = G @ W`, shape `(2, 3)`: row 0 is `0·(2, −1, 1) = (0, 0, 0)`; row 1 is `6·(2, −1, 1) = (12, −6, 6)`.

Every backward value has the shape of its forward value: `bar_W` is `(1, 3)` like `W`, `bar_b` is `(1, 1)` like `b`, `bar_X` is `(2, 3)` like `X`.

**In Python, line by line.**

<!-- run:NN06-15 -->
```python
import numpy as np
import torch

X = np.array([[1.0, 2.0, -1.0], [3.0, -2.0, 4.0]])     # (N, D) = (2, 3)
W = np.array([[2.0, -1.0, 1.0]])                        # (H, D) = (1, 3)
b = np.array([[1.0]])                                   # (1, H) = (1, 1)
T = np.array([[0.0], [1.0]])                            # (N, H) = (2, 1)
N = X.shape[0]

# Forward, one operation per line, with shapes.
Wt = W.T                                 # (D, H)
M = X @ Wt                               # (N, H)
P = M + b                                # (N, H): b is broadcast over the N rows
R = P - T                                # (N, H)
S = R * R                                # (N, H)
L = S.sum() / (2 * N)                    # ()
print("P", P.ravel().tolist(), " R", R.ravel().tolist(), " L", float(L))

# Backward, in the reverse order, one rule per line.
bar_L = 1.0                              # the seed
bar_S = np.full(S.shape, bar_L / (2 * N))          # sum then scale: every entry gets 1/(2N)
bar_R = bar_S * R + bar_S * R                      # R*R uses R in both slots: two contributions
bar_P = bar_R                                      # P - T: partial 1 for P
bar_M = bar_P                                      # addition: M was not broadcast
bar_b = bar_P.sum(axis=0, keepdims=True)           # addition: b was broadcast over axis 0
bar_Wt = X.T @ bar_M                               # matmul, right operand: (D, N) @ (N, H) -> (D, H)
bar_X = bar_M @ Wt.T                               # matmul, left operand:  (N, H) @ (H, D) -> (N, D)
bar_W = bar_Wt.T                                   # transpose: (H, D)
for name, value in (("bar_R (= G = R/N)", bar_R), ("bar_b", bar_b), ("bar_W", bar_W), ("bar_X", bar_X)):
    print(f"{name:18s} shape {str(value.shape):7s} {value.tolist()}")

# The same graph in PyTorch autograd (64-bit floats).
tX = torch.tensor(X, requires_grad=True)
tW = torch.tensor(W, requires_grad=True)
tb = torch.tensor(b, requires_grad=True)
tL = (((tX @ tW.T + tb) - torch.tensor(T)) ** 2).sum() / (2 * N)
tL.backward()
print("torch L", tL.item(), " W.grad", tW.grad.tolist(), " b.grad", tb.grad.tolist(), " X.grad", (tX.grad + 0.0).tolist())

# The denominator is part of the objective. With H = 2 the two "MSE" conventions differ.
R2 = np.array([[1.0, -3.0], [2.0, 4.0]])           # residuals with N = 2, H = 2
per_example = np.sum(R2 * R2) / (2 * 2)            # sum over features, mean over examples, half
all_entries = 0.5 * np.mean(R2 * R2)               # half of the mean over all N*H entries
print("H = 2: sum/(2N) =", float(per_example), "  0.5*mean over all entries =", float(all_entries),
      "  ratio", float(per_example / all_entries))
```

<!-- out:NN06-15 -->
```text
P [0.0, 13.0]  R [0.0, 12.0]  L 36.0
bar_R (= G = R/N)  shape (2, 1)  [[0.0], [6.0]]
bar_b              shape (1, 1)  [[6.0]]
bar_W              shape (1, 3)  [[18.0, -12.0, 24.0]]
bar_X              shape (2, 3)  [[0.0, 0.0, 0.0], [12.0, -6.0, 6.0]]
torch L 36.0  W.grad [[18.0, -12.0, 24.0]]  b.grad [[6.0]]  X.grad [[0.0, 0.0, 0.0], [12.0, -6.0, 6.0]]
H = 2: sum/(2N) = 7.5   0.5*mean over all entries = 3.75   ratio 2.0
```

- The forward block has one operation per line, with the shape in the comment: `Wt = W.T` is the transpose node, `M = X @ Wt` the matrix product, `P = M + b` the broadcast addition, `R = P - T`, `S = R * R`, and `L = S.sum() / (2 * N)`.
- The backward block reads the forward block from the bottom. `bar_S` gives every entry `1/(2N)`. `bar_R = bar_S * R + bar_S * R` has two terms because `R * R` uses `R` in both slots. `bar_b` uses `sum(axis=0, keepdims=True)`: the reverse of broadcasting. `bar_Wt = X.T @ bar_M` and `bar_X = bar_M @ Wt.T` are the two matmul rules, and `bar_W = bar_Wt.T` is the transpose rule.
- The printed values are steps 5 to 10.
- The PyTorch block builds the same graph with 64-bit tensors. `torch.tensor` creates these leaves from the input arrays, and `requires_grad=True` enables gradient tracking. Outputs of tracked operations also require gradients but are not leaves: for `x = torch.tensor(2.0, requires_grad=True)` and `y = x*x`, both require gradients, while `x.is_leaf` is `True` and `y.is_leaf` is `False`. By default `.grad` is populated only on leaves; `tL.backward()` runs reverse mode from the scalar loss; `.grad` holds the result. All three gradients agree with the hand computation. (`+ 0.0` in the last print only turns a negative zero into `0.0` for display.)
- The last block shows why the denominator must be stated. With H = 2, "sum over features, mean over examples, half" gives 7.5, and "half of the mean over all entries" gives 3.75: a factor of H = 2 in the loss and in every gradient.

The second snippet extends the small tape of the previous section with `matmul`, `transpose`, `tanh`, `mean` and `binary_loss`, the operations of the laboratory engine, and runs a two-layer network on the four XOR inputs.

<!-- run:NN06-16 -->
```python
import numpy as np
import torch


def unbroadcast(gradient, shape):
    while gradient.ndim > len(shape):
        gradient = np.sum(gradient, axis=0)
    for axis, size in enumerate(shape):
        if size == 1 and gradient.shape[axis] != 1:
            gradient = np.sum(gradient, axis=axis, keepdims=True)
    return gradient


class Tape:
    def __init__(self):
        self.records = []

    def _append(self, value, parents=(), pullback=None):
        snapshot = np.array(value, dtype=np.float64)
        snapshot.flags.writeable = False
        self.records.append((snapshot, parents, pullback))
        return len(self.records) - 1

    def leaf(self, value):
        return self._append(value)

    def value(self, node):
        return self.records[node][0].copy()

    def add(self, left, right):
        a, b = self.records[left][0], self.records[right][0]
        return self._append(a + b, (left, right), lambda g: (unbroadcast(g, a.shape), unbroadcast(g, b.shape)))

    def matmul(self, left, right):
        a, b = self.records[left][0], self.records[right][0]
        return self._append(a @ b, (left, right), lambda g: (g @ b.T, a.T @ g))

    def transpose(self, node):
        a = self.records[node][0]
        return self._append(a.T, (node,), lambda g: (g.T,))

    def tanh(self, node):
        value = np.tanh(self.records[node][0])
        return self._append(value, (node,), lambda g: (g * (1.0 - value * value),))

    def mean(self, node):
        a = self.records[node][0]
        return self._append(a.mean(), (node,), lambda g: (np.broadcast_to(g, a.shape) / a.size,))

    def binary_loss(self, logits, targets):
        z = self.records[logits][0]
        fixed = np.array(targets, dtype=np.float64)
        value = np.maximum(z, 0) - z * fixed + np.log1p(np.exp(-np.abs(z)))
        factor = 1.0 / (1.0 + np.exp(-z)) - fixed
        return self._append(value, (logits,), lambda g: (g * factor,))

    def backward(self, output):
        adjoints = [np.zeros_like(value) for value, _, _ in self.records]
        adjoints[output] = np.array(1.0)
        for index in range(len(self.records) - 1, -1, -1):
            value, parents, pullback = self.records[index]
            if parents:
                for parent, contribution in zip(parents, pullback(adjoints[index])):
                    adjoints[parent] = adjoints[parent] + contribution
        return adjoints


def build(W1v, b1v, W2v, b2v, X, y):
    t = Tape()
    W1, b1, W2, b2 = t.leaf(W1v), t.leaf(b1v), t.leaf(W2v), t.leaf(b2v)
    hidden = t.tanh(t.add(t.matmul(t.leaf(X), t.transpose(W1)), b1))      # (N, H)
    logits = t.add(t.matmul(hidden, t.transpose(W2)), b2)                 # (N, 1)
    loss = t.mean(t.binary_loss(logits, y))                               # ()
    return t, (W1, b1, W2, b2), loss


rng = np.random.default_rng(7)
X = np.array([[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0]])     # (N, D) = (4, 2)
y = np.array([[0.0], [1.0], [1.0], [0.0]])                         # (N, 1)
values = [rng.standard_normal((3, 2)), rng.standard_normal((1, 3)),      # W1 (H, D), b1 (1, H)
          rng.standard_normal((1, 3)), rng.standard_normal((1, 1))]      # W2 (1, H), b2 (1, 1)
names = ["W1 (3, 2)", "b1 (1, 3)", "W2 (1, 3)", "b2 (1, 1)"]

tape, handles, loss = build(*values, X, y)
adjoints = tape.backward(loss)
print("loss", round(tape.value(loss).item(), 12), "  tape nodes:", len(tape.records))

# PyTorch autograd on the same model.
tv = [torch.tensor(v, requires_grad=True) for v in values]
t_logits = torch.tanh(torch.tensor(X) @ tv[0].T + tv[1]) @ tv[2].T + tv[3]
t_loss = torch.nn.functional.binary_cross_entropy_with_logits(t_logits, torch.tensor(y))
t_loss.backward()
print("torch loss", round(t_loss.item(), 12))


# Finite differences of the tape's own forward value (an outside check of the backward rules only).
def loss_at(replaced, index, new_value):
    changed = [v.copy() for v in values]
    changed[replaced][index] = new_value
    t, _, node = build(*changed, X, y)
    return t.value(node).item()


h = 1e-6
print("parameter   shape of gradient   tape = torch within 1e-12   tape = nudged within 1e-8")
for k, (name, handle) in enumerate(zip(names, handles)):
    mine = adjoints[handle]
    nudged = np.zeros_like(mine)
    for index in np.ndindex(*mine.shape):
        nudged[index] = (loss_at(k, index, values[k][index] + h) - loss_at(k, index, values[k][index] - h)) / (2 * h)
    print(f"{name:11s} {str(mine.shape):19s} {str(bool(np.max(np.abs(mine - tv[k].grad.numpy())) < 1e-12)):27s}"
          f"{bool(np.max(np.abs(mine - nudged)) < 1e-8)}")
```

<!-- out:NN06-16 -->
```text
loss 0.703441531996   tape nodes: 14
torch loss 0.703441531996
parameter   shape of gradient   tape = torch within 1e-12   tape = nudged within 1e-8
W1 (3, 2)   (3, 2)              True                       True
b1 (1, 3)   (1, 3)              True                       True
W2 (1, 3)   (1, 3)              True                       True
b2 (1, 1)   (1, 1)              True                       True
```

- Each new method records a value and a pullback: `matmul` stores `lambda g: (g @ b.T, a.T @ g)`; `transpose` stores `g.T`; `tanh` stores `g * (1 - value*value)`; `mean` broadcasts `g` to the input's shape and divides by `a.size`, the number of entries; `binary_loss` stores `g * (sigmoid(z) - y)`.
- `build` records the whole network. Read it from the inside out: `t.transpose(W1)` is `(D, H)`; `t.matmul(t.leaf(X), ...)` is `(N, H)`; `t.add(..., b1)` broadcasts the bias; `t.tanh(...)` is the hidden layer. The tape has 14 records.
- `tape.backward(loss)` returns one adjoint per record; `adjoints[handle]` is the gradient of the parameter with that handle.
- The PyTorch lines compute the same loss with `binary_cross_entropy_with_logits` (mean over the four examples). The loss values agree to 12 digits.
- `loss_at` rebuilds the tape with one parameter entry changed; the loop nudges every entry of every parameter. The table reports, for each parameter, that the gradient has the parameter's shape, that it equals PyTorch's within `1e-12`, and that it equals the nudged slope within `1e-8`.

**Picture.**

![The affine layer drawn as a chain of boxes W, W.T, M, P, R, L with X, b and T entering from below; black solid arrows go forward, orange dashed arrows go backward, and each is labelled with a formula and a shape](../../figures/NN06_graph_shapes.png)

*What to notice: every orange label has the same shape as the box at its arrowhead. Shapes change along the backward path at four nodes: the loss, the broadcast addition, the matrix product and the transpose. At the loss, the scalar seed `bar_L = 1` of shape `()` gives `bar_R = R/N` of shape `(2, 1)`. At the matrix product and the transpose the rule itself changes the shape: `bar_M` `(2, 1)` becomes `bar_X = bar_M @ W` `(2, 3)` and the sensitivity of `W.T`, `(3, 1)`; the transpose turns `(3, 1)` into `bar_W` `(1, 3)`. At the addition `P = M + b` the rule passes `bar_P` through unchanged to `M`, both `(2, 1)`, but `b` gets `(1, 1)`: `b` was broadcast over the two rows, so its two contributions are added. That sum is the only change of shape caused by broadcasting. `T` has no backward edge: it is data, not a parameter.*

**Common mistake.** Calling the loss "MSE" and not writing its denominator. The output above shows two formulas that both carry that name and differ by a factor of 2 when H = 2. A gradient check then fails by exactly that factor, and the error is in the loss definition, not in any reverse rule.

**Why a researcher cares.** This layer is `Linear` in `code/09_transformer_numpy_backprop.py` (lines 148 to 155), with one difference of storage. `Linear` stores `W` with shape `(d_in, d_out)`, the transpose of this example's `(H, D)`, and computes `x @ W + b` with no transpose. So its three lines are `X.T @ dY` for `dW` (line 152), the column sum for `db` (line 154) and `dy @ W.T` for `dx` (line 155): the transposes sit on the other operands. The weight line is this example's `G.T @ X` transposed, `(G.T @ X).T = X.T @ G`, because the stored weight is transposed; the input line `dy @ W.T` computes this example's `G @ W`, because the stored `W` of `Linear` is this example's `W.T`. Section 15.12 of [chapter 15](../../../tutorial/15_backprop_by_hand.md) makes the same comparison with PyTorch autograd for the whole transformer that this snippet makes for two layers. The PyTorch documentation describes the object being compared against: autograd records a graph "whose leaves are the input tensors and roots are the output tensors", and "the graph is recreated from scratch at every iteration". Lesson [046](../../lessons/05_calculus/046_multivariable_chain_rule_and_reverse_mode.md), section "Derive a batched dense layer backward pass", works the same layer with different numbers.

## Numerical agreement checks a program under a declared protocol

The mathematical proofs state identities for all inputs satisfying their assumptions. A numerical audit tests whether a particular implementation behaves consistently on chosen representable inputs. The [laboratory protocol](array_autodiff/PROTOCOL.md), [tests](array_autodiff/test_engine.py), and observed report (not included in public edition) separate those claims.

An operation-level check can compare an input-direction contraction of the returned VJP with the finite difference of the independently evaluated scalar function `phi_G`. A coordinate check perturbs one input coordinate at a time; a directional check perturbs a chosen array H. Both must hold G fixed. Neither should call the very backward rule it is trying to test to construct its expected derivative.

For a coordinate x, construct representable neighbors `x_plus` and `x_minus`, verify they differ, and divide the two function values' difference by their actual separation. A nominal step can round away. For a smooth scalar restriction with a bounded third derivative, symmetric finite-difference truncation is of order h², while subtraction and function-evaluation error can dominate for tiny h. Thus smaller h does not always improve agreement. Directional checks additionally need care if independently rounded coordinates no longer lie exactly on one proposed line; their numerical limits do not disappear by giving the perturbation a name.

Compare derivatives only after checking matching shapes and finiteness. One possible predeclared symmetric gate is `abs(a−b) ≤ atol + rtol*max(abs(a),abs(b))` for every coordinate, with finite positive allowances suited to that fixture's scale. Validate the comparison arithmetic too: an infinite bound or NaN difference cannot certify agreement. An absolute allowance handles values near zero; a relative allowance scales with magnitude. Choosing the allowance after inspecting a failure weakens the evidence unless the change has an independent numerical justification and the original failure is retained.

Use several independent routes. A hand contraction establishes exact small values. The existing scalar tape expresses the same network through different primitive granularity. The manual array model supplies specialized network formulas. Finite differences use nearby forward evaluations. They can still share a mistaken objective or parameter ordering, so the protocol must also specify those independently. A copied formula in two functions is weak independence.

Deliberately wrong controls test the audit's ability to notice named faults. Missing a broadcast sum should fail on several uses of each input; averaging twice should fail for N>1; a misplaced transpose needs nonsquare, nontrivial matrices; losing accumulation needs a shared node. A test that rejects malformed shapes exercises validation, while a test that rejects a wrong same-shape gradient exercises numerical correctness. Neither replaces the other.

Training loss is separate evidence again. A wrong gradient may decrease one loss for a while, and a correct gradient does not establish a scientifically useful objective, generalization, or a performance improvement. Read the report's actual runtime, source hashes, tolerances, cases, and controls before interpreting a passed suite. This chapter does not infer unmeasured GPU execution, speedup, or broader curriculum completion from a small CPU engine.

### Step by step: what a gradient check can catch, and what it cannot

This part slows down three ideas: (1) how a nudged (finite-difference) check is set up so that it does not depend on the code under test, (2) why the choice of test arrays decides which faults are visible, (3) how a tolerance is written and evaluated.

A **fixture** is a fixed set of test inputs. A **fault** is a deliberate mistake planted in the code to see whether the test notices. A **tolerance** is the largest disagreement that still counts as agreement.

**Say it aloud.**

- `(f(x+h) − f(x−h)) / (2h)` is read "f at x plus h, minus f at x minus h, over two h": the central difference, also called the nudged slope.
- `|a − b| ≤ atol + rtol·max(|a|, |b|)` is read "the absolute difference of a and b is at most atol plus rtol times the larger of their sizes". `atol` is the absolute tolerance, `rtol` the relative tolerance.
- "The check is independent" means: the reference number was computed from the forward function only, with no call to the backward rule being tested.
- "The fixture detects the fault" means: with that fault planted, the comparison fails.

**How to think about it.**

1. Where does the reference number come from? If it came from the same backward code, the check proves nothing.
2. Which faults would give the same number on this fixture? A batch of one example cannot tell a sum from a mean. Square matrices cannot tell a transpose from its absence by shape.
3. What sizes do the compared numbers have? A relative tolerance alone gives a shrinking absolute allowance near zero. With `0 < rtol < 1`, it rejects a nonzero value compared with exact zero, but accepts exact equality at zero. It can also accept unequal values arbitrarily close to zero: for `a = 1e-9`, `b = 1e-9 + 1e-16` and `rtol = 1e-6`, the exact difference is `1e-16` and the relative allowance is `1.0000001e-15`, so the pair passes. An absolute allowance supplies a floor; choose it to fit the fixture's scale.
4. Did I run a control? Plant a fault and confirm that the check fails. A check that has never failed has not been shown to work.

**By hand, every step.** The tolerance arithmetic of the chapter's exercise 14.

1. Case one: `a = 1e-9`, `b = 0`, `atol = 1e-12`, `rtol = 1e-6`.
2. Difference: `|a − b| = 1e-9`.
3. Larger size: `max(1e-9, 0) = 1e-9`. Relative part: `1e-6 · 1e-9 = 1e-15`.
4. Allowance: `1e-12 + 1e-15 = 1.001e-12`.
5. Is `1e-9 ≤ 1.001e-12`? No. The gate fails: near zero the absolute tolerance decides, and the difference is a thousand times larger than it.
6. Case two: `a = 1000000.0001`, `b = 1000000`, `atol = 1e-10`, `rtol = 1e-9`.
7. Difference: `1e-4`. Relative part: `1e-9 · 1e6 = 1e-3`. Allowance: about `1e-3`.
8. Is `1e-4 ≤ 1e-3`? Yes. The gate passes: for large numbers the relative part decides.

And the directional check of exercise 13. The correct gradient is `(1, 2)`; a faulty one is `(1, 99)`.

9. Along the direction `(1, 0)`: correct gives `1·1 + 2·0 = 1`; faulty gives `1·1 + 99·0 = 1`. Equal. This direction cannot see the fault.
10. Along `(0, 1)`: correct gives 2, faulty gives 99. Detected.

**In Python, line by line.**

<!-- run:NN06-17 -->
```python
import numpy as np


def loss(W, b, X, T):
    """L = sum((X @ W.T + b - T)^2) / (2N): the objective of the chapter's third worked example."""
    R = X @ W.T + b - T
    return float(np.sum(R * R) / (2 * X.shape[0]))


def gradients(W, b, X, T, fault=None):
    """Hand-written reverse pass for W and b, with optional deliberate faults."""
    N = X.shape[0]
    G = (X @ W.T + b - T) / N                               # (N, H)
    bar_b = G.sum(axis=0, keepdims=True)                    # (1, H)
    bar_W = G.T @ X                                         # (H, D)
    if fault == "missing bias sum":
        bar_b = G[:1]                                       # keeps one example only
    if fault == "double average":
        bar_W, bar_b = bar_W / N, bar_b / N                 # divides by N a second time
    if fault == "misplaced transpose":
        bar_W = X.T @ G                                     # (D, H): the transpose of the right answer
    return bar_W, bar_b


def nudged(W, b, X, T, h=1e-6):
    out_W, out_b = np.zeros_like(W), np.zeros_like(b)
    for index in np.ndindex(*W.shape):
        E = np.zeros_like(W)
        E[index] = h
        out_W[index] = (loss(W + E, b, X, T) - loss(W - E, b, X, T)) / (2 * h)
    for index in np.ndindex(*b.shape):
        E = np.zeros_like(b)
        E[index] = h
        out_b[index] = (loss(W, b + E, X, T) - loss(W, b - E, X, T)) / (2 * h)
    return out_W, out_b


def passes(actual, reference, atol=1e-8, rtol=1e-5):
    if actual.shape != reference.shape:
        return False
    if not (np.isfinite(actual).all() and np.isfinite(reference).all()):
        return False
    if not (np.isfinite(atol) and np.isfinite(rtol) and atol > 0 and rtol > 0):
        return False
    with np.errstate(over="ignore", invalid="ignore"):
        difference = np.abs(actual - reference)
        allowance = atol + rtol * np.maximum(np.abs(actual), np.abs(reference))
    return bool(np.all(np.isfinite(difference) & np.isfinite(allowance)
                       & (difference <= allowance)))


fixtures = {"N=1, D=2, H=2": (1, 2, 2), "N=3, D=2, H=2": (3, 2, 2), "N=3, D=2, H=4": (3, 2, 4)}
faults = [None, "missing bias sum", "double average", "misplaced transpose"]
print(f"{'fault':22s}" + "".join(f"{name:>16s}" for name in fixtures))
for fault in faults:
    rng = np.random.default_rng(3)                         # replay the same numerical fixtures for every fault
    row = f"{str(fault):22s}"
    for N, D, H in fixtures.values():
        X, T = rng.standard_normal((N, D)), rng.standard_normal((N, H))
        W, b = rng.standard_normal((H, D)), rng.standard_normal((1, H))
        ref_W, ref_b = nudged(W, b, X, T)
        got_W, got_b = gradients(W, b, X, T, fault)
        if got_W.shape != W.shape or got_b.shape != b.shape:
            row += f"{'shape error':>16s}"                  # a wrong shape is caught before any number is compared
        else:
            ok = passes(got_W, ref_W) and passes(got_b, ref_b)
            row += f"{'passes' if ok else 'DETECTED':>16s}"
    print(row)

# Invalid comparisons must fail even if inf <= inf would be True.
for label, actual, reference, atol, rtol in (
    ("equal finite", np.array([1.0]), np.array([1.0]), 1e-8, 1e-5),
    ("infinite input", np.array([np.inf]), np.array([0.0]), 1e-8, 1e-5),
    ("NaN input", np.array([np.nan]), np.array([0.0]), 1e-8, 1e-5),
    ("subtraction overflow", np.array([1e308]), np.array([-1e308]), 1e-8, 1e-5),
    ("allowance overflow", np.array([1e308]), np.array([1e308]), 1e308, 1e308),
    ("infinite tolerance", np.array([1.0]), np.array([0.0]), np.inf, 1e-5),
    ("shape mismatch", np.ones((1, 1)), np.ones(1), 1e-8, 1e-5),
):
    print("gate", label + ":", passes(actual, reference, atol, rtol))

# A directional check sees only one direction. Exercise 13 of the chapter:
correct, faulty = np.array([1.0, 2.0]), np.array([1.0, 99.0])
for direction in (np.array([1.0, 0.0]), np.array([0.0, 1.0]), np.array([1.0, 1.0])):
    print("direction", direction.tolist(), ": correct", float(correct @ direction), " faulty", float(faulty @ direction))

# The symmetric gate of exercise 14.
for a, b_, atol, rtol in ((1e-9, 0.0, 1e-12, 1e-6), (1e6 + 1e-4, 1e6, 1e-10, 1e-9)):
    allowance = atol + rtol * max(abs(a), abs(b_))
    print(f"|a - b| = {abs(a - b_):.6e}   allowance = {allowance:.6e}   passes: {abs(a - b_) <= allowance}")
```

<!-- out:NN06-17 -->
```text
fault                    N=1, D=2, H=2   N=3, D=2, H=2   N=3, D=2, H=4
None                            passes          passes          passes
missing bias sum                passes        DETECTED        DETECTED
double average                  passes        DETECTED        DETECTED
misplaced transpose           DETECTED        DETECTED     shape error
gate equal finite: True
gate infinite input: False
gate NaN input: False
gate subtraction overflow: False
gate allowance overflow: False
gate infinite tolerance: False
gate shape mismatch: False
direction [1.0, 0.0] : correct 1.0  faulty 1.0
direction [0.0, 1.0] : correct 2.0  faulty 99.0
direction [1.0, 1.0] : correct 3.0  faulty 100.0
|a - b| = 1.000000e-09   allowance = 1.001000e-12   passes: False
|a - b| = 9.999995e-05   allowance = 1.000000e-03   passes: True
```

- `loss` is the objective of the third worked example, computed forward only.
- `gradients` is a hand-written reverse pass for `W` and `b`. The argument `fault` plants one mistake: `G[:1]` keeps the first example's row in place of the sum over examples; dividing `bar_W` and `bar_b` by `N` again is the double average; `X.T @ G` is the matmul rule without the final transpose.
- `nudged` computes the reference from `loss` alone, one entry at a time. It never calls `gradients`.
- `passes` first checks matching shapes, finite entries and finite positive tolerances. It computes the difference and allowance inside `np.errstate`, which suppresses overflow warnings only for those operations. It then rejects nonfinite comparison results: even finite inputs can overflow during subtraction or in the allowance. `np.all` requires every entry to pass. The printed controls accept the equal finite pair and reject each invalid comparison; an infinite bound cannot certify agreement.
- The double loop runs every fault on every fixture. Resetting `rng` to seed 3 at the start of each fault row replays identical X, T, W and b arrays for each fixture, including the no-fault baseline. A gradient with the wrong shape is reported as `shape error` before any number is compared.
- Row `None` (no fault) passes everywhere: the check does not raise false alarms here. With N = 1 the missing bias sum and the double average both pass: one row is the whole batch, and dividing by 1 changes nothing. With N = 3 both are detected. The misplaced transpose is detected by numbers when D = H = 2 (the shapes agree, the values do not) and by shape when H = 4.
- After the gate controls, the three direction lines are steps 9 and 10, plus the direction `(1, 1)`.
- The last two lines are steps 1 to 8. In the second line the difference prints as `9.999995e-05`, not the `1e-4` of step 7. The literal `1e6 + 1e-4` is rounded to the nearest float64 before anything is subtracted: near one million the spacing between floats is `2⁻³³ ≈ 1.16·10⁻¹⁰`, so `1000000.0001` cannot be stored exactly, and the stored value minus `1e6` is `9.999994654…·10⁻⁵`. The hand calculation in step 7 is exact real arithmetic; the run shows the float version. The gap is far too small to change the verdict.

**Picture.**

![A table with four rows (no fault, missing bias sum, double average, misplaced transpose) and three columns of fixtures; the two cells for N = 1 with the bias-sum and double-average faults are hatched and marked "passes (MISSED)"](../../figures/NN06_audit_matrix.png)

*What to notice: the two hatched cells are faults that the N = 1 fixture cannot see. Every fault is seen by at least one fixture, and the correct code passes all three. A test suite needs the column that catches each row.*

**Common mistake.** Reporting "the gradient check passed" without saying on which shapes. The table shows two real faults passing a check on a batch of one. State the fixture: batch size above one, all axis lengths different, a seed that is not all ones.

**Why a researcher cares.** `code/09_transformer_numpy_backprop.py` checks every module with `numerical_gradient` (line 457) against a random seed `R` passed to `backward`, and section 15.10 of [chapter 15](../../../tutorial/15_backprop_by_hand.md), "Gradient checking as a discipline", lists what planted bugs look like. The laboratory for this chapter keeps its own protocol and wrong-control tests in `prereq/research/neural_networks/array_autodiff/`. A paper that introduces a custom backward rule is believed when it reports such a check with its fixtures and tolerances.

## Exercises

Write the shapes and assumptions first. Predict on paper before using either NumPy or the laboratory. For each numerical answer, identify whether its justification is an algebraic derivation, a finite example, or an observed run.

1. For `F(X)=X*X`, derive the differential and remainder. Prove that the remainder divided by `‖H‖_F` tends to zero. Then derive the VJP for an arbitrary same-shape seed G. Explain why replacing the differential by the entire finite change would be wrong.
2. For U=`[[1,2,3],[4,5,6]]` and V=`[[−1,0,2],[1,−2,0]]`, compute their Frobenius contraction. State why `U@V` is undefined, why `U@V.T` is defined, and why that matrix still is not the contraction. State what scalar objective an all-ones output seed selects.
3. Broadcast a source of shape `(3,1)` to `(2,3,4)`. Write its index map. For `G[b,i,k]=100b+10i+k`, derive all three source sensitivities without constructing the broadcast array. Explain both the summation axes and the final shape.
4. Let a=`[[2],[3]]`, b=`[[5,7,11]]`, Y=a*b, and G=`[[1,2,0],[−1,3,4]]`. Derive both VJP arrays and shapes. Give a concrete reason that reducing G before multiplying by the other operand gives the wrong general rule.
5. X has shape `(2,3,4)` and Y is its mean over axes `(0,2)` without retained dimensions. For seed `(8,16,24)`, describe every input sensitivity and its NumPy shape restoration. Compare the result with a forward sum over those same axes. Explain what changes for `axis=()`.
6. With residual shape `(N,H)`, compare `L1=ΣR²/(2N)` and `L2=ΣR²/(2NH)`. Derive both residual gradients. What happens when the entire example batch is duplicated? What happens when every output feature is duplicated? Explain why one tested shape cannot settle the denominator contract.
7. Let A=`[[1,−2,3]]`, B=`[[2,0],[1,−1],[0,4]]`, and G=`[[2,−1]]`. Compute C, `⟨G,C⟩_F`, and both matrix-product VJPs. Show one coefficient sum from each VJP and give all shapes.
8. For X=`[[1,0,−1],[2,1,0]]`, define Y=X@X.T and seed G=`[[1,2],[0,3]]`. Derive the full VJP to X by treating the two argument routes separately. Calculate its entries. Explain why replacing G by a symmetric matrix in every test could hide a missing route or transpose mistake.
9. Build `q=x*x` and `L=sum(q+q+x)` for x=(1,−2). Trace adjoints at L, q, and x, accounting for both repeated q uses and both multiplication slots. State what two backward calls with seeds one and two should return and what they must not do to the first result.
10. X=`[[2],[3]]` and Y=X*X. Give the VJP for G=`[[1],[−2]]`. Compare an all-ones seed and coordinate-selecting seeds. Why does the lab reject a seed of shape `(2,)`, and why is a scalar seed insufficient even though the forward expression is entrywise?
11. Predictions have shape `(2,1)` with entries zero and one, while targets have shape `(2,)` with those same values. Compute the accidentally broadcast residual and its entrywise mean squared error. Derive the prediction gradient of that wrong objective. Compare the intended paired objective and identify which validation boundary must prevent the mistake.
12. A caller creates an array containing two, records x and q=x*x, then overwrites the caller array with seven before backward. What should the snapshot-based engine return? Contrast reusing x twice with creating separate x and y leaves from the same original array and requesting xy. Explain numerical equality, storage sharing, and graph identity separately.
13. An audit tests only direction H=(1,0). The correct gradient is (1,2), but a faulty engine returns (1,99). Show why the directional audit passes and propose a test that detects the error. State why finitely many such checks still do not prove a nonlinear rule at every input.
14. Apply the symmetric gate with atol=10⁻¹² and rtol=10⁻⁶ to a=10⁻⁹,b=0. Then use atol=10⁻¹⁰ and rtol=10⁻⁹ for a=10⁶+10⁻⁴,b=10⁶. Which pair passes in real arithmetic? Explain why infinities, NaNs, or overflowed comparison arithmetic must be rejected before interpreting such inequalities.
15. Explain why a finite positive input to log can still be rejected by this float64 engine, and why a finite input to exp can fail. Distinguish the real function's domain from the interface's representability domain. Does using AD remove either problem?
16. Design an audit for a shared affine weight and broadcast bias that must detect missing bias collection, double averaging, and overwrite instead of accumulation. Specify a useful batch size and matrix shapes, the references, one ownership test, and which evidence would still be missing after every gate passes.

## Worked solutions

1. Expand `(X+H)*(X+H)−X*X=2X*H+H*H`. The first term is linear in H. Since `Σ_i H_i⁴≤(Σ_i H_i²)²`, taking square roots gives `‖H*H‖_F≤‖H‖_F²`; division by a nonzero `‖H‖_F` therefore tends to zero. Contracting the linear term with G gives `Σ_i (2G_iX_i)H_i`, so the VJP is `2G*X`, with X's shape. The finite increment includes H*H, which is not linear in H and is not part of the derivative.
2. The contraction is −1+0+6+4−10+0=−1. U and V are both `(2,3)`, so U@V would require three to equal two. U@V.T is `(2,2)`; its diagonal entries are the inner products of corresponding rows, and adding that diagonal yields −1, but the matrix itself has four entries. The direct contraction is the sum of corresponding entrywise products. An all-ones output seed selects the scalar sum of the output entries, not the complete output Jacobian.
3. `rho(b,i,k)=(i,0)`. For each i, sum over b=0,1 and k=0,1,2,3. The 100b terms total 400, the 10i terms total 80i, and the k terms total 12. The sensitivities are 412,492,572, stored as shape `(3,1)`. In padded coordinates `(1,3,1)`, reduce output axes zero and two with dimensions retained, then remove the inserted leading singleton. No division appears because broadcasting introduced no mean.
4. The a contribution is the rowwise sum of G*b: first row `5+14+0=19`; second `−5+21+44=60`, shape `(2,1)`. The b contribution is the columnwise sum of G*a: `2−3=−1`, `4+9=13`, `0+12=12`, shape `(1,3)`. For a, different columns have different multipliers 5,7,11. A row sum of G erases which multiplier belongs to which contribution, so it cannot generally reproduce the weighted sum.
5. Each mean groups 2·4=8 entries. Restore the seed to `(1,3,1)`, divide by eight, and broadcast to `(2,3,4)`. Every coordinate at middle-axis index zero receives one, at index one receives two, and at index two receives three, independently of the first and last indices. A sum gives eight, sixteen, and twenty-four instead. With `axis=()`, there is no grouped coordinate, the output retains `(2,3,4)`, the group size is one, and the reverse is the seed itself with that exact shape.
6. Differentiating each square yields `grad_R L1=R/N` and `grad_R L2=R/(NH)`. Duplicating all examples doubles both the summed contributions and the corresponding example denominator, so either objective and its shared-parameter gradients are unchanged in real arithmetic. Duplicating all output features doubles L1 but leaves L2 unchanged because only L2's denominator also doubles. For shared parameters duplicated consistently, the analogous contribution scaling follows the same sums. H=1 makes the formulas identical; N=1 can conceal an extra averaging error over examples. Definitions must select the intended objective before either test.
7. C has shape `(1,2)` and values `[[0,14]]`, giving contraction −14. `bar_A=G@B.T=[[4,3,−4]]`, shape `(1,3)`; its middle entry is `2·1+(−1)·(−1)=3`. `bar_B=A.T@G=[[2,−1],[−4,2],[6,−3]]`, shape `(3,2)`; entry `(2,1)` is `3·(−1)=−3`. These are coefficients of perturbations of different argument arrays. No inversion or square-matrix assumption was used.
8. The left matrix-product slot contributes G@X. The right slot contributes X.T@G to the transpose node, whose pullback contributes `(X.T@G).T=G.T@X` to X. Add them: `(G+G.T)@X`. Here `G+G.T=[[2,2],[2,6]]`, giving `[[6,2,−2],[14,6,−2]]`, shape `(2,3)`. With symmetric G the two routes have equal numerical values, so a faulty formula that doubles the wrong route can look correct. A missing route alone still gives half the result when nonzero; symmetry does not make every fault invisible. The nonsymmetric seed distinguishes the two routes.
9. L=9 and its scalar adjoint is one. The outer sum distributes one to each entry. Each of q's two uses contributes one, so `bar_q=(2,2)`. Its two multiplication slots each contribute `bar_q*x=2x`; the direct x path adds `(1,1)`. Thus `bar_x=(5,−7)`. Seed two gives `(10,−14)`. Each call must start from fresh zero buffers and preserve the previous returned arrays; returning `(15,−21)` from unintended cross-call accumulation violates this contract.
10. The VJP is `2G*X=[[4],[−12]]`. Ones select the sum and give `[[4],[6]]`. The first coordinate seed `[[1],[0]]` gives `[[4],[0]]`; the second `[[0],[1]]` gives `[[0],[6]]`. A `(2,)` seed has a different coordinate space and could broadcast into the wrong shape. A scalar supplies no declared weighting of the two output coordinates; this API requires that choice explicitly, even if another interface might choose a default sum convention.
11. The residual is `[[0,−1],[1,0]]`; the mean of its four squares is 1/2. For prediction p_i, differentiate the two entries in row i: `(2/4)Σ_j(p_i−y_j)`. The gradient is the column `[−1/2,1/2]`. Proper paired residuals are both zero, so the intended loss and gradient are zero. Generic broadcasting and AD can be internally correct here; target-shape validation at the modeled loss or application boundary must enforce pairing. The laboratory's binary-loss primitive enforces its exact target shape.
12. The recorded value is two, q is four, and its derivative with respect to that leaf is four. The caller's later value seven belongs to a different current array state. Separate x and y leaves with values two give xy=4 and two independent partials, two and two; reusing one x identifies the two argument coordinates and adds them to four. Equal values do not identify variables. Shared caller storage does not survive the leaf-copy boundary. The repeated handle, not the ndarray's original address, expresses shared graph identity.
13. Both contractions with H are one, so that direction sees none of the second-coordinate error. Direction `(0,1)` produces two versus ninety-nine; coordinate checks over both basis directions detect it. At one fixed point, checking a full basis determines a linear map's action in exact arithmetic. A finite numerical tolerance and finitely many chosen points still do not establish the rule at every point of a nonlinear function or every accepted shape.
14. The first allowance is `10⁻¹²+10⁻¹⁵=1.001·10⁻¹²`, much smaller than 10⁻⁹, so it fails. The second difference is 10⁻⁴ and allowance is approximately 0.0010000001001, so it passes. Actual stored decimal values introduce tiny rounding differences that do not change these widely separated outcomes. An infinite reference or allowance makes the comparison meaningless as an accuracy gate, while NaN comparisons need not behave like ordered real numbers. Compute differences and bounds under an explicit finite-value policy; accepting “finite inputs” alone does not prevent subtraction overflow.
15. A tiny positive float64 x is in the real logarithm's domain, but its derivative 1/x may exceed float64's largest finite value. Likewise, a sufficiently large finite x gives a real exp(x) that exceeds that representation. The interface rejects an unrepresentable forward value or required derivative even though the real expression may exist. AD supplies derivative formulas rather than a finite-difference approximation; those formulas still execute with rounding and range limits.
16. One suitable fixture uses N=3,D=2,H=4, with nonzero unequal entries and a shared `(4,2)` weight leaf used in more than one graph route, plus a `(1,4)` bias reused by all three examples. Declare the exact loss denominator, compare every parameter coordinate against a hand-checkable case and a separately expressed scalar reference, then use a separately evaluated forward objective for finite differences. Require rejection of a wrong bias gradient that keeps only one example, a full correct gradient divided by N again, and an overwrite control dropping a shared route. Mutate original inputs and returned gradient arrays between repeated backward calls and require the stored computation's result to remain unchanged. Passing establishes those cases and controls; it does not prove every input, all possible mutation attacks, higher derivatives, measured speedup, GPU execution, or held-out predictive performance.

## Checkpoint

Without consulting a formula table, derive a broadcast pullback and both matrix-product pullbacks from the contraction identity. Trace one shared node through two different uses and state why ancestor discovery and numerical accumulation treat repetition differently. Given an output shape, say exactly what a seed means and which input-shaped arrays one backward call must return.

Then execute the two standalone examples and the dependent graph recipe, compare their values with your predictions, and inspect the laboratory's tests and report. Explain one case that checks mathematics, one that checks ownership, one that checks invalid-input rejection, and one wrong control that checks the audit itself. Before proceeding to a larger model, you should be able to locate every objective denominator, identify the stored values used by each local rule, and distinguish a proven identity from the observed behavior of this finite implementation.

[Previous research chapter](05_building_a_scalar_autodiff_engine.md) · [Array AD laboratory](array_autodiff/README.md) · [Neural-network track](README.md)

## Thinking like a researcher

### Questions to ask every time

1. What is the shape of every value, and does every sensitivity have the shape of its value?
2. Which scalar is being differentiated: a scalar output, or `sum(G * Y)` for a stated seed `G`?
3. For each input entry of this operation: which output entries did it reach? One: multiply. Several: multiply and add.
4. Was anything broadcast? Then the reverse rule sums over the broadcast axes.
5. Was anything reduced? Then the reverse rule copies back, and a mean divides by the count once.
6. Is any node used more than once, or any index repeated? Then contributions are added.
7. Would my test still pass if a transpose were missing, a sum were a mean, or the batch had one example? If so, the fixture is too symmetric.
8. Does the adjoint identity hold for random `G` and `H`?

### Where this lives in real systems

- `code/09_transformer_numpy_backprop.py`: `Linear.backward` (lines 148 to 155) is the matmul rule plus the bias sum; `Embedding.backward` (line 83) is scatter-add with `np.add.at`; `LearnedPositionalEncoding.backward` (line 124) is the reverse of broadcasting over the batch; `Attention.backward` (lines 246 to 256) is the matmul rule on stacks, with `swapaxes(-1, -2)` as the transpose; `split_heads` (lines 264 to 266) reshapes then transposes; `merge_heads` (lines 269 to 271) transposes back then reshapes back. Each is the reverse rule of the other.
- [Chapter 15 of the tutorial](../../../tutorial/15_backprop_by_hand.md) derives each of these by hand (15.3 to 15.8), checks them numerically (15.10) and compares them with PyTorch autograd (15.12).
- [Part 8 of the line-by-line walk-through](../../../tutorial/00_transformer_line_by_line_8_backward_pass_part_1.md) reads the same file one line at a time: shapes (8.4), embedding (8.8), linear (8.10), ReLU (8.11).
- PyTorch autograd performs the same procedure on tensors. For real outputs, its `backward` requires an explicit `gradient` argument (the seed) when the output has more than one element. A one-element output can use an implicit seed of one even with shape `(1,)` or `(1, 1)`. Gradients accumulate into the leaves' `.grad`; saved forward values are normally freed, so reuse needs a rebuilt or deliberately retained graph.
- The laboratory engine of this chapter, `prereq/research/neural_networks/array_autodiff/engine.py`, is the complete version of the small tapes in the snippets, with input validation.

### A small investigation

**Question.** Can the dot-product test, with no finite differences and no step size, detect the five planted faults in the seven linear cases below? How must its setup change for a nonlinear operation?

**Method.** The seven cases below use maps that are linear in the differentiated input, with any other operand held fixed: `H ↦ H @ B`, `H ↦ H.sum(axis=...)`, `H ↦ H[ids]` and so on. For a linear map `J` the adjoint identity says `sum(G * J(H)) = sum(J*(G) * H)` for every `H` and `G`. So draw random `H` and `G`, compute both sides, and compare. This is called the **dot-product test**.

For a nonlinear operation F, fix a forward input X and test the linear map `J(H) = DF(X)[H]`, not `F(H)`. For example, for `F(x) = exp(x)` at X = 1, the differential is `J(H) = exp(1)·H`. At H = 0 and G = 1, both adjoint contractions are zero; substituting `F(H)` instead gives `exp(0) = 1` on the left and rejects a correct reverse rule. Addition of a fixed nonzero bias is affine: its differential sends H to H, without adding the bias. The derivative must be established separately, by a derivation or an independent numerical check.

**Prediction, written before running.** For the seven correct rules the two sides agree to rounding error, a relative mismatch below `1e-12`. For the five wrong rules (mean in place of sum, extra division in the sum rule, missing transpose on a square matrix, same axes on a cube, buffered `+=`) the mismatch is of ordinary size, not small.

**Criterion, fixed before running.** A rule passes if the relative mismatch is below `1e-12`. The prediction is wrong if any correct rule fails or any wrong rule passes.

<!-- run:NN06-18 -->
```python
import numpy as np

rng = np.random.default_rng(0)


def unbroadcast(gradient, shape):
    while gradient.ndim > len(shape):
        gradient = np.sum(gradient, axis=0)
    for axis, size in enumerate(shape):
        if size == 1 and gradient.shape[axis] != 1:
            gradient = np.sum(gradient, axis=axis, keepdims=True)
    return gradient


def dot(U, V):
    return float(np.sum(U * V))


def test(name, forward_linear, reverse, in_shape, out_shape):
    """Compare <G, J[H]> with <J*[G], H> for random G and H. J is linear, so J[H] is the forward map itself."""
    H, G = rng.standard_normal(in_shape), rng.standard_normal(out_shape)
    left, right = dot(G, forward_linear(H)), dot(reverse(G), H)
    scale = max(abs(left), abs(right), 1e-300)
    return name, abs(left - right) / scale


B = rng.standard_normal((3, 4))
A = rng.standard_normal((2, 3))
ids = np.array([2, 0, 2, 1])
axes = (1, 2, 0)
cases = [
    ("broadcast (3,1) -> (2,3,4)", lambda H: np.broadcast_to(H, (2, 3, 4)), lambda G: unbroadcast(G, (3, 1)), (3, 1), (2, 3, 4)),
    ("sum over axes (0,2)", lambda H: H.sum(axis=(0, 2)), lambda G: np.broadcast_to(G[None, :, None], (2, 3, 4)), (2, 3, 4), (3,)),
    ("matmul, left operand", lambda H: H @ B, lambda G: G @ B.T, (2, 3), (2, 4)),
    ("matmul, right operand", lambda H: A @ H, lambda G: A.T @ G, (3, 4), (2, 4)),
    ("transpose axes (1,2,0)", lambda H: H.transpose(axes), lambda G: G.transpose(np.argsort(axes)), (2, 3, 4), (3, 4, 2)),
    ("reshape (2,6) -> (3,4)", lambda H: H.reshape(3, 4), lambda G: G.reshape(2, 6), (2, 6), (3, 4)),
    ("gather rows [2,0,2,1]", lambda H: H[ids], lambda G: (lambda Z: (np.add.at(Z, ids, G), Z)[1])(np.zeros((3, 5))), (3, 5), (4, 5)),
]
wrong = [
    ("WRONG broadcast: mean, not sum", lambda H: np.broadcast_to(H, (2, 3, 4)),
     lambda G: G.mean(axis=(0, 2)).reshape(3, 1), (3, 1), (2, 3, 4)),
    ("WRONG sum: divide by the count", lambda H: H.sum(axis=(0, 2)),
     lambda G: np.broadcast_to(G[None, :, None], (2, 3, 4)) / 8, (2, 3, 4), (3,)),
    ("WRONG matmul: G @ B on square B", lambda H: H @ B[:, :3], lambda G: G @ B[:, :3], (2, 3), (2, 3)),
    ("WRONG transpose: same axes on a cube", lambda H: H.transpose(axes), lambda G: G.transpose(axes), (3, 3, 3), (3, 3, 3)),
    ("WRONG gather: buffered +=", lambda H: H[ids],
     lambda G: (lambda Z: (Z.__setitem__(ids, Z[ids] + G), Z)[1])(np.zeros((3, 5))), (3, 5), (4, 5)),
]
print("rule                                    relative mismatch of the two inner products")
for case in cases + wrong:
    name, mismatch = test(*case)
    print(f"{name:39s} " + ("below 1e-12   ok" if mismatch < 1e-12 else f"{mismatch:.3f}         VIOLATED"))
```

<!-- out:NN06-18 -->
```text
rule                                    relative mismatch of the two inner products
broadcast (3,1) -> (2,3,4)              below 1e-12   ok
sum over axes (0,2)                     below 1e-12   ok
matmul, left operand                    below 1e-12   ok
matmul, right operand                   below 1e-12   ok
transpose axes (1,2,0)                  below 1e-12   ok
reshape (2,6) -> (3,4)                  below 1e-12   ok
gather rows [2,0,2,1]                   below 1e-12   ok
WRONG broadcast: mean, not sum          0.875         VIOLATED
WRONG sum: divide by the count          0.875         VIOLATED
WRONG matmul: G @ B on square B         1.917         VIOLATED
WRONG transpose: same axes on a cube    1.887         VIOLATED
WRONG gather: buffered +=               0.416         VIOLATED
```

**Reading the result.** All seven correct rules pass; all five wrong rules are violated, with mismatches between 0.4 and 1.9. All five wrong rules return arrays of exactly the input's shape (`(3, 1)`, `(2, 3, 4)`, `(2, 3)`, `(3, 3, 3)` and `(3, 5)`), so a shape check would have accepted every one of them; only the numbers expose them. In the code, `test` draws `H` with the input's shape and `G` with the output's shape from the seeded generator, `left` is `sum(G * J(H))`, `right` is `sum(J*(G) * H)`, and the mismatch is their difference divided by the larger size. Two reverse rules in the list are written as one-line expressions with a trick that needs reading slowly. `(lambda Z: (np.add.at(Z, ids, G), Z)[1])(np.zeros((3, 5)))` defines a function of `Z` and calls it at once on a fresh `(3, 5)` array of zeros; inside, the tuple `(np.add.at(Z, ids, G), Z)` is built from left to right, so `np.add.at` first adds the rows of `G` into `Z` in place (it returns `None`), and `[1]` then picks the second item, the filled `Z`. As ordinary lines it is `Z = np.zeros((3, 5))`, then `np.add.at(Z, ids, G)`, then return `Z`. The wrong gather rule does the same with `Z.__setitem__(ids, Z[ids] + G)`, which is the method that the statement `Z[ids] = Z[ids] + G` calls: a buffered assignment, so a repeated index keeps only one contribution.

**What this does not show.** The test checks that the reverse rule is the adjoint of the linear map that was passed in. It does not check that this linear map is the right differential of a nonlinear operation such as `tanh`; that needs a separate derivation or an independent finite-difference check. One random draw can also miss a fault that affects only a few entries; several draws and several shapes reduce that risk.

### Say it in one minute

"Array reverse mode answers one question: given how much a scalar changes per unit change of each output entry, how much does it change per unit change of each input entry? The answer for each operation is its vector–Jacobian product, and it always has the input's shape. I find it by asking which output entries each input entry reached. An entrywise function reaches one, so the rule is a multiplication. A broadcast copies an entry into many places, so the rule sums over the broadcast axes. A sum collects many entries, so the rule copies back, and a mean also divides by the count. A matrix product `C = A @ B` gives `bar_A = G @ B.T` and `bar_B = A.T @ G`; I check the transposes by saying the shapes aloud on a nonsquare example. Reshape and transpose move sensitivities back where the values came from. A lookup with repeated indices adds once per occurrence. A node with several users adds their contributions. For one scalar loss, one backward pass gives every gradient at the cost of a few forward passes, where forward mode would need one pass per parameter. I trust a rule after it passes the dot-product test and a finite-difference check on a fixture with unequal axis lengths and more than one example."

## More practice, fully worked

**Problem 1 (by hand: broadcast multiplication).** `X = [[1, 2], [3, 4]]`, `r = [10, 20]` with shape `(2,)`, `Y = X * r`, and the sensitivity of `Y` is `G = [[1, 1], [2, −1]]`. Find `bar_r` and `bar_X`.

*Solution.* `r` is broadcast over the two rows: `Y[i,j] = X[i,j]·r[j]`. Entry `r[0]` is used by `Y[0,0]` with slope `X[0,0] = 1` and by `Y[1,0]` with slope `X[1,0] = 3`. So `bar_r[0] = G[0,0]·1 + G[1,0]·3 = 1 + 6 = 7`. Entry `r[1]` is used by `Y[0,1]` with slope 2 and by `Y[1,1]` with slope 4: `bar_r[1] = 1·2 + (−1)·4 = −2`. So `bar_r = (7, −2)`, which is `(G * X).sum(axis=0)`: multiply first, then sum over the broadcast axis. `X` was not broadcast: `bar_X = G * r = [[10, 20], [20, −20]]`.

**Problem 2 (by hand: a matrix product).** `A = [[1], [2]]` (shape `(2, 1)`), `B = [[3, −1]]` (shape `(1, 2)`), `G = [[1, 0], [2, 1]]`. Find `C`, `phi = sum(G * C)`, `bar_A` and `bar_B`, and check the shapes aloud.

*Solution.* `C = A @ B = [[3, −1], [6, −2]]`, shape `(2, 2)`. `phi = 1·3 + 0·(−1) + 2·6 + 1·(−2) = 13`. `bar_A = G @ B.T`: shapes "two by two, times two by one, gives two by one, the shape of A". Row 0: `1·3 + 0·(−1) = 3`. Row 1: `2·3 + 1·(−1) = 5`. So `bar_A = [[3], [5]]`. `bar_B = A.T @ G`: shapes "one by two, times two by two, gives one by two, the shape of B". Column 0: `1·1 + 2·2 = 5`. Column 1: `1·0 + 2·1 = 2`. So `bar_B = [[5, 2]]`. Check: the map is linear in `A`, so `sum(bar_A * A) = 3·1 + 5·2 = 13 = phi`, and likewise `sum(bar_B * B) = 5·3 + 2·(−1) = 13`.

**Problem 3 (find and repair).** A dense layer stores `W` with shape `(H, D)` and computes `P = X @ W.T + b`. Its backward method is:

```text
bar_W = X.T @ G
bar_b = G.mean(axis=0, keepdims=True)
bar_X = G @ W
```

Find the two faults and repair them. Which test shapes reveal each?

*Solution.* Fault one: `X.T @ G` has shape `(D, N) @ (N, H) = (D, H)`, the transpose of `W`'s shape. It is the sensitivity of the node `W.T`, and the transpose rule has not been applied. Repair: `bar_W = (X.T @ G).T`, which equals `G.T @ X` (snippet NN06-09 prints both). A fixture with `D ≠ H` shows it as a shape error; with `D = H` only the numbers show it (the row "misplaced transpose" in the output of NN06-17). Fault two: the bias was broadcast over the batch, so its gradient is a sum, `G.sum(axis=0, keepdims=True)`. The mean divides by N, although nothing in `P = X @ W.T + b` divided `b` by N. If the loss above the layer is itself a mean over the N examples (as in the third worked example), its factor `1/N` is already inside `G`, and the mean divides by N a second time; if the loss is a sum, the mean introduces a factor `1/N` that belongs nowhere. A fixture with N = 1 cannot see this; any N above 1 can. `bar_X = G @ W` is correct: `(N, H) @ (H, D) = (N, D)`.

**Problem 4 (explain aloud).** Explain to someone who knows the scalar chain rule why the gradient of a bias is a sum over the batch and not a mean.

*Solution (a model spoken answer).* "The bias is one number per output unit, and the layer adds that same number to every example in the batch. So if there are three examples, the bias is used three times. If I move the bias by a small amount, all three predictions move, and the loss changes by the sum of the three effects: each effect is that example's sensitivity times one. That is the scalar rule for a variable that is used in several places: add the contributions. Nothing in the forward pass divided the bias by three, so nothing in the backward pass divides by three either. If the loss is a mean over examples, the factor one-third is already inside each example's sensitivity, because it entered when the loss was differentiated. Taking a mean again would count it twice."

**Problem 5 (coding: stacks of matrices).** `A` has shape `(2, 3, 4)` and `B` has shape `(2, 4, 5)`: each is a stack of 2 matrices, and `A @ B` multiplies them pair by pair (the NumPy manual: arrays with more than two axes are "treated as a stack of matrices residing in the last two indexes"). Write the two reverse rules and test them. This operation is not in the laboratory engine.

*Solution.*

<!-- run:NN06-19 -->
```python
import numpy as np

rng = np.random.default_rng(1)
A = rng.integers(-3, 4, size=(2, 3, 4)).astype(np.float64)      # a stack of 2 matrices, each (3, 4)
B = rng.integers(-3, 4, size=(2, 4, 5)).astype(np.float64)      # a stack of 2 matrices, each (4, 5)
G = rng.integers(-3, 4, size=(2, 3, 5)).astype(np.float64)      # the shape of C = A @ B

C = A @ B                                                        # matmul treats the last two axes as matrices
bar_A = G @ B.transpose(0, 2, 1)                                 # swap only the last two axes
bar_B = A.transpose(0, 2, 1) @ G
print("shapes: C", C.shape, " bar_A", bar_A.shape, " bar_B", bar_B.shape)

# Check 1: each matrix of the stack follows the two-dimensional rule.
for s in range(2):
    print(f"stack entry {s}: bar_A matches G[s] @ B[s].T: {np.array_equal(bar_A[s], G[s] @ B[s].T)}"
          f"   bar_B matches A[s].T @ G[s]: {np.array_equal(bar_B[s], A[s].T @ G[s])}")

# Check 2: the adjoint identity with integer perturbations (exact in floats).
H = rng.integers(-2, 3, size=A.shape).astype(np.float64)
K = rng.integers(-2, 3, size=B.shape).astype(np.float64)
left = float(np.sum(G * (H @ B + A @ K)))
right = float(np.sum(bar_A * H) + np.sum(bar_B * K))
print("adjoint identity:", left, "=", right)

# The tempting mistake: .T reverses ALL axes of a rank-3 array.
print("B.T has shape", B.T.shape, " but the rule needs", B.transpose(0, 2, 1).shape)
try:
    G @ B.T
except ValueError:
    print("G @ B.T -> ValueError: the shapes do not line up")
```

<!-- out:NN06-19 -->
```text
shapes: C (2, 3, 5)  bar_A (2, 3, 4)  bar_B (2, 4, 5)
stack entry 0: bar_A matches G[s] @ B[s].T: True   bar_B matches A[s].T @ G[s]: True
stack entry 1: bar_A matches G[s] @ B[s].T: True   bar_B matches A[s].T @ G[s]: True
adjoint identity: 166.0 = 166.0
B.T has shape (5, 4, 2)  but the rule needs (2, 5, 4)
G @ B.T -> ValueError: the shapes do not line up
```

The rule is the two-dimensional rule applied to each pair, so the transpose must exchange only the last two axes: `B.transpose(0, 2, 1)`. The first check compares each matrix of the stack with the two-dimensional formula. The second is the adjoint identity with whole-number perturbations `H` and `K`, which is exact in floating point: both sides are 166. The tempting `B.T` reverses all three axes, giving shape `(5, 4, 2)`, and the product then fails. With equal axis lengths it would not fail, and would be wrong. `code/09_transformer_numpy_backprop.py` writes this transpose as `swapaxes(-1, -2)` (lines 249 to 255).

**Problem 6 (machine learning: attention scores).** One attention head computes scores `S = Q @ K.T`, where row i of `Q` is the query of token i and row j of `K` is the key of token j, both of shape `(T, d)`. Given the sensitivity `dS` of the scores, derive `dQ` and `dK`, and say what a seed that selects the single score `S[0, 1]` returns.

*Solution.* Write `B = K.T`, so `S = Q @ B`. Left-operand rule: `dQ = dS @ B.T = dS @ K`. Shapes: "T by T, times T by d, gives T by d". Right-operand rule: `dB = Q.T @ dS`, shape `(d, T)`; `B` is the transpose of `K`, so the transpose rule gives `dK = (Q.T @ dS).T = dS.T @ Q`, shape `(T, d)`.

<!-- run:NN06-20 -->
```python
import numpy as np

# Attention scores for one head: S = Q @ K.T, shape (T, T). Row i = query i, column j = key j.
Q = np.array([[2.0, 0.0], [0.0, 1.0], [1.0, 1.0]])      # (T, d) = (3, 2)
K = np.array([[0.0, 1.0], [2.0, 0.0], [1.0, 1.0]])      # (T, d) = (3, 2)
S = Q @ K.T
print("S = Q @ K.T")
print(S)

# Suppose the loss cares only about the score of query 0 with key 1: the seed selects that entry.
dS = np.zeros_like(S)
dS[0, 1] = 1.0
dQ = dS @ K              # matmul rule for the left operand, with B = K.T, so B.T = K
dK = dS.T @ Q            # right-operand rule gives Q.T @ dS for K.T; the transpose rule turns it into dS.T @ Q
print("dQ =", dQ.tolist(), " (only row 0 is nonzero, and it equals key 1)")
print("dK =", dK.tolist(), " (only row 1 is nonzero, and it equals query 0)")

# A general seed, checked by nudging.
dS = np.array([[1.0, -1.0, 0.0], [0.5, 0.0, 2.0], [0.0, 3.0, -2.0]])
dQ, dK = dS @ K, dS.T @ Q
h = 1e-6
nQ, nK = np.zeros_like(Q), np.zeros_like(K)
for index in np.ndindex(*Q.shape):
    E = np.zeros_like(Q)
    E[index] = h
    nQ[index] = (np.sum(dS * ((Q + E) @ K.T)) - np.sum(dS * ((Q - E) @ K.T))) / (2 * h)
    nK[index] = (np.sum(dS * (Q @ (K + E).T)) - np.sum(dS * (Q @ (K - E).T))) / (2 * h)
print("general seed: dQ equals nudged within 1e-7:", bool(np.max(np.abs(dQ - nQ)) < 1e-7),
      "  dK equals nudged within 1e-7:", bool(np.max(np.abs(dK - nK)) < 1e-7))
```

<!-- out:NN06-20 -->
```text
S = Q @ K.T
[[0. 4. 2.]
 [1. 0. 1.]
 [1. 2. 2.]]
dQ = [[2.0, 0.0], [0.0, 0.0], [0.0, 0.0]]  (only row 0 is nonzero, and it equals key 1)
dK = [[0.0, 0.0], [2.0, 0.0], [0.0, 0.0]]  (only row 1 is nonzero, and it equals query 0)
general seed: dQ equals nudged within 1e-7: True   dK equals nudged within 1e-7: True
```

`S[0, 1] = 4` is the dot product of query 0, `(2, 0)`, with key 1, `(2, 0)`. With a seed that is 1 at that entry and 0 elsewhere, `dQ` is zero except in row 0, where it equals key 1; `dK` is zero except in row 1, where it equals query 0. That is the derivative of a dot product: the slope with respect to one vector is the other vector. A general seed is confirmed by nudging. The transformer code has the same two lines with the scaling factor `1/sqrt(dk)`: `dQ = dS @ K / sqrt(dk)` (line 254) and `dK = dS.swapaxes(-1,-2) @ Q / sqrt(dk)` (line 255).

**Problem 7 (by hand: counting cost).** A two-layer network has D = 10 inputs, H = 64 hidden units and one output, with parameters `W1` of shape `(64, 10)`, `b1` of shape `(1, 64)`, `w2` of shape `(64, 1)` and `b2` of shape `(1, 1)`. The loss is one number. How many parameters are there, how many passes does forward mode need for the whole gradient, and how many does reverse mode need?

*Solution.* Parameters: `64·10 + 64 + 64 + 1 = 769`. Forward mode gives one directional derivative per pass, so the whole gradient takes 769 passes, each costing somewhat more than one evaluation of the loss. Reverse mode takes one forward pass and one backward pass. The last row of the output of NN06-13 counts it for N = 5 examples: 8,005 multiplications for reverse mode against 6,159,690 for forward mode, a ratio of 769.5.

## Notebook

The companion notebook is [`pqNN06_array_reverse_mode.ipynb`](../../../notebooks/prereq_steps/pqNN06_array_reverse_mode.ipynb) (source: `notebooks/prereq_steps/pqNN06_array_reverse_mode.py`). It is the workbench for this chapter: it derives each reverse rule with loops and then in one line, lets you change the arrays and the seeds, draws this chapter's figures live from `code/prereq_steps/figures/fNN06.py`, has one plot whose network size you can change (the cost of forward mode against reverse mode), and ends with five "Try it" tasks with worked answers. It uses NumPy and Matplotlib only and runs in a few seconds.

## Sources

The original layer's source checks are recorded in `runs/prereq_steps_20261208/NN06_sources_checked.md`. The sources opened again or added during the second review are recorded, with supporting phrases, in `runs/prereq_steps_20261208/second_pass/NN06_disposition.md`. The source records use the review date 2026-12-08.

**Primary sources**

1. Atılım Güneş Baydin, Barak A. Pearlmutter, Alexey Andreyevich Radul and Jeffrey Mark Siskind, "Automatic Differentiation in Machine Learning: a Survey", *Journal of Machine Learning Research* 18(153):1–43, 2018. <https://jmlr.org/papers/v18/17-468.html> (PDF: <https://jmlr.org/papers/volume18/17-468/17-468.pdf>), accessed 2026-12-08. Used for: the cost of the Jacobian by forward mode (n passes) and reverse mode (m passes) with the constant c, and the storage cost of reverse mode (section 3.2).
2. PyTorch documentation, version 2.15, "Autograd mechanics". <https://docs.pytorch.org/docs/2.15/notes/autograd.html>, accessed 2026-12-08. Used for: the recorded graph whose leaves are the input tensors and roots the output tensors, recreated at every iteration.
3. PyTorch documentation, version 2.15, `torch.Tensor.backward`. <https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.backward.html>, accessed 2026-12-08. Used for: an explicit `gradient` argument for real outputs with more than one element, with matching shape; accumulation in the leaves; freeing or retaining saved forward values. The behaviour was also run here with torch 2.15.0 (snippets NN06-15 and NN06-16).
4. NumPy v2.5 Manual, "Broadcasting". <https://numpy.org/doc/2.5/user/basics.broadcasting.html>, accessed 2026-12-08. Used for: the broadcasting rule (trailing dimensions first; equal or one; missing dimensions have size one).
5. NumPy v2.5 Manual, `numpy.ufunc.at`. <https://numpy.org/doc/2.5/reference/generated/numpy.ufunc.at.html>, accessed 2026-12-08. Used for: unbuffered accumulation for repeated indices, and the `a[[0,0]] += 1` example.
6. NumPy v2.5 Manual, `numpy.matmul`. <https://numpy.org/doc/2.5/reference/generated/numpy.matmul.html>, accessed 2026-12-08. Used for: two-dimensional arguments multiplied like conventional matrices; stacks of matrices in the last two indexes; the `ValueError` for mismatched inner sizes; `@` as shorthand.
7. NumPy v2.5 Manual, `numpy.transpose`. <https://numpy.org/doc/2.5/reference/generated/numpy.transpose.html>, accessed 2026-12-08. Used for: the meaning of the `axes` argument and `argsort(axes)` as the inverse.
8. NumPy v2.5 Manual, `numpy.broadcast_to`. <https://numpy.org/doc/2.5/reference/generated/numpy.broadcast_to.html>, accessed 2026-12-08. Used for: the result is a read-only view in which several elements may refer to one memory location.
9. NumPy v2.5 Manual, `numpy.sum`. <https://numpy.org/doc/2.5/reference/generated/numpy.sum.html>, accessed 2026-12-08. Used for: `axis` as a tuple and the meaning of `keepdims`.
10. PyTorch documentation, version 2.15, `torch.Tensor.is_leaf`. <https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.is_leaf.html>, accessed 2026-12-08. Used for: distinguishing a user-created leaf from the result of a tracked operation; default `.grad` retention.
11. NumPy v2.5 Manual, `numpy.argsort`. <https://numpy.org/doc/2.5/reference/generated/numpy.argsort.html>, accessed 2026-12-08. Used for: the positions that sort the axis labels and therefore invert a permutation.

**Secondary sources to expand with**

1. This repository, `tutorial/15_backprop_by_hand.md` and `code/09_transformer_numpy_backprop.py`: the same rules applied to every module of a transformer, with gradient checks. Opened for this lesson; the line numbers quoted above were read from the file on 2026-12-08.
2. This repository, `tutorial/00_transformer_line_by_line_8_backward_pass_part_1.md`: the backward pass read line by line.
3. This repository, prerequisite lessons 046 and 062 and the document `prereq/documents/01_automatic_differentiation/TUTORIAL.md`: the proofs of the rules used here and the general cost model.
4. Andrej Karpathy, micrograd, `micrograd/engine.py`. <https://github.com/karpathy/micrograd/blob/master/micrograd/engine.py>, accessed 2026-12-08. A scalar engine; useful to compare with the array tape here (the same accumulation with `+=`, no shapes).

**Unverified**

- The bound "c < 6" on the cost ratio is quoted from the survey above, which attributes it to Griewank and Walther, *Evaluating Derivatives* (2008). That book was not opened; the bound is cited here only as the survey reports it.
- The multiplication counts in snippet NN06-13 are a counting model written for this lesson (multiplications only; additions, `tanh` and memory traffic are ignored). They illustrate the scaling and are not a measurement of running time.
- The original text reports its examples under CPython 3.14.8 and NumPy 2.5.3. The snippets of this layer were run under Python 3.13.5 and NumPy 2.5.4 only.
