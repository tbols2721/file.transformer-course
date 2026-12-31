# Residual connections: shapes, path sums and limits

<!-- steps-layer: 2026-12-08 -->

This chapter has a step-by-step layer added on 2026-12-08. The original text is unchanged. Each numbered section is followed by a "Step by step" part that slows it down: how to say each formula aloud, which questions to ask about it, the arithmetic by hand with one operation per step, the same thing in Python line by line, and a picture. Run every snippet yourself and predict its output before you run it. The order of ideas is: one number through one block `y = x + f(x)`; its derivative `1 + f′(x)`; a full branch with all its parameters; a stack of blocks as a product of Jacobians, first with single numbers, then with matrices over 50 layers; the same product expanded into `2^n` paths; what can and cannot be promised about the size of the gradient; where the normaliser sits (post-norm and pre-norm); and the residual lines of the repository's Transformer. Chapter [NN11](11_normalization_and_state.md) supplies the normaliser used in section 6.


This chapter derives residual shapes, ordered paths and complete reverse rules from designed hand examples. The [source note](residual_mechanisms/SOURCE_AND_SCOPE.md) distinguishes those calculations from the separately demonstrated [standalone numerical API](residual_mechanisms/API.md). Read the mathematics before the [line-by-line code guide](residual_mechanisms/CODE_GUIDE.md); the generic primitive is not a trainer or a ResNet benchmark reproduction.

## Prerequisites

Start with [NN09 dense banks](09_trainable_deep_dense_networks.md), [NN10 regularization and stored masks](10_regularization_dropout_and_stopping.md), and [NN11 normalization](11_normalization_and_state.md). NN09 supplies the affine/activation chain and the single objective denominator; NN10 distinguishes a sampled forward function from a fixed realization; NN11 derives the complete normalization Jacobian. NN12 joins those pieces through an additional shortcut. It does not replace them or extend their actual engines by implication.

Use [021 shapes](../../lessons/03_linear_algebra/021_vectors_and_shapes.md), [023 composition](../../lessons/03_linear_algebra/023_matrices_and_linear_maps.md), [025 rank/nullspace](../../lessons/03_linear_algebra/025_spaces_bases_rank_and_nullspace.md), [028 singular values](../../lessons/03_linear_algebra/028_symmetric_matrices_and_svd.md), [029 conditioning](../../lessons/03_linear_algebra/029_pca_conditioning_and_numerical_rank.md), [045 Jacobians](../../lessons/05_calculus/045_multivariable_derivatives_and_jacobians.md), [046 shared-path reverse](../../lessons/05_calculus/046_multivariable_chain_rule_and_reverse_mode.md), [062 reuse adjoints](../../lessons/07_scientific_python/062_broadcasting_reductions_and_matrix_derivatives.md), [063 rounding](../../lessons/07_scientific_python/063_floating_point_rounding_and_error.md), and [064 array ownership](../../lessons/07_scientific_python/064_numpy_dtypes_ownership_and_numerical_contracts.md). The proofs needed here are also supplied locally. Probability is needed only when discussing an expectation over masks, not for a fixed multiplier's derivative.

## Learning goals

Define a dimensionally valid identity or learned projection shortcut. Derive forward perturbations, input adjoints, every branch/shortcut weight and bias gradient, and the scalar gain gradient. Expand a depth product into ordered paths without commuting matrices. Prove local singular-value bounds and construct cancellation, nonnormal and depth counterexamples. Compare pre/post normalization at their actual evaluation points. Locate the corresponding paths in the existing Transformer. Distinguish a local derivative, a finite arithmetic contract, a trainable integration and a task study.

## Mental model

A residual block offers two routes from an input to a common sum: the shortcut and a transformed branch. Adding the routes adds their local changes. That extra route can preserve information, reinforce a change or cancel it. A normalizer after the sum transforms both routes. A fixed dropout multiplier on the branch changes that branch only. A shortcut's presence is a graph fact; stable learning is a separate question.

## Speaking the language

A **vector** is an ordered coordinate list. A **shape** states every axis length and meaning. An **affine map** is a linear matrix map plus a bias. An **identity map** returns its input unchanged. A **shortcut** bypasses the transformed branch; a learned dimension-changing shortcut is often called a projection even when it is neither idempotent nor orthogonal. The **residual branch** F is the added transformation; the word residual here does not mean a regression error or eigenpair residual. **Composition** applies one function after another. A **Jacobian** is the matrix of local output partials with respect to input coordinates. An **adjoint** is the derivative of one scalar objective with respect to an intermediate array.

An **objective** L is the scalar whose derivatives we ask for. A **parameter** is a declared coordinate of the function; a **trainable** parameter is one a later optimizer may update. A **cache** retains the intermediate values/configuration of a particular forward calculation; a **version** identifies its matching parameter values/layout. A matrix's **rank** is the dimension of its output space; its **nullspace** consists of inputs it maps to zero. An **eigenvalue** λ has a nonzero vector v satisfying Kv=λv. An **orthogonal** square matrix U satisfies UᵀU=I and preserves Euclidean lengths. **Idempotent** means P²=P. **Coordinate reuse** means multiple outputs depend on the same parameter identity, so their scalar-objective derivative contributions add.

| Symbol | Meaning and spoken reading |
|---|---|
| x∈R^d, y∈R^e | Column input and output, widths d and e |
| θ | Branch parameters, fixed while differentiating x |
| F_θ:R^d→R^e | Differentiable transformed branch, “F theta” |
| α∈R | Scalar branch gain, not NN09's optimizer step size |
| P∈R^(e×d), c∈R^e | Column-layout shortcut matrix and optional shortcut bias |
| I_d | d-by-d identity, only for equal widths |
| J_F(x)∈R^(e×d) | Branch Jacobian evaluated at x |
| δx, δy | Small forward perturbations; they are not reverse gradients |
| g=∇_y L∈R^e | Upstream column adjoint of already specified scalar L |
| K=∂y/∂x | Complete block Jacobian |
| JVP=Kδx; VJP=Kᵀg | Forward local perturbation / column reverse result |
| ‖v‖₂, ‖K‖₂ | Euclidean length / induced maximum stretch |
| σ_min, σ_max | Minimum and maximum unit-direction stretch for square K |
| κ₂=σ_max/σ_min | Local linear condition number when σ_min>0 |
| X∈R^(B×d), G∈R^(B×e) | Row-batched input and upstream adjoint |
| S=Pᵀ∈R^(d×e) | Same shortcut in row-layout code |
| ⊙; Aᵀ | Coordinate multiplication; transpose |

Read `I+αJ_F` aloud as “identity plus alpha times the branch Jacobian.” It does not say “identity times the branch derivative.” Read `K₂K₁` as “apply K one, then K two.” Read `∂L/∂b_j` as “scalar-objective derivative with respect to shared feature bias j”; it sums every use of that same parameter. A **path** is an ordered sequence of graph edges. **Cancellation** means vector contributions sum to a smaller vector, possibly zero. A **nonnormal matrix** satisfies KᵀK≠KKᵀ; its eigenvalues alone need not describe its singular stretches.

## 1. Make the forward function well defined

An identity-shortcut block is `y=x+αF_θ(x)`. It requires e=d; a vector of width two cannot be added to a branch of width three by wishing for an identity. Addition requires the same logical coordinates, not just broadcastable storage. α is scalar and fixed for the input derivative. α=0 gives y=x even when F is nonzero. α=1 is the usual unscaled sum. There is no activation after this sum unless explicitly named.

For unequal widths or an explicitly learned shortcut, define

```text
y = P x + c + α F_θ(x),   P:(e,d), c:(e,).
```

Omitting c means a fixed zero shortcut bias, not an invisible trainable parameter. P need not preserve lengths or have full rank. An orthogonal projection is a special square P with P²=P and Pᵀ=P; an arbitrary learned shortcut is not that object. With P=I and c=0 the projection expression recovers the identity case, but a trainable P=I has additional parameter derivatives that a fixed identity does not have.

**Worked example 1** in [the hand set](residual_mechanisms/HAND_EXAMPLES.md) computes y and both routes for a signed linear branch. **Example 2** shows a valid 2→3 shortcut and all its derivatives. Neither is a model execution.

### Step by step: one residual block, forward, by hand

This part slows down `y = x + αF_θ(x)`, the requirement that the two widths agree, the gain `α`, and the learned shortcut `y = Px + c + αF(x)`.

**Say it aloud.**

- `y = x + f(x)`. Symbols: "y equals x plus f of x." Meaning: "the output is the input itself, plus a correction computed from the input."
- `y = x + αF_θ(x)`. "y equals x plus alpha times F theta of x." `α` (alpha) is one number that scales the branch. `θ` (theta) stands for all the branch's parameters.
- The two parts have names. The `x` that is copied is the **shortcut** (also "skip connection" or "identity path"). `F(x)` is the **branch** (also "residual branch" or "residual function"). The whole thing is a **residual block**.
- `y = Px + c + αF(x)`. "y equals P x plus c plus alpha F of x." Here the shortcut is not a copy; it is a matrix `P` times x plus a bias `c`. It is called a "projection shortcut" by custom, even though `P` is an ordinary matrix.
- Why the word "residual"? If the block should compute some target function `H(x)`, for the unscaled identity shortcut `y = x + F(x)`, the branch must supply `F(x) = H(x) − x`: what is left over after the input is subtracted. For `y = Px + c + αF(x)` with `α ≠ 0`, subtract `Px + c` from both sides, then divide by α: `F(x) = (H(x) − Px − c)/α`. At `α = 0`, the target can be met only if `H(x) = Px + c`; the branch cannot change that output. "Residual" means "what remains". He, Zhang, Ren and Sun write: "We explicitly reformulate the layers as learning residual functions with reference to the layer inputs" (source 1, abstract).

**How to think about it.**

1. What kind of object is each part? `x` is a vector of width d. `F(x)` is a vector of width e. A sum of two vectors needs `e = d`, entry for entry. Ask this first, before anything else.
2. What does the block compute when the branch outputs zero? `y = x + 0 = x`. The block is the identity map. A plain layer `y = f(x)` that outputs zero has destroyed its input.
3. So what is the easy thing for each kind of layer to do? For a plain layer, "do nothing" means learning `f(x) = x`, a specific non-trivial function. For an unscaled identity-shortcut block, "do nothing" means `F = 0` exactly. Small weights may give a small correction, depending on inputs and biases; they do not give exact zero. For `F(x) = 0.01x` at `x = 1`, the block gives `1.01`, not `1`. In the dense branch of section 3, `W₂ = 0` leaves `F = b₂`; setting both `W₂ = 0` and `b₂ = 0` gives zero for finite hidden values. He and co-authors motivate the design this way: "if an identity mapping were optimal, it would be easier to push the residual to zero than to fit an identity mapping by a stack of nonlinear layers" (source 1, section 1).
4. What does `α` do? `α = 1` is the ordinary block. `α = 0` switches the branch off. Values between scale the correction. It is a number in the forward function, not a learning rate.
5. What changes when the widths differ? An identity cannot map width 2 to width 3. Either the branch keeps the width (the Transformer does: every sub-layer outputs `d_model` numbers), or the shortcut uses a fixed or learned map `P` of shape `(e, d)`. A fixed map can pad `(1, 2)` to `(1, 2, 0)`. Source 1, section 3.3, offers zero padding (option A) as well as a learned projection (option B).
6. What is not in the block? No activation after the sum, no normaliser, no dropout, unless stated. Each of those is a separate decision (sections 6 and 7).

**By hand, every step.** First one number, with `f(x) = x²` and `x = 3`.

1. Shortcut: a copy of x. `3`.
2. Branch: `f(3) = 3·3 = 9`.
3. Sum: `y = 3 + 9 = 12`.

Now a vector (Hand example 1 of the chapter's set): `x = (1, 2)`, `F(x) = Ax` with `A = diag(2, −1)`, `α = 1/2`.

4. Branch, coordinate 1: `2·1 + 0·2 = 2`. Coordinate 2: `0·1 + (−1)·2 = −2`. So `F(x) = (2, −2)`.
5. Scale by α: `(1/2)·(2, −2) = (1, −1)`.
6. Add the shortcut, coordinate by coordinate: `y = (1 + 1, 2 + (−1)) = (2, 1)`.
7. With `α = 0`: `y = (1 + 0, 2 + 0) = (1, 2) = x`, although `F(x) = (2, −2)` is not zero.

Now the learned shortcut (Hand example 2): `x = (1, 2)`, `P = [[1, 0], [0, 1], [1, −1]]`, `c = (0, 1, 0)`, `F(x) = (x₁ + x₂, 2x₁, −x₂)`, `α = 1/2`.

8. `Px`: row 1 gives `1·1 + 0·2 = 1`; row 2 gives `0·1 + 1·2 = 2`; row 3 gives `1·1 + (−1)·2 = −1`. So `Px = (1, 2, −1)`, a vector of width 3.
9. `F(x) = (1 + 2, 2·1, −2) = (3, 2, −2)`. Half of it: `(3/2, 1, −1)`.
10. `y = Px + c + αF = (1 + 0 + 3/2, 2 + 1 + 1, −1 + 0 − 1) = (5/2, 4, −2)`.

**Picture.** The left panel shows steps 1 to 3: the solid line carries the copy, the dashed line goes through the branch, and the two meet at the plus sign. The right panel is the same block read backwards; section 2 explains it.

![Two diagrams of one residual block. Left, forward: a box "x = 3" sends a thick solid arrow labelled "shortcut: a copy of x (3)" to a plus sign, and a dashed arrow up to a box "f(x) = x squared = 9" which sends a dashed arrow down to the plus sign; the output is y = 12. Right, backward: the arrows are reversed; "dy = 2" enters the plus sign, the solid arrow carries "dy times 1 (2)", the dashed route passes a box "times f prime of x = 6, 2 times 6 = 12", and the two arrive at a box "dx = 14" with the note 2 + 12 = 14.](../../figures/NN12_block_routes.png)

**In Python, line by line.**

<!-- run:NN12-01 -->
```python
from fractions import Fraction as Fr

# One number through one residual block: y = x + f(x), with f(x) = x squared.
x = Fr(3)
branch = x * x            # the transformed route
shortcut = x              # the copy
y = shortcut + branch
print("x =", x, "  shortcut =", shortcut, "  branch f(x) =", branch, "  y =", y)

# A vector through a block with a gain: y = x + alpha * F(x), F(x) = A x, A = diag(2, -1).
x = [Fr(1), Fr(2)]
A = [[Fr(2), Fr(0)], [Fr(0), Fr(-1)]]
alpha = Fr(1, 2)
F = [A[0][0] * x[0] + A[0][1] * x[1], A[1][0] * x[0] + A[1][1] * x[1]]
scaled = [alpha * F[0], alpha * F[1]]
y = [x[0] + scaled[0], x[1] + scaled[1]]
print("F(x) =", [str(v) for v in F], "  alpha F(x) =", [str(v) for v in scaled], "  y =", [str(v) for v in y])

# alpha = 0 switches the branch off: the block returns its input.
print("alpha = 0:", [str(x[0] + 0 * F[0]), str(x[1] + 0 * F[1])])
# What the block must learn if the target is "return the input": F = 0, not F = identity.
print("plain layer needs f(x) = x; residual block needs F(x) =", [str(v - v) for v in x])
```

<!-- out:NN12-01 -->
```text
x = 3   shortcut = 3   branch f(x) = 9   y = 12
F(x) = ['2', '-2']   alpha F(x) = ['1', '-1']   y = ['2', '1']
alpha = 0: ['1', '2']
plain layer needs f(x) = x; residual block needs F(x) = ['0', '0']
```

- `from fractions import Fraction as Fr` gives exact fractions, so the printed values are the hand values.
- `branch = x * x` and `shortcut = x` are the two routes; `y = shortcut + branch` is the block. It prints `3`, `9`, `12`.
- `F = [A[0][0] * x[0] + A[0][1] * x[1], ...]` is the matrix-vector product written out: row 0 of A times x, then row 1 of A times x.
- `scaled = [alpha * F[0], alpha * F[1]]` is step 5; `y = [x[0] + scaled[0], x[1] + scaled[1]]` is step 6. Output `2, 1`.
- The `alpha = 0` line prints `1, 2`: the input.
- The last line prints what the branch must output for the block to return its input: `0, 0`.

**Common mistake.** Adding two arrays whose shapes are not equal but can be broadcast. NumPy raises an error for width 2 plus width 3. It raises no error for shape `(2,)` plus shape `(2, 1)`: it builds a `(2, 2)` table.

<!-- run:NN12-02 -->
```python
import numpy as np

x = np.array([1.0, 2.0])                       # width d = 2

# 1. A branch of another width cannot be added to x.
branch3 = np.array([3.0, 2.0, -2.0])           # width e = 3
try:
    x + branch3
except ValueError as e:
    print("width 2 + width 3 ->", type(e).__name__, ":", e)

# 2. The dangerous case: shapes that broadcast. No error, wrong object.
branch_column = np.array([[10.0], [20.0]])     # shape (2, 1) by accident
wrong = x + branch_column
print("shape (2,) + shape (2, 1) ->", wrong.shape, wrong.tolist())

# 3. A guard that refuses anything but equal shapes.
def residual_add(x, branch):
    if x.shape != branch.shape:
        raise ValueError(f"shortcut shape {x.shape} != branch shape {branch.shape}")
    return x + branch

try:
    residual_add(x, branch_column)
except ValueError as e:
    print("guarded add ->", e)

# 4. Different widths need a compatible shortcut; this example can be learned: y = P x + c + alpha F(x).
P = np.array([[1.0, 0.0], [0.0, 1.0], [1.0, -1.0]])    # shape (e, d) = (3, 2)
c = np.array([0.0, 1.0, 0.0])
F = np.array([x[0] + x[1], 2 * x[0], -x[1]])            # a branch from width 2 to width 3
alpha = 0.5
print("P x =", (P @ x).tolist(), "  F(x) =", F.tolist(), "  y =", (P @ x + c + alpha * F).tolist())
print("P is an orthogonal projection:", bool(P.shape[0] == P.shape[1] and np.allclose(P @ P, P) and np.allclose(P.T, P)))
```

<!-- out:NN12-02 -->
```text
width 2 + width 3 -> ValueError : operands could not be broadcast together with shapes (2,) (3,)
shape (2,) + shape (2, 1) -> (2, 2) [[11.0, 12.0], [21.0, 22.0]]
guarded add -> shortcut shape (2,) != branch shape (2, 1)
P x = [1.0, 2.0, -1.0]   F(x) = [3.0, 2.0, -2.0]   y = [2.5, 4.0, -2.0]
P is an orthogonal projection: False
```

- The first `try` shows the honest failure: `operands could not be broadcast together with shapes (2,) (3,)`.
- `x + branch_column` returns a `(2, 2)` array, `[[11, 12], [21, 22]]`. Nothing warns you. The "sum" is no longer a residual connection: every input coordinate was added to every branch coordinate.
- `residual_add` compares `x.shape != branch.shape` and refuses. A residual addition needs equal shapes, not broadcastable shapes.
- Part 4 is steps 8 to 10: `P @ x` gives `1, 2, −1` and `y` is `2.5, 4, −2`.
- The last line checks whether `P` is an **orthogonal projection** (square with `P·P = P` and `Pᵀ = P`, checked approximately here). A square idempotent matrix is a linear projection; symmetry distinguishes an orthogonal projection from an **oblique projection**, which projects along directions that need not be perpendicular to its image. For `P = [[1, 1], [0, 0]]`, multiplication gives `P² = [[1·1 + 1·0, 1·1 + 1·0], [0, 0]] = P`, but `Pᵀ = [[1, 0], [1, 0]] ≠ P`: an oblique projection. The rectangular shortcut in the snippet is not an orthogonal projection; "projection shortcut" is a name for a learned linear shortcut.

**Why a researcher cares.** In `code/transformer.py` the residual block is line 143, `return self.norm(x + self.dropout(sublayer(x)))`, and line 142 for the other order. The `x +` is the shortcut. Every sub-layer (attention, feed-forward) returns a tensor of shape `(B, T, d_model)`, the same as its input, so the fixed identity shortcut is always valid and the model has no projection shortcuts at all. That is one reason the Transformer has one width `d_model` from the embedding to the last layer. [The Transformer, line by line 4, section 4.10](../../../tutorial/00_transformer_line_by_line_4_feed_forward_residual_norm_encoder.md) walks those lines.

## 2. Derive the complete input and parameter reverse

Differentiability means `F(x+δx)=F(x)+J_F(x)δx+r(δx)`, with `‖r(δx)‖/‖δx‖→0`. Substitution gives `δy=(P+αJ_F)δx+αr(δx)`, hence

```text
K = P + α J_F(x);       identity case: K = I + α J_F(x).
δy = K δx to first order.
```

The scalar change is `δL=gᵀδy=gᵀKδx=(Kᵀg)ᵀδx`. Therefore

```text
g_x = Pᵀ g + α J_F(x)ᵀ g.
g_θ = α (∂F/∂θ)ᵀ g.
g_P = g xᵀ,       g_c = g,       g_α = gᵀ F(x).
```

These are partial derivatives holding other independent parameters fixed. The shortcut bias receives the unscaled g; the branch output bias receives αg. If a parameter is shared between routes, sum its contributions instead of treating copies as separate parameters. If α=0, every branch-parameter derivative is zero, but the derivative with respect to a trainable α can be nonzero because F(x) remains the derivative of αF. A forward implementation that skips F at α=0 cannot report that trainable-gain derivative without obtaining F by another declared route.

The identity contribution to g_x is exactly g before combination. The total is g+αJ_Fᵀg. The other summand may oppose it. **Example 3** has a perfect identity route and a zero total Jacobian. “There is an unchanged path” does not entail “the complete gradient is unchanged or nonzero.”

### Step by step: the derivative of a residual block is one plus the branch derivative

This part slows down `K = I + αJ_F(x)`, the reverse rule `g_x = g + αJ_Fᵀg`, the parameter gradients, and the warning that an unchanged path does not make an unchanged total.

**Say it aloud.**

- For one number: `dy/dx = 1 + f′(x)`. "d y d x equals one plus f prime of x." Meaning: "the slope of the block is the slope of the copy, which is one, plus the slope of the branch."
- `K = I + αJ_F(x)`. "K equals the identity plus alpha times the Jacobian of F at x." `K` is the Jacobian of the whole block. It is a sum of two matrices, not a product.
- `g_x = g + αJ_F(x)ᵀ g`. "g x equals g, plus alpha times J F transpose times g." Meaning: "the gradient arriving at the output is passed to the input twice: once unchanged through the shortcut, once through the branch; the two results are added."
- `g_α = gᵀF(x)`. "g alpha equals g dot F of x": the gradient of the gain is the dot product of the upstream gradient with the branch output.
- Words: `g` is an **adjoint** or **upstream gradient**, `∂L/∂y` for a scalar loss `L`. A **JVP** (Jacobian-vector product) `Kδx` pushes a small change forward. A **VJP** (vector-Jacobian product) `Kᵀg` pulls a gradient back.

**How to think about it.**

1. Why does a sum of routes give a sum of derivatives? Write `y = a + b` with `a = x` and `b = f(x)`. A sum changes by as much as its terms change: `∂y/∂a = 1`, `∂y/∂b = 1`. The copy has `da/dx = 1`. The branch has `db/dx = f′(x)`. The chain rule with two routes adds them: `1·1 + 1·f′(x)`.
2. What does a plain layer have instead? `y = f(x)` has slope `f′(x)` alone. If the branch is weak (`f′` near 0), the plain layer's slope is near 0 and the block's slope is near 1. That one sentence is the reason for this chapter.
3. Is the total slope at least 1? No. `1 + f′(x)` is smaller than 1 whenever `f′(x)` is negative, and equals 0 when `f′(x) = −1`. The shortcut guarantees that the number 1 is one of the two terms. It does not guarantee the sum.
4. Which point is the branch derivative taken at? At the block's actual input `x`. In a stack, each block has its own input.
5. What do the parameters receive? The branch parameters see the upstream gradient scaled by α, through the branch only. A learned shortcut's `P` and `c` see the unscaled `g`. A trainable `α` sees `gᵀF(x)`, which needs the branch output even when `α = 0`.
6. How do I check any of this? With the dot test: for any `δx` and any `g`, `gᵀ(Kδx)` must equal `(Kᵀg)ᵀδx`. And with a central difference.

**By hand, every step.** One number: `y = x + x²` at `x = 3`.

1. Copy route: `d(x)/dx = 1`.
2. Branch route: `d(x²)/dx = 2x = 6`.
3. Total: `1 + 6 = 7`.
4. Check by algebra: `y = x + x²`, so `dy/dx = 1 + 2x = 7` at 3.
5. Reverse with an upstream gradient `dy = 2`: the copy route delivers `2·1 = 2`; the branch route delivers `2·6 = 12`; `dx = 2 + 12 = 14`. This is the right panel of the picture in section 1.

The vector block of Hand example 1: `K = I + αA` with `A = diag(2, −1)`, `α = 1/2`, upstream `g = (3, 4)`.

6. `αA = diag(1, −1/2)`. `K = diag(1 + 1, 1 − 1/2) = diag(2, 1/2)`.
7. Forward, `δx = (1, −2)`: `Kδx = (2·1, (1/2)·(−2)) = (2, −1)`.
8. Reverse, shortcut part: `g = (3, 4)`.
9. Reverse, branch part: `αAᵀg = (1·3, (−1/2)·4) = (3, −2)`.
10. Sum: `g_x = (3 + 3, 4 − 2) = (6, 2)`.
11. Dot test: `gᵀ(Kδx) = 3·2 + 4·(−1) = 2`. `g_xᵀδx = 6·1 + 2·(−2) = 2`. Equal.
12. Gain gradient: `g_α = gᵀF(x) = 3·2 + 4·(−2) = −2`.
13. Read step 10 again: coordinate 2 has a shortcut derivative of 1 and a total derivative of `1/2`. The branch opposed the shortcut.

Cancellation (Hand example 3): `y = x + θx` with `θ = −1`, `x = 3`.

14. `y = 3 − 3 = 0`. Slope: `1 + θ = 0`. The input receives no gradient at all, although the copy route is present.
15. The output remains sensitive to the parameter: `∂y/∂θ = x = 3`. The loss gradient is `∂L/∂θ = g·3`, where `g = ∂L/∂y`. For `L = y`, `g = 1` and the gradient is 3. For `L = y²/2` at this zero output, `g = y = 0` and the gradient is zero. Output sensitivity alone does not guarantee an update.

**By hand, every step.** Why a trainable shortcut receives `g_P = gxᵀ`. Hold x, c, α and the branch parameters fixed; vary only the entries of P.

1. For `x = (1, 2)` and upstream `g = (3, 4)`, changing P gives `δy = (δP)x`. Its coordinates are `δy₁ = δP₁₁ + 2δP₁₂` and `δy₂ = δP₂₁ + 2δP₂₂` (matrix multiplication).
2. The first-order loss change is `δL = gᵀδy`. Substitution gives `δL = 3δP₁₁ + 6δP₁₂ + 4δP₂₁ + 8δP₂₂` (distributive law). Each coefficient is the derivative with respect to that entry, so `g_P = [[3, 6], [4, 8]]`.
3. In general, `δy_i = Σ_{j=1}^d δP_ij x_j`. Substitute into the loss change: `δL = Σ_{i=1}^e g_i δy_i = Σ_{i=1}^e Σ_{j=1}^d g_i x_j δP_ij`.
4. By the definition of the parameter gradient, `δL = Σ_i Σ_j (g_P)_ij δP_ij` to first order. The entries of δP can vary independently. Matching their coefficients gives `(g_P)_ij = g_i x_j`.
5. The matrix with those entries is the **outer product** `gxᵀ`: an e-entry column times a d-entry row, with shape `(e, d)`, the same as P. Say: "entry i j is upstream coordinate i times input coordinate j."
6. Check the concrete example with `δP = [[0, 1], [−1, 0]]`. The forward change is `(2, −1)`, so `gᵀδy = 3·2 + 4·(−1) = 2`. Summing gradient entries times perturbations gives `6 − 4 = 2` too. The snippet below checks both routes.

**In Python, line by line.**

<!-- run:NN12-03 -->
```python
# y = x + f(x) with f(x) = x squared. Derivative by the two-path rule, then checked.
def f(x):
    return x * x

def block(x):
    return x + f(x)

x = 3.0
path_copy = 1.0                 # d(x)/dx
path_branch = 2 * x             # d(x^2)/dx
print("copy path:", path_copy, "  branch path:", path_branch, "  sum:", path_copy + path_branch)

for h in (1e-1, 1e-3, 1e-5):
    central = (block(x + h) - block(x - h)) / (2 * h)
    print(f"h = {h:.0e}  central difference = {central:.10f}")

# Reverse mode: an upstream gradient dy arrives; both paths receive a copy; the results add.
dy = 2.0
dx = dy * 1.0 + dy * (2 * x)
print("upstream dy =", dy, "  dx = dy*1 + dy*f'(x) =", dx)
print("forgetting the copy path gives", dy * (2 * x), "  forgetting the branch gives", dy * 1.0)

# The same slope when f is small: the block is close to the identity and its slope is close to 1.
for a in (0.5, 0.1, 0.01, 0.0):
    print(f"f(x) = {a} x:  slope 1 + f' = {1 + a}   plain layer slope f' = {a}")
```

<!-- out:NN12-03 -->
```text
copy path: 1.0   branch path: 6.0   sum: 7.0
h = 1e-01  central difference = 7.0000000000
h = 1e-03  central difference = 7.0000000000
h = 1e-05  central difference = 7.0000000000
upstream dy = 2.0   dx = dy*1 + dy*f'(x) = 14.0
forgetting the copy path gives 12.0   forgetting the branch gives 2.0
f(x) = 0.5 x:  slope 1 + f' = 1.5   plain layer slope f' = 0.5
f(x) = 0.1 x:  slope 1 + f' = 1.1   plain layer slope f' = 0.1
f(x) = 0.01 x:  slope 1 + f' = 1.01   plain layer slope f' = 0.01
f(x) = 0.0 x:  slope 1 + f' = 1.0   plain layer slope f' = 0.0
```

- `path_copy = 1.0` and `path_branch = 2 * x` are steps 1 and 2; their sum prints `7.0`.
- The loop computes `(block(x + h) − block(x − h)) / (2h)` for three step sizes. For a quadratic the central difference has no truncation error, so all three print `7.0000000000`.
- `dx = dy * 1.0 + dy * (2 * x)` is step 5: `14.0`.
- The next line prints the two wrong answers: `12.0` if the copy route is forgotten, `2.0` if the branch is forgotten.
- The last loop compares a block and a plain layer for a weak branch `f(x) = a·x`: the block's slope is `1 + a`, the plain layer's is `a`. At `a = 0.01`: `1.01` against `0.01`.

<!-- run:NN12-04 -->
```python
import numpy as np

x = np.array([1.0, 2.0])
A = np.diag([2.0, -1.0])           # branch F(x) = A x, so its Jacobian is A at every x
alpha = 0.5
g = np.array([3.0, 4.0])           # upstream adjoint dL/dy for L = 3 y1 + 4 y2

def block(x):
    return x + alpha * (A @ x)

K = np.eye(2) + alpha * A
print("K = I + alpha J_F =\n", K)

dx = np.array([1.0, -2.0])
print("forward:  K dx =", K @ dx)
shortcut_part = g
branch_part = alpha * (A.T @ g)
gx = shortcut_part + branch_part
print("reverse:  shortcut", shortcut_part, " + branch", branch_part, " =", gx)
print("dot check:  g.(K dx) =", g @ (K @ dx), "   g_x.dx =", gx @ dx)

h = 1e-6
fd = np.array([(g @ block(x + h * e) - g @ block(x - h * e)) / (2 * h) for e in np.eye(2)])
print("finite differences of L:", fd.round(6))
print("gradient of a trainable alpha, g.F(x):", g @ (A @ x))

# Vary a trainable shortcut P while holding the input and the branch fixed.
gP = np.outer(g, x)                       # entry (i, j) is g[i] * x[j]
deltaP = np.array([[0.0, 1.0], [-1.0, 0.0]])
print("trainable shortcut g_P = g x^T:", gP.tolist())
print("shortcut-weight dot check:", g @ (deltaP @ x), (gP * deltaP).sum())

# Cancellation: the copy path is present and the total derivative is zero.
theta, xs = -1.0, 3.0
print("y = x + theta x at theta = -1:", xs + theta * xs, "  K = 1 + theta =", 1 + theta,
      "  dy/dtheta =", xs)
```

<!-- out:NN12-04 -->
```text
K = I + alpha J_F =
 [[2.  0. ]
 [0.  0.5]]
forward:  K dx = [ 2. -1.]
reverse:  shortcut [3. 4.]  + branch [ 3. -2.]  = [6. 2.]
dot check:  g.(K dx) = 2.0    g_x.dx = 2.0
finite differences of L: [6. 2.]
gradient of a trainable alpha, g.F(x): -2.0
trainable shortcut g_P = g x^T: [[3.0, 6.0], [4.0, 8.0]]
shortcut-weight dot check: 2.0 2.0
y = x + theta x at theta = -1: 0.0   K = 1 + theta = 0.0   dy/dtheta = 3.0
```

- `K = np.eye(2) + alpha * A` is step 6.
- `K @ dx` is the forward product of step 7.
- `shortcut_part = g` and `branch_part = alpha * (A.T @ g)` are steps 8 and 9, kept as two named values so the sum is visible. Their sum is `[6, 2]`.
- The dot check prints `2.0` twice.
- `fd` nudges each input coordinate by `±h` and differences the scalar `g @ block(x)`: `[6, 2]`, the same.
- `np.outer(g, x)` forms `g_P`, with rows `[3, 6]` and `[4, 8]`: entry `(i, j)` is `g[i] * x[j]` (source 6). `deltaP` changes two shortcut entries. `g @ (deltaP @ x)` computes the resulting loss change through the forward route; `(gP * deltaP).sum()` collects the parameter-gradient contributions. Both print `2.0`.
- The last line is the cancellation of steps 14 and 15: output `0.0`, input slope `0.0`, output sensitivity `dy/dtheta = 3.0`. Multiply that last value by the chosen objective's upstream gradient to obtain `dL/dtheta`.

**Common mistake.** Saying "the gradient through a residual block is at least as large as the upstream gradient because of the identity". Step 13 and step 14 are counterexamples: `1/2` and `0`. The correct statement is "one term of the sum is the upstream gradient itself". Whether the sum is large or small depends on the branch.

**Common mistake.** Reading `I + αJ_F` as "identity times the branch Jacobian", or implementing the reverse as `g = branch_backward(g)` without the `g +`. The snippet's `12.0` shows the size of that error for one block; section 7 shows it for a stack.

**Why a researcher cares.** The reverse rule is two characters of code. In `code/09_transformer_numpy_backprop.py` the block's backward pass is `dh = dy + self.ln2.backward(self.ffn.backward(dy))`: the `dy +` is the shortcut's copy of the upstream gradient. [The Transformer, line by line 9, section 9.3](../../../tutorial/00_transformer_line_by_line_9_backward_pass_part_2.md) derives this rule with the same `f(x) = x²` at `x = 3` and checks the value 7 against finite differences and PyTorch.

## 3. Full dense branch, shapes and bias reuse

Use the row convention employed by NN09 and the Transformer. For positive B,d,h,e,

```text
Z = X W₁ + b₁,        W₁:(d,h), b₁:(h,), Z:(B,h)
H = φ(Z),             H:(B,h)
F = H W₂ + b₂,        W₂:(h,e), b₂:(e,), F:(B,e)
Y = X S + c + αF,     S:(d,e), c:(e,), Y:(B,e).
```

Feature biases are reused across B. φ is coordinatewise; use a differentiable φ or a declared smooth ReLU branch. ReLU is max(0,z), slope one for z>0 and zero for z<0, and has no classical derivative at z=0. Selecting reverse slope zero at the kink is an algorithmic convention, not a theorem of differentiability. Smooth derivative comparisons must not cross a kink.

For G=∂L/∂Y, with L and its normalization already declared:

```text
E₂ = αG
dW₂ = Hᵀ E₂                db₂ = sum_rows E₂
dH = E₂ W₂ᵀ
E₁ = dH ⊙ φ′(Z)
dW₁ = Xᵀ E₁                db₁ = sum_rows E₁
dX_branch = E₁ W₁ᵀ
dS = Xᵀ G                  dc = sum_rows G
dX = G Sᵀ + dX_branch
dα = sum_(i,j) G_ij F_ij.
```

For a fixed identity, replace G Sᵀ by G and do not return dS/dc as trainable quantities. These are exactly the transposes of the column formulas: row weight W₁ corresponds to column matrix W₁ᵀ. Do not transpose a mathematical formula twice. Every dW shape matches its W, every db retains its feature axis, and dX has X's shape. On `(B,T,d)`, flatten only leading row uses for matrix products and sum `(B,T)` for biases; the branch operates independently at each position unless F includes position-mixing attention. A shared scalar α sums all output coordinates and row uses.

There are `dh+h+he+e` branch parameters. A learned shortcut adds `de` and, if c is trainable, e. Fixed identity adds zero. A trainable scalar α adds one. Batch size changes reuse sums, not parameter count. **Examples 4–5** work every branch/shortcut bias and the two-row reuse sum.

If the objective is a batch mean, its factor 1/B is already present in G. Never divide db or dW by B again. If it includes an NN10 penalty, add that separate penalty gradient once in the declared parameter layout. These block adjoints describe the data path; neither an optimizer nor a penalty appears merely because there is a shortcut.

### Step by step: a full dense branch, every shape and every gradient

This part slows down the row-convention formulas for a branch `X → Z → H → F`, a learned shortcut `S`, the gain `α`, and the eleven reverse lines.

**Say it aloud.**

- `Z = XW₁ + b₁`. "Z equals X times W one, plus b one." Rows of `X` are examples; this is the row convention, where a weight of shape `(d, h)` multiplies on the right.
- `H = φ(Z)`. "H equals phi of Z": the activation applied to every entry.
- `F = HW₂ + b₂`, then `Y = XS + c + αF`. "Y equals X S plus c plus alpha F."
- `E₂ = αG`. "E two equals alpha G": the adjoint that enters the branch is the upstream adjoint scaled by the gain.
- `dW₂ = HᵀE₂`. "d W two equals H transpose times E two." `db₂ = sum_rows E₂`: "d b two is E two summed over the rows."
- `dX = GSᵀ + dX_branch`. "d X equals G S transpose, plus the branch's d X." Two routes, added.

**How to think about it.**

1. Write the shape beside every line before computing anything. `X:(B, d)`, `W₁:(d, h)`, `Z:(B, h)`, `W₂:(h, e)`, `F:(B, e)`, `S:(d, e)`, `Y:(B, e)`.
2. Every gradient has the shape of the thing it is the gradient of. `dW₁` is `(d, h)`. `db₁` is `(h,)`. `dX` is `(B, d)`. If a shape does not match, a transpose or a sum is wrong.
3. Where does `α` enter the reverse pass? Once, at the top of the branch: `E₂ = αG`. Everything downstream inside the branch inherits it. The shortcut's `dS`, `dc` and `GSᵀ` use `G` without α.
4. Why are biases summed over rows? One bias vector is used by every row. A parameter used in several places receives the sum of the gradients from all uses (NN11 section 4 made the same argument for gamma and beta).
5. Where is the `1/B` of a mean loss? Inside `G` already. Do not divide again.
6. How many parameters? Branch: `dh + h + he + e`. Learned shortcut: `de + e`. Fixed identity: none. The batch size does not appear.

**By hand, every step.** Hand example 4: one row `X = (1, −2)`; `W₁ = [[1, 0], [0, 1]]`, `b₁ = (0, 3)`; ReLU; `W₂ = [[2, 1], [−1, 3]]`, `b₂ = (1, −1)`; `S = [[1, 2], [0, −1]]`, `c = (0, 1)`; `α = 1/2`; `G = (2, −1)`.

1. `XW₁ = (1·1 + (−2)·0, 1·0 + (−2)·1) = (1, −2)`. Add `b₁`: `Z = (1, 1)`.
2. ReLU: both entries are positive, so `H = (1, 1)` and both slopes are 1.
3. `HW₂ = (1·2 + 1·(−1), 1·1 + 1·3) = (1, 4)`. Add `b₂`: `F = (2, 3)`.
4. Shortcut: `XS = (1·1 + (−2)·0, 1·2 + (−2)·(−1)) = (1, 4)`. Add `c`: `(1, 5)`.
5. `Y = (1, 5) + (1/2)(2, 3) = (2, 13/2)`.
6. Reverse. `E₂ = αG = (1, −1/2)`.
7. `dW₂ = HᵀE₂`: a column `(1, 1)ᵀ` times a row `(1, −1/2)` gives `[[1, −1/2], [1, −1/2]]`. `db₂ = (1, −1/2)`.
8. `dH = E₂W₂ᵀ = (1·2 + (−1/2)·1, 1·(−1) + (−1/2)·3) = (3/2, −5/2)`.
9. `E₁ = dH ⊙ φ′(Z) = (3/2, −5/2)`, since both slopes are 1.
10. `dW₁ = XᵀE₁`: column `(1, −2)ᵀ` times row `(3/2, −5/2)` gives `[[3/2, −5/2], [−3, 5]]`. `db₁ = (3/2, −5/2)`.
11. `dX_branch = E₁W₁ᵀ = (3/2, −5/2)`, because `W₁` is the identity.
12. Shortcut reverse: `GSᵀ = (2·1 + (−1)·2, 2·0 + (−1)·(−1)) = (0, 1)`.
13. `dX = (0, 1) + (3/2, −5/2) = (3/2, −3/2)`.
14. `dS = XᵀG`: column `(1, −2)ᵀ` times row `(2, −1)` gives `[[2, −1], [−4, 2]]`. `dc = G = (2, −1)`.
15. `dα = sum of G⊙F = 2·2 + (−1)·3 = 1`.
16. Count: `4 + 2 + 4 + 2 = 12` branch parameters, `4 + 2 = 6` shortcut parameters, 1 gain.

**In Python, line by line.**

<!-- run:NN12-05 -->
```python
import numpy as np

# Hand example 4 of the chapter's set: one row, ReLU branch, learned shortcut, row convention.
X = np.array([[1.0, -2.0]])
W1 = np.array([[1.0, 0.0], [0.0, 1.0]]); b1 = np.array([0.0, 3.0])
W2 = np.array([[2.0, 1.0], [-1.0, 3.0]]); b2 = np.array([1.0, -1.0])
S = np.array([[1.0, 2.0], [0.0, -1.0]]); c = np.array([0.0, 1.0])
alpha = 0.5
G = np.array([[2.0, -1.0]])                      # dL/dY for L = 2 Y1 - Y2


def forward(X, W1, b1, W2, b2, S, c, alpha):
    Z = X @ W1 + b1
    H = np.maximum(Z, 0.0)
    F = H @ W2 + b2
    Y = X @ S + c + alpha * F
    return Y, (Z, H, F)


Y, (Z, H, F) = forward(X, W1, b1, W2, b2, S, c, alpha)
print("Z =", Z, " H =", H, " F =", F, " Y =", Y)

E2 = alpha * G
dW2 = H.T @ E2;            db2 = E2.sum(axis=0)
dH = E2 @ W2.T
E1 = dH * (Z > 0)
dW1 = X.T @ E1;            db1 = E1.sum(axis=0)
dX_branch = E1 @ W1.T
dS = X.T @ G;              dc = G.sum(axis=0)
dX = G @ S.T + dX_branch
dalpha = (G * F).sum()
print("E2 =", E2, " dH =", dH, " E1 =", E1)
print("dW2 =", dW2.tolist(), " db2 =", db2)
print("dW1 =", dW1.tolist(), " db1 =", db1)
print("dS  =", dS.tolist(), " dc  =", dc)
print("dX  =", dX, " dalpha =", dalpha)


def loss(**changed):
    p = dict(X=X, W1=W1, b1=b1, W2=W2, b2=b2, S=S, c=c, alpha=alpha) | changed
    return (G * forward(**p)[0]).sum()


def numeric(name, value, h=1e-6):
    out = np.zeros_like(value)
    for idx in np.ndindex(value.shape):
        up, down = value.copy(), value.copy()
        up[idx] += h; down[idx] -= h
        out[idx] = (loss(**{name: up}) - loss(**{name: down})) / (2 * h)
    return out


worst = max(np.abs(numeric(n, v) - d).max() for n, v, d in
            (("X", X, dX), ("W1", W1, dW1), ("b1", b1, db1), ("W2", W2, dW2), ("b2", b2, db2), ("S", S, dS), ("c", c, dc)))
print("largest difference from central differences over all 20 array entries:", f"{worst:.1e}")
print("dalpha by central difference:", round((loss(alpha=alpha + 1e-6) - loss(alpha=alpha - 1e-6)) / 2e-6, 6))
print("parameter count:", W1.size + b1.size + W2.size + b2.size, "branch +", S.size + c.size, "shortcut + 1 gain")
```

<!-- out:NN12-05 -->
```text
Z = [[1. 1.]]  H = [[1. 1.]]  F = [[2. 3.]]  Y = [[2.  6.5]]
E2 = [[ 1.  -0.5]]  dH = [[ 1.5 -2.5]]  E1 = [[ 1.5 -2.5]]
dW2 = [[1.0, -0.5], [1.0, -0.5]]  db2 = [ 1.  -0.5]
dW1 = [[1.5, -2.5], [-3.0, 5.0]]  db1 = [ 1.5 -2.5]
dS  = [[2.0, -1.0], [-4.0, 2.0]]  dc  = [ 2. -1.]
dX  = [[ 1.5 -1.5]]  dalpha = 1.0
largest difference from central differences over all 20 array entries: 9.0e-10
dalpha by central difference: 1.0
parameter count: 12 branch + 6 shortcut + 1 gain
```

- `forward` is the four forward lines, in the same order as the mathematics. `np.maximum(Z, 0.0)` is ReLU.
- The first print shows `Z`, `H`, `F`, `Y`: steps 1 to 5.
- The reverse block is the chapter's eleven lines, one statement each. `H.T @ E2` builds `dW₂`; `E2.sum(axis=0)` is the sum over rows; `dH * (Z > 0)` multiplies by the ReLU slope (`True` counts as 1, `False` as 0).
- `dX = G @ S.T + dX_branch` adds the two routes.
- `loss(**changed)` rebuilds the scalar `sum(G * Y)` with one argument replaced. `p = dict(...) | changed` merges two dictionaries; the right one wins.
- `numeric` nudges one entry of one array by `±h` and differences the loss. `np.ndindex(value.shape)` yields every index of the array.
- The `worst = max(...)` line compares all seven arrays, 20 entries in total (2 input entries and 18 array-valued parameters), with their central differences. The largest difference is `9.0e-10`.
- The parameter count prints `12 branch + 6 shortcut + 1 gain`.

**Common mistake.** Dividing a bias gradient by the batch size a second time, or forgetting that the bias is shared.

<!-- run:NN12-06 -->
```python
import numpy as np

# Two rows share every parameter. L = Y1 - 2 Y2, with no averaging.
X = np.array([[1.0], [3.0]])
W1, b1, W2, b2, alpha = 2.0, 1.0, 1.0, -1.0, 0.5
G = np.array([[1.0], [-2.0]])

Z = X * W1 + b1
H = np.maximum(Z, 0.0)
F = H * W2 + b2
Y = X + alpha * F                       # fixed identity shortcut
E2 = alpha * G
E1 = E2 * W2 * (Z > 0)
print("Y =", Y.ravel(), "  E2 =", E2.ravel())
print("db2: per-row contributions", E2.ravel(), " summed:", E2.sum())
print("dW2:", (H * E2).sum(), "  dW1:", (X * E1).sum(), "  db1:", E1.sum())
print("dX  = G + branch:", (G + E1 * W1).ravel(), "  dalpha:", (G * F).sum())

# The mistake: dividing by the batch size a second time.
print("db2 divided by B again:", E2.sum() / 2, " (wrong for this L)")
# If the objective is the mean, the 1/B is already inside G:
G_mean = G / 2
print("objective L/2: db2 =", (alpha * G_mean).sum(), " (halved once, through G)")
```

<!-- out:NN12-06 -->
```text
Y = [2. 6.]   E2 = [ 0.5 -1. ]
db2: per-row contributions [ 0.5 -1. ]  summed: -0.5
dW2: -5.5   dW1: -2.5   db1: -0.5
dX  = G + branch: [ 2. -4.]   dalpha: -10.0
db2 divided by B again: -0.25  (wrong for this L)
objective L/2: db2 = -0.25  (halved once, through G)
```

- Two rows `X = (1, 3)` go through a branch with scalar weights; the loss is `Y₁ − 2Y₂`, so `G = (1, −2)`.
- `E2 = alpha * G` gives one number per row, `0.5` and `−1`. `db₂` is their sum, `−0.5`.
- `dX = G + E1 * W1` is the fixed-identity version of the last reverse line: the shortcut contributes `G` itself. It prints `2, −4`.
- Dividing `db₂` by `B = 2` again gives `−0.25`, which is the gradient of a different loss, `L/2`. The last line shows the right way to get `−0.25`: put the `1/2` into `G`, once.

**Why a researcher cares.** The feed-forward sub-layer of a Transformer is this branch with `φ = ReLU`, `h = d_ff` and a fixed identity shortcut: `FFN(x) = max(0, xW₁ + b₁)W₂ + b₂` ([line by line 4, sections 4.1 to 4.6](../../../tutorial/00_transformer_line_by_line_4_feed_forward_residual_norm_encoder.md)). On a `(B, T, d)` tensor the "rows" are all positions of all sentences, and the bias sums run over both leading axes.

## 4. Depth is an ordered product and a sum of ordered paths

Let x_l=x_(l−1)+α_lF_l(x_(l−1)) for l=1,…,L, and define A_l=α_lJ_(F_l)(x_(l−1)). Evaluation points are the actual intermediate states, not the initial x repeated at every layer. Local K_l=I+A_l. Repeated chain rule gives

```text
K_total = K_L K_(L−1) ... K₁,
g₀ = K₁ᵀ K₂ᵀ ... K_Lᵀ g_L.
```

The rightmost matrix acts first. For two layers,

`(I+A₂)(I+A₁)=I+A₁+A₂+A₂A₁`.

The four terms are the skip/skip, branch/skip, skip/branch and branch/branch paths. For L layers, choose either I or A_l at each layer, retaining the original descending matrix order. Distributivity produces 2^L symbolic path terms. This identity is evaluated at fixed local Jacobians; it is not 2^L separately executed nonlinear networks. Induction proves it: multiplying each old term on the left by I+A_(L+1) creates its skip and branch extensions, preserving order.

Reverse transposes every term, reversing its matrix product order. It still adds contributions, not averages them. Noncommuting A matrices generally satisfy A₂A₁≠A₁A₂. **Example 6** computes both ordered shear products and their different reverse results. Rearranging depth to make algebra look symmetric changes the function. If parameters are tied across layers, their derivatives sum every use through all downstream paths; **Example 7** proves that a repeated scalar parameter cannot be counted just once.

<!-- Static mechanism 2 placement: ordered products and paths, after section 4. -->

### Step by step: a stack is a product of Jacobians, and the product is a sum over paths

This part slows down `K_total = K_L ⋯ K₁`, the reverse product `g₀ = K₁ᵀ ⋯ K_Lᵀ g_L`, the expansion `(I + A₂)(I + A₁) = I + A₁ + A₂ + A₂A₁`, and the count of `2^L` paths. It does the product first with single numbers, then with matrices over 50 layers, then expands it.

**Say it aloud.**

- `x_l = x_(l−1) + F_l(x_(l−1))`. "x l equals x l minus one, plus F l of x l minus one." Block number `l` takes the previous state and adds a correction.
- `K_l = I + A_l`. "K l equals the identity plus A l", where `A_l` is the branch Jacobian of block `l` (times its gain), taken at the input that block received.
- `K_total = K_L K_(L−1) ⋯ K₁`. "K total equals K L times K L minus one, and so on, down to K one." The rightmost matrix acts first, because it belongs to the first block.
- `g₀ = K₁ᵀ K₂ᵀ ⋯ K_Lᵀ g_L`. "g zero equals K one transpose times K two transpose, up to K L transpose, times g L." Read from the right: the gradient at the top is multiplied first by the last block's transpose.
- `(I + A₂)(I + A₁) = I + A₁ + A₂ + A₂A₁`. "Identity plus A two, times identity plus A one, equals identity, plus A one, plus A two, plus A two A one."
- A **path** is one choice, per block, of "shortcut" or "branch". Its **length** is the number of branches it takes.

**How to think about it.**

1. Why a product? The chain rule. A small change `δx₀` becomes `K₁δx₀` after block 1, then `K₂(K₁δx₀)` after block 2. Each block multiplies by its own Jacobian.
2. What happens to a product of many numbers? If every factor is `0.5`, fifty of them give about `10⁻¹⁵`. If every factor is `1.5`, about `10⁸`. A product depends on how its factors combine. Fifty alternating factors `2, 1/2` have product `(2·1/2)²⁵ = 1`. Factors close to 1 are neither necessary nor sufficient for a moderate deep product.
3. What does the shortcut do to the factors? It changes each factor from `a` to `1 + a`. A weak branch (`a` near 0) now gives a factor near 1. A plain layer with a weak Jacobian gives a factor near 0. This controls one factor; depth still matters.
4. Is the residual product safe from growth? No. `(1 + a)^L` grows without bound for any fixed `a > 0`. Weak branches can still accumulate growth or decay: `1.01¹⁰⁰⁰ ≈ 20959.16`, while `0.99¹⁰⁰⁰ ≈ 0.00004317125`. Control the depth-dependent product bounds of section 5, not only each branch separately. A normaliser changes the Jacobian and does not automatically bound it.
5. Why expand the product into a sum? Because the sum shows where the gradient travels. Each term is one path. The term `I` is the path that skips every branch.
6. How many terms? Each block doubles the number: 2 choices per block, `2^L` in all. The number of paths that take exactly `k` branches is the binomial coefficient `C(L, k)` ("L choose k").
7. May I reorder the matrices in a term? No. `A₂A₁` means "branch 1, then branch 2". `A₁A₂` is another product and usually another matrix.
8. What kind of object is a path here? One term of a product of fixed local Jacobians. It is not a separately trained network. Veit, Wilber and Belongie unroll the nonlinear recursion into nested expressions in their "unraveled view" (source 2, section 3). They do not distribute a nonlinear function over a sum. With `f₁(x) = f₂(x) = x²` at `x = 1`, the two blocks give `x₁ = 1 + 1 = 2`, then `x₂ = 2 + 4 = 6`. The correct expansion is `x + f₁(x) + f₂(x + f₁(x))`; replacing its last term by `f₂(x) + f₂(f₁(x))` would give `1 + 1 + 1 + 1 = 4`. The additive ordered-product identity here is for fixed local Jacobians.

**By hand, every step.** First single numbers. Every plain layer multiplies by `a = 1/2`; every residual block by `1 + a = 3/2`.

1. One layer: plain `1/2`; residual `3/2`.
2. Two layers: plain `(1/2)(1/2) = 1/4`; residual `(3/2)(3/2) = 9/4`.
3. Three layers: plain `1/8`; residual `27/8 = 3.375`.
4. Ten layers: plain `1/1024 ≈ 0.00098`; residual `(3/2)¹⁰ ≈ 57.7`.
5. Now a weak branch, `a = 0.01`, fifty layers: plain `0.01⁵⁰ = 10⁻¹⁰⁰`; residual `1.01⁵⁰ ≈ 1.645`.
6. A weak negative branch, `a = −0.01`: residual `0.99⁵⁰ ≈ 0.605`. Still a usable number.
7. A strong negative branch, `a = −1/2`: residual `(1/2)⁵⁰ ≈ 8.9·10⁻¹⁶`. The shortcut did not help: the branch cancelled half of it in every block.

Now expand two blocks, numbers first, with `a₁ = 1/2` and `a₂ = −1/3`.

8. `(1 + a₂)(1 + a₁)`: multiply out. `1·1 + 1·a₁ + a₂·1 + a₂·a₁`.
9. Four terms: `1`, `1/2`, `−1/3`, `(−1/3)(1/2) = −1/6`.
10. Sum: `1 + 1/2 − 1/3 − 1/6 = 1`. Check: `(2/3)(3/2) = 1`.

Three blocks, adding `a₃ = 1/4`: multiply every one of the four terms by `1` (skip block 3) and by `a₃` (take block 3).

11. Skipping block 3 keeps the four terms: `1`, `1/2`, `−1/3`, `−1/6`.
12. Taking block 3 gives four new terms: `1/4`, `1/8`, `−1/12`, `−1/24`.
13. Eight terms. By length: length 0: `1`. Length 1: `1/2, −1/3, 1/4`. Length 2: `−1/6, 1/8, −1/12`. Length 3: `−1/24`. Counts `1, 3, 3, 1`.
14. Sum: `1 + (1/2 − 1/3 + 1/4) + (−1/6 + 1/8 − 1/12) − 1/24 = 1 + 5/12 − 1/8 − 1/24 = 24/24 + 10/24 − 3/24 − 1/24 = 30/24 = 5/4`. Check: `(3/2)(2/3)(5/4) = 5/4`.

Now matrices (Hand example 6): `A₁ = [[0, 1], [0, 0]]`, `A₂ = [[0, 0], [1, 0]]`.

15. `A₂A₁`: row 1 of `A₂` is `(0, 0)`, so row 1 of the product is `(0, 0)`. Row 2 of `A₂` is `(1, 0)`: it picks row 1 of `A₁`, `(0, 1)`. So `A₂A₁ = [[0, 0], [0, 1]]`.
16. The four paths: `I = [[1, 0], [0, 1]]`, `A₁`, `A₂`, `A₂A₁`. Add entry by entry: `[[1+0+0+0, 0+1+0+0], [0+0+1+0, 1+0+0+1]] = [[1, 1], [1, 2]]`.
17. Direct product: `(I + A₂)(I + A₁) = [[1, 0], [1, 1]]·[[1, 1], [0, 1]] = [[1, 1], [1, 2]]`. The same.
18. The other order: `A₁A₂ = [[1, 0], [0, 0]]`, which is not `A₂A₁`; and `(I + A₁)(I + A₂) = [[2, 1], [1, 1]]`. Swapping two blocks gives another network.

**Picture.** Every path through two blocks and through three blocks. A flat solid segment is a shortcut; a dashed bump is a branch.

![Two panels of path diagrams. Left, two blocks: four rows, each a line from left to right through two segments; the rows are labelled I (length 0), A1 (length 1), A2 (length 1) and A2 A1 (length 2); flat solid segments mark shortcuts and dashed bumps mark branches. Right, three blocks: eight rows labelled I, A1, A2, A3, A2 A1, A3 A1, A3 A2 and A3 A2 A1, with lengths 0, 1, 1, 1, 2, 2, 2, 3. The titles give the counts by length: 1, 2, 1 and 1, 3, 3, 1.](../../figures/NN12_paths.png)

**Moving picture.** [An identity path inside a sum of gradients](../../viz/pages/NN12_identity_path_keeps_the_gradient.html) It compares aᴸ with (1 + a)ᴸ for the lesson’s scalar branches, then expands three blocks into path groups with counts 1, 3, 3, 1. The all-skip term stays 1, yet a = −1 makes the total derivative zero. Open the file in a browser (double-click it; it needs no server and no internet). It has 8 steps with a line to say aloud at each, sliders for depth and branch derivative, and switches for paths and magnitude bounds, 2 questions to answer before you look, and a Python program that prints the same numbers. Multiply (1 + 0.5)³ and add the four path-group contributions by hand first.

**In Python, line by line.** Single numbers first.

<!-- run:NN12-07 -->
```python
from fractions import Fraction as Fr

# One number through a stack. Plain layer: x -> a x (slope a). Residual block: x -> x + a x (slope 1 + a).
print("a = 1/2, by exact fractions")
print(f"{'depth':>5} {'plain a^L':>22} {'residual (1+a)^L':>22}")
a = Fr(1, 2)
for L in (1, 2, 3, 10, 50):
    plain, resid = a ** L, (1 + a) ** L
    print(f"{L:>5} {float(plain):>22.6e} {float(resid):>22.6e}")
print("exact at depth 3:", a ** 3, "and", (1 + a) ** 3)

print()
print("depth 50 for several branch slopes a")
print(f"{'a':>6} {'plain a^50':>14} {'residual (1+a)^50':>20}")
for a in (0.5, 0.1, 0.01, -0.01, -0.1, -0.5, 1.5):
    print(f"{a:>6} {a ** 50:>14.3e} {(1 + a) ** 50:>20.3e}")
```

<!-- out:NN12-07 -->
```text
a = 1/2, by exact fractions
depth              plain a^L       residual (1+a)^L
    1           5.000000e-01           1.500000e+00
    2           2.500000e-01           2.250000e+00
    3           1.250000e-01           3.375000e+00
   10           9.765625e-04           5.766504e+01
   50           8.881784e-16           6.376215e+08
exact at depth 3: 1/8 and 27/8

depth 50 for several branch slopes a
     a     plain a^50    residual (1+a)^50
   0.5      8.882e-16            6.376e+08
   0.1      1.000e-50            1.174e+02
  0.01     1.000e-100            1.645e+00
 -0.01     1.000e-100            6.050e-01
  -0.1      1.000e-50            5.154e-03
  -0.5      8.882e-16            8.882e-16
   1.5      6.376e+08            7.889e+19
```

- `a ** L` and `(1 + a) ** L` are the two products for a stack of identical layers. With `Fraction` the depth-3 values print exactly: `1/8` and `27/8`.
- The second table fixes the depth at 50 and changes the branch slope. Read the rows `0.01` and `−0.01`: the plain product is `10⁻¹⁰⁰`, the residual products are `1.645` and `0.605`.
- Read the rows `−0.5` and `1.5` too: the residual stack vanishes for one and reaches `7.9·10¹⁹` for the other.

Now matrices, 50 layers, width 16.

<!-- run:NN12-08 -->
```python
import numpy as np

d, L = 16, 50


def gradient_norms(make_jacobian, seed):
    """Send a unit upstream gradient down through L layers; record its length after each layer."""
    rng = np.random.default_rng(seed)
    g = rng.standard_normal(d)
    g = g / np.linalg.norm(g)
    norms = [1.0]
    for _ in range(L):
        A = rng.standard_normal((d, d)) / np.sqrt(d)      # one random branch Jacobian, typical stretch 1
        g = make_jacobian(A).T @ g                         # reverse step: multiply by the transpose
        norms.append(np.linalg.norm(g))
    return np.array(norms)


stacks = {
    "plain, 0.8 A": lambda A: 0.8 * A,
    "plain, 1.25 A": lambda A: 1.25 * A,
    "resid, I + 0.1 A": lambda A: np.eye(d) + 0.1 * A,
    "resid, I + 0.8 A": lambda A: np.eye(d) + 0.8 * A,
}
print("length of the gradient after passing k layers (unit length at the top), seed 0")
print(f"{'layers':>6} " + " ".join(f"{name:>17}" for name in stacks))
runs = {name: gradient_norms(fn, seed=0) for name, fn in stacks.items()}
for k in (0, 1, 5, 10, 20, 30, 40, 50):
    print(f"{k:>6} " + " ".join(f"{runs[name][k]:>17.3e}" for name in stacks))

print()
print("after 50 layers, five seeds: smallest / largest")
for name, fn in stacks.items():
    ends = [gradient_norms(fn, seed)[-1] for seed in range(5)]
    print(f"{name:>17}: {min(ends):.3e} / {max(ends):.3e}")
```

<!-- out:NN12-08 -->
```text
length of the gradient after passing k layers (unit length at the top), seed 0
layers      plain, 0.8 A     plain, 1.25 A  resid, I + 0.1 A  resid, I + 0.8 A
     0         1.000e+00         1.000e+00         1.000e+00         1.000e+00
     1         7.696e-01         1.203e+00         1.011e+00         1.304e+00
     5         1.993e-01         1.856e+00         1.031e+00         1.944e+00
    10         6.362e-02         5.519e+00         1.067e+00         5.014e+00
    20         3.935e-03         2.960e+01         1.116e+00         9.322e+01
    30         2.242e-04         1.463e+02         1.118e+00         8.893e+02
    40         4.047e-05         2.290e+03         1.022e+00         9.630e+03
    50         3.071e-06         1.507e+04         1.099e+00         8.400e+04

after 50 layers, five seeds: smallest / largest
     plain, 0.8 A: 1.506e-06 / 5.522e-06
    plain, 1.25 A: 7.393e+03 / 2.711e+04
 resid, I + 0.1 A: 1.099e+00 / 1.474e+00
 resid, I + 0.8 A: 6.249e+04 / 5.076e+05
```

- `gradient_norms` starts with a random upstream gradient `g` of length 1 at the top of the stack.
- `A = rng.standard_normal((d, d)) / np.sqrt(d)` draws one random branch Jacobian per layer. The division by `sqrt(d)` makes a typical vector keep roughly its length under `A`.
- `g = make_jacobian(A).T @ g` is one reverse step: multiply by the transpose of that layer's Jacobian. After the loop this has computed `K₁ᵀ ⋯ K_Lᵀ g_L`, one factor at a time, without ever forming the product matrix.
- `stacks` holds four ways to turn `A` into a layer Jacobian: two plain (`0.8 A`, `1.25 A`) and two residual (`I + 0.1 A`, `I + 0.8 A`).
- The table: the plain stack with `0.8 A` shrinks the gradient to `3.1·10⁻⁶`; the plain stack with `1.25 A` grows it to `1.5·10⁴`; the residual stack with a weak branch ends at `1.099`; the residual stack with a strong branch grows to `8.4·10⁴`.
- The last block repeats the experiment for five seeds. The four observed ranges do not overlap, so the ordering holds across seeds 0–4. These sample minima and maxima do not bound other draws.

![A line plot with a logarithmic vertical axis from one millionth to one hundred thousand and a horizontal axis from 0 to 50 layers. Four curves start at 1. A dashed curve with downward triangles, "plain, 0.8 A", falls steadily to 3.1e-06. A dotted curve with upward triangles, "plain, 1.25 A", rises to about 1.5e+04. A dash-dot curve with squares, "residual, I + 0.8 A", rises to about 8e+04. A solid curve with circles, "residual, I + 0.1 A", stays on the horizontal line at 1 and ends at 1.1.](../../figures/NN12_gradient_vs_depth.png)

Now the expansion into paths.

<!-- run:NN12-09 -->
```python
import itertools
import numpy as np

A1 = np.array([[0.0, 1.0], [0.0, 0.0]])
A2 = np.array([[0.0, 0.0], [1.0, 0.0]])
A3 = np.array([[0.5, 0.0], [0.0, -0.5]])
I = np.eye(2)


def expand(branches):
    """Every path: at each block choose skip (0) or branch (1). Later blocks multiply on the left."""
    total = np.zeros((2, 2))
    rows = []
    for choice in itertools.product((0, 1), repeat=len(branches)):
        term = I
        for A, taken in zip(branches, choice):
            term = (A if taken else I) @ term
        name = "".join(f"A{k + 1} " for k, taken in reversed(list(enumerate(choice))) if taken).strip() or "I"
        rows.append((sum(choice), name, term))
        total = total + term
    return rows, total


for branches in ([A1, A2], [A1, A2, A3]):
    rows, total = expand(branches)
    product = I
    for A in branches:
        product = (I + A) @ product
    print(f"{len(branches)} blocks: {len(rows)} paths")
    for length, name, term in sorted(rows, key=lambda r: r[0]):
        print(f"  length {length}  {name:<9} {term.tolist()}")
    print("  sum of the paths:", total.tolist())
    print("  product (I+A_n)...(I+A_1):", product.tolist(), " equal:", bool(np.allclose(total, product)))

print("order matters: A2 A1 =", (A2 @ A1).tolist(), "  A1 A2 =", (A1 @ A2).tolist())
print("(I+A2)(I+A1) =", ((I + A2) @ (I + A1)).tolist(), "  (I+A1)(I+A2) =", ((I + A1) @ (I + A2)).tolist())
```

<!-- out:NN12-09 -->
```text
2 blocks: 4 paths
  length 0  I         [[1.0, 0.0], [0.0, 1.0]]
  length 1  A2        [[0.0, 0.0], [1.0, 0.0]]
  length 1  A1        [[0.0, 1.0], [0.0, 0.0]]
  length 2  A2 A1     [[0.0, 0.0], [0.0, 1.0]]
  sum of the paths: [[1.0, 1.0], [1.0, 2.0]]
  product (I+A_n)...(I+A_1): [[1.0, 1.0], [1.0, 2.0]]  equal: True
3 blocks: 8 paths
  length 0  I         [[1.0, 0.0], [0.0, 1.0]]
  length 1  A3        [[0.5, 0.0], [0.0, -0.5]]
  length 1  A2        [[0.0, 0.0], [1.0, 0.0]]
  length 1  A1        [[0.0, 1.0], [0.0, 0.0]]
  length 2  A3 A2     [[0.0, 0.0], [-0.5, 0.0]]
  length 2  A3 A1     [[0.0, 0.5], [0.0, 0.0]]
  length 2  A2 A1     [[0.0, 0.0], [0.0, 1.0]]
  length 3  A3 A2 A1  [[0.0, 0.0], [0.0, -0.5]]
  sum of the paths: [[1.5, 1.5], [0.5, 1.0]]
  product (I+A_n)...(I+A_1): [[1.5, 1.5], [0.5, 1.0]]  equal: True
order matters: A2 A1 = [[0.0, 0.0], [0.0, 1.0]]   A1 A2 = [[1.0, 0.0], [0.0, 0.0]]
(I+A2)(I+A1) = [[1.0, 1.0], [1.0, 2.0]]   (I+A1)(I+A2) = [[2.0, 1.0], [1.0, 1.0]]
```

- `itertools.product((0, 1), repeat=n)` lists every choice of skip (0) or branch (1) for n blocks: 4 tuples for 2 blocks, 8 for 3.
- `term = (A if taken else I) @ term` multiplies the next block's choice on the left, which keeps later blocks to the left in the product.
- `name` writes the product in the usual order, last block first, such as `A3 A1`.
- For each stack the snippet prints every path with its length and matrix, the sum of all paths, and the direct product `(I + A_n) ⋯ (I + A₁)`. `equal: True` both times.
- The last two lines are step 18.

Finally, how much each length carries.

<!-- run:NN12-10 -->
```python
import math
import numpy as np

# 1. Counting. With n blocks, a path that takes k branches has length k. There are C(n, k) of them.
for n in (2, 12, 54):
    counts = [math.comb(n, k) for k in range(n + 1)]
    print(f"n = {n:2d}: {sum(counts)} paths = 2^{n}; most common length {counts.index(max(counts))}")
print("n = 3 counts by length:", [math.comb(3, k) for k in range(4)])

# 2. One number per block: every branch has slope a. A path of length k contributes a^k.
n, a = 54, 0.1
weights = np.array([math.comb(n, k) * a ** k for k in range(n + 1)])
shares = weights / weights.sum()
print(f"scalar stack, n = {n}, a = {a}: total slope (rounded): sum {weights.sum():.4f}, direct {(1 + a) ** n:.4f}")
print("share of the slope by path length k = 0..10:", shares[:11].round(4).tolist())
print("mean length of a path, counting each path once:", n / 2)
print("mean length, weighting each path by its contribution:", round(float((np.arange(n + 1) * shares).sum()), 4),
      "  formula n a/(1+a):", round(n * a / (1 + a), 4))
print("share carried by paths of length 10 or less:", round(float(shares[:11].sum()), 4),
      "  those paths as a fraction of all paths:", f"{sum(math.comb(n, k) for k in range(11)) / 2 ** n:.2e}")

# 3. Matrices. P_k = the sum of all C(n, k) ordered products that use exactly k branches.
#    It is the coefficient of t^k in (I + t A_n) ... (I + t A_1); build it one block at a time.
d, n, scale = 16, 54, 0.1
rng = np.random.default_rng(0)
coeffs = [np.eye(d)] + [np.zeros((d, d)) for _ in range(n)]
for _ in range(n):
    A = scale * rng.standard_normal((d, d)) / np.sqrt(d)
    for k in range(n, 0, -1):                      # new P_k = old P_k + A @ old P_(k-1)
        coeffs[k] = coeffs[k] + A @ coeffs[k - 1]
g = rng.standard_normal(d)
g = g / np.linalg.norm(g)
by_length = np.array([np.linalg.norm(P.T @ g) for P in coeffs])
total = sum(P.T @ g for P in coeffs)
print("matrix stack: length of the gradient carried by paths of length k = 0..8:")
print("  ", by_length[:9].round(4).tolist())
print("length of the whole gradient:", round(float(np.linalg.norm(total)), 4),
      "  largest contribution is at length", int(by_length.argmax()))
print("upper bound on the norm from paths longer than 10 (rounded):", f"{by_length[11:].sum():.1e}")
```

<!-- out:NN12-10 -->
```text
n =  2: 4 paths = 2^2; most common length 1
n = 12: 4096 paths = 2^12; most common length 6
n = 54: 18014398509481984 paths = 2^54; most common length 27
n = 3 counts by length: [1, 3, 3, 1]
scalar stack, n = 54, a = 0.1: total slope (rounded): sum 171.8719, direct 171.8719
share of the slope by path length k = 0..10: [0.0058, 0.0314, 0.0833, 0.1443, 0.184, 0.184, 0.1503, 0.103, 0.0605, 0.0309, 0.0139]
mean length of a path, counting each path once: 27.0
mean length, weighting each path by its contribution: 4.9091   formula n a/(1+a): 4.9091
share carried by paths of length 10 or less: 0.9915   those paths as a fraction of all paths: 1.69e-06
matrix stack: length of the gradient carried by paths of length k = 0..8:
   [1.0, 0.693, 0.3453, 0.1039, 0.0436, 0.0111, 0.0044, 0.0013, 0.0002]
length of the whole gradient: 1.1948   largest contribution is at length 0
upper bound on the norm from paths longer than 10 (rounded): 3.8e-06
```

- `math.comb(n, k)` is the binomial coefficient `C(n, k)`. For 54 blocks there are `2⁵⁴ ≈ 1.8·10¹⁶` paths and the most common length is 27.
- Part 2 gives every branch the slope `a = 0.1`. A path of length k contributes `a^k`, and there are `C(n, k)` of them, so length k carries `C(n, k)·a^k`. For this positive scalar slope the contributions add without cancellation. Their total is `(1 + a)^n ≈ 171.87` (the binomial theorem; rounded to two decimal places).
- The shares peak at lengths 4 and 5. The mean length weighted by contribution is `n·a/(1 + a) ≈ 4.91` (two decimal places), against 27 when every path counts once. Paths of length 10 or less carry `99.15%` of the slope and are `0.00017%` of all paths.
- To derive the scalar mean for `a ≥ 0`, start with `Σ_k C(n,k)a^k = (1+a)^n`. Differentiate this finite polynomial: `Σ_{k=1}^n k C(n,k)a^(k−1) = n(1+a)^(n−1)`. Multiply by a, then divide by the positive total `(1+a)^n`: `Σ_k k C(n,k)a^k/(1+a)^n = na/(1+a)`. Say: "sum length times its share; divide the weighted total by the total contribution." At `a = 0`, only the length-zero term remains. Negative slopes can cancel and do not define nonnegative shares.
- Part 3 groups vector contributions by length without listing `2⁵⁴` paths. `coeffs[k]` holds the sum of all products that use exactly k branches. Adding one block with Jacobian `A` updates `new P_k = old P_k + A @ old P_(k−1)`: a path of length k either skipped the new block (it was already of length k) or took it (it was of length `k−1`). The loop runs k downwards so that `coeffs[k − 1]` is still the old value when it is used.
- The printed lengths fall quickly: `1.0, 0.693, 0.345, 0.104, 0.044, …`. The sum of the norms for lengths above 10 rounds to `3.8·10⁻⁶`; the triangle inequality makes the unrounded sum an upper bound on the norm of their combined vector. Norms of different length groups need not add to the total gradient norm.

![A bar chart with path length from 0 to 54 on the horizontal axis. Wide hatched bars form a bell centred on 27, labelled "share of the paths that have this length (binomial count)", with a dotted vertical line "mean path length 27". Narrow solid bars form a peak between lengths 2 and 8, highest at 4 and 5, labelled "share of the gradient carried by paths of this length (a = 0.1)", with a dashed vertical line "mean length weighted by gradient 4.9".](../../figures/NN12_path_lengths.png)

**Common mistake.** "A residual network cannot have exploding or vanishing gradients." The tables above contain both: `(1/2)⁵⁰` with a branch slope of `−1/2`, and `8.4·10⁴` with `I + 0.8A`. What the shortcut provides is one path, the term `I`, whose contribution does not depend on depth. What the other `2^L − 1` paths add up to depends on the branches.

**Common mistake.** Reading "`2^L` paths" as "`2^L` independent networks whose gradients are averaged". The contributions are added, not averaged. Paths reuse a branch's parameters wherever they take that same branch; they need not use every branch. For independently parameterized scalar branches `F₁(x) = θ₁x` and `F₂(x) = θ₂x`, the four derivative terms are `1`, `θ₁`, `θ₂` and `θ₂θ₁`. The identity term uses no parameters, and the two length-one terms use different parameters. Contributions can cancel (steps 9 and 10: four terms that sum to 1).

**Why a researcher cares.** Two papers, both opened for this chapter. He, Zhang, Ren and Sun (source 1) introduced the block; note what they did and did not claim. Their motivating observation is the "degradation problem": "adding more layers to a suitably deep model leads to higher training error" (section 1). They state that for their plain networks, which use batch normalisation, "this optimization difficulty is unlikely to be caused by vanishing gradients" (section 4.1). So the product-of-factors argument above is a mechanism you can compute, not the paper's stated explanation of its results. Veit, Wilber and Belongie (source 2) wrote a residual network as "a collection of many paths of differing length", counted `2^n` paths with binomial lengths, and measured on a trained network with 54 blocks that "almost all of the gradient updates during training come from paths between 5 and 17 modules long", which are "only 0.45% of all paths" (section 5); their abstract's version is "most of the gradient in a residual network with 110 layers comes from paths that are only 10-34 layers deep". The bar chart above reproduces the shape of their Figure 6 with a made-up scalar stack; the numbers 5 to 17 are theirs, measured on a trained image model, and are not reproduced here. For the Transformer's own measurement, [line by line 9, section 9.3](../../../tutorial/00_transformer_line_by_line_9_backward_pass_part_2.md) stacks 1 to 32 real blocks with and without the `x +`: with it the gradient ratio stays between 1.42 and 17.1; without it, at depth 32, between `1.96·10⁻⁵` and `2.70·10⁻²`.

## 5. What local singular-value bounds actually say

For a real square K, define `σ_max(K)=max_(‖v‖=1)‖Kv‖` and `σ_min(K)=min_(‖v‖=1)‖Kv‖`. The finite-dimensional unit sphere is closed and bounded; the continuous norm function therefore attains these extrema by the finite-dimensional extreme-value result used in lesson047. The induced operator norm is σ_max. σ_min>0 means K is invertible; for every v, `σ_min‖v‖≤‖Kv‖≤σ_max‖v‖`. These are directional stretches, not eigenvalue magnitudes of an arbitrary matrix.

For K=I+αJ set r=|α|‖J‖₂. Triangle inequality gives `‖Kv‖≤‖v‖+|α|‖Jv‖≤(1+r)‖v‖`. Reverse triangle inequality gives `‖Kv‖≥‖v‖−|α|‖Jv‖≥(1−r)‖v‖`; lengths are also nonnegative. Thus

```text
σ_max(K) ≤ 1+r,       σ_min(K) ≥ max(0,1−r).
```

If r<1 this proves invertibility of this local Jacobian and `κ₂(K)≤(1+r)/(1−r)`. If r≥1, the lower bound is zero and says nothing about actual invertibility; it does not prove singularity. For a learned square P the same argument yields `σ_min(P+αJ)≥max(0,σ_min(P)−|α|‖J‖)` and `σ_max≤‖P‖+|α|‖J‖`. A rank-deficient shortcut has no promised positive lower bound.

For a compatible square depth product, applying each stretch inequality in turn proves

```text
σ_max(K_total) ≤ product_l σ_max(K_l),
σ_min(K_total) ≥ product_l σ_min(K_l).
```

Positive per-layer lower bounds can become tiny with depth; upper bounds can become large. Combining r_l<1 yields condition bound `product_l (1+r_l)/(1−r_l)`, which can be loose. Small α alone is not a sufficient condition if ‖J‖ is large. These statements concern the input Jacobian at one fixed parameter/input configuration. They prove neither global invertibility of the nonlinear map nor a training, optimizer, loss or generalization guarantee.

**Example 8** derives exact nonnormal singular values despite every eigenvalue being one. **Example 9** distinguishes norm growth from condition number for a rotation-like branch and then shows scalar depth growth/decay. Even κ=1 allows all directions to be amplified equally. Local good conditioning is not the same as bounded absolute gradient magnitude.

<!-- Static mechanism 1 placement: identity, cancellation and bounds, after section 5. -->

### Step by step: what can be promised about the size of the gradient

This part slows down the singular values `σ_max`, `σ_min`, the bounds `σ_max(K) ≤ 1 + r` and `σ_min(K) ≥ max(0, 1 − r)` with `r = |α|‖J‖₂`, the product bounds for depth, and Hand examples 8 and 9.

**Say it aloud.**

- `σ_max(K)`: "sigma max of K", the largest factor by which `K` can stretch a vector. `σ_min(K)`: "sigma min of K", the smallest. They are the **singular values** at the two ends (lesson 028).
- `‖J‖₂`: "the two-norm of J", another name for `σ_max(J)`.
- `r = |α|‖J‖₂`. "r equals the absolute value of alpha times the norm of J": the largest stretch of the scaled branch.
- `σ_max(K) ≤ 1 + r` and `σ_min(K) ≥ max(0, 1 − r)`. "Sigma max of K is at most one plus r; sigma min of K is at least one minus r, or zero if that is negative."
- `κ₂ = σ_max/σ_min`. "Kappa two", the **condition number**: how unequally the matrix treats different directions.

**How to think about it.**

1. What question do these numbers answer? "By what factor can this block change the length of a gradient?" Any vector `v` satisfies `σ_min‖v‖ ≤ ‖Kv‖ ≤ σ_max‖v‖`. The transpose has the same singular values, so the same holds for the reverse step.
2. Why does the shortcut give a bound? `Kv = v + αJv`. The first piece has length `‖v‖`. The second has length at most `r‖v‖`. Two vectors added together give a length between the difference and the sum of their lengths (triangle inequality). So `‖Kv‖` is between `(1 − r)‖v‖` and `(1 + r)‖v‖`.
3. When does this lower bound guarantee positive minimum stretch? When `r < 1`, since then `1 − r > 0`. This condition is sufficient, not necessary. For the scalar `J = 1`, `α = 1`, we have `r = 1` but `K = 2`, whose minimum stretch is 2 (Problem 7). When `r ≥ 1` this lower bound is 0; it does not prove that some direction is destroyed. The upper bound remains valid too.
4. Over depth? Each block multiplies the length by a factor in `[1 − r, 1 + r]`, so L blocks give a factor in `[(1 − r)^L, (1 + r)^L]`. With a common bound `r = 0.1` and `L = 50`, the endpoints are `0.9⁵⁰` and `1.1⁵⁰`, approximately `0.00515` and `117.39`: finite, but wide. A bound is a guarantee, not a prediction.
5. Why not use eigenvalues? Eigenvalues describe directions that the matrix maps onto themselves. Stretch is about lengths of all vectors. For a matrix that is not symmetric the two can disagree badly (Hand example 8).
6. Is a condition number of 1 the same as "safe"? No. It says all directions are treated alike. All of them may still grow by the same factor in every block (Hand example 9).

**By hand, every step.** Hand example 8: `K = [[1, 2], [0, 1]] = I + J` with `J = [[0, 2], [0, 0]]`.

1. Eigenvalues: `K` is triangular, so they are its diagonal entries: 1 and 1.
2. `KᵀK`: `Kᵀ = [[1, 0], [2, 1]]`. Product: entry (1,1) `1·1 + 0·0 = 1`; (1,2) `1·2 + 0·1 = 2`; (2,1) `2·1 + 1·0 = 2`; (2,2) `2·2 + 1·1 = 5`. So `KᵀK = [[1, 2], [2, 5]]`.
3. Its eigenvalues solve `λ² − (1 + 5)λ + (1·5 − 2·2) = λ² − 6λ + 1 = 0`.
4. `λ = (6 ± sqrt(36 − 4))/2 = 3 ± sqrt(8) = 3 ± 2√2`: about `5.828` and `0.172`.
5. Singular values are their square roots. `(√2 + 1)² = 2 + 2√2 + 1 = 3 + 2√2`, so `σ_max = √2 + 1 ≈ 2.414`. Likewise `σ_min = √2 − 1 ≈ 0.414`.
6. Condition number: `(√2 + 1)/(√2 − 1) = (√2 + 1)² = 3 + 2√2 ≈ 5.83`.
7. The bound: `‖J‖₂ = 2` (J maps `(0, 1)` to `(2, 0)`), so `r = 2`. It says `σ_max ≤ 3` (true: 2.414) and `σ_min ≥ max(0, −1) = 0` (true, and uninformative: the real value is 0.414).
8. So a matrix whose eigenvalues are both exactly 1 stretches one direction by 2.4 and shrinks another to 0.41.

Hand example 9: `J = [[0, −1], [1, 0]]` (a quarter turn), `α = 1/2`.

9. `K = I + J/2 = [[1, −1/2], [1/2, 1]]`.
10. `KᵀK = [[1 + 1/4, −1/2 + 1/2], [−1/2 + 1/2, 1/4 + 1]] = (5/4)I`.
11. Every vector is stretched by `sqrt(5/4) = √5/2 ≈ 1.118`. Condition number 1.
12. Ten such blocks: `(5/4)⁵ = 3125/1024 ≈ 3.05`. Every direction grew threefold, with perfect conditioning.

**In Python, line by line.**

<!-- run:NN12-11 -->
```python
import numpy as np

# Hand example 8: every eigenvalue is 1, the two stretches are very different.
K = np.array([[1.0, 2.0], [0.0, 1.0]])
J = K - np.eye(2)
sv = np.linalg.svd(K, compute_uv=False)
print("eigenvalues of K:", np.linalg.eigvals(K))
print("K^T K =", (K.T @ K).tolist(), "  its eigenvalues:", np.linalg.eigvalsh(K.T @ K).round(6))
print("singular values:", sv.round(6), "  sqrt(2)+1, sqrt(2)-1:", round(2 ** 0.5 + 1, 6), round(2 ** 0.5 - 1, 6))
print("condition number:", round(sv[0] / sv[1], 6), "  3 + 2 sqrt(2):", round(3 + 2 * 2 ** 0.5, 6))
r = np.linalg.norm(J, 2)
print("r = ||J|| =", r, "  bound: sigma_max <=", 1 + r, "  sigma_min >=", max(0.0, 1 - r))

# The bound on 1000 random blocks K = I + alpha J.
rng = np.random.default_rng(0)
ok = True
tightest = 0.0
for _ in range(1000):
    Jr = rng.standard_normal((5, 5))
    alpha = rng.uniform(-0.3, 0.3)
    r = abs(alpha) * np.linalg.norm(Jr, 2)
    s = np.linalg.svd(np.eye(5) + alpha * Jr, compute_uv=False)
    ok = ok and s[0] <= 1 + r + 1e-12 and s[-1] >= max(0.0, 1 - r) - 1e-12
    tightest = max(tightest, s[0] / (1 + r))
print("1000 random blocks: both bounds hold:", bool(ok), "  largest sigma_max/(1+r):", round(tightest, 4))

# Depth: with r = 0.1 in every block, the gradient stays between 0.9^L and 1.1^L.
L, r = 50, 0.1
g = rng.standard_normal(5)
g = g / np.linalg.norm(g)
for _ in range(L):
    Jr = rng.standard_normal((5, 5))
    Jr = Jr / np.linalg.norm(Jr, 2)                    # stretch exactly 1
    g = (np.eye(5) + r * Jr).T @ g
print(f"50 blocks with r = 0.1: bounds {(1 - r) ** L:.4f} to {(1 + r) ** L:.1f}, measured {np.linalg.norm(g):.4f}")

# Hand example 9: perfect conditioning, and still growth.
K9 = np.eye(2) + 0.5 * np.array([[0.0, -1.0], [1.0, 0.0]])
print("rotation-like branch: singular values", np.linalg.svd(K9, compute_uv=False).round(6),
      " ten blocks stretch by", round(float(np.linalg.svd(np.linalg.matrix_power(K9, 10), compute_uv=False)[0]), 6),
      "(exact stretch:", 3125 / 1024, ")")
```

<!-- out:NN12-11 -->
```text
eigenvalues of K: [1.+0.j 1.+0.j]
K^T K = [[1.0, 2.0], [2.0, 5.0]]   its eigenvalues: [0.171573 5.828427]
singular values: [2.414214 0.414214]   sqrt(2)+1, sqrt(2)-1: 2.414214 0.414214
condition number: 5.828427   3 + 2 sqrt(2): 5.828427
r = ||J|| = 2.0   bound: sigma_max <= 3.0   sigma_min >= 0.0
1000 random blocks: both bounds hold: True   largest sigma_max/(1+r): 0.9999
50 blocks with r = 0.1: bounds 0.0052 to 117.4, measured 0.8926
rotation-like branch: singular values [1.118034 1.118034]  ten blocks stretch by 3.051758 (exact stretch: 3.0517578125 )
```

- `np.linalg.eigvals(K)` prints `1, 1`. `np.linalg.svd(K, compute_uv=False)` returns the singular values, largest first: `2.414214, 0.414214`, equal to `√2 ± 1`.
- `np.linalg.norm(J, 2)` is the two-norm: `2.0`. The bound line prints `3.0` and `0.0`.
- The loop draws 1000 random blocks `I + αJ` of width 5 and checks both bounds on each. `both bounds hold: True`. The ratio `0.9999` shows that the upper bound is sometimes almost reached.
- The depth experiment gives every block exactly `r = 0.1` (the random `Jr` is divided by its own norm). The bounds are `0.0052` and `117.4`; the measured length after 50 blocks is `0.8926`. Far inside: random branches do not line up to push the same direction every time.
- The last line is Hand example 9: both singular values `1.118034`, and ten blocks stretch by `3125/1024 ≈ 3.051758` (six decimal places).

**Common mistake.** "All eigenvalues of the block Jacobian are close to 1, so gradients are preserved." Step 8 is the counterexample. Check singular values, or measure the gradient length directly.

**Why a researcher cares.** For a finite stack with `|α_l|‖J_l‖ ≤ r < 1`, these bounds give a positive minimum stretch `(1 − r)^L` and maximum stretch at most `(1 + r)^L`. The lower bound can still be tiny at large depth. Scaling the branch by α scales its Jacobian, but normalising its input does not guarantee a small branch norm. For `B(x) = F(N(x))`, the chain rule gives `J_B(x) = J_F(N(x))J_N(x)`. At a constant width-two input with unit normalisation gains, `J_N = Q/√ε`, where `Q = [[1/2, −1/2], [−1/2, 1/2]]` has norm one (NN11 section 6). With `ε = 10⁻⁵`, `‖J_N‖₂ ≈ 316.228`; even `F(u) = 0.01u` gives `‖J_B‖₂ ≈ 3.162 > 1`. The bounds describe the input Jacobian at one fixed set of weights. They say nothing about whether training succeeds.

## 6. Normalization before versus after the residual

Let N:R^d→R^d be last-axis layer normalization with fixed affine γ,β and ε>0. NN11 supplies `μ=mean(x)`, `c=x−μ1`, `v=mean(c²)`, `s=√(v+ε)`, `h=c/s`, `N(x)=γ⊙h+β`. Its normalized-core Jacobian is

`J_h=(1/s)[I−11ᵀ/d−ccᵀ/(d s²)]`.

The affine output Jacobian is `J_N=diag(γ)J_h`. The core kills the all-ones direction: J_h1=0. Positive epsilon retains radial centered sensitivity; it does not restore the missing mean direction. This is a derivative of a finite within-row function, not a covariance-whitening theorem.

Two separately defined identity-shortcut architectures are

```text
post: z=x+αF(x);                 y=N(z)
pre:  u=N(x);                   y=x+αF(u).
K_post = J_N(z) [I+α J_F(x)]
K_pre  = I+α J_F(u) J_N(x).
```

Normalizer and branch arguments differ. Multiplication order differs. For reverse, post first computes q=J_N(z)ᵀg, then g_x=q+αJ_F(x)ᵀq. Pre first computes branch adjoint αJ_F(u)ᵀg at u, passes that through J_N(x)ᵀ, then adds direct g. With learned normalization parameters η, post has `g_η=(∂N(z)/∂η)ᵀg`; pre has `g_η=(∂N(x)/∂η)ᵀ[αJ_F(u)ᵀg]`. Post branch θ uses α(∂F(x)/∂θ)ᵀq; pre uses α(∂F(u)/∂θ)ᵀg. Affine sharing sums all leading uses as in NN11.

For differentiable pre LN, K_pre1=1 because J_N(x)1=0. This particular shift direction has a direct local route. It says nothing about every other singular direction. Post K has rank at most d−1 because its left factor has rank at most d−1. It need not kill the *input* all-ones direction: the branch might map that direction to a nonconstant vector before N. Rank loss and the identity of a null direction are different statements. **Example 10** computes both complete Jacobians at carefully specified points. **Example 11** computes a nonconstant post-LN forward and all branch, gain and bias derivatives; its separate zero-gain case shows a zero input derivative with a nonzero bias derivative.

### Step by step: post-norm and pre-norm, two equations traced

This part slows down the two arrangements `y = N(x + αF(x))` and `y = x + αF(N(x))`, their Jacobians `K_post = J_N(z)[I + αJ_F(x)]` and `K_pre = I + αJ_F(u)J_N(x)`, and Hand example 10. `N` is the layer normalisation of [NN11](11_normalization_and_state.md).

**Say it aloud.**

- Post-norm: `z = x + αF(x)`, then `y = N(z)`. "z equals x plus alpha F of x; y equals N of z." The normaliser comes after (post) the addition.
- Pre-norm: `u = N(x)`, then `y = x + αF(u)`. "u equals N of x; y equals x plus alpha F of u." The normaliser comes before (pre) the branch.
- `K_post = J_N(z)[I + αJ_F(x)]`. "K post equals the Jacobian of N at z, times the bracket identity plus alpha J F at x." A product: the normaliser's Jacobian multiplies everything.
- `K_pre = I + αJ_F(u)J_N(x)`. "K pre equals the identity, plus alpha times J F at u times J N at x." A sum: the identity stands alone.
- Names in papers: "Post-LN" and "Pre-LN" (source 4); "post-norm", "pre-norm".

**How to think about it.**

1. Trace each equation and ask: on the way from x to y, which operations does the copy of x pass through? Post-norm: the addition, then `N`. Pre-norm: the addition only.
2. So where is the identity path? In pre-norm, x reaches y as a plain copy: the term `I` in `K_pre`. In post-norm there is no term `I`: the copy is multiplied by `J_N(z)`. The identity path is present in one and interrupted in the other.
3. What does `J_N` do to a vector? NN11 section 5: the normalized core kills the all-ones direction. For the nonzero centered radial vector c, use `cᵀc = dv` in the displayed Jacobian: `J_h c = (1/s)(1 − v/s²)c = εc/s³`. A centered vector w perpendicular to c satisfies `J_h w = w/s`. The radial factor relative to these other centered directions is `ε/(v+ε)`, small only when `v` is much larger than ε. For `x = (0.1, −0.1)` and `ε = 1`, this ratio is `100/101 ≈ 0.990099`, so relative attenuation is small. Finally `J_N = diag(γ)J_h` applies the affine gains; those can change directions and lengths. `J_N 1 = 0`, so it is never the identity.
4. What follows for a stack? Pre-norm: `x_L = x₀ + (branch output 1) + ⋯ + (branch output L)`. The input is still there, untouched, at the top. Post-norm: `x_L = N(⋯N(x₀ + F₁(x₀))⋯)`. Every layer's normaliser acts on everything below it.
5. What is the price of pre-norm? Nothing normalises the main line. Its size can grow with depth as branch outputs accumulate, so the pre-norm Transformer studied in source 4 adds a final normaliser before prediction to control that scale. This is an architecture choice, not a mathematical requirement for every pre-norm stack. If every branch is zero, induction gives `x_L = x₀` at any depth without a final normaliser.
6. Which points are the Jacobians evaluated at? Post: `J_F` at x, `J_N` at z. Pre: `J_N` at x, `J_F` at u. Different points, different order. Moving the normaliser is a different function, not a rewrite of the same one.
7. Does "pre-norm has an identity path" mean "pre-norm trains better"? That is an empirical question. The derivative fact is exact; the training claim needs experiments (see "Why a researcher cares").

**By hand, every step.** Hand example 10: width 2, `F(x) = Ax` with `A = diag(1, 2)`, `α = 1`, `x = (0, 0)`; `N` with gain 1, shift 0 and `ε = 1`.

1. The normaliser's Jacobian at the zero vector. From NN11: `J_h = (1/s)[I − 11ᵀ/d − ccᵀ/(d s²)]`. At `x = 0`: `c = 0`, `v = 0`, `s = sqrt(0 + 1) = 1`. So `J_N = I − 11ᵀ/2 = [[1/2, −1/2], [−1/2, 1/2]]`. Call it `Q`.
2. Post-norm: `z = x + Ax = 0`, so `J_N(z) = Q` too.
3. `I + A = diag(2, 3)`.
4. `K_post = Q(I + A)`: row 1: `(1/2·2, −1/2·3) = (1, −3/2)`. Row 2: `(−1/2·2, 1/2·3) = (−1, 3/2)`. So `K_post = [[1, −3/2], [−1, 3/2]]`.
5. Pre-norm: `u = N(0) = 0`. `AQ`: row 1 of A scales row 1 of Q by 1: `(1/2, −1/2)`. Row 2 scales row 2 of Q by 2: `(−1, 1)`. So `AQ = [[1/2, −1/2], [−1, 1]]`.
6. `K_pre = I + AQ = [[3/2, −1/2], [−1, 2]]`.
7. Apply both to the all-ones direction `(1, 1)`. `K_pre(1, 1) = (3/2 − 1/2, −1 + 2) = (1, 1)`: returned unchanged, through the identity; the branch contributed nothing because `Q(1, 1) = 0`.
8. `K_post(1, 1) = (1 − 3/2, −1 + 3/2) = (−1/2, 1/2)`: not preserved.
9. Rank. The two rows of `K_post` are negatives of each other: rank 1. It sends `(3, 2)` to `(3 − 3, −3 + 3) = (0, 0)`. A whole direction of the input has no effect on the output.
10. `det K_pre = (3/2)(2) − (−1/2)(−1) = 3 − 1/2 = 5/2`. Not zero: full rank here.

**Picture.**

![Two block diagrams. Left, post-norm, titled y = N(x + F(x)), K_post = J_N times (I + J_F): a solid shortcut arrow runs from x to a plus sign and then through a box N to y; a dashed branch goes from x through a box F to the plus sign; a note reads "N is on the main line: every route passes through it". Right, pre-norm, titled y = x + F(N(x)), K_pre = I + J_F times J_N: the solid shortcut runs from x through the plus sign straight to y; the dashed branch goes from x through a box N, then a box F, to the plus sign; a note reads "main line untouched: x reaches y as a plain copy".](../../figures/NN12_pre_post.png)

**In Python, line by line.**

<!-- run:NN12-12 -->
```python
import numpy as np


def layer_norm(v, eps=1.0):
    c = v - v.mean()
    return c / np.sqrt((c * c).mean() + eps)


A = np.diag([1.0, 2.0])


def F(v):
    return A @ v


def post(x):                    # normalise after the addition
    z = x + F(x)
    return layer_norm(z)


def pre(x):                     # normalise inside the branch
    u = layer_norm(x)
    return x + F(u)


def jacobian(f, at, h=1e-6):
    return np.stack([(f(at + h * e) - f(at - h * e)) / (2 * h) for e in np.eye(len(at))], axis=1)


x = np.zeros(2)                 # Hand example 10: both normalisers are evaluated at the zero vector
Q = np.eye(2) - np.ones((2, 2)) / 2
print("Q = J_N at 0 =", Q.tolist())
print("K_post by hand, Q (I + A):", (Q @ (np.eye(2) + A)).tolist())
print("K_post measured          :", jacobian(post, x).round(6).tolist())
print("K_pre  by hand, I + A Q  :", (np.eye(2) + A @ Q).tolist())
print("K_pre  measured          :", jacobian(pre, x).round(6).tolist())
ones = np.ones(2)
print("K_pre  @ (1,1) =", (np.eye(2) + A @ Q) @ ones, "   K_post @ (1,1) =", Q @ (np.eye(2) + A) @ ones)
print("rank of K_post:", np.linalg.matrix_rank(Q @ (np.eye(2) + A)), "  K_post @ (3,2) =", Q @ (np.eye(2) + A) @ np.array([3.0, 2.0]))
print("determinant of K_pre:", round(float(np.linalg.det(np.eye(2) + A @ Q)), 6))

# The test of "is there an identity path": switch the branch off.
x = np.array([0.5, -1.0, 2.0, 0.3])
print("branch switched off (F = 0):  pre  gives", x, "= x")
print("                              post gives", layer_norm(x).round(4), "= N(x), not x")
```

<!-- out:NN12-12 -->
```text
Q = J_N at 0 = [[0.5, -0.5], [-0.5, 0.5]]
K_post by hand, Q (I + A): [[1.0, -1.5], [-1.0, 1.5]]
K_post measured          : [[1.0, -1.5], [-1.0, 1.5]]
K_pre  by hand, I + A Q  : [[1.5, -0.5], [-1.0, 2.0]]
K_pre  measured          : [[1.5, -0.5], [-1.0, 2.0]]
K_pre  @ (1,1) = [1. 1.]    K_post @ (1,1) = [-0.5  0.5]
rank of K_post: 1   K_post @ (3,2) = [0. 0.]
determinant of K_pre: 2.5
branch switched off (F = 0):  pre  gives [ 0.5 -1.   2.   0.3] = x
                              post gives [ 0.0342 -0.9929  1.0614 -0.1027] = N(x), not x
```

- `layer_norm` is NN11's six lines for one vector with `ε = 1`.
- `post` and `pre` are the two equations, each in two statements, in the order they are traced above.
- `jacobian` measures a Jacobian by central differences: column j is `(f(x + h e_j) − f(x − h e_j))/(2h)`.
- The four matrix lines print the hand matrices of steps 4 and 6 beside the measured ones. They agree.
- The next lines are steps 7 to 10: `K_pre @ (1,1) = [1, 1]`, `K_post @ (1,1) = [−0.5, 0.5]`, rank 1, `K_post @ (3,2) = [0, 0]`, determinant `2.5`.
- The last two lines are the plainest test of "is there an identity path": switch the branch off. Pre-norm returns `x`. Post-norm returns `N(x)`.

Now a stack of 50 blocks of width 8, with a branch `tanh(W·)`.

<!-- run:NN12-13 -->
```python
import numpy as np

d, L = 8, 50
rng = np.random.default_rng(0)
Ws = [0.5 * rng.standard_normal((d, d)) / np.sqrt(d) for _ in range(L)]


def N(v, eps=1e-5):
    c = v - v.mean()
    return c / np.sqrt((c * c).mean() + eps)


def run(x, order, depth, branch_on=True):
    for W in Ws[:depth]:
        if order == "post":
            x = N(x + (np.tanh(W @ x) if branch_on else 0.0))
        else:
            x = x + (np.tanh(W @ N(x)) if branch_on else 0.0)
    return x


def jacobian(f, at, h=1e-6):
    return np.stack([(f(at + h * e) - f(at - h * e)) / (2 * h) for e in np.eye(len(at))], axis=1)


x0 = rng.standard_normal(d)
ones = np.ones(d)
print("depth   pre: |K 1 - 1|   pre: smallest stretch   post: |K 1|   post: smallest stretch < 1e-6   pre: |x_L|   post: |x_L|")
for depth in (1, 2, 10, 50):
    Kpre = jacobian(lambda v: run(v, "pre", depth), x0)
    Kpost = jacobian(lambda v: run(v, "post", depth), x0)
    print(f"{depth:5d}   {np.abs(Kpre @ ones - ones).max():13.1e}   {np.linalg.svd(Kpre, compute_uv=False)[-1]:21.4f}"
          f"   {np.linalg.norm(Kpost @ ones):11.4f}   {str(bool(np.linalg.svd(Kpost, compute_uv=False)[-1] < 1e-6)):>29}"
          f"   {np.linalg.norm(run(x0, 'pre', depth)):10.4f}   {np.linalg.norm(run(x0, 'post', depth)):11.4f}")

# Pre-norm is a sum: x_L = x_0 + (branch output 1) + ... + (branch output L). Check it.
x, total = x0.copy(), x0.copy()
for W in Ws:
    out = np.tanh(W @ N(x))
    total = total + out
    x = x + out
print("pre-norm: x_L equals x_0 plus the sum of the 50 branch outputs:", bool(np.allclose(x, total)))

# Branches off: the pre-norm stack is the identity map; the post-norm stack is not.
print("branches off, 50 blocks: pre  |x_L - x_0| =", np.abs(run(x0, "pre", L, False) - x0).max())
print("branches off, 50 blocks: post |x_L - x_0| =", round(float(np.abs(run(x0, "post", L, False) - x0).max()), 4))
```

<!-- out:NN12-13 -->
```text
depth   pre: |K 1 - 1|   pre: smallest stretch   post: |K 1|   post: smallest stretch < 1e-6   pre: |x_L|   post: |x_L|
    1         2.0e-10                  0.4148        2.1470                            True       1.8784        2.8284
    2         4.2e-10                  0.3744        2.2323                            True       2.5362        2.8284
   10         1.6e-09                  0.1212        3.3578                            True       3.8267        2.8284
   50         3.0e-09                  0.0793        2.6995                            True       5.7335        2.8284
pre-norm: x_L equals x_0 plus the sum of the 50 branch outputs: True
branches off, 50 blocks: pre  |x_L - x_0| = 0.0
branches off, 50 blocks: post |x_L - x_0| = 0.5895
```

- `run` applies `depth` blocks in either order; `branch_on=False` replaces every branch by zero.
- Column "pre: |K 1 − 1|": the largest absolute entry of `K_pre·1 − 1`, where `K_pre` is the Jacobian of the whole stack. `np.abs` takes each entry's magnitude before `.max()` selects the largest. It is at rounding level (`10⁻⁹`) at every depth: the all-ones direction passes through 50 pre-norm blocks unchanged.
- Column "pre: smallest stretch": the smallest singular value of the whole pre-norm Jacobian. It is positive at every depth (`0.0793` at 50): no direction is lost.
- The post-norm columns: `K_post·1` is not `1`, and the smallest stretch is below `10⁻⁶` at every depth: at least one input direction has no effect on the output.
- The last two columns show the price named in question 5. The post-norm lengths round to `2.8284` at every tested depth, close to `√8`. The core has squared length `Σ_i c_i²/(v+ε) = 8v/(v+ε)`, so its length is `√(8v/(v+ε)) < √8` for positive finite v and ε. At `v = 0` its length is zero. Here ε is `10⁻⁵`. The pre-norm state grows: `1.88, 2.54, 3.83, 5.73`.
- "x_L equals x₀ plus the sum of the 50 branch outputs: True" is the sum form of question 4.
- With the branches off, 50 pre-norm blocks return the input exactly (`0.0`); 50 post-norm blocks do not (`0.5895`).

**Common mistake.** Treating the two arrangements as the same model with a cosmetic difference, and loading weights trained in one order into code that runs the other. The functions differ (step 4 against step 6), and this repository's pre-norm Transformer also adds a final normaliser that its post-norm variant does not have. In `code/transformer.py` that is line 168: `self.norm = nn.LayerNorm(cfg.d_model) if cfg.pre_norm else nn.Identity()`.

**Why a researcher cares.** The original Transformer is post-norm: "the output of each sub-layer is LayerNorm(x + Sublayer(x))" (source 3, section 3.1). Xiong and co-authors (source 4) studied both at initialisation: for post-norm "the expected gradients of the parameters near the output layer are large", which is why it needs a learning-rate warm-up, while for pre-norm "the gradients are well-behaved at initialization". He and co-authors made the corresponding point for image networks: with identity shortcuts and nothing after the addition, "the forward and backward signals can be directly propagated from one block to any other block" (source 5, abstract). The repository measures this on its own model: [line by line 4, section 4.11](../../../tutorial/00_transformer_line_by_line_4_feed_forward_residual_norm_encoder.md) reports that in a 6-layer decoder at initialisation the gradient norm of layer 6 is 6.84 to 7.69 times that of layer 1 for post-norm, and 0.65 to 0.78 times for pre-norm, over five seeds. [Chapter 7, section 7.12](../../../tutorial/07_transformer_architecture.md) and [Chapter 12, section 12.4](../../../tutorial/12_after_the_paper.md) place the two orders in the architecture and in later models.

## 7. Fixed dropout and actual Transformer paths

A multiplier m is a declared fixed vector for a particular pathwise derivative. Let D_m=diag(m). The branch-masked sum is `z=x+α(m⊙F(x))`, with `K_z=I+αD_mJ_F(x)`. Reverse sends α(m⊙g_z) into F and sends g_z unchanged through the shortcut. A zero mask coordinate does not erase its direct shortcut. Evaluation m=1 removes the mask. If m was sampled by inverted dropout with retention q, its retained values are 1/q; that expectation statement assumes the NN10 finite law. No random mask is drawn here, and α is not the retention probability.

When N follows the sum, `K=J_N(z)[I+αD_mJ_F(x)]`. Normalization receives the realized z; its Jacobian generally changes with m. Therefore expectation of the unnormalized branch sum need not equal expectation of the normalized output. A fresh mask in reverse or in each side of a finite difference changes the question. **Example 12** compares a fixed masked route, its reverse and a wrong shortcut-mask rule.

The existing [base Transformer](../../documents/03_transformer/model.py) has one encoder and one decoder layer, post normalization and no dropout. In `_forward`, it forms `enc0+sub` before `_norm`; it similarly adds the FF and all three decoder sublayers before normalization. In `loss_and_grad`, it reverses each `_norm` first, then adds direct and transformed adjoints. Self-attention's same input supplied queries and key/values, so it adds both branch-input routes as well as the shortcut. Cross-attention returns a query contribution to the decoder and a distinct memory contribution to the encoder. A shortcut only combines routes that reach that input.

The [notebook reference](../../documents/03_transformer/notebooks/reference.py) extends the reconstruction. Its `encoder_layer_forward` orders attention → dropout → residual sum → normalization, then FF → dropout → sum → normalization. The [whole-graph reverse](../../documents/03_transformer/notebooks/backward.py) reverses normalization, sends a stored-multiplier-scaled copy through the branch, and adds the direct unmasked copy. [Notebook 04](../../documents/03_transformer/notebooks/04_residual_ffn_postnorm_dropout.ipynb), cells n04-c010–n04-c025, exposes LN/dropout/FF equations and the example direct+FF adjoint. These are actual postnorm sources; our pre formula is a proposed comparison, not an implemented switch in those files.

Both existing source families have their own matching-input/parameter cache rules. The base module explicitly forbids mutation between forward and matching reverse; it does not promise independently owned parameter cache copies. This chapter's stronger future ownership proposal changes no old contract. No BN state, residual dense trainer or new paper recreation is supplied here.

<!-- Static mechanism 4 placement: normalization order and fixed mask, after section 7. -->

### Step by step: dropout on the branch, and the residual lines of the Transformer

This part slows down `z = x + α(m ⊙ F(x))`, its reverse rule, Hand example 12, and then reads the residual lines of the repository's Transformer code one by one.

**Say it aloud.**

- `z = x + α(m ⊙ F(x))`. "z equals x plus alpha times m, entrywise times F of x." `m` is the dropout multiplier from NN10: 0 for a dropped coordinate, `1/q` for a kept one.
- `K_z = I + αD_m J_F(x)`. "K z equals the identity plus alpha times D m times J F." `D_m` is the diagonal matrix with `m` on its diagonal.
- Reverse: "send alpha times m times g into the branch; send g, unchanged, through the shortcut; add."
- In the code: `x + self.dropout(sublayer(self.norm(x)))`. "x plus dropout of sublayer of norm of x."

**How to think about it.**

1. What does the mask touch? Only the branch output. The shortcut is outside the dropout call. A dropped coordinate loses its correction and keeps its copy.
2. Which mask does the reverse pass use? The same realised mask as the forward pass. A fresh mask would differentiate another function (NN10).
3. Where is each operation relative to the addition? Read the expression from the inside out and write the order down: norm, sub-layer, dropout, add (pre-norm); or sub-layer, dropout, add, norm (post-norm).
4. How many routes reach a given input? In self-attention the same tensor is the query, the key and the value, so the branch alone has three input routes; with the shortcut there are four to add.

**By hand, every step.** Hand example 12: `x = (1, 2)`, `F(x) = Ax` with `A = [[1, 2], [−1, 1]]`, `α = 1/2`, `m = (2, 0)`, `g = (3, 4)`.

1. `F(x) = (1·1 + 2·2, −1·1 + 1·2) = (5, 1)`.
2. Mask: `m ⊙ F = (2·5, 0·1) = (10, 0)`.
3. `y = x + (1/2)(10, 0) = (6, 2)`. Coordinate 2 is its own input: the branch was dropped there, the shortcut was not.
4. `D_m A = [[2·1, 2·2], [0, 0]] = [[2, 4], [0, 0]]`. `K = I + (1/2)D_m A = [[2, 2], [0, 1]]`.
5. Reverse. Branch seed: `α(m ⊙ g) = (1/2)(2·3, 0·4) = (3, 0)`.
6. Through the branch: `Aᵀ(3, 0) = (1·3 + (−1)·0, 2·3 + 1·0) = (3, 6)`.
7. Shortcut: `g = (3, 4)`, unchanged.
8. Sum: `(3 + 3, 6 + 4) = (6, 10)`.
9. The wrong rule, masking the shortcut as well: `m ⊙ g + (3, 6) = (6, 0) + (3, 6) = (9, 6)`.

**In Python, line by line.**

<!-- run:NN12-14 -->
```python
import numpy as np

# Hand example 12: a fixed multiplier m on the branch only.
x = np.array([1.0, 2.0])
A = np.array([[1.0, 2.0], [-1.0, 1.0]])
alpha = 0.5
m = np.array([2.0, 0.0])            # a kept coordinate (scaled by 1/q with q = 1/2) and a dropped one
g = np.array([3.0, 4.0])


def block(x):
    return x + alpha * (m * (A @ x))


print("F(x) =", A @ x, "  m * F =", m * (A @ x), "  y =", block(x))
K = np.eye(2) + alpha * np.diag(m) @ A
print("K = I + alpha D_m A =", K.tolist())

branch_seed = alpha * (m * g)                 # the mask multiplies the branch's gradient
right = g + A.T @ branch_seed                 # the shortcut receives g unchanged
wrong = m * g + A.T @ branch_seed             # the mistake: masking the shortcut too
h = 1e-6
fd = np.array([(g @ block(x + h * e) - g @ block(x - h * e)) / (2 * h) for e in np.eye(2)])
print("branch seed:", branch_seed, "  right:", right, "  wrong (shortcut masked):", wrong)
print("finite differences:", fd.round(6))
print("coordinate 2 of the branch is dropped; its shortcut derivative is still", K[1, 1])
print("gradient of a trainable alpha:", g @ (m * (A @ x)))

# A different forward function: the fixed mask acts on the whole sum.
sum_before_mask = x + alpha * (A @ x)
K_whole_mask = np.diag(m) @ (np.eye(2) + alpha * A)
print("whole-sum mask: sum =", sum_before_mask, " output =", m * sum_before_mask)
print("whole-sum mask: Jacobian =", K_whole_mask.tolist())
print("whole-sum mask: adjoint at sum =", m * g, " input gradient =", K_whole_mask.T @ g)
```

<!-- out:NN12-14 -->
```text
F(x) = [5. 1.]   m * F = [10.  0.]   y = [6. 2.]
K = I + alpha D_m A = [[2.0, 2.0], [0.0, 1.0]]
branch seed: [3. 0.]   right: [ 6. 10.]   wrong (shortcut masked): [9. 6.]
finite differences: [ 6. 10.]
coordinate 2 of the branch is dropped; its shortcut derivative is still 1.0
gradient of a trainable alpha: 30.0
whole-sum mask: sum = [3.5 2.5]  output = [7. 0.]
whole-sum mask: Jacobian = [[3.0, 2.0], [0.0, 0.0]]
whole-sum mask: adjoint at sum = [6. 0.]  input gradient = [9. 6.]
```

- `block` is the forward function with the fixed multiplier `m`.
- `branch_seed = alpha * (m * g)` is step 5. `right = g + A.T @ branch_seed` is steps 6 to 8. `wrong = m * g + A.T @ branch_seed` is step 9.
- The finite differences print `[6, 10]`: they agree with `right` and not with `wrong`.
- `K[1, 1]` is `1.0`: the dropped coordinate still has its shortcut derivative.
- `sum_before_mask` forms the unmasked sum. `K_whole_mask` then puts the mask on both routes. Its second row is zero, but its second column is not: input coordinate 2 still affects retained output coordinate 1. The adjoint at the sum is `[6, 0]`; multiplying by the sum's transposed Jacobian gives input gradient `[9, 6]`.

**The Transformer's lines, one by one.** `code/transformer.py`, class `SublayerConnection`:

- Line 136, `self.norm = nn.LayerNorm(d_model)`: the normaliser `N`.
- Line 137, `self.dropout = nn.Dropout(dropout)`: the mask `m`, drawn afresh on every call in train mode and equal to all ones in eval mode.
- Line 142, `return x + self.dropout(sublayer(self.norm(x)))`: pre-norm. Inside out: `self.norm(x)` is `u = N(x)`; `sublayer(...)` is `F(u)`; `self.dropout(...)` is `m ⊙ F(u)`; `x + ...` is the shortcut. In this chapter's notation, `y = x + m ⊙ F(N(x))` with `α = 1`.
- Line 143, `return self.norm(x + self.dropout(sublayer(x)))`: post-norm, the paper's order. `sublayer(x)` is `F(x)`; dropout masks it; `x + ...` adds the shortcut; `self.norm(...)` normalises the sum. `y = N(x + m ⊙ F(x))`.
- Lines 158 and 159, in `EncoderLayer.forward`: `x = self.sub1(x, lambda y: self.self_attn(y, y, y, src_mask))` then `return self.sub2(x, self.ffn)`. Two residual blocks per encoder layer: one whose branch is self-attention, one whose branch is the feed-forward network. A decoder layer has three (lines 185 to 187).

`code/09_transformer_numpy_backprop.py`, class `Block`, is the pre-norm version with a hand-written reverse pass:

- Line 337, `h = x + self.attn.forward(self.ln1.forward(x), mask)`: first block, `h = x + Attn(N₁(x))`.
- Line 338, `return h + self.ffn.forward(self.ln2.forward(h))`: second block, `y = h + FFN(N₂(h))`.
- Line 342, `dh = dy + self.ln2.backward(self.ffn.backward(dy))`: reverse of the second block. `dy` goes into the branch (`ffn.backward`), then through the normaliser's reverse (`ln2.backward`), and the plain `dy` is added. This is `g_x = g + J_Nᵀ J_Fᵀ g`, the transpose of `K_pre = I + J_F J_N`.
- Line 344, `return dh + self.ln1.backward(self.attn.backward(dh))`: the same for the first block.

The snippet below re-types that pattern with a small branch in place of attention, stacks three blocks, and checks the reverse pass.

<!-- run:NN12-15 -->
```python
import numpy as np

# A pre-norm block written the way code/09_transformer_numpy_backprop.py writes it:
#   forward:  h = x + branch(ln(x))          backward:  dx = dy + ln.backward(branch.backward(dy))


class LayerNorm:
    def __init__(self, eps=1e-5):
        self.eps = eps

    def forward(self, x):
        mu = x.mean(axis=-1, keepdims=True)
        self.rstd = 1.0 / np.sqrt(x.var(axis=-1, keepdims=True) + self.eps)
        self.xhat = (x - mu) * self.rstd
        return self.xhat

    def backward(self, dy):
        return self.rstd * (dy - dy.mean(axis=-1, keepdims=True)
                            - self.xhat * (dy * self.xhat).mean(axis=-1, keepdims=True))


class TanhLinear:                       # a small stand-in for attention or the feed-forward network
    def __init__(self, W):
        self.W = W

    def forward(self, x):
        self.x = x
        self.out = np.tanh(x @ self.W)
        return self.out

    def backward(self, dy):
        dz = dy * (1.0 - self.out ** 2)
        self.dW = self.x.T @ dz
        return dz @ self.W.T


class Block:
    def __init__(self, W):
        self.ln, self.branch = LayerNorm(), TanhLinear(W)

    def forward(self, x):
        return x + self.branch.forward(self.ln.forward(x))

    def backward(self, dy):
        return dy + self.ln.backward(self.branch.backward(dy))      # "dy +" is the residual connection


rng = np.random.default_rng(0)
blocks = [Block(0.5 * rng.standard_normal((4, 4))) for _ in range(3)]
x = rng.standard_normal((2, 4))                 # (rows, d): two positions, width 4
dy_top = rng.standard_normal((2, 4))


def forward(x):
    for b in blocks:
        x = b.forward(x)
    return x


forward(x)
dx = dy_top
for b in reversed(blocks):
    dx = b.backward(dx)

h = 1e-6
numeric = np.zeros_like(x)
for idx in np.ndindex(x.shape):
    up, down = x.copy(), x.copy()
    up[idx] += h
    down[idx] -= h
    numeric[idx] = ((dy_top * forward(up)).sum() - (dy_top * forward(down)).sum()) / (2 * h)
print("three pre-norm blocks: largest |backward - central difference|:", f"{np.abs(dx - numeric).max():.1e}")

# The same backward pass with the "dy +" left out of every block.
forward(x)
bad = dy_top
for b in reversed(blocks):
    bad = b.ln.backward(b.branch.backward(bad))
print("without 'dy +': largest error:", round(float(np.abs(bad - numeric).max()), 4),
      "  length of that gradient:", round(float(np.linalg.norm(bad)), 4), " correct length:", round(float(np.linalg.norm(dx)), 4))
print("each row of the wrong gradient sums to zero:", bool(np.allclose(bad.sum(axis=-1), 0.0)),
      "  rows of the right gradient sum to:", dx.sum(axis=-1).round(4), "= row sums of dy:", dy_top.sum(axis=-1).round(4))
```

<!-- out:NN12-15 -->
```text
three pre-norm blocks: largest |backward - central difference|: 3.7e-10
without 'dy +': largest error: 1.3159   length of that gradient: 0.1843  correct length: 2.6541
each row of the wrong gradient sums to zero: True   rows of the right gradient sum to: [-0.7199 -0.3628] = row sums of dy: [-0.7199 -0.3628]
```

- `LayerNorm.forward` stores `rstd` and `xhat`; `LayerNorm.backward` is NN11's three-term rule with gain 1.
- `TanhLinear` is the stand-in branch: `tanh(x @ W)` forward; backward multiplies by `1 − tanh²` and by `Wᵀ`.
- `Block.forward` is `x + branch(ln(x))`. `Block.backward` is `dy + ln.backward(branch.backward(dy))`. The order inside is the forward order reversed: the branch was applied last, so it is undone first.
- The three blocks are run forward, then backward in reverse order. The result agrees with central differences to `3.7·10⁻¹⁰`.
- The second experiment removes `dy +` from every block. The error is `1.3159`; the gradient's length is `0.1843` where the correct one is `2.6541`.
- The last line shows a fingerprint of that bug. Without the shortcut term every route passes through a layer normalisation's reverse, whose output sums to zero along each row (NN11 section 3). With the shortcut, the row sums of `dx` equal the row sums of `dy`: the all-ones component travelled down the identity path untouched, as section 6 predicted.

**Common mistake.** Putting the dropout around the whole sum, `dropout(x + sublayer(x))`. A dropped output coordinate loses its copy and correction. Its adjoint at the sum before dropout is zero; the corresponding input coordinate can still receive a gradient through retained branch outputs. With this section's values, the sum is `(7/2, 5/2)` and the masked output is `(7, 0)`. Its Jacobian is `D_m(I + αA) = [[3, 2], [0, 0]]`. Reverse multiplication gives `(3·3 + 0·4, 2·3 + 0·4) = (9, 6)`: input coordinate 2 still receives 6. Step 9 computes the derivative of this different forward function, not of the intended branch-only mask.

**Why a researcher cares.** These few characters decide the gradient paths of the whole model. When reading any Transformer code base, find the line with the `x +` and write down the order of normaliser, sub-layer, dropout and addition before reading anything else. [Line by line 4, sections 4.7 to 4.10](../../../tutorial/00_transformer_line_by_line_4_feed_forward_residual_norm_encoder.md) does this for `code/transformer.py`; [line by line 9, section 9.12](../../../tutorial/00_transformer_line_by_line_9_backward_pass_part_2.md) derives the four `Block` lines; [Chapter 7, section 7.5](../../../tutorial/07_transformer_architecture.md) shows the encoder layer as two "Add & Norm" steps.

## 8. Ownership and numerical truth before integration

A matching cache identifies the exact forward inputs, parameter layout/version, α, activation branch, any normalization placement/ε/affine parameters and any realized mask. A future standalone API should own the values needed by reverse and reject mismatches before producing a partial gradient. Returning a writable array must not return internal mutable state. This is a proposed boundary; a Python object contract is not protection against a hostile interpreter.

Finite inputs do not promise finite intermediates. A finite matrix product, branch scale or addition may overflow in float64. A mathematically canceled expression can overflow before cancellation. Reject unsupported arithmetic without silently clipping, changing α, inserting a normalizer or returning an old result as current. Preserve the actual failure in future evidence. Exact real algebra, independently checked numerical references and observed candidate values are separate kinds of evidence.

Integration into NN09 would change configuration, parameter packing, model version, forward cache, reverse assembly and update/checkpoint state. Dropout would additionally change mask/RNG custody; normalization can add affine parameters and, for BN, accepted buffers/counts. A projection shortcut changes widths and layouts. Merely wrapping a display or appending a math formula does none of this. Such integration requires its own source freeze, independent derivative/state gates and explicit execution release. A future task study requires separate data/splits, selection, failures, budgets and uncertainty. This chapter is not paper11 ResNet's architecture/training recreation and makes no claim about its benchmark results.

<!-- Static mechanism 3 placement: full shapes and parameter adjoints, after section 8. -->

### Step by step: caches, finite numbers, and what each kind of evidence shows

This part slows down three practical statements of the section: a reverse pass must use the cache of its own forward pass; finite inputs do not guarantee finite intermediates; and a hand calculation, a numerical check and a training result are different kinds of evidence.

**Say it aloud.**

- "A cache is the set of values a forward pass saved for its reverse pass." For a residual block: the input, the branch's intermediate values, the mask if any, the gain.
- "A stale cache is a cache from another forward pass."
- "Overflow: a result too large for the number format. In float64 it becomes `inf`. `inf − inf` is `nan`, not a number."

**How to think about it.**

1. Which values does the reverse rule need? `g_x = g + αJ_F(x)ᵀg` needs `J_F` at the x that was used. If x, the weights, the mask or α have changed since the forward pass, the saved values describe another function.
2. Does a wrong cache raise an error? Not by itself. Shapes still match. The numbers are wrong silently. So the code must either own copies of what it needs or check that nothing changed.
3. Can a sum that is small in exact arithmetic fail in floating point? Yes. The computer evaluates the pieces first. If a piece overflows, the cancellation never happens.
4. What should code do then? Stop and report. Clipping, rescaling or returning an earlier result would hide the failure.
5. What does each kind of evidence show? A hand derivation shows what the formula is. A finite-difference check shows that the code computes that formula at the points tested. Neither shows that a network with this block trains well; that needs a training experiment with its own controls.

**By hand, every step.** Overflow before cancellation, with float64's largest number about `1.8·10³⁰⁸`.

1. Take `big = 10²⁰⁰`. In exact arithmetic `1 + big·big − big·big = 1`.
2. The computer first forms `big·big = 10⁴⁰⁰`. That exceeds `1.8·10³⁰⁸`. The result is stored as `inf`.
3. `1 + inf = inf`.
4. `inf − inf` has no defined value. The result is `nan`.
5. So the computed answer is `nan` where the exact answer is 1.

**In Python, line by line.**

<!-- run:NN12-16 -->
```python
import numpy as np

# 1. Finite inputs, an intermediate that is not finite.
big = np.float64(1e200)
with np.errstate(over="ignore", invalid="ignore"):
    branch = big * big                       # exceeds the largest float64, about 1.8e308
    y = np.float64(1.0) + branch - branch    # in real arithmetic this is 1
print("branch =", branch, "  1 + branch - branch =", y, "  finite:", bool(np.isfinite(y)))


def checked_block(x, W, alpha):
    """y = x + alpha * (W @ x); refuses a non-finite result instead of returning it."""
    with np.errstate(over="ignore", invalid="ignore"):
        y = x + alpha * (W @ x)
    if not np.all(np.isfinite(y)):
        raise FloatingPointError("residual block produced a non-finite value")
    return y


try:
    checked_block(np.array([1e200, 1.0]), np.array([[1e200, 0.0], [0.0, 1.0]]), 1.0)
except FloatingPointError as e:
    print("checked block ->", type(e).__name__, ":", e)

# 2. A stale cache: reverse with values saved from another forward pass.
W = np.array([[0.5, -1.0], [0.25, 0.75]])


def forward(x):
    out = np.tanh(W @ x)
    return x + out, {"x": x.copy(), "out": out.copy()}


def backward(g, cache):
    return g + W.T @ (g * (1.0 - cache["out"] ** 2))


g = np.array([1.0, -2.0])
x_new, x_old = np.array([0.3, 0.2]), np.array([2.0, -1.0])
_, cache_old = forward(x_old)
_, cache_new = forward(x_new)
h = 1e-6
fd = np.array([(g @ forward(x_new + h * e)[0] - g @ forward(x_new - h * e)[0]) / (2 * h) for e in np.eye(2)])
print("matching cache:", backward(g, cache_new).round(6), "  finite differences:", fd.round(6))
print("stale cache   :", backward(g, cache_old).round(6), "  (no error is raised)")

# 3. A cache that stores a reference changes when the caller edits the input in place.
x = np.array([0.3, 0.2])
shared = {"x": x}            # no copy
x *= 10.0
print("cache without a copy now holds", shared["x"], "; with a copy it still holds", cache_new["x"])
```

<!-- out:NN12-16 -->
```text
branch = inf   1 + branch - branch = nan   finite: False
checked block -> FloatingPointError : residual block produced a non-finite value
matching cache: [ 1.023234 -4.424058]   finite differences: [ 1.023234 -4.424058]
stale cache   : [ 0.565318 -3.480673]   (no error is raised)
cache without a copy now holds [3. 2.] ; with a copy it still holds [0.3 0.2]
```

- `np.errstate(over="ignore", invalid="ignore")` silences NumPy's warnings for these two lines so the snippet's output is only what it prints. The values are still `inf` and `nan`.
- `checked_block` computes the block and then tests `np.all(np.isfinite(y))`. It raises `FloatingPointError` instead of returning a non-finite array.
- `forward` returns the output and a cache with copies (`x.copy()`, `out.copy()`). `backward` computes `g + Wᵀ(g ⊙ (1 − out²))` from a cache.
- With the matching cache the reverse result equals the finite differences: `1.023234, −4.424058`. With the cache of another input it prints `0.565318, −3.480673`, and no error is raised.
- The last lines show why the cache holds copies. `shared = {"x": x}` stores a reference; after `x *= 10.0` the cache "remembers" `3, 2`, values that were never used in a forward pass. The copied cache still holds `0.3, 0.2`.

**Common mistake.** Reporting "the gradient check passed" as evidence that a model design works. The check in this chapter's snippets shows that each reverse rule matches its forward function. It is silent about optimisation, about data and about generalisation.

**Why a researcher cares.** Framework bugs of this family are real and quiet: an in-place edit of a tensor that a reverse pass still needs, a dropout mask redrawn between forward and backward, a `nan` that appears only at one depth or one learning rate. Knowing that a residual block's reverse pass needs exactly the forward input, the branch's intermediates, the mask and the gain tells you what to inspect first.

## Translation practice

1. “Add an identity shortcut” → same input/output coordinates, fixed I, K=I+αJ; not a broadcast or a new trainable bank.
2. “Projection shortcut” → specify P or row S, widths and optional bias; not automatically an orthogonal projection.
3. “The direct derivative is one” → one path supplies I; add the branch before claiming a complete stretch or adjoint.
4. “More gradient paths” → sum ordered contributions; a greater path count does not rule out cancellation.
5. “All eigenvalues equal one” → inspect singular stretches before calling a nonnormal matrix well conditioned.
6. “Move normalization earlier” → change evaluation points, parameters' upstream adjoints and matrix order; not an algebraic simplification.
7. “Use dropout backward” → use the retained forward multiplier on the branch only, then add the direct route.
8. “A correct local gradient trains better” → requires an additional empirical question and controlled study; not a derivative theorem.

## Exercises

Attempt [all 24 transfers](residual_mechanisms/EXERCISES.md). They cover dimensions, every parameter/bias, path order, cancellation, singular values, normalization, fixed masks, ownership and evidence limits. The [12 complete hand examples](residual_mechanisms/HAND_EXAMPLES.md) provide reconstruction practice before those transfers.

## Worked solutions

[Full solutions](residual_mechanisms/SOLUTIONS.md) show intermediate quantities and explain each wrong-rule witness. The [original four specifications](residual_mechanisms/VISUALIZATION_SPECS.md) preserve the broader designed mathematical questions. The implemented controls select only their declared hand or saved records: 53 useful views within a 466-token route domain, with missing records refused rather than invented. Read [the actual API and code guide](residual_mechanisms/CODE_GUIDE.md) after completing the derivations. Current numerical, decoder and standalone functional evidence and the separate scoped three-capture readability acceptance are described in the [scope note](residual_mechanisms/SOURCE_AND_SCOPE.md).

## Checkpoint

From a new shape, state both routes and derive the complete input/parameter reverse without a second objective division. Expand a depth-two product in correct order, prove the local stretch bounds, and exhibit cancellation and eigenvalue-versus-singular-value counterexamples. Derive pre/post LN including gain/bias upstreams and locate the actual Transformer ordering. Explain fixed-mask custody and the separate future ownership, finite arithmetic, trainable integration and study gates. If you cannot state a theorem's hypotheses or distinguish a hand value from an observed execution, return to that section before implementation.

## Thinking like a researcher

### Questions to ask every time

Use this list whenever a diagram, a paper or a code base shows a skip connection.

1. **Shapes.** Do the shortcut and the branch have exactly equal shapes? If not, what maps one width to the other, and is it learned?
2. **Routes.** Which routes lead from this input to this output? Write the block as a sum and name each term.
3. **Derivative.** What is the block's Jacobian: `I + J_F`, or something times that? Is there a bare `I`?
4. **Order.** Where are the normaliser, the dropout and any activation relative to the addition? Does anything act on the main line?
5. **Size of the branch.** How large is `|α|‖J_F‖` at initialisation? Below 1 the lower bound of section 5 is positive; at or above 1 that lower bound is zero, but the upper bound still applies. For a normalized branch, measure the composite Jacobian.
6. **Depth.** How many blocks, hence how many paths? Which path lengths carry the gradient?
7. **Cancellation.** Could the branch oppose the shortcut? A present path is not a preserved gradient.
8. **Reverse.** Does the backward code add the upstream gradient to the branch's result? With the mask and the cache of the same forward pass?
9. **Evidence.** Is the claim a derivative identity, a numerical check at some points, or a training result? Which one is being offered for which?

### Where this lives in real systems

Every pointer below was opened and checked on 2026-12-08.

- `code/transformer.py`: line 142 (pre-norm) and line 143 (post-norm) are the residual blocks; line 37 holds the `pre_norm` switch; lines 158 and 159 apply two blocks per encoder layer and lines 185 to 187 create three per decoder layer; line 168 is the final normaliser of a pre-norm encoder. Explained in [The Transformer, line by line 4, sections 4.7 to 4.11 and 4.18](../../../tutorial/00_transformer_line_by_line_4_feed_forward_residual_norm_encoder.md).
- `code/09_transformer_numpy_backprop.py`, class `Block` (line 326): forward lines 337 and 338, reverse lines 342 and 344, each with its `x +` or `dy +`. Derived and measured in [line by line 9, sections 9.3 and 9.12](../../../tutorial/00_transformer_line_by_line_9_backward_pass_part_2.md); section 9.3 holds the depth table with and without the shortcut.
- The architecture view: [Chapter 7, sections 7.5, 7.6 and 7.12](../../../tutorial/07_transformer_architecture.md).
- Later models (pre-norm, one final normaliser): [Chapter 12, sections 12.3 and 12.4](../../../tutorial/12_after_the_paper.md).
- The companion educational Transformer that section 7 of this chapter reads: [`prereq/documents/03_transformer/model.py`](../../documents/03_transformer/model.py), post-norm, no dropout.

### A small investigation

Question: how does branch scale affect a distribution formed from the squared norms of gradient contributions grouped by path length?

Define `P_k` as the sum of all ordered path matrices of length k, `v_k = P_kᵀg`, and `S_k = ‖v_k‖²`. The reported share is `q_k = S_k/S`, where `S = Σ_j S_j`. These shares sum to one, but they are not additive shares of the total gradient's squared norm:

`‖Σ_k v_k‖² = S + 2Σ_{j<k} v_jᵀv_k`.

The last terms are **cross terms**: dot products between different length groups. For a scalar block with branch slope −1 and upstream gradient 1, the two vectors are 1 and −1. Both reported shares are `1/2`, yet the total gradient is zero. Read the statistic as "each length group's squared norm divided by the sum of those squared norms."

**By hand, every step.** Why expected squared contributions have a binomial form in this experiment:

1. Fix a nonzero g independently of the branch matrices. Each matrix has independent entries of mean zero and variance `ρ²/d`; different layers are independent too. Here E means expectation over the random matrices. For a fixed vector w, write coordinate j as `(Aᵀw)_j = Σ_i A_ij w_i`. Squaring a sum includes both squares and cross terms:

   `(Σ_i A_ij w_i)² = Σ_i A_ij² w_i² + 2Σ_{i<ℓ} A_ij A_ℓj w_i w_ℓ`.

   With two coordinates this is `(A_1j w₁ + A_2j w₂)² = A_1j² w₁² + 2A_1j A_2j w₁w₂ + A_2j² w₂²` (distributive law). Take expectations term by term. For `i ≠ ℓ`, independence gives `E[A_ij A_ℓj] = E[A_ij]E[A_ℓj] = 0·0 = 0`; this removes the cross terms. For the square terms, `E[A_ij²] = Var(A_ij) + E[A_ij]² = ρ²/d`. Thus `E[(Aᵀw)_j²] = (ρ²/d)Σ_i w_i² = (ρ²/d)‖w‖²`. Summing over all d output coordinates gives `E‖Aᵀw‖² = d(ρ²/d)‖w‖² = ρ²‖w‖²`. Say: "expand first; independent zero-mean entries cancel the cross terms in expectation, not in each draw."
2. Apply that identity successively along a path of length k. Each next matrix is independent of the vector it acts on. The expected squared norm is `ρ^(2k)‖g‖²`.
3. Distinct paths can share matrices, so we cannot assume their contributions are independent. But some layer occurs in one path and not the other. Hold all other matrices fixed. The dot product of their contributions is linear in the entries of that one matrix; its conditional expectation is zero because those entries have mean zero. Averaging the remaining matrices preserves zero. This proves zero expected cross terms; it does not claim every draw is orthogonal.
4. Expand `S_k` into individual path squared norms and their cross terms. There are `C(n,k)` diagonal terms; step 3 removes the cross terms in expectation. Thus `E[S_k] = C(n,k)ρ^(2k)‖g‖²`. The same conclusion holds after averaging an independent random g with finite second moment.
5. Sum over k: the binomial theorem gives `Σ_k E[S_k] = (1+ρ²)^n‖g‖²` for fixed g. Divide by this total to obtain `C(n,k)ρ^(2k)/(1+ρ²)^n = C(n,k)p^k(1−p)^(n−k)`, with `p = ρ²/(1+ρ²)`. These normalized expected weights form a binomial distribution.
6. The finite-polynomial derivation in section 4, with `a = ρ²`, gives its mean `nρ²/(1+ρ²)`. This is a ratio of expectations. The code instead normalizes each draw first, then averages `Σ_k kS_k/Σ_k S_k`. An expectation of a ratio need not equal a ratio of expectations. For example, if T is equally likely to be 0 or 2, `E[T/(1+T)] = (0+2/3)/2 = 1/3`, while `E[T]/(1+E[T]) = 1/2`.

- **Prediction to test.** Use the expected-weight formula as an approximation to the average of separately normalized draws. At depth 50 it predicts mean lengths approximately `0.495`, `1.923`, `6.897`, `19.512` for `ρ = 0.1, 0.2, 0.4, 0.8` (three decimal places). The unweighted path-count mean is 25. Write your prediction before running.
- **Method.** For each ρ and each of 10 seeds, draw the 50 matrices of width 16, construct each `P_k`, draw an independent g, compute `q_k`, and record `Σ_k kq_k`.
- **Criterion, decided before running.** The approximation passes this check if the mean over the 10 seeds is within 15% of the expected-weight formula for every ρ (ratio between 0.85 and 1.15).

<!-- run:NN12-17 -->
```python
import numpy as np

d, n = 16, 50


def shares_by_length(rho, seed):
    """Normalize length-group squared norms by their sum, not by the total gradient norm."""
    rng = np.random.default_rng(seed)
    coeffs = [np.eye(d)] + [np.zeros((d, d)) for _ in range(n)]
    for _ in range(n):
        A = rho * rng.standard_normal((d, d)) / np.sqrt(d)
        for k in range(n, 0, -1):
            coeffs[k] = coeffs[k] + A @ coeffs[k - 1]
    g = rng.standard_normal(d)
    squared = np.array([np.sum((P.T @ g) ** 2) for P in coeffs])
    return squared / squared.sum()


lengths = np.arange(n + 1)
print(" rho   predicted mean length   measured (10 seeds: mean, min, max)   ratio   group-norm share of length <= 5")
for rho in (0.1, 0.2, 0.4, 0.8):
    predicted = n * rho ** 2 / (1 + rho ** 2)
    runs = np.array([shares_by_length(rho, seed) for seed in range(10)])
    means = runs @ lengths
    print(f"{rho:4.1f}   {predicted:21.3f}   {means.mean():8.3f} {means.min():8.3f} {means.max():8.3f}"
          f"   {means.mean() / predicted:16.3f}   {runs[:, :6].sum(axis=1).mean():20.8f}")
print("mean length when every path counts once:", n / 2)
```

<!-- out:NN12-17 -->
```text
 rho   predicted mean length   measured (10 seeds: mean, min, max)   ratio   group-norm share of length <= 5
 0.1                   0.495      0.488    0.310    0.622              0.986             0.99998709
 0.2                   1.923      1.964    1.674    2.299              1.021             0.98528945
 0.4                   6.897      6.696    5.349    7.290              0.971             0.33101852
 0.8                  19.512     19.480   18.122   20.925              0.998             0.00001633
mean length when every path counts once: 25.0
```

- **Result.** The ratios of measured to predicted are `0.986, 1.021, 0.971, 0.998`. All four are inside the range. The approximation passes this finite check.
- **What the numbers mean.** For `ρ = 0.1`, this statistic has mean length about `0.488`; its mean share at lengths at most five is about `99.998709%`. For `ρ = 0.8`, the corresponding mean length is about `19.480`, and the short-length share is about `0.00163342%`. Neither endpoint is exactly zero or one. These are shares of summed group squared norms, not of the total gradient's squared norm.
- **Spread.** For `ρ = 0.1`, the observed mean lengths range from `0.310` to `0.622`. The formula describes normalized expected weights; it is tested here as an approximation to the average of normalized draws.
- **What would have changed my mind.** A mean near 25 for small ρ, or ratios outside the stated range, would reject this approximation on these seeds. Zero expected cross terms are proved above; a disagreement would not refute that identity. Normalizing before averaging and finite sampling can both affect the comparison.
- **What it does not show.** These matrices are independently drawn linear branches. The calculation gives no training guarantee and no universal short-path claim for trained Jacobians. The source's path-length measurements concern its trained image model, not this statistic on random matrices.

### Say it in one minute

"A residual block computes its input plus a correction: y equals x plus F of x. Because the output is a sum of two routes, its derivative is a sum too: the identity plus the branch Jacobian. A plain layer with a weak Jacobian multiplies the gradient by something near zero; a residual block with a weak branch multiplies it by something near the identity. Over many layers the accumulated change still depends on depth; even weak branches can produce growth or decay. Multiply the product out and you get two to the n paths, one for each choice of shortcut or branch per block; the count of paths peaks at half the depth, while our weak random branches put most of the summed group squared norms at short lengths. Those shares omit cross terms between length groups. None of this is a guarantee: branches can cancel the shortcut, and strong branches can still explode. The bound sigma min of K at least one minus r guarantees positive minimum stretch when r is below one. That condition is sufficient, not necessary, as Problem 7 shows. In a Transformer every sub-layer is such a block. The original puts the normaliser after the addition, on the main line, so there is no bare identity; pre-norm puts it inside the branch, so the input reaches the output as a plain copy, and the cited architecture adds a final normaliser before prediction."

## More practice, fully worked

**Problem 1 (by hand, routine).** A block computes `y = x + x³/4`. At `x = 2`: compute y, the slope `dy/dx`, and `dx` for an upstream gradient `dy = 5`. Compare with the plain layer `y = x³/4`.

Solution.

1. Branch: `2³/4 = 8/4 = 2`. Output: `y = 2 + 2 = 4`.
2. Branch slope: `3x²/4 = 3·4/4 = 3`.
3. Block slope: `1 + 3 = 4`.
4. Reverse: copy route `5·1 = 5`; branch route `5·3 = 15`; `dx = 20`.
5. Plain layer: output 2, slope 3, `dx = 15`. The difference is the copy route's 5.

**Problem 2 (by hand, paths).** Three blocks have branch slopes `a₁ = 1/2`, `a₂ = −1/3`, `a₃ = 1/4` (single numbers). List all eight paths with their contributions, group them by length, and check the sum against the product.

Solution.

1. Length 0: `1`.
2. Length 1: `a₁ = 1/2`, `a₂ = −1/3`, `a₃ = 1/4`. Subtotal `6/12 − 4/12 + 3/12 = 5/12`.
3. Length 2: `a₂a₁ = −1/6`, `a₃a₁ = 1/8`, `a₃a₂ = −1/12`. Subtotal `−4/24 + 3/24 − 2/24 = −1/8`.
4. Length 3: `a₃a₂a₁ = −1/24`.
5. Sum: `24/24 + 10/24 − 3/24 − 1/24 = 30/24 = 5/4`.
6. Product: `(1 + 1/2)(1 − 1/3)(1 + 1/4) = (3/2)(2/3)(5/4) = 5/4`. Equal.
7. Counts by length: `1, 3, 3, 1`, the binomial coefficients `C(3, k)`.

**Problem 3 (find and repair the error).** The backward pass below is for three blocks `x → x + tanh(w·x)`. Find two numerical errors and change the loop to the usual reverse traversal. Explain why traversal order alone does not change this scalar product once each slope is paired with its correct input.

<!-- run:NN12-18 -->
```python
import math

weights = [0.5, -0.8, 0.3]            # three residual blocks: x -> x + tanh(w x)


def forward(x):
    xs = [x]
    for w in weights:
        xs.append(xs[-1] + math.tanh(w * xs[-1]))
    return xs                          # xs[0] is the input, xs[3] the output


def backward_buggy(xs, dy):
    g = dy
    for w in weights:                                          # forward order; scalars commute, but reverse traversal is the general rule
        slope = w * (1 - math.tanh(w * xs[-1]) ** 2)           # bug 2: evaluated at the final output
        g = g * slope                                          # bug 3: the copy path is missing
    return g


def backward_fixed(xs, dy):
    g = dy
    for k in reversed(range(len(weights))):                    # last block first
        w = weights[k]
        slope = w * (1 - math.tanh(w * xs[k]) ** 2)            # at the input of block k, the value it saw
        g = g + g * slope                                      # copy path plus branch path
    return g


x0 = 0.7
xs = forward(x0)
h = 1e-6
numeric = (forward(x0 + h)[-1] - forward(x0 - h)[-1]) / (2 * h)
print("states:", [round(v, 6) for v in xs])
print("buggy :", round(backward_buggy(xs, 1.0), 6))
print("fixed :", round(backward_fixed(xs, 1.0), 6))
print("central difference:", round(numeric, 6))
slopes = [w * (1 - math.tanh(w * xs[k]) ** 2) for k, w in enumerate(weights)]
print("branch slopes a1, a2, a3:", [round(a, 6) for a in slopes])
print("product of (1 + a):", round(math.prod(1 + a for a in slopes), 6))
```

<!-- out:NN12-18 -->
```text
states: [0.7, 1.036376, 0.356383, 0.462892]
buggy : -0.097618
fixed : 1.066614
central difference: 1.066614
branch slopes a1, a2, a3: [0.443426, -0.430088, 0.296597]
product of (1 + a): 1.066614
```

Solution. Traversal convention: visit the last block first to match reverse mode. Here correctly evaluated scalar factors commute, so reversing their order alone is not a numerical repair. Bug 2: every slope is evaluated at the final output `xs[-1]`; block k's slope must be evaluated at `xs[k]`, the input that block received. Bug 3: `g = g * slope` multiplies by the branch slope only; the block's slope is `1 + slope`, so the update is `g = g + g * slope`. The repaired function, the central difference, and the product of the three `(1 + a)` factors all round to `1.066614`. The buggy one rounds to `−0.097618`: wrong sign and much smaller magnitude. Matrix factors generally do not commute, so reverse traversal matters for the vector version.

**Problem 4 (explain aloud).** A colleague says: "Residual connections solve the vanishing gradient problem because the gradient always has a path with derivative one." In under a minute, say what is right in this sentence and what needs correcting.

Model answer. "What is right: the block's derivative is the identity plus the branch Jacobian, so when you multiply out the product over all blocks, one of the terms is the identity itself, and its size does not depend on depth. A plain stack has no such term; its only term is the product of all the layer Jacobians, which shrinks fast when each is weak. What needs correcting: the gradient is the sum of all two-to-the-n terms, not that one term. The others can add to it, which is how residual stacks explode when branches are strong, or cancel it: with a branch derivative of minus one the block's total derivative is zero although the identity path is there. With a common branch-stretch bound r below one, a unit upstream gradient has length between one minus r to the L and one plus r to the L. These bounds still depend on depth; the lower one can be tiny. Also, the paper that introduced the block did not attribute its result to vanishing gradients; its plain baselines used batch normalisation and had healthy gradient norms. And the position of the normaliser matters: in the post-norm Transformer the identity is multiplied by the normaliser's Jacobian in every layer."

**Problem 5 (coding).** Write a residual stack of L blocks `X → X + α·tanh(XW_l)` for rows of shape `(B, d)`, with a reverse pass that returns the input gradient and every weight gradient, and check it against central differences.

<!-- run:NN12-19 -->
```python
import numpy as np


class ResidualStack:
    """L blocks x -> x + alpha * tanh(x @ W_l) on rows of shape (B, d), with a hand-written reverse pass."""

    def __init__(self, d, L, alpha, seed):
        rng = np.random.default_rng(seed)
        self.Ws = [rng.standard_normal((d, d)) / np.sqrt(d) for _ in range(L)]
        self.alpha = alpha

    def forward(self, X):
        self.cache = []
        for W in self.Ws:
            out = np.tanh(X @ W)
            self.cache.append((X.copy(), out))          # owned copies: later edits of X cannot change them
            X = X + self.alpha * out
        return X

    def backward(self, G):
        """Return dL/dX0, the list of dL/dW_l, and the gradient length entering each block."""
        dWs, lengths = [None] * len(self.Ws), [float(np.linalg.norm(G))]
        for l in reversed(range(len(self.Ws))):
            X, out = self.cache[l]
            E = self.alpha * G * (1.0 - out ** 2)        # adjoint at the branch pre-activation
            dWs[l] = X.T @ E
            G = G + E @ self.Ws[l].T                     # shortcut copy + branch
            lengths.append(float(np.linalg.norm(G)))
        return G, dWs, lengths


stack = ResidualStack(d=6, L=20, alpha=0.3, seed=0)
rng = np.random.default_rng(1)
X = rng.standard_normal((3, 6))
G = rng.standard_normal((3, 6))
stack.forward(X)
dX, dWs, lengths = stack.backward(G)


def loss(X):
    return float((G * stack.forward(X)).sum())


h = 1e-6
worst = 0.0
for idx in np.ndindex(X.shape):
    up, down = X.copy(), X.copy()
    up[idx] += h
    down[idx] -= h
    worst = max(worst, abs((loss(up) - loss(down)) / (2 * h) - dX[idx]))
print("input gradient, 18 entries: largest difference from central differences:", f"{worst:.1e}")

W = stack.Ws[4]
worst = 0.0
for idx in ((0, 0), (2, 5), (5, 1)):
    old = W[idx]
    W[idx] = old + h
    up = loss(X)
    W[idx] = old - h
    down = loss(X)
    W[idx] = old
    worst = max(worst, abs((up - down) / (2 * h) - dWs[4][idx]))
print("three entries of dW for block 5: largest difference:", f"{worst:.1e}")
print("gradient length entering blocks 20, 15, 10, 5, 1 and at the input:",
      [round(lengths[k], 3) for k in (0, 5, 10, 15, 19, 20)])
print("shapes:", dX.shape, dWs[0].shape)
```

<!-- out:NN12-19 -->
```text
input gradient, 18 entries: largest difference from central differences: 9.9e-10
three entries of dW for block 5: largest difference: 1.3e-09
gradient length entering blocks 20, 15, 10, 5, 1 and at the input: [5.055, 5.24, 5.38, 6.657, 7.552, 7.622]
shapes: (3, 6) (6, 6)
```

Solution notes. `forward` stores, for each block, a copy of the input it received and the branch output. `backward` walks the blocks last to first. For each one, `E = alpha * G * (1 − out²)` is the adjoint at the branch's pre-activation (the gain enters here, once); `dWs[l] = X.T @ E` has the shape of `W_l`; `G = G + E @ W_l.T` adds the shortcut's copy to the branch's result. The input gradient agrees with central differences on all 18 entries (`9.9·10⁻¹⁰`), and three entries of one weight gradient agree to `1.3·10⁻⁹`. The gradient's length changes slowly across the 20 blocks, from `5.055` at the top to `7.622` at the input.

**Problem 6 (machine learning connection).** The base Transformer has 6 encoder layers and 6 decoder layers. Count the residual blocks in each stack and the paths through each. What fraction of the encoder's paths have length 2 or less? If every branch had slope `a`, what share of the derivative would those paths carry for `a = 0.05`, `0.2` and `1`?

Solution.

1. An encoder layer has two sub-layers, each wrapped in a residual connection (source 3, section 3.1): `6·2 = 12` blocks. A decoder layer has three: `6·3 = 18` blocks.
2. Paths: `2¹² = 4096` and `2¹⁸ = 262144`.
3. A length-two path chooses two different blocks. Choose a first block in 12 ways and a second in 11 ways: `12·11 = 132` ordered choices. Each pair was counted twice, once in each selection order. Divide by two: `C(12, 2) = 132/2 = 66`. The path itself still traverses the chosen blocks in network order. Length zero has one choice (skip every block), and length one has 12 choices. So `C(12, 0) + C(12, 1) + C(12, 2) = 1 + 12 + 66 = 79`. Fraction: `79/4096 ≈ 1.93%`.

<!-- run:NN12-20 -->
```python
import math

# Residual blocks in the original Transformer (base model: 6 encoder layers, 6 decoder layers).
encoder_blocks = 6 * 2          # self-attention + feed-forward in each encoder layer
decoder_blocks = 6 * 3          # self-attention + cross-attention + feed-forward in each decoder layer
for name, n in (("encoder", encoder_blocks), ("decoder", decoder_blocks)):
    counts = [math.comb(n, k) for k in range(n + 1)]
    print(f"{name}: {n} residual blocks, {2 ** n} paths, by length 0..{n}:")
    print("  ", counts)
    print("   paths of length 2 or less:", sum(counts[:3]), f"= {sum(counts[:3]) / 2 ** n:.4%} of all paths")

# If every branch had slope a, the share of the derivative carried by paths of length <= 2:
n = encoder_blocks
for a in (0.05, 0.2, 1.0):
    weights = [math.comb(n, k) * a ** k for k in range(n + 1)]
    mean_length = sum(k * w for k, w in enumerate(weights)) / sum(weights)
    print(f"a = {a}: share of length <= 2 = {sum(weights[:3]) / sum(weights):.4f},"
          f" weighted mean length = {mean_length:.3f} (formula {n * a / (1 + a):.3f})")
```

<!-- out:NN12-20 -->
```text
encoder: 12 residual blocks, 4096 paths, by length 0..12:
   [1, 12, 66, 220, 495, 792, 924, 792, 495, 220, 66, 12, 1]
   paths of length 2 or less: 79 = 1.9287% of all paths
decoder: 18 residual blocks, 262144 paths, by length 0..18:
   [1, 18, 153, 816, 3060, 8568, 18564, 31824, 43758, 48620, 43758, 31824, 18564, 8568, 3060, 816, 153, 18, 1]
   paths of length 2 or less: 172 = 0.0656% of all paths
a = 0.05: share of length <= 2 = 0.9828, weighted mean length = 0.571 (formula 0.571)
a = 0.2: share of length <= 2 = 0.6774, weighted mean length = 2.000 (formula 2.000)
a = 1.0: share of length <= 2 = 0.0193, weighted mean length = 6.000 (formula 6.000)
```

4. With slope `a`, length k carries `C(12, k)·a^k` of a total `(1 + a)¹²`. For `a = 0.05` the 79 short paths carry `98.28%`; for `a = 0.2`, `67.74%`; for `a = 1`, `1.93%`, the same as their share of the count.
5. Two cautions. The count of paths is a fact about the graph. The shares are for a made-up stack of equal single-number slopes. And in the post-norm model each path also passes through one normaliser per block (section 6), so its "shortcut" segments are not bare identities; the count applies as it stands to the pre-norm arrangement.

**Problem 7 (hard, proof).** Prove that if `r = |α|‖J‖₂ < 1` then `K = I + αJ` is invertible, and give a 1-by-1 example with `r = 1` where `K` is singular and another with `r = 1` where it is not.

Solution.

1. To show: `Kv = 0` only for `v = 0`. (A square matrix with that property is invertible, lesson 025.)
2. Let `v` be any vector. `Kv = v + αJv`.
3. By the reverse triangle inequality, `‖v + αJv‖ ≥ ‖v‖ − ‖αJv‖`.
4. By the definition of the norm, `‖αJv‖ = |α|‖Jv‖ ≤ |α|‖J‖₂‖v‖ = r‖v‖`.
5. So `‖Kv‖ ≥ (1 − r)‖v‖`. This is where the hypothesis `r < 1` is used: `1 − r > 0`.
6. If `Kv = 0` then `0 ≥ (1 − r)‖v‖`, and since `1 − r > 0` this forces `‖v‖ = 0`, that is `v = 0`. So `K` is invertible, and `σ_min(K) ≥ 1 − r`.
7. Example with `r = 1`, singular: `J = −1`, `α = 1`. `K = 1 − 1 = 0`. This is the cancellation of section 2.
8. Example with `r = 1`, invertible: `J = 1`, `α = 1`. `K = 2`.
9. So at `r = 1` the bound `σ_min ≥ 0` cannot be improved in general, and it also does not prove singularity.

## Notebook

The companion notebook is [pqNN12_residual_connections_and_path_sums.ipynb](../../../notebooks/prereq_steps/pqNN12_residual_connections_and_path_sums.ipynb) (source of truth: `pqNN12_residual_connections_and_path_sums.py` in the same folder, in Jupytext percent format). It follows this chapter's order with NumPy only: one block by hand, the two-route derivative with a finite-difference check, the vector block with its dot test, a stack as a product of single numbers, 50 layers of matrices on a logarithmic plot you can change, the expansion into paths for 2 and 3 blocks, path lengths against gradient share, singular-value bounds, post-norm against pre-norm, and a pre-norm block with its `dy +`. Each code cell is preceded by what it does, a "Say it aloud" line and a "Predict first" prompt, and is followed by "What to notice". Values you can change are marked `# <- edit me`: the branch slope, the depth, the branch scale, the matrices of the path expansion. It redraws this chapter's figures from the figure script. It ends with five "Try it" exercises, each with a worked answer cell that runs.

## Sources

Every URL below was opened on 2026-12-08 and the cited statement was found in the text.

**Primary sources**

1. K. He, X. Zhang, S. Ren and J. Sun, "Deep Residual Learning for Image Recognition", arXiv:1512.03385 (10 December 2015; CVPR 2016). <https://arxiv.org/abs/1512.03385>. Accessed 2026-12-08. Abstract ("We explicitly reformulate the layers as learning residual functions with reference to the layer inputs"); section 1 (the degradation problem: "adding more layers to a suitably deep model leads to higher training error"; "if an identity mapping were optimal, it would be easier to push the residual to zero than to fit an identity mapping by a stack of nonlinear layers"; "Identity shortcut connections add neither extra parameter nor computational complexity"); section 3.2 (equation 1, `y = F(x, {W_i}) + x`; equation 2 with the projection `W_s`; "The dimensions of x and F must be equal in Eqn.(1)"); section 4.1 ("this optimization difficulty is unlikely to be caused by vanishing gradients"). Used in: sections 1 and 4, Problem 4. [Full text](https://arxiv.org/html/1512.03385#S3.SS3) opened 2026-12-08. Section 3.3 option A says "with extra zero entries padded"; option B learns a projection.
2. A. Veit, M. Wilber and S. Belongie, "Residual Networks Behave Like Ensembles of Relatively Shallow Networks", arXiv:1605.06431 (version 2, 27 October 2016; NIPS 2016). <https://arxiv.org/abs/1605.06431>. Accessed 2026-12-08. Abstract ("a collection of many paths of differing length"; "most of the gradient in a residual network with 110 layers comes from paths that are only 10-34 layers deep"); section 3 (the unraveled view, equations 4 to 6; "residual networks have 2^n paths connecting input to output layers"); section 5 ("the distribution of all possible path lengths through a residual network follows a Binomial distribution"; for 54 modules "almost all of the gradient updates during training come from paths between 5 and 17 modules long", which "constitute only 0.45% of all paths"; Figure 6). Used in: section 4 and the investigation. [Full text](https://arxiv.org/html/1605.06431v2#S3) opened 2026-12-08. Section 3 says "unrolling the recursion into an exponential number of nested terms"; equations 4–6 keep nonlinear calls nested.
3. A. Vaswani, N. Shazeer, N. Parmar, J. Uszkoreit, L. Jones, A. N. Gomez, Ł. Kaiser and I. Polosukhin, "Attention Is All You Need", arXiv:1706.03762 (version 7, 2 August 2023). <https://arxiv.org/abs/1706.03762v7>, text read at <https://arxiv.org/html/1706.03762v7>. Accessed 2026-12-08. Section 3.1: "We employ a residual connection around each of the two sub-layers, followed by layer normalization"; "the output of each sub-layer is LayerNorm(x + Sublayer(x))"; all sub-layers produce outputs of dimension `d_model`. Used in: sections 1, 3, 6, 7 and Problem 6.
4. R. Xiong, Y. Yang, D. He, K. Zheng, S. Zheng, C. Xing, H. Zhang, Y. Lan, L. Wang and T.-Y. Liu, "On Layer Normalization in the Transformer Architecture", arXiv:2002.04745 (version 2, 29 June 2020; ICML 2020). <https://arxiv.org/abs/2002.04745>. Accessed 2026-12-08. Abstract (post-norm: "the expected gradients of the parameters near the output layer are large"; pre-norm: "the gradients are well-behaved at initialization"); section 3 (the two arrangements side by side; pre-norm "puts the layer normalization inside the residual connection" and uses a final layer normalization before the prediction). Used in: section 6. [Full text](https://arxiv.org/html/2002.04745v2#S3) opened 2026-12-08. The model "equips with an additional final-layer normalization before prediction"; this describes the architecture studied.
5. K. He, X. Zhang, S. Ren and J. Sun, "Identity Mappings in Deep Residual Networks", arXiv:1603.05027 (version 3, 25 July 2016). <https://arxiv.org/abs/1603.05027>. Accessed 2026-12-08. Abstract only: "the forward and backward signals can be directly propagated from one block to any other block" when identity mappings are used as the skip connections and after-addition activation. Used in: section 6.
6. NumPy Developers, [numpy.outer — NumPy 2.5 manual](https://numpy.org/doc/2.5/reference/generated/numpy.outer.html). Checked for the second review dated 2026-12-08. Returns: `out[i, j] = a[i] * b[j]`. Used in: section 2, the shortcut-weight gradient check in NN12-04.

**Secondary sources to expand with**

- Eric W. Weisstein, [Projection Matrix — Wolfram MathWorld](https://mathworld.wolfram.com/ProjectionMatrix.html). Checked for the second review dated 2026-12-08. Distinguishes idempotent projection matrices from orthogonal projections, which additionally require symmetry over the reals; expands the terminology in section 1.
- A. Zhang, Z. C. Lipton, M. Li and A. J. Smola, *Dive into Deep Learning*, the section on residual networks. <https://d2l.ai/chapter_convolutional-modern/resnet.html>. Accessed 2026-12-08. It explains that "a residual block learns the residual" `g(x) = f(x) − x` "and adds the input back", gives code for a residual block and builds ResNet-18. Read it for the image-model setting this chapter leaves out.
- The main tutorial's own treatments listed under "Where this lives in real systems", which give the same mathematics on the repository's Transformer with measurements: line by line 4 (sections 4.7 to 4.12), line by line 9 (sections 9.3 and 9.12), Chapter 7 (section 7.12) and Chapter 12 (section 12.4).
- [NN11](11_normalization_and_state.md), sections 3, 5 and 10, for the normaliser's Jacobian used in section 6 here.

**Unverified**

- The body of source 5 beyond its abstract was not read; only the abstract's statement is used.
- The statement in section 8 about typical framework bugs (in-place edits, redrawn masks) is from general experience, not from a cited source.
- Source 1's venue (CVPR 2016) is from memory; the arXiv page opened shows the submission date.
