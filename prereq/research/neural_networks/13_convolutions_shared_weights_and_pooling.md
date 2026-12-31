# Convolution: local indexing, shared parameters and reverse accumulation

<!-- steps-layer: 2026-12-08 -->

This chapter has a step-by-step layer added on 2026-12-08. The original text is unchanged. After each numbered section there is a "Step by step" part that slows the section down: how to say each formula aloud, which questions to ask about it, the arithmetic by hand with one operation per step, the same calculation in Python explained line by line (plain loops first, then NumPy, then PyTorch), and a picture. Run every snippet yourself and write down your prediction before you run it. Two small examples are used again and again so that you can watch one set of numbers go through every idea: in one dimension the input `x = (1, 2, 0, −1, 3, 1, 2)` with the kernel `k = (2, −1, 1)`, and in two dimensions a 5×5 image with a 3×3 kernel. The snippets re-type the small pieces they need. They follow the chapter's equations and the hand calculations in [HAND_EXAMPLES.md](convolution_mechanisms/HAND_EXAMPLES.md); the chapter's own companion source files are not part of this checkout, so no snippet imports them.

An image is a table of numbers with declared spatial and channel coordinates. A convolutional layer reuses a small parameter table at many locations. Understanding its implementation means understanding which coordinates each output reads, which parameter identities those uses share, and where their derivatives return. This chapter develops those three questions before discussing a vision network.

## Prerequisites

Use [vectors and shapes](../../lessons/03_linear_algebra/021_vectors_and_shapes.md), [linear maps](../../lessons/03_linear_algebra/023_matrices_and_linear_maps.md), [rank and nullspaces](../../lessons/03_linear_algebra/025_spaces_bases_rank_and_nullspace.md), [tensors and contractions](../../lessons/03_linear_algebra/030_tensors_shapes_and_contractions.md), [Jacobians](../../lessons/05_calculus/045_multivariable_derivatives_and_jacobians.md), [reverse mode](../../lessons/05_calculus/046_multivariable_chain_rule_and_reverse_mode.md), [array coordinates](../../lessons/07_scientific_python/061_array_storage_shapes_strides_and_indexing.md) and [array derivatives](../../lessons/07_scientific_python/062_broadcasting_reductions_and_matrix_derivatives.md). The [array reverse chapter](06_array_reverse_mode.md) supplies seeds, inner products and accumulation. The [dense chapter](09_trainable_deep_dense_networks.md) supplies parameters, caches and a scalar objective.

For the later composition discussion, use [normalization](11_normalization_and_state.md). The residual teaching packet (not included in public edition) is independently reviewed staged teaching, not a published NN12 chapter. Its equations can be read now; its publication status must not be confused with the existing NN11 route. No probability prerequisite is needed for a fixed array or its derivative. Evaluating a trained image classifier would additionally require [NN07's evaluation boundaries](07_minibatches_and_held_out_evaluation.md).

## Learning goals

Read every coordinate in a local spatial operation. Derive output lengths from legal window starts. Distinguish correlation from kernel reversal, stride from dilation, spatial reuse from channel mixing, and groups from batches. Derive input, kernel and bias adjoints by collecting coefficients, including overlapping windows and every shared use. Demonstrate why a transpose is an adjoint rather than an inverse. Compute nominal receptive-field spans and explain their limits. Derive average-pool reverse and a declared max-pool branch rule. Assemble a shape-compatible residual vision block without promising useful learning or blanket invariance.

## Mental model

Each output chooses a window, multiplies its entries by shared kernel entries, adds across channels and offsets, then adds one channel bias. The window moves; the kernel's parameter identity stays. In reverse, every use sends a contribution back to the input coordinate and kernel coordinate that produced it. Contributions landing on the same coordinate add. The movement rule and the reuse rule together explain the forward and backward passes.

## Speaking the language

A **sample** is one array in a batch. A **channel** is one feature plane; RGB channels are one possible input, while later channels are learned features rather than literal colors. A **spatial coordinate** locates an entry within a plane. A **kernel** is the small parameter array used in each window. A **feature map** is a channel's spatial output table. **Weight sharing** means the same kernel parameter is used at multiple locations; equal-valued independent parameters are not shared identities.

**Padding** specifies values beyond the stored spatial boundary. **Stride** is the spacing between neighboring window origins. **Dilation** is the spacing between neighboring kernel taps inside a window. **Groups** restrict which input channels connect to which output channels. **Pooling** reduces a spatial window without a trainable kernel in this chapter. A **receptive field** names input locations with computational paths to an output; a rectangular span can overestimate the actual nonzero support. **Equivariance** means transforming the input transforms the output in a specified corresponding way. **Invariance** means the output stays unchanged. These are different equations.

Before reading the shapes: `Kh` and `Kw` are the positive integer kernel height and width. `Ho` and `Wo` are the output height and width; the layer requires both to be positive integers. Say "kernel rows, kernel columns" and "output rows, output columns".

| Symbol | Meaning and shape |
| --- | --- |
| B, C, O, H, W | Batch count, input channels, output channels, height, width; positive integers |
| X | Input of shape (B,C,H,W), called NCHW layout with N=B |
| K | Kernel of shape (O,C/G,Kh,Kw) |
| b | Channel bias of shape (O,) |
| G | Positive group count dividing C and O |
| sh, sw; dh, dw | Positive integer spatial strides; kernel dilations |
| pt,pb,pl,pr | Nonnegative integer top, bottom, left and right zero padding |
| Y | Output (B,O,Ho,Wo) |
| n,o,u,v | Sample, output channel, output row and output column indices |
| c,a,t | Local input-channel index, kernel row and kernel column indices |
| Delta=dY | Output-shaped adjoint of a specified scalar objective Psi |
| dX,dK,db | Entrywise partial derivatives of Psi, with their original shapes |
| delta X | A forward perturbation; a different object from reverse dX |
| A_K; A_K* | Fixed-kernel linear map; its Euclidean/Frobenius adjoint |

Indices are zero-based. Read `dK[o,c,a,t]` as “the scalar-objective derivative with respect to output-channel o's kernel entry at local input channel c, row a, column t.” Summation over output locations does not create an additional kernel axis. Spatial stride here is a window displacement; an ndarray memory stride in lesson 061 is a storage displacement. They need not be numerically related.

## 1. Start with one dimension and make reversal visible

For x of length L, k of length M and no padding, unit stride or dilation, define the valid cross-correlation

```text
y[u] = b + sum_{a=0}^{M-1} k[a] x[u+a],
u=0,...,L-M.
```

“Valid” means every selected coordinate lies inside x. The output has L-M+1 entries when L>=M. This is an affine function of x for fixed k,b and of k for fixed x,b. Jointly it is bilinear in x,k plus the bias: linearity in one argument does not make the joint map linear.

In a discrete convolution on the integer line, a customary formula is `(k*x)[u]=sum_a k[a] x[u-a]`. To compare valid windows at the same left origin in our finite convention, reverse k: `sum_a k[M-1-a] x[u+a]`. This corresponds to evaluating that full convolution at index u+M-1. Kernel reversal and the origin alignment are both named; an unexplained “flip” can hide an off-by-one shift.

The official [Conv2d definition](https://docs.pytorch.org/docs/2.14/generated/torch.nn.Conv2d.html) calls its spatial operation cross-correlation. This chapter uses that unflipped orientation. “Convolutional layer” remains a common layer name, but it does not license silently reversing the parameter table.

**Example 1:** x=(1,2,3,4), k=(2,-1), b=1 gives y=(1,2,3). **Example 2:** with b=0, the unflipped result is (0,1,2), whereas the reversed-kernel result is (3,4,5). [The worked set](convolution_mechanisms/HAND_EXAMPLES.md) expands every product.

### Step by step: one dimension, every window, and what "reversal" means

This part slows down three things from the section above: the formula `y[u] = b + Σ k[a] x[u+a]` computed for every window of a seven-number input; the difference between this operation (cross-correlation) and the convolution of mathematics (the kernel is reversed); and which of the two a deep-learning library computes.

Two words first. A **kernel** is a short list of numbers that is laid on top of part of the input. A **window** is the part of the input that the kernel currently covers. The kernel entries are called **taps** in the chapter: tap `a` is the kernel entry at position `a`.

**Say it aloud.** Read `y[u] = b + Σ_{a=0}^{M−1} k[a] x[u+a]` in two ways.

- Symbol by symbol: "y at u equals b plus the sum, for a from zero to M minus one, of k at a times x at u plus a."
- By meaning: "to get output number u, lay the kernel on the input with its left end at position u, multiply each kernel entry by the input entry under it, add the products, then add the bias."
- Read `u = 0, ..., L−M` as "u runs from zero to L minus M": these are the left ends at which the whole kernel still lies inside the input.
- The index `u+a` is one index, "u plus a". It is the input position under tap a when the window starts at u. Do not read `x[u+a]` as "x at u, plus a": nothing is added to a value of x.
- Say "the cross-correlation of x with k" for this operation. Say "the convolution of x with k" only for the version with the reversed kernel (below), or when you name a library layer ("a conv layer") and have checked what the library computes.

**How to think about it.**

1. What kind of object is each thing? `x` is a list of L numbers. `k` is a list of M numbers. `b` is one number. `y` is a list of `L−M+1` numbers. `u` and `a` are whole-number positions, counted from zero.
2. What is fixed and what varies? While one output `y[u]` is computed, `u` is fixed and `a` runs over the kernel. From one output to the next, `u` grows by one and the **same** kernel is used again. That reuse is the subject of this chapter.
3. What does one output measure? It is the dot product (lesson 022) of the kernel with one window, plus the bias. The dot-product part is large and positive when the window has large entries where the kernel has large entries of the same sign. The bias shifts that score: in Example 1 the first dot product is `2·1 + (−1)·2 = 0`, then the bias gives `0 + 1 = 1`. So a kernel is a small pattern, and `y[u]` scores how well the input near position u matches it.
4. What is the smallest example? `M = 1`: the kernel is one number, each window is one input entry, and `y[u] = k[0]·x[u] + b`. The output is the input scaled and moved.
5. What would break it? `M > L`: the kernel is longer than the input and no window fits. The formula `L−M+1` then gives zero or a negative count, and the chapter refuses that case.
6. Which statements about linearity are true? With `k` and `b` fixed, each `y[u]` is a sum of constants times inputs, plus a constant: the chapter calls this **affine** in x (linear plus a fixed shift). With x and b fixed it is affine in k in the same way. In both together it is not linear: with `b = 0`, doubling x doubles y, doubling k doubles y, and doubling both multiplies y by four. A map that is linear in each argument separately is called **bilinear**.
7. What is it not saying? It does not say that the output has the same length as the input (it is shorter by `M−1`). It does not reverse the kernel.

**By hand, every step.** Use `x = (1, 2, 0, −1, 3, 1, 2)`, `k = (2, −1, 1)`, `b = 0`. Positions in x are `i = 0, ..., 6`, so `L = 7`. Positions in k are `a = 0, 1, 2`, so `M = 3`.

1. Count the windows. The left end u can be 0, 1, 2, 3 or 4. At `u = 4` the window covers positions 4, 5, 6, and 6 is the last position. At `u = 5` it would need position 7, which does not exist. So there are 5 windows, and `L−M+1 = 7−3+1 = 5` agrees.
2. Window `u = 0` covers `x[0], x[1], x[2] = 1, 2, 0`.
   - Tap 0: `k[0]·x[0] = 2·1 = 2`.
   - Tap 1: `k[1]·x[1] = (−1)·2 = −2`.
   - Tap 2: `k[2]·x[2] = 1·0 = 0`.
   - Add: `2 + (−2) = 0`, then `0 + 0 = 0`. So `y[0] = 0`.
3. Window `u = 1` covers `x[1], x[2], x[3] = 2, 0, −1`.
   - `2·2 = 4`; `(−1)·0 = 0`; `1·(−1) = −1`.
   - Add: `4 + 0 = 4`, then `4 + (−1) = 3`. So `y[1] = 3`.
4. Window `u = 2` covers `x[2], x[3], x[4] = 0, −1, 3`.
   - `2·0 = 0`; `(−1)·(−1) = 1`; `1·3 = 3`.
   - Add: `0 + 1 = 1`, then `1 + 3 = 4`. So `y[2] = 4`.
5. Window `u = 3` covers `x[3], x[4], x[5] = −1, 3, 1`.
   - `2·(−1) = −2`; `(−1)·3 = −3`; `1·1 = 1`.
   - Add: `−2 + (−3) = −5`, then `−5 + 1 = −4`. So `y[3] = −4`.
6. Window `u = 4` covers `x[4], x[5], x[6] = 3, 1, 2`.
   - `2·3 = 6`; `(−1)·1 = −1`; `1·2 = 2`.
   - Add: `6 + (−1) = 5`, then `5 + 2 = 7`. So `y[4] = 7`.
7. Result: `y = (0, 3, 4, −4, 7)`.
8. With a bias, add it to every output. With `b = 1`: `y = (1, 4, 5, −3, 8)`. One bias, five uses.
9. Check by a different route. Add all five outputs: `0+3+4−4+7 = 10`. Now group the fifteen products by tap, not by window. Tap 0 met `x[0..4]`, whose sum is `1+2+0−1+3 = 5`; tap 1 met `x[1..5]`, sum `2+0−1+3+1 = 5`; tap 2 met `x[2..6]`, sum `0−1+3+1+2 = 5`. So the total is `2·5 + (−1)·5 + 1·5 = 10`. The two totals agree. Regrouping the same products "by parameter" is the move that section 4 uses to find the kernel's gradient.

**Picture.** Look first at the top row: the seven inputs with their positions. Then go down the five rows, one per window. The orange cells are the window; the number after × in each orange cell is the kernel entry on that cell. The kernel entries `×2, ×−1, ×1` are the same in every row and only their place changes. The blue box on the right is the output of that row. Conclude: five placements, one kernel, five outputs.

![Five rows show the kernel 2, minus 1, 1 placed at each of five positions on the seven inputs, with the three products and their sum beside each row](../../figures/NN13_conv1d_windows.png)

**Moving picture.** [The window moves; the weights stay fixed](../../viz/pages/NN13_window_slides_and_shares_weights.html) Slide k = (2, −1, 1) across the seven inputs, then reuse the nine weights of the image kernel at every output. Trace the later receptive-field example to see why its span is 11 but only 9 input positions have a path to the output. Open the file in a browser (double-click it; it needs no server and no internet). It has 8 steps with a line to say aloud at each, sliders for the window position, padding, stride, image output and layer count, a picture choice and a kernel-reversal switch, 2 questions to answer before you look, and a Python program that prints the same numbers. Compute y[2] and count the starts for padding 1 and stride 2 by hand first.

**In Python, line by line.** Plain Python, two loops, every product printed.

<!-- run:NN13-01 -->
```python
x = [1, 2, 0, -1, 3, 1, 2]      # the input: seven numbers
k = [2, -1, 1]                  # the kernel: three numbers
L = len(x)
M = len(k)
n_out = L - M + 1               # number of places the kernel fits
print("L =", L, " M =", M, " outputs =", n_out)

y = []
for u in range(n_out):          # u is the left edge of the window
    window = x[u:u + M]
    total = 0
    parts = []
    for a in range(M):          # a is the position inside the kernel
        product = k[a] * x[u + a]
        total = total + product
        parts.append(f"{k[a]}*{x[u + a]}")
    print(f"u={u}  window={window}  " + " + ".join(parts) + f" = {total}")
    y.append(total)
print("y =", y)
```
<!-- out:NN13-01 -->
```text
L = 7  M = 3  outputs = 5
u=0  window=[1, 2, 0]  2*1 + -1*2 + 1*0 = 0
u=1  window=[2, 0, -1]  2*2 + -1*0 + 1*-1 = 3
u=2  window=[0, -1, 3]  2*0 + -1*-1 + 1*3 = 4
u=3  window=[-1, 3, 1]  2*-1 + -1*3 + 1*1 = -4
u=4  window=[3, 1, 2]  2*3 + -1*1 + 1*2 = 7
y = [0, 3, 4, -4, 7]
```

- `x = [...]`, `k = [...]`: two Python lists. Say "x is the list one, two, zero, minus one, three, one, two".
- `L = len(x)`, `M = len(k)`: the lengths 7 and 3.
- `n_out = L - M + 1`: the number of windows, 5. Say "n out is L minus M plus one".
- `for u in range(n_out):` runs `u` through 0, 1, 2, 3, 4. Say "for each left end u".
- `window = x[u:u + M]` is a slice: the entries from position u up to, but not including, position `u+M`. It is used only for printing.
- `total = 0` starts the running sum for this window; `parts = []` collects text for the printed line.
- `for a in range(M):` runs `a` through 0, 1, 2: the taps.
- `product = k[a] * x[u + a]` is one term of the sum. Say "k at a times x at u plus a".
- `total = total + product` adds it to the running sum.
- The `print` line shows the window, the three products as text, and their sum. Compare each printed line with steps 2 to 6 above.
- `y.append(total)` stores the output. After the loop, `y` holds `[0, 3, 4, -4, 7]`.

**Say it aloud.** Now the convolution of mathematics. The chapter writes it as `(k*x)[u] = Σ_a k[a] x[u−a]`.

- Symbol by symbol: "k star x at u equals the sum over a of k at a times x at u minus a."
- By meaning: "as the kernel index goes up, the input index goes down: the kernel is laid on the input back to front."
- The only change from cross-correlation is the sign in the index: `u+a` became `u−a`. In `u+a`, tap 0 meets the leftmost input of the window. In `u−a`, tap 0 meets the rightmost.
- The star `*` here is the convolution sign of mathematics, not multiplication. The PyTorch documentation uses a different star, `⋆`, for cross-correlation. Say "convolved with" for `*` and "cross-correlated with" for `⋆`.

**How to think about it.**

1. What is the same? Both operations slide a kernel and take a dot product with each window. The set of windows is the same.
2. What differs? Which kernel entry sits on which input entry. Convolution uses the kernel in reverse order, `(k[M−1], ..., k[0])`.
3. When can you not tell them apart? When the kernel reads the same in both directions, such as `(1, 5, 1)`. To test which operation a function computes, use a kernel that is not symmetric.
4. Why does the chapter also name an "origin alignment"? The convolution formula puts its output at index `n = u + M − 1`, the position of the window's right end, while our formula puts it at the window's left end u. The numbers are the same; the label on each number differs by `M − 1`. A "flip" with the wrong label is an off-by-`M−1` shift.
5. Does it matter for learning? If the kernel is learned from data, the optimizer can learn either a kernel or its reverse, so both conventions can represent the same functions. It matters when numbers are moved between conventions: a kernel designed by hand, a filter from a signal-processing text, or weights copied between libraries.

**By hand, every step.** Reverse the kernel: `k` reversed is `(1, −1, 2)`. Slide it over the same x.

1. `u = 0`, window `1, 2, 0`: `1·1 = 1`; `(−1)·2 = −2`; `2·0 = 0`; sum `1−2+0 = −1`.
2. `u = 1`, window `2, 0, −1`: `1·2 = 2`; `(−1)·0 = 0`; `2·(−1) = −2`; sum `2+0−2 = 0`.
3. `u = 2`, window `0, −1, 3`: `1·0 = 0`; `(−1)·(−1) = 1`; `2·3 = 6`; sum `0+1+6 = 7`.
4. `u = 3`, window `−1, 3, 1`: `1·(−1) = −1`; `(−1)·3 = −3`; `2·1 = 2`; sum `−1−3+2 = −2`.
5. `u = 4`, window `3, 1, 2`: `1·3 = 3`; `(−1)·1 = −1`; `2·2 = 4`; sum `3−1+4 = 6`.
6. Result with the reversed kernel: `(−1, 0, 7, −2, 6)`. Compare with the unreversed result `(0, 3, 4, −4, 7)`: same length, different numbers.
7. Check against the convolution formula with its own index. Take `n = 2`: `(k*x)[2] = k[0]x[2] + k[1]x[1] + k[2]x[0] = 2·0 + (−1)·2 + 1·1 = −1`. That is the first number of step 6, which we labelled `u = 0`. So `n = u + M − 1 = 0 + 2 = 2`, as the section says. Take `n = 6`: `2·x[6] + (−1)·x[5] + 1·x[4] = 4 − 1 + 3 = 6`, the last number, `u = 4`.

**In Python, line by line.** NumPy has both operations under their mathematical names. PyTorch's layer is named after convolution. The snippet asks each one which operation it computes.

<!-- run:NN13-02 -->
```python
import numpy as np
import torch
import torch.nn.functional as F

x = np.array([1, 2, 0, -1, 3, 1, 2])
k = np.array([2, -1, 1])


def slide(x, k):
    """Unflipped sliding dot product (cross-correlation), valid windows only."""
    M = len(k)
    return np.array([int(np.dot(k, x[u:u + M])) for u in range(len(x) - M + 1)])


print("slide(x, k)              :", slide(x, k))
print("slide(x, k reversed)     :", slide(x, k[::-1]))
print("np.correlate(x, k)       :", np.correlate(x, k, mode="valid"))
print("np.convolve(x, k)        :", np.convolve(x, k, mode="valid"))

xt = torch.tensor(x, dtype=torch.float64).reshape(1, 1, 7)   # (batch, channels, length)
kt = torch.tensor(k, dtype=torch.float64).reshape(1, 1, 3)   # (out channels, in channels, length)
print("torch F.conv1d(x, k)     :", F.conv1d(xt, kt).reshape(-1).to(torch.int64).numpy())

sym = np.array([1, 5, 1])       # a kernel equal to its own reverse
print("symmetric kernel, both   :", slide(x, sym), np.convolve(x, sym, mode="valid"))
```
<!-- out:NN13-02 -->
```text
slide(x, k)              : [ 0  3  4 -4  7]
slide(x, k reversed)     : [-1  0  7 -2  6]
np.correlate(x, k)       : [ 0  3  4 -4  7]
np.convolve(x, k)        : [-1  0  7 -2  6]
torch F.conv1d(x, k)     : [ 0  3  4 -4  7]
symmetric kernel, both   : [11  1 -2 15 10] [11  1 -2 15 10]
```

- `import numpy as np` and the two `torch` imports load the array library and PyTorch. `F` is the usual short name for `torch.nn.functional`.
- `x = np.array(...)`, `k = np.array(...)`: one-dimensional NumPy arrays of whole numbers.
- `def slide(x, k):` is our own reference. Inside, `np.dot(k, x[u:u + M])` is the dot product of the kernel with one window, and the list comprehension does it for each left end `u`. Nothing is reversed.
- `slide(x, k)` prints `[0 3 4 -4 7]`, the hand result. `k[::-1]` is the slice "all entries, step minus one": the reversed kernel `(1, −1, 2)`. `slide(x, k[::-1])` prints the second hand result.
- `np.correlate(x, k, mode="valid")` equals `slide(x, k)`: NumPy's "correlate" does not reverse. `mode="valid"` keeps only the windows that lie fully inside x.
- `np.convolve(x, k, mode="valid")` equals `slide(x, k[::-1])`: NumPy's "convolve" reverses the kernel, as its documented formula `(a * v)_n = Σ_m a_m v_{n−m}` says.
- `xt = torch.tensor(...).reshape(1, 1, 7)`: PyTorch wants the input as (batch, channels, length); here one sequence with one channel. `kt` has shape (output channels, input channels, kernel length) = (1, 1, 3).
- `F.conv1d(xt, kt)` returns shape (1, 1, 5). `.reshape(-1)` flattens it to five numbers. They equal `slide(x, k)`. **PyTorch's "conv" does not reverse the kernel.**
- The last line uses the symmetric kernel `(1, 5, 1)`: `slide` and `np.convolve` print the same list, so this kernel cannot tell the two operations apart.

What the PyTorch 2.15 documentation says, quoted. For the layer [`torch.nn.Conv2d`](https://docs.pytorch.org/docs/2.15/generated/torch.nn.Conv2d.html) the output is defined as `out(N_i, C_out_j) = bias(C_out_j) + Σ_k weight(C_out_j, k) ⋆ input(N_i, k)`, "where ⋆ is the valid 2D cross-correlation operator". The page describes `stride` as "the stride for the cross-correlation". The function page [`torch.nn.functional.conv2d`](https://docs.pytorch.org/docs/2.15/generated/torch.nn.functional.conv2d.html) opens with "Applies a 2D convolution over an input image composed of several input planes." So the name says convolution and the definition says cross-correlation. The run above settles it for the installed version (PyTorch 2.15.0): no reversal. The chapter's original text links the 2.14 pages; the 2.15 pages carry the same definition.

**Common mistake.** Checking a PyTorch convolution with `np.convolve`. The wrong move: "conv means convolve, so `np.convolve(x, k, mode='valid')` should reproduce `F.conv1d`." The real output above shows the result: `np.convolve` prints `[-1  0  7 -2  6]` while `F.conv1d` prints `[ 0  3  4 -4  7]`. How to notice: the two lists have the same length and similar sizes, so a shape check passes; only a value check with an asymmetric kernel shows it. The repair: compare with `np.correlate(x, k, mode="valid")`, or reverse the kernel first, `np.convolve(x, k[::-1], mode="valid")`. A test that uses a symmetric kernel such as `(1, 1, 1)` can never catch this error.

**Why a researcher cares.** Every convolution layer in a vision model, every patch-embedding layer of a Vision Transformer and every one-dimensional convolution over a token sequence is this sliding dot product. The main tutorial defines the same coordinates in [Neural Networks Foundations, Part 2, section 1](../../../tutorial/00_nn_foundations_2_architectures.md#1-convolution-define-the-coordinates-first), and its hand example calls `F.conv2d` at `code/nn/nn2.py` line 119 inside the function `cnn_hand`. Three places where the orientation matters in real work: (1) when you copy trained weights between libraries, or between your own NumPy reference and PyTorch, a reversed kernel gives a model that runs and is wrong; (2) when you visualise a learned filter and read it as "the pattern this unit detects", the pattern is the kernel as stored (cross-correlation), not its mirror image; (3) when you read a signal-processing derivation, its `*` reverses. Dumoulin and Visin's guide states the usual position of the field in a footnote: "While there is a distinction between convolution and cross-correlation from a signal processing perspective, the two become interchangeable when the kernel is learned." Interchangeable for learning does not mean equal as numbers.

## 2. Derive shape from window starts

With dilation d, the M taps occupy offsets 0,d,...,d(M-1). Their bounding span has length `E=d(M-1)+1`. This is an effective kernel length, not a count of trainable taps. With left/right padding pL,pR and stride s, output u starts at `s*u-pL` in original coordinates. Its rightmost selected coordinate is `s*u-pL+E-1`.

We permit starts from the first padded coordinate, u>=0, and require the entire span to fit in the declared padded extent. Thus

```text
s*u + E <= L+pL+pR,
Lo = floor((L+pL+pR-E)/s)+1.
```

We require Lo>=1. If the padded extent is smaller than E, this local interface refuses the configuration instead of inventing an empty output. For a valid output, let Q=L+pL+pR−E. The unused right padded tail after the final window has length r=Q−s floor(Q/s)=Q mod s. This tail is distinct from any unsampled interior coordinates caused by stride or dilation. Shape alone does not tell whether a real input coordinate was sampled. Dilation and stride can leave holes even inside the bounding extent.

Define zero extension `x_tilde[i]=x[i]` for 0<=i<L and zero otherwise. Now

```text
y[u] = b + sum_a k[a] x_tilde[s*u-pL+d*a].
```

Padding values are constants, not extra trainable input entries. Our asymmetric four-sided padding is a local explicit contract; it is not a claim that every framework's single padding argument has this interface. [Dumoulin and Visin, relationships 5, 6 and 15](https://arxiv.org/pdf/1603.07285#page=15) give the corresponding symmetric shape arithmetic. We derive our asymmetric version from the starts above.

**Example 3:** L=5,M=3,s=2,d=1,pL=1,pR=2 gives Lo=3. **Example 4:** L=5,M=2,s=1,d=2,no padding gives Lo=3, although the kernel still has only two parameters. Both include complete forward and reverse arithmetic in the worked set.

### Step by step: the output length, derived by counting window starts

This part derives the output-length formula from nothing but counting. It starts with the plain case and adds one thing at a time: padding, then stride, then dilation. Each addition is checked on the seven-number input. The formula is never memorised first; it is what the count turns out to be.

Four words, each defined once. **Padding** `p` means: pretend there are p extra entries, all zero, before the first input and p more after the last. **Stride** `s` means: move the window s places between one output and the next. **Dilation** `d` means: inside one window, the taps sit d places apart. The **extent** `E` is the number of positions from the first tap to the last tap, both counted; with dilation 1 it equals the kernel length M.

**Say it aloud.** Read `Lo = floor((L + pL + pR − E)/s) + 1`.

- Symbol by symbol: "L o equals the floor of, L plus p L plus p R minus E, all over s; plus one."
- By meaning: "take the padded length, remove the room the kernel itself needs, count how many whole strides fit in what is left, and add one for the starting position."
- `floor(q)` is "the floor of q": the largest whole number not above q. `floor(2.5) = 2`, `floor(3) = 3`.
- Read `E = d(M−1) + 1` as "E equals d times, M minus one, plus one". By meaning: "M taps have M minus one gaps between them; each gap is d places; add one for the first tap."
- Read `s·u − pL` as "s times u, minus p L": the position, in the numbering of the stored input, where window u starts. It is negative when the window starts inside the left padding.
- Do not say "the kernel size is E". The kernel has M trainable numbers. E is how much room they span.

**How to think about it.**

1. What kind of object is `Lo`? A count: a whole number of windows. A formula that returns 3.5 is wrong before any other check.
2. What question does it answer? "At how many places can I put the window?" Every output-size question is this question.
3. What are the two conditions on a start? It may not begin before the padded line begins, and the whole extent must end at or before the padded line's end.
4. What is fixed and what varies? L, M, p, s, d are settings chosen once. The start varies.
5. Why "+1"? Because both ends are counted. The starts 0, 1, 2, 3, 4 run from 0 to 4, and that is five numbers, not four. This is the counting rule of lesson 015 (count both ends): a fence with four gaps has five posts.
6. Why floor? Because the last stride may not fit. If 5 places are left and the stride is 2, the starts are 0, 2, 4; a start at 6 would not fit; one place at the end is left over.
7. What is it not saying? It does not say that every input entry is read. Section 2's "unused tail" and the holes of dilation are real: the shape can be right while some inputs never reach any output.

**By hand, every step.** Throughout, `L = 7` and `M = 3` unless a step says otherwise.

Stage A: no padding, stride 1, dilation 1.

1. Number the input positions `0, 1, ..., L−1`. The last position is `L−1 = 6`.
2. A window that starts at u covers `u, u+1, ..., u+M−1`. Its last position is `u+M−1`.
3. The window fits when its last position is at most the last input position: `u + M − 1 ≤ L − 1`.
4. Add 1 to both sides: `u + M ≤ L`. Subtract M from both sides: `u ≤ L − M`.
5. The window may not start before position 0: `u ≥ 0`.
6. So the legal starts are the whole numbers from 0 to `L−M`. Counting both ends, there are `(L−M) − 0 + 1 = L−M+1` of them.
7. With numbers: `u ≤ 7−3 = 4`; starts 0, 1, 2, 3, 4; count `7−3+1 = 5`. This matches section 1.

Stage B: add padding p on each side.

1. The line now has `p + L + p = L + 2p` positions. Nothing else changed.
2. Apply stage A to a line of length `L + 2p`: the count is `(L + 2p) − M + 1`.
3. With `p = 1`: `7 + 2 − 3 + 1 = 7`. The output is as long as the input.
4. Where does window u start, in the numbering of the stored input? The padded line's position 0 is stored position `−p`. So window u starts at stored position `u − p`. With `p = 1`, window 0 starts at `−1` and covers `−1, 0, 1`: one padded zero and two real entries.
5. General fact, checked: with stride 1, dilation 1 and an odd kernel length, the padding `p = (M−1)/2` keeps the length, because `L + 2·(M−1)/2 − M + 1 = L + M − 1 − M + 1 = L`. For `M = 3` that is `p = 1`; for `M = 5`, `p = 2`.
6. If the left and right paddings differ, the line has `pL + L + pR` positions and the count is `L + pL + pR − M + 1`. The section's formula writes it this way.

Stage C: add stride s.

1. Write `Q = L + 2p − M` for the largest legal start on the padded line (stage B, step 2, without the `+1`).
2. With stride s the starts are `0, s, 2s, 3s, ...`: window u starts at `s·u`.
3. Window u is legal when `s·u ≤ Q`. Divide both sides by the positive number s: `u ≤ Q/s`.
4. u is a whole number, so the largest legal u is `floor(Q/s)`.
5. The legal u are `0, 1, ..., floor(Q/s)`: that is `floor(Q/s) + 1` windows.
6. With `p = 0, s = 2`: `Q = 7−3 = 4`; `4/2 = 2`; `floor(2) = 2`; count `2+1 = 3`; starts 0, 2, 4.
7. With `L = 8, p = 0, s = 2`: `Q = 8−3 = 5`; `5/2 = 2.5`; `floor(2.5) = 2`; count 3; starts 0, 2, 4. The last window covers 4, 5, 6. Position 7 is never read. The leftover is `Q − s·floor(Q/s) = 5 − 4 = 1`, which is `5 mod 2` (the remainder of 5 divided by 2). The section calls this the unused tail r.
8. With `p = 1, s = 2`: `Q = 7+2−3 = 6`; `6/2 = 3`; count 4; padded starts 0, 2, 4, 6, which are stored positions `−1, 1, 3, 5`.

Stage D: add dilation d.

1. With dilation d, tap a sits at offset `d·a` from the start: offsets `0, d, 2d, ..., d(M−1)`.
2. The last offset is `d(M−1)`, so the window spans `E = d(M−1) + 1` positions.
3. Every earlier stage used the kernel only through the room it needs. Replace M by E: `Lo = floor((L + pL + pR − E)/s) + 1`.
4. With `d = 2, M = 3`: `E = 2·2 + 1 = 5`; `Lo = floor((7−5)/1) + 1 = 3`. Window 0 reads positions 0, 2, 4.
5. Check with `d = 1`: `E = 1·(M−1) + 1 = M`, and the formula returns to stage C.

The chapter's two examples, as checks of the general formula.

1. Example 3: `L=5, M=3, s=2, d=1, pL=1, pR=2`. `E = 3`. Padded length `1+5+2 = 8`. `Q = 8−3 = 5`. `floor(5/2) = 2`. `Lo = 3`. Tail `r = 5 mod 2 = 1`: one padded zero at the far right is never under a window. Starts in stored coordinates: `2·0−1 = −1`, `2·1−1 = 1`, `2·2−1 = 3`.
2. Example 4: `L=5, M=2, s=1, d=2`, no padding. `E = 2·1 + 1 = 3`. `Q = 5−3 = 2`. `Lo = 2+1 = 3`. The kernel still has two parameters.
3. Check by a different route: the PyTorch 2.15 documentation of `Conv2d` gives `H_out = floor((H_in + 2×padding[0] − dilation[0]×(kernel_size[0]−1) − 1)/stride[0] + 1)`. Its numerator is `H_in + 2p − d(K−1) − 1 = H_in + 2p − E`, and a whole number added inside a floor can be moved outside it, so this is `floor((H_in + 2p − E)/s) + 1`: the same formula with `pL = pR = p`.

**Picture.** Three panels, one setting each. Look at the row of cells first: white cells are stored inputs, hatched cells are padded zeros. Each orange bar under the row is one window and its black tick is the window's start. Count the bars in each panel and compare with the number in the panel's title. In the bottom panel the ticks are two cells apart: that is stride 2.

![Three panels count the windows of a length-3 kernel on seven inputs: five windows with no padding, seven with padding one, four with padding one and stride two](../../figures/NN13_padding_stride.png)

**In Python, line by line.** The function `window_starts` contains no formula: it tries each start and keeps the ones that fit. The function `formula` is the derived expression. PyTorch is the third opinion.

<!-- run:NN13-03 -->
```python
import torch
import torch.nn.functional as F


def window_starts(L, M, pL=0, pR=0, s=1, d=1):
    """List every legal window start, in original coordinates, by trying them one by one."""
    E = d * (M - 1) + 1                 # extent: positions from the first tap to the last tap
    padded = pL + L + pR                # length of the line after padding
    starts = []
    start = 0                           # a position on the padded line
    while start + E <= padded:          # the whole extent must fit
        starts.append(start - pL)       # the same place in original coordinates
        start = start + s               # the next window is s places further
    return starts


def formula(L, M, pL=0, pR=0, s=1, d=1):
    E = d * (M - 1) + 1
    return (L + pL + pR - E) // s + 1


cases = [
    ("plain", dict(L=7, M=3)),
    ("padding 1", dict(L=7, M=3, pL=1, pR=1)),
    ("stride 2", dict(L=7, M=3, s=2)),
    ("stride 2, L=8", dict(L=8, M=3, s=2)),
    ("padding 1, stride 2", dict(L=7, M=3, pL=1, pR=1, s=2)),
    ("dilation 2", dict(L=7, M=3, d=2)),
    ("chapter example 3", dict(L=5, M=3, pL=1, pR=2, s=2)),
    ("chapter example 4", dict(L=5, M=2, d=2)),
]
print(f"{'case':20s} {'starts':26s} count formula torch")
for name, c in cases:
    starts = window_starts(**c)
    x = F.pad(torch.zeros(1, 1, c["L"]), (c.get("pL", 0), c.get("pR", 0)))     # zeros on the left and right
    out = F.conv1d(x, torch.zeros(1, 1, c["M"]), stride=c.get("s", 1), dilation=c.get("d", 1))
    print(f"{name:20s} {str(starts):26s} {len(starts):5d} {formula(**c):7d} {out.shape[-1]:5d}")
```
<!-- out:NN13-03 -->
```text
case                 starts                     count formula torch
plain                [0, 1, 2, 3, 4]                5       5     5
padding 1            [-1, 0, 1, 2, 3, 4, 5]         7       7     7
stride 2             [0, 2, 4]                      3       3     3
stride 2, L=8        [0, 2, 4]                      3       3     3
padding 1, stride 2  [-1, 1, 3, 5]                  4       4     4
dilation 2           [0, 1, 2]                      3       3     3
chapter example 3    [-1, 1, 3]                     3       3     3
chapter example 4    [0, 1, 2]                      3       3     3
```

- `def window_starts(L, M, pL=0, pR=0, s=1, d=1):` the settings, with the plain case as the default values.
- `E = d * (M - 1) + 1`: the extent. `padded = pL + L + pR`: the length of the padded line.
- `start = 0` is the first candidate, the left end of the padded line.
- `while start + E <= padded:` keeps going while the window, which covers `start` to `start + E − 1`, still ends inside the line. Say "while start plus E is at most padded".
- `starts.append(start - pL)` records the start in stored coordinates; this is the section's `s·u − pL`.
- `start = start + s` moves one stride.
- `def formula(...)`: `//` is floor division for whole numbers in Python: `5 // 2` is 2. Say "L plus p L plus p R minus E, floor-divided by s, plus one".
- `cases` is a list of (name, settings) pairs. `window_starts(**c)` passes a dictionary as named arguments.
- `F.pad(torch.zeros(1, 1, L), (pL, pR))` puts `pL` zeros on the left and `pR` on the right of a zero input of length L, so that unequal paddings can be tested.
- `F.conv1d(x, torch.zeros(1, 1, M), stride=..., dilation=...)` runs PyTorch's layer; only the last entry of its shape, the output length, is printed.
- Read the table row by row: the three counts agree in every row. In the row "stride 2, L=8" the starts stop at 4, as in stage C, step 7.

**Common mistake.** Three wrong moves with the same formula, and what each one prints.

<!-- run:NN13-04 -->
```python
import torch
import torch.nn.functional as F

L, M, p, s = 8, 3, 0, 2
print("true division :", (L + 2 * p - M) / s + 1)
print("rounded       :", round((L + 2 * p - M) / s + 1))
print("floor division:", (L + 2 * p - M) // s + 1)
print("torch         :", F.conv1d(torch.zeros(1, 1, L), torch.zeros(1, 1, M), stride=s).shape[-1])

L, M, p, s = 7, 3, 1, 1
print("padding counted once :", (L + p - M) // s + 1)
print("padding counted twice:", (L + 2 * p - M) // s + 1)
print("torch                :", F.conv1d(torch.zeros(1, 1, L), torch.zeros(1, 1, M), padding=p).shape[-1])

# which inputs does stride 2 on L = 8 never read?
read = sorted({2 * u + a for u in range((8 - 3) // 2 + 1) for a in range(3)})
print("positions read:", read, " never read:", [i for i in range(8) if i not in read])
```
<!-- out:NN13-04 -->
```text
true division : 3.5
rounded       : 4
floor division: 3
torch         : 3
padding counted once : 6
padding counted twice: 7
torch                : 7
positions read: [0, 1, 2, 3, 4, 5, 6]  never read: [7]
```

- True division: `(8 − 3)/2 + 1` is `3.5`. A count cannot be 3.5. Rounding it gives 4, and PyTorch gives 3. The repair is floor division, `//`.
- Padding counted once: padding 1 means one zero on **each** side, so the line grows by 2. Counting it once gives 6 where PyTorch gives 7.
- Believing that a correct shape means every input was used: with `L = 8`, `M = 3`, stride 2, the last line shows that position 7 is never read. Its gradient will be exactly zero whatever the data. How to notice: compute the tail `r = Q mod s`; when it is not zero, some trailing positions are unread.

**Why a researcher cares.** Shape arithmetic decides whether a network can be built at all, and it is the first thing to check when a model fails with a size error. The [Vision Transformer chapter](../../../tutorial/26_beyond_text.md#262-images-as-sequences-the-patch-trick) cuts an image into patches with a kernel of side p and stride p; with `L = 28, M = 7, s = 7` the formula gives `floor(21/7) + 1 = 4` patches per side, and `code/18_vision_transformer.py` line 142 builds that layer as `nn.Conv2d(C, d, kernel_size=p, stride=p)`. The main tutorial repeats the formula in [Foundations Part 2, section 1](../../../tutorial/00_nn_foundations_2_architectures.md#1-convolution-define-the-coordinates-first). In research the silent failure is the unused tail: a model whose input size is not matched to its strides drops the last rows and columns of every image, the shapes all look right, and the accuracy is a little lower than it should be for a reason no error message reports.

<!-- NN13 mechanism 1: sliding coordinates and shape, after section 2. -->

## 3. Extend the indexed function to two dimensions and channel groups

Take NCHW X and the shapes in the notation table. Set `Cg=C/G`, `Og=O/G`. Output channel o belongs to group `g=floor(o/Og)`. Its connected input channels are `g*Cg+c` for c=0,...,Cg-1. The spatial coordinate read by tap (a,t) at output (u,v) is

```text
i = sh*u-pt+dh*a,
j = sw*v-pl+dw*t.
Y[n,o,u,v] = b[o] + sum_{c,a,t}
    K[o,c,a,t] X_tilde[n,g*Cg+c,i,j].
```

The height/width formulas are independent:

```text
Eh=dh*(Kh-1)+1; Ew=dw*(Kw-1)+1,
Ho=floor((H+pt+pb-Eh)/sh)+1,
Wo=floor((W+pl+pr-Ew)/sw)+1.
```

All output indices must exist. Zero extension preserves batch/channel identities and changes only spatial out-of-range reads. Groups never mix samples. Group one connects every input channel to every output channel. Group G=C with O=C*m and integer multiplier m gives each input channel its own m output kernels: depthwise correlation. A subsequent 1-by-1 ordinary correlation may mix channels, but depthwise alone does not do so. Group divisibility and this depthwise terminology agree with the [official group description](https://docs.pytorch.org/docs/2.14/generated/torch.nn.Conv2d.html).

Each output channel has Cg*Kh*Kw kernel parameters and one bias: total `O*Cg*Kh*Kw+O`. The count is independent of B,Ho,Wo because those axes reuse parameters. The multiply-add terms per forward call are `B*O*Ho*Wo*Cg*Kh*Kw` in the straightforward conceptual loop, including multiplications by padded zeros. Parameter counts and these operation counts are different objects; optimized implementations may avoid some literal operations.

**Example 5** calculates a complete 3-by-3→2-by-2 single-channel map. **Example 6** mixes two channels using a 1-by-1 kernel; spatial locality need not imply channel isolation. **Example 7** uses four channels and two groups; disconnected cross-group derivatives are exactly zero for this layer.

### Step by step: a 3×3 kernel on a 5×5 image, channels, and counting shared weights

This part slows down the section's formula for `Y[n,o,u,v]`. It first drops everything except the two spatial axes (one image, one input channel, one output channel, no padding, stride 1, dilation 1) and computes a 3×3 kernel on a 5×5 image: four outputs with every product written, then all nine by loops, by NumPy and by PyTorch. Then it puts back the channel sum. Last, it counts parameters by hand: a convolution layer against a dense layer on the same input.

The example, used for the rest of the chapter's step-by-step parts:

```text
X = [[1, 2, 0, 1, 3],        K = [[ 1, 0, -1],
     [0, 1, 2, 3, 1],             [ 0, 2,  0],
     [2, 0, 1, 1, 0],             [-1, 1,  0]]
     [1, 3, 0, 2, 2],
     [0, 1, 1, 0, 1]]
```

Rows are numbered from the top, columns from the left, both from zero. `X[1][3]` is row 1, column 3: the value 3.

**Say it aloud.** Read the single-channel form `Y[u,v] = b + Σ_{a,t} K[a,t] X[u+a, v+t]`.

- Symbol by symbol: "Y at u, v equals b plus the sum over a and t of K at a, t times X at u plus a, v plus t."
- By meaning: "put the kernel's top-left corner on row u, column v of the image; multiply each of the nine kernel entries by the pixel under it; add the nine products; add the bias."
- `u` and `v` say where the window is (output row, output column). `a` and `t` say where you are inside the kernel (kernel row, kernel column). The pixel under kernel entry (a, t) is at row `u+a`, column `v+t`.
- Read the full form `Y[n,o,u,v] = b[o] + Σ_{c,a,t} K[o,c,a,t] X̃[n, g·Cg+c, i, j]` as: "for sample n and output channel o, at output row u and column v: start from that channel's bias; then for every connected input channel c and every kernel position a, t, add the kernel entry times the padded input at the coordinate i, j that this tap reads." `X̃` ("X tilde") is X extended with zeros outside its stored area.
- Read the shape `(B, C, H, W)` as "batch, channels, height, width", in that order. Read `(O, C/G, Kh, Kw)` as "output channels, input channels per group, kernel height, kernel width".
- Do not say "the kernel is 3×3" when there are several channels. Say "the kernel is 3×3 spatially". Its full shape has four axes.

**How to think about it.**

1. What kind of object is each thing? X is a table (5 rows, 5 columns). K is a table (3 by 3). Y is a table whose side lengths come from section 2's count, applied once to rows and once to columns: `5−3+1 = 3` each way, so Y is 3 by 3.
2. How many windows? 3 row starts times 3 column starts: 9. The two axes are independent, which is why the section gives one formula for `Ho` and one for `Wo`.
3. What is one output? A dot product plus the bias: flatten the 3×3 window into nine numbers, flatten the kernel into nine numbers, take their dot product, then add b. The worked example below sets b to zero. Two dimensions change the bookkeeping, not the operation.
4. What do channels add? A third sum. With C input channels and `G = 1`, the kernel has one 3×3 slice per input channel; each slice is laid on its own channel at the same window position, and all `C·3·3` products are added into one number. One output channel needs one such stack. O output channels need O stacks. That gives the kernel shape `(O, C, Kh, Kw)`.
5. What stays out of the sum? The batch axis. Sample 0 and sample 1 never meet inside a convolution.
6. What do groups change? Which input channels an output channel may read. With `G = 1` every output channel reads all input channels. With `G = C` (depthwise) each input channel has its own output channels and no mixing happens in this layer.
7. What is it not saying? "Local" refers to space only. An ungrouped 1×1 kernel reads one pixel position and can still mix all channels at that position. With groups it reads only the channels in its group.

**By hand, every step.** Four of the nine outputs, with all nine products each. `b = 0`.

Output `Y[0,0]`: window rows 0 to 2, columns 0 to 2.

1. Kernel row 0 `(1, 0, −1)` on pixels `(1, 2, 0)`: `1·1 = 1`; `0·2 = 0`; `(−1)·0 = 0`. Row sum: `1`.
2. Kernel row 1 `(0, 2, 0)` on pixels `(0, 1, 2)`: `0·0 = 0`; `2·1 = 2`; `0·2 = 0`. Row sum: `2`.
3. Kernel row 2 `(−1, 1, 0)` on pixels `(2, 0, 1)`: `(−1)·2 = −2`; `1·0 = 0`; `0·1 = 0`. Row sum: `−2`.
4. Add the three row sums: `1 + 2 = 3`, then `3 + (−2) = 1`. `Y[0,0] = 1`.

Output `Y[0,1]`: window rows 0 to 2, columns 1 to 3.

1. `(1, 0, −1)` on `(2, 0, 1)`: `2 + 0 − 1 = 1`.
2. `(0, 2, 0)` on `(1, 2, 3)`: `0 + 4 + 0 = 4`.
3. `(−1, 1, 0)` on `(0, 1, 1)`: `0 + 1 + 0 = 1`.
4. `1 + 4 + 1 = 6`. `Y[0,1] = 6`.

Output `Y[1,0]`: window rows 1 to 3, columns 0 to 2.

1. `(1, 0, −1)` on `(0, 1, 2)`: `0 + 0 − 2 = −2`.
2. `(0, 2, 0)` on `(2, 0, 1)`: `0 + 0 + 0 = 0`.
3. `(−1, 1, 0)` on `(1, 3, 0)`: `−1 + 3 + 0 = 2`.
4. `−2 + 0 + 2 = 0`. `Y[1,0] = 0`.

Output `Y[2,2]`: window rows 2 to 4, columns 2 to 4.

1. `(1, 0, −1)` on `(1, 1, 0)`: `1 + 0 − 0 = 1`.
2. `(0, 2, 0)` on `(0, 2, 2)`: `0 + 4 + 0 = 4`.
3. `(−1, 1, 0)` on `(1, 0, 1)`: `−1 + 0 + 0 = −1`.
4. `1 + 4 − 1 = 4`. `Y[2,2] = 4`.

A shorter route for this kernel, as a check. Only five kernel entries are not zero: `K[0,0] = 1`, `K[0,2] = −1`, `K[1,1] = 2`, `K[2,0] = −1`, `K[2,1] = 1`. So `Y[u,v] = X[u,v] − X[u,v+2] + 2·X[u+1,v+1] − X[u+2,v] + X[u+2,v+1]`. For `(u,v) = (0,1)`: `2 − 1 + 2·2 − 0 + 1 = 6`. The same value by a different grouping.

**Picture.** Nine small copies of the image, one per output, laid out like the output itself (3 rows of 3). In each copy, look at the orange square: that is the window. Inside it, the bold number is the pixel and the small orange number after × is the kernel entry on that pixel. The title of each copy gives the output value. Check the four outputs computed above against the titles, then compute one of the other five yourself and compare.

![Nine copies of the five by five image; in each one a three by three window is marked at one of the nine positions, with the kernel entries written under the pixels and the output value in the title](../../figures/NN13_conv2d_windows.png)

**In Python, line by line.** First plain Python lists and four nested loops. The loop order is the formula's order: where is the window (u, v), then where in the kernel (a, t).

<!-- run:NN13-05 -->
```python
X = [[1, 2, 0, 1, 3],
     [0, 1, 2, 3, 1],
     [2, 0, 1, 1, 0],
     [1, 3, 0, 2, 2],
     [0, 1, 1, 0, 1]]           # the image: 5 rows, 5 columns
K = [[1, 0, -1],
     [0, 2, 0],
     [-1, 1, 0]]                # the kernel: 3 rows, 3 columns
H, W = len(X), len(X[0])
Kh, Kw = len(K), len(K[0])
Ho, Wo = H - Kh + 1, W - Kw + 1
print("output shape:", (Ho, Wo))

Y = [[0] * Wo for _ in range(Ho)]
for u in range(Ho):                     # u: top row of the window
    for v in range(Wo):                 # v: left column of the window
        total = 0
        for a in range(Kh):             # a: row inside the kernel
            for t in range(Kw):         # t: column inside the kernel
                total += K[a][t] * X[u + a][v + t]
        Y[u][v] = total
        if (u, v) in [(0, 0), (0, 1), (1, 0), (2, 2)]:
            print(f"window at (u={u}, v={v}):")
            for a in range(Kh):
                print("   ", X[u + a][v:v + Kw], "  times kernel row", K[a])
            print("    sum of the nine products =", total)
print("Y =")
for row in Y:
    print("   ", row)
```
<!-- out:NN13-05 -->
```text
output shape: (3, 3)
window at (u=0, v=0):
    [1, 2, 0]   times kernel row [1, 0, -1]
    [0, 1, 2]   times kernel row [0, 2, 0]
    [2, 0, 1]   times kernel row [-1, 1, 0]
    sum of the nine products = 1
window at (u=0, v=1):
    [2, 0, 1]   times kernel row [1, 0, -1]
    [1, 2, 3]   times kernel row [0, 2, 0]
    [0, 1, 1]   times kernel row [-1, 1, 0]
    sum of the nine products = 6
window at (u=1, v=0):
    [0, 1, 2]   times kernel row [1, 0, -1]
    [2, 0, 1]   times kernel row [0, 2, 0]
    [1, 3, 0]   times kernel row [-1, 1, 0]
    sum of the nine products = 0
window at (u=2, v=2):
    [1, 1, 0]   times kernel row [1, 0, -1]
    [0, 2, 2]   times kernel row [0, 2, 0]
    [1, 0, 1]   times kernel row [-1, 1, 0]
    sum of the nine products = 4
Y =
    [1, 6, 3]
    [0, -3, 5]
    [8, -1, 4]
```

- `X = [[...], ...]` is a list of five rows; `X[i][j]` is row i, column j. `K` likewise, three rows.
- `H, W = len(X), len(X[0])`: the number of rows and the length of the first row: 5 and 5. `Kh, Kw`: 3 and 3.
- `Ho, Wo = H - Kh + 1, W - Kw + 1`: section 2's count on each axis: 3 and 3.
- `Y = [[0] * Wo for _ in range(Ho)]` builds a 3×3 table of zeros. (The list comprehension makes three separate rows. `[[0] * Wo] * Ho` would make one row shared three times, a classic error.)
- `for u in range(Ho):` and `for v in range(Wo):` visit the nine window positions, row by row.
- `for a in range(Kh):` and `for t in range(Kw):` visit the nine kernel entries.
- `total += K[a][t] * X[u + a][v + t]` is one term of the sum. Say "add K at a, t times X at u plus a, v plus t".
- `Y[u][v] = total` stores the output.
- The `if` block prints the window and kernel rows for the four positions worked by hand. `X[u + a][v:v + Kw]` is the slice of row `u+a` under the kernel.
- The final loop prints Y: `[1, 6, 3]`, `[0, -3, 5]`, `[8, -1, 4]`.

Now the same computation three ways: loops over windows with NumPy inside, all windows at once with NumPy, and PyTorch.

<!-- run:NN13-06 -->
```python
import numpy as np
import torch
import torch.nn.functional as F
from numpy.lib.stride_tricks import sliding_window_view

X = np.array([[1, 2, 0, 1, 3],
              [0, 1, 2, 3, 1],
              [2, 0, 1, 1, 0],
              [1, 3, 0, 2, 2],
              [0, 1, 1, 0, 1]])
K = np.array([[1, 0, -1],
              [0, 2, 0],
              [-1, 1, 0]])

# 1. plain loops over output positions, one window product each
Y_loop = np.zeros((3, 3), dtype=np.int64)
for u in range(3):
    for v in range(3):
        Y_loop[u, v] = np.sum(K * X[u:u + 3, v:v + 3])

# 2. NumPy: all nine windows at once, then one contraction
windows = sliding_window_view(X, (3, 3))
print("windows.shape:", windows.shape)
Y_np = np.einsum("uvat,at->uv", windows, K)

# 3. PyTorch: input (batch, channels, H, W), weight (out, in, Kh, Kw)
Xt = torch.tensor(X, dtype=torch.float64).reshape(1, 1, 5, 5)
Kt = torch.tensor(K, dtype=torch.float64).reshape(1, 1, 3, 3)
Y_t = F.conv2d(Xt, Kt)
print("torch output shape:", tuple(Y_t.shape))

print("loops:\n", Y_loop)
print("NumPy equals loops:", np.array_equal(Y_np, Y_loop))
print("torch equals loops:", np.array_equal(Y_t.reshape(3, 3).numpy(), Y_loop.astype(float)))

# the flipped kernel gives a different answer: true convolution
K_flip = K[::-1, ::-1]
print("flipped kernel:\n", K_flip)
Y_flip = np.einsum("uvat,at->uv", windows, K_flip)
print("with flipped kernel:\n", Y_flip)
```
<!-- out:NN13-06 -->
```text
windows.shape: (3, 3, 3, 3)
torch output shape: (1, 1, 3, 3)
loops:
 [[ 1  6  3]
 [ 0 -3  5]
 [ 8 -1  4]]
NumPy equals loops: True
torch equals loops: True
flipped kernel:
 [[ 0  1 -1]
 [ 0  2  0]
 [-1  0  1]]
with flipped kernel:
 [[ 3  4  3]
 [-2  0  6]
 [ 6 -1  5]]
```

- `X = np.array(...)`, `K = np.array(...)`: NumPy arrays of shape (5, 5) and (3, 3).
- Route 1. `X[u:u + 3, v:v + 3]` is a two-dimensional slice: the 3×3 window. `K * X[...]` multiplies entry by entry (not a matrix product). `np.sum` adds the nine products.
- Route 2. `sliding_window_view(X, (3, 3))` returns every 3×3 window without copying data. Its shape is `(3, 3, 3, 3)`: the first two axes say which window (u, v), the last two say where inside the window (a, t). The NumPy 2.5 manual states this rule: "`view.shape = x_shape_trimmed + window_shape`", where the trimmed shape is the input shape "with every entry reduced by one less than the corresponding window size": `5 − (3−1) = 3`.
- `np.einsum("uvat,at->uv", windows, K)`: the string names the axes. `windows` has axes u, v, a, t; `K` has axes a, t; the output keeps u, v. Letters that do not appear after `->` are summed. Say "for each u, v: sum over a and t of windows times K". This is the formula written as one call. `np.einsum` is NumPy's function for "multiply these arrays entry by entry along matching letters, then add over the letters that are dropped"; if it is new to you, read the call as the four nested loops of the previous snippet.
- Route 3. `torch.tensor(X, dtype=torch.float64).reshape(1, 1, 5, 5)`: PyTorch needs (batch, channels, height, width). The two leading ones say "one image, one channel". The kernel is reshaped to (1, 1, 3, 3): "one output channel, one input channel".
- `F.conv2d(Xt, Kt)` returns shape (1, 1, 3, 3). All three routes give the same nine numbers.
- `K[::-1, ::-1]` reverses the rows and the columns: a rotation by half a turn. Using it gives a different table (`[[3, 4, 3], [-2, 0, 6], [6, -1, 5]]`). That table is the true convolution of section 1, in two dimensions. PyTorch's result equals the unflipped one.

Channels, one step further. Two input channels, one output channel, a 2×2 kernel slice per channel, bias 10.

<!-- run:NN13-07 -->
```python
import torch
import torch.nn.functional as F

# two input channels of 3 x 3, one output channel, kernel 2 x 2 per input channel
X = [[[1, 0, 2], [0, 1, 0], [3, 0, 1]],          # channel 0
     [[0, 2, 0], [1, 1, 1], [0, 0, 2]]]          # channel 1
K = [[[1, 0], [0, 1]],                           # kernel slice that reads channel 0
     [[2, 0], [0, -1]]]                          # kernel slice that reads channel 1
b = 10

Y = [[b, b], [b, b]]                             # every output starts from the bias
for u in range(2):
    for v in range(2):
        for c in range(2):                       # NEW loop: add over input channels
            part = sum(K[c][a][t] * X[c][u + a][v + t] for a in range(2) for t in range(2))
            Y[u][v] += part
            print(f"output ({u},{v}): channel {c} contributes {part}")
print("Y =", Y)

Xt = torch.tensor(X, dtype=torch.float64).reshape(1, 2, 3, 3)      # (batch 1, channels 2, 3, 3)
Kt = torch.tensor(K, dtype=torch.float64).reshape(1, 2, 2, 2)      # (out 1, in 2, 2, 2)
print("torch:", F.conv2d(Xt, Kt, bias=torch.tensor([10.0], dtype=torch.float64)).reshape(2, 2).tolist())
print("parameters: weights", 1 * 2 * 2 * 2, "+ bias", 1)
```
<!-- out:NN13-07 -->
```text
output (0,0): channel 0 contributes 2
output (0,0): channel 1 contributes -1
output (0,1): channel 0 contributes 0
output (0,1): channel 1 contributes 3
output (1,0): channel 0 contributes 0
output (1,0): channel 1 contributes 2
output (1,1): channel 0 contributes 2
output (1,1): channel 1 contributes 0
Y = [[11, 13], [12, 12]]
torch: [[11.0, 13.0], [12.0, 12.0]]
parameters: weights 8 + bias 1
```

- `X` now has three levels: `X[c][i][j]` is channel c, row i, column j. `K[c][a][t]` is the kernel slice for input channel c.
- `Y = [[b, b], [b, b]]`: each output starts from the bias. The bias is added once per output, not once per channel and not once per tap.
- `for c in range(2):` is the new loop. `part` is the 2×2 window product for one channel; `Y[u][v] += part` adds the channels together.
- Check `Y[0][0]` by hand: channel 0 gives `1·1 + 0·0 + 0·0 + 1·1 = 2`; channel 1 gives `2·0 + 0·2 + 0·1 + (−1)·1 = −1`; with the bias, `10 + 2 − 1 = 11`.
- `Xt` has shape (1, 2, 3, 3) and `Kt` has shape (1, 2, 2, 2). PyTorch returns the same table.

**By hand, every step.** Trace a group index with `C = 4`, `O = 4`, `G = 2` and output channel `o = 3`. Groups divide both channel counts.

1. Inputs per group: `Cg = C/G = 4/2 = 2`.
2. Outputs per group: `Og = O/G = 4/2 = 2`.
3. Output 3 belongs to group `g = floor(o/Og) = floor(3/2) = 1`.
4. That group's first input channel is `g·Cg = 1·2 = 2`.
5. The local input index c runs through 0 and 1. Convert each to a full input index: `2 + 0 = 2`, then `2 + 1 = 3`.
6. Thus output channel 3 reads input channels 2 and 3, not 0 and 1. `K[3,0,a,t]` multiplies input channel 2; local kernel index 0 does not mean full input channel 0. Output channels 0 and 1 instead belong to group 0 and read inputs 0 and 1. The loop below checks every output channel.

**Say it aloud.** "O g is the number of outputs per group; floor-dividing o by O g selects the group. Multiply that group by C g to find its first input, then add the local input index."

**In Python, line by line.** Plain integer arithmetic traces the channel choices without any spatial calculation.

<!-- run:NN13-26 -->
```python
C, O, G = 4, 4, 2
Cg, Og = C // G, O // G
print("input channels per group:", Cg, "output channels per group:", Og)
for o in range(O):
    g = o // Og
    inputs = [g * Cg + c for c in range(Cg)]
    print(f"output {o}: group {g}, input channels {inputs}")
```
<!-- out:NN13-26 -->
```text
input channels per group: 2 output channels per group: 2
output 0: group 0, input channels [0, 1]
output 1: group 0, input channels [0, 1]
output 2: group 1, input channels [2, 3]
output 3: group 1, input channels [2, 3]
```

- `C, O, G` set the input, output and group counts. `Cg, Og` divide the channels into equal groups.
- `for o in range(O)` visits output channels 0 through 3. `g = o // Og` selects the group by floor division.
- `inputs` lists `g * Cg + c` for each local input index c. `print` shows the full channel indices; no batch index changes.

**Common mistake.** Passing tables with the wrong number of axes to `F.conv2d`.

<!-- run:NN13-08 -->
```python
import numpy as np
import torch
import torch.nn.functional as F

X = torch.arange(25.0).reshape(5, 5)
K = torch.ones(3, 3)
try:
    F.conv2d(X, K)                                  # shapes (5, 5) and (3, 3): axes are missing
except RuntimeError as e:
    print("RuntimeError:", str(e).splitlines()[0])

Y = F.conv2d(X.reshape(1, 1, 5, 5), K.reshape(1, 1, 3, 3))
print("after adding the two leading axes:", tuple(Y.shape))
print("as a plain 3 x 3 table:", Y.reshape(3, 3).tolist())
```
<!-- out:NN13-08 -->
```text
RuntimeError: Expected 3D (unbatched) or 4D (batched) input to conv2d, but got input of size: [5, 5]
after adding the two leading axes: (1, 1, 3, 3)
as a plain 3 x 3 table: [[54.0, 63.0, 72.0], [99.0, 108.0, 117.0], [144.0, 153.0, 162.0]]
```

The wrong move: an image is a table, a kernel is a table, so pass `(5, 5)` and `(3, 3)`. The error message says what the function expects: a 4D input (batched) or 3D (one image with a channel axis). How to notice: read the shape in the message, `[5, 5]`, and compare with (batch, channels, height, width). The repair: add the two leading axes with `reshape(1, 1, 5, 5)`, and give the kernel its (out, in, Kh, Kw) shape. A related silent error has no message: an image stored as (height, width, channels), as many image files are, passed where (channels, height, width) is expected. The call can succeed with the axes misread. Print shapes and say each axis by name before the first call.

**Say it aloud.** The parameter count `O·Cg·Kh·Kw + O`: "O times C g times K h times K w, plus O". By meaning: "each output channel owns one small kernel for each input channel it reads, and one bias". Say "this layer has ten parameters" for the number of trainable numbers. Do not say "ten connections": a connection is one use of a parameter, and there are many more uses than parameters.

**How to think about it.**

1. What is a parameter? One trainable number that the optimizer changes. What is a use? One place in the forward computation where that number multiplies something.
2. In a dense layer (chapter NN09) every (input, output) pair has its own weight. For one sample each weight is used once. Across B samples each weight is used B times: I inputs and J outputs give `I·J` weights and `B·I·J` weight uses. For example, one weight `w = 2` applied to the batch `(1, 3)` gives outputs `(2, 6)`: one parameter, two uses.
3. In a convolution layer one kernel entry is also reused across spatial output positions. It has `B·Ho·Wo` uses across a batch. That spatial reuse is the extra **weight sharing** compared with a dense layer applied once per sample.
4. Which sizes does the parameter count depend on? Only channels and kernel size. Not on the image height or width, and not on the batch size. A convolution layer built for 32×32 images runs unchanged on 64×64 images. A dense layer does not.
5. What is given up? Freedom. The layer must respond to a pattern in the same way wherever it appears. That is an assumption about the data, called an **inductive bias**: a preference built into the model before it sees data.
6. What is it not saying? Equal values do not make weights shared. Two separate parameters that happen to hold the same number are still two parameters; the optimizer can move them apart.

**By hand, every step.** Count both layers for our case: input 5×5 with one channel, output 3×3 with one channel.

1. Convolution weights: the kernel is 3×3, so `3·3 = 9` weights.
2. Convolution bias: one output channel, so 1 bias.
3. Convolution total: `9 + 1 = 10` parameters.
4. Uses of the weights in one forward pass: 9 windows, 9 kernel entries each: `9·9 = 81` multiplications. Each weight is used 9 times.
5. Dense layer inputs: flatten the image: `5·5 = 25` numbers.
6. Dense layer outputs: flatten the output: `3·3 = 9` numbers.
7. Dense weights: one per (input, output) pair: `25·9 = 225`.
8. Dense biases: one per output: 9.
9. Dense total: `225 + 9 = 234` parameters.
10. Ratio: `234/10 = 23.4`. The dense layer has more than twenty times the parameters for the same input and output sizes.
11. See the convolution as a special dense layer. Each of the 9 outputs reads 9 of the 25 pixels, so `9·9 = 81` of the 225 dense weights are in use and the other `225 − 81 = 144` are fixed at zero. The 81 in-use weights are tied in 9 groups of 9 equal values. Tie the 9 output biases to one scalar too. Untied biases would leave `9 + 9 = 18` parameters; tying them leaves `9 + 1 = 10`. On a zero image, every convolution output must equal that same bias. "For these shapes, a convolution is a dense layer with the non-window weights fixed at zero, the remaining weights tied by kernel offset, and the output biases tied together."

A larger ungrouped case: 3 input channels, 16 output channels, kernel 3×3, stride 1, dilation 1, on a 32×32 image with padding 1 (so the output is also 32×32).

1. Weights: `O·C·Kh·Kw = 16·3·3·3`. `16·3 = 48`; `48·9 = 432`.
2. Biases: 16. Total: `432 + 16 = 448`.
3. Dense layer on the same sizes. Inputs: `3·32·32 = 3·1024 = 3072`. Outputs: `16·32·32 = 16·1024 = 16384`.
4. Dense weights: `3072·16384 = 50,331,648`. Biases: 16,384. Total: `50,348,032`.
5. The convolution uses 448 parameters where the dense layer uses about fifty million.

The first layer of LeNet-5 as a check from the literature. LeCun, Bottou, Bengio and Haffner (1998), section II.B, write: "Layer C1 is a convolutional layer with 6 feature maps. Each unit in each feature map is connected to a 5x5 neighborhood in the input. The size of the feature maps is 28x28 [...] C1 contains 156 trainable parameters, and 122,304 connections."

1. Output side: input 32, kernel 5, no padding: `32 − 5 + 1 = 28`. Agrees with "28x28".
2. Parameters: 6 maps, each with `5·5 = 25` weights and 1 bias: `6·26 = 156`. Agrees.
3. Connections (uses, counting the bias): `6·28·28·26`. `28·28 = 784`; `784·26 = 20,384`; `20,384·6 = 122,304`. Agrees.
4. The same paper, section II.A, says of the whole network: "The network in figure 2 contains 340,908 connections, but only 60,000 trainable free parameters because of the weight sharing."

**Picture.** Two small networks from seven inputs to five outputs. On the left, the dense layer: 35 grey lines, each one a different weight. On the right, the convolution layer: 15 lines in three styles (solid blue, dashed orange, dotted green). All lines of one style are the same parameter, used five times. Look at one output on the right, say y2: it has one line of each style, going to x2, x3, x4. Then look at one style, say the dashed one: it goes straight up from x1, x2, x3, x4, x5. The picture draws weights only; the convolution also shares one bias across these outputs.

![Left: seven inputs joined to five outputs by thirty-five grey lines. Right: each output joined to three neighbouring inputs by a solid, a dashed and a dotted line, fifteen lines in three repeated styles](../../figures/NN13_weight_sharing.png)

**In Python, line by line.**

<!-- run:NN13-09 -->
```python
import torch

# one image of 5 x 5 pixels, one channel in, one channel out, kernel 3 x 3
H = W = 5
Kh = Kw = 3
Ho, Wo = H - Kh + 1, W - Kw + 1

conv_weights = Kh * Kw                  # nine numbers, used at every position
conv_bias = 1
dense_inputs = H * W                    # 25 pixels, flattened
dense_outputs = Ho * Wo                 # 9 outputs, flattened
dense_weights = dense_inputs * dense_outputs
dense_bias = dense_outputs
print("conv : weights", conv_weights, "+ bias", conv_bias, "=", conv_weights + conv_bias)
print("dense: weights", dense_weights, "+ bias", dense_bias, "=", dense_weights + dense_bias)
print("uses of kernel weights in one forward pass:", Ho * Wo * Kh * Kw)

conv = torch.nn.Conv2d(1, 1, kernel_size=3)
dense = torch.nn.Linear(25, 9)
print("torch Conv2d parameters:", sum(p.numel() for p in conv.parameters()))
print("torch Linear parameters:", sum(p.numel() for p in dense.parameters()))

# the same count for a larger case: 3 input channels, 16 output channels, 3 x 3, image 32 x 32, padding 1
C, O, k, side = 3, 16, 3, 32
print("conv 3->16, 3x3:", O * C * k * k + O,
      " torch:", sum(p.numel() for p in torch.nn.Conv2d(C, O, k, padding=1).parameters()))
print("dense, same input and output sizes:", (C * side * side) * (O * side * side) + O * side * side)

# the first layer of LeNet-5: 6 maps, 5 x 5 kernels, 32 x 32 input, 28 x 28 output
print("LeNet-5 C1 parameters:", 6 * (5 * 5 + 1), " connections:", 6 * 28 * 28 * (5 * 5 + 1))
```
<!-- out:NN13-09 -->
```text
conv : weights 9 + bias 1 = 10
dense: weights 225 + bias 9 = 234
uses of kernel weights in one forward pass: 81
torch Conv2d parameters: 10
torch Linear parameters: 234
conv 3->16, 3x3: 448  torch: 448
dense, same input and output sizes: 50348032
LeNet-5 C1 parameters: 156  connections: 122304
```

- The first block repeats the hand count with names: `conv_weights = Kh * Kw` is 9; `dense_weights = dense_inputs * dense_outputs` is `25·9 = 225`.
- `Ho * Wo * Kh * Kw` is 81: the number of uses of kernel weights in one forward pass (the section's multiply-add count with `B = O = Cg = 1`).
- `torch.nn.Conv2d(1, 1, kernel_size=3)` builds a layer with 1 input channel and 1 output channel. `conv.parameters()` yields its weight tensor (shape (1, 1, 3, 3)) and its bias (shape (1,)). `p.numel()` is the number of entries of a tensor; the sum is 10.
- `torch.nn.Linear(25, 9)` is a dense layer from 25 inputs to 9 outputs: `225 + 9 = 234`.
- The second block counts the larger case both ways and prints 448 and 50348032.
- The last line recomputes LeNet-5's C1: 156 parameters and 122304 connections, the two numbers quoted from the paper.

**Why a researcher cares.** Parameter count, compute and data need are three different budgets, and weight sharing moves them differently. It cuts parameters by orders of magnitude; it does not cut the multiply-adds per output; and it applies the same local detector at every position. The output still records where each response occurred; a later readout decides whether to keep that information. LeCun et al. (1998, section II.A) name the three ideas together: "Convolutional Networks combine three architectural ideas to ensure some degree of shift, scale, and distortion invariance: local receptive fields, shared weights (or weight replication), and spatial or temporal sub-sampling." The main tutorial measures what the assumption is worth: in [chapter 26, section 26.7](../../../tutorial/26_beyond_text.md#267-little-data-the-inductive-bias-story-measured), with only 1,000 training images a small CNN reaches 95.87% test accuracy and a Vision Transformer 82.66%, and the gap shrinks with more data. A Transformer shares weights too, across positions of a sequence: the same attention and feed-forward weights are applied at every token. When you read a paper's parameter table, ask for each layer: how many parameters, how many uses of each, and which symmetry of the data does the sharing assume? The investigation at the end compares two whole models on a small problem. Their differences include sharing, locality and readout; it does not measure sharing alone.

## 4. Derive every reverse contribution

Choose a scalar objective Psi and let `Delta[n,o,u,v]=partial Psi/partial Y[n,o,u,v]`. For an isolated probe use `Psi=sum Delta*Y` with a fixed supplied Delta. For a larger network, Delta arrives from later operations. The layer does not choose a loss denominator on its own.

Vary input, kernel and bias while holding shape/index choices fixed:

```text
delta Y[n,o,u,v] = delta b[o] + sum_{c,a,t} (
    delta K[o,c,a,t]*X_tilde[n,g*Cg+c,i,j]
  + K[o,c,a,t]*delta X_tilde[n,g*Cg+c,i,j]).
delta Psi = sum_{n,o,u,v} Delta[n,o,u,v]*delta Y[n,o,u,v].
```

Collecting independent parameter coefficients yields

```text
db[o] = sum_{n,u,v} Delta[n,o,u,v],
dK[o,c,a,t] = sum_{n,u,v}
    Delta[n,o,u,v]*X_tilde[n,g*Cg+c,i,j].
```

For dX, it is clearer to specify a scatter-add loop than solve index congruences. Initialize exact-shape dX,dK,db to zero. For every output and connected tap, compute i,j from the original forward metadata. When i,j are real input coordinates, add

```text
dX[n,g*Cg+c,i,j] += Delta[n,o,u,v]*K[o,c,a,t].
```

The kernel derivative at that tap adds Delta times the real input value; padded taps add zero. The bias contribution is once per output, outside the tap loop. Summing bias inside that loop would multiply db by Cg*Kh*Kw. Assigning dX rather than adding loses overlaps and other output-channel routes. Assigning dK loses spatial and sample sharing. A zero-valued input can have a nonzero input derivative because that derivative multiplies K, not X.

This derivation covers full batch/channel/spatial reuse. If Psi is a mean, its 1/count appears in Delta at the objective. Applying another mean in db or dK is a different function's derivative. Shared kernels across two deliberate layer calls receive both calls' dK contributions; unrelated equal-valued kernels do not.

**Example 1** gives dX=(2,3,-4,1), dK=(2,4), db=2 for Delta=(1,2,-1). **Example 5** supplies every two-dimensional gradient. Their signed seeds reveal lost routes that an all-ones check can hide. [Exercise 24](convolution_mechanisms/EXERCISES.md) asks for an independent reconstruction and its wrong-rule witnesses.

### Step by step: the gradient of a shared kernel, derived on the small case and checked

This part derives the three reverse rules of the section (`dK`, `db`, `dX`) on the one-dimensional example, where every term can be written out. It then checks the kernel rule in two independent ways: by finite differences and by PyTorch's automatic differentiation.

Words used. A **scalar objective** `Ψ` ("psi") is one number computed from the outputs; in training it is the loss. The **seed** or **output adjoint** `Δ[u]` ("delta at u") is the derivative of Ψ with respect to output `y[u]`: how much Ψ changes per unit change of that output. Chapter NN06 introduced both. In this part Δ is given, as if a later layer had sent it back. The example seed is `Δ = (1, −1, 2, 0, 1)`: it has both signs and a zero, which helps expose errors that a constant seed can hide. No single seed rules out every wrong rule.

**Say it aloud.**

- `Δ[u] = ∂Ψ/∂y[u]`: "delta at u is the partial derivative of psi with respect to y at u". By meaning: "how strongly the objective reacts to output u".
- `dk[a] = Σ_u Δ[u]·x[u+a]`: "d k at a equals the sum over u of delta at u times x at u plus a". By meaning: "for kernel entry a, go through every window; in each one, take the input value that this entry was multiplied by, weight it by that window's seed, and add".
- `db = Σ_u Δ[u]`: "d b equals the sum of the seeds". The bias was added to every output with coefficient 1.
- `dx[u+a] += Δ[u]·k[a]`: "add delta at u times k at a into d x at position u plus a". The sign `+=` is read "plus-equals" or "add into".
- Do not say "the gradient of the kernel at window u". The kernel has one gradient entry per kernel entry. Window contributions are added; they do not make a new axis.
- `dk` here means the array of partial derivatives `∂Ψ/∂k[a]`, in the chapter's notation. It is not a small change of k; the chapter writes a small change as `delta k`.

**How to think about it.**

1. What kind of object is `dk`? An array with the same shape as k: one number per kernel entry. Likewise `dx` has the shape of x and `db` is one number.
2. What question does `dk[a]` answer? "If I increase kernel entry a by a small amount and change nothing else, by how much per unit does Ψ change?"
3. Where does kernel entry a appear in the computation? In every window, once. So a change of `k[a]` changes every output, and Ψ feels all of those changes together. The total effect is the sum of the separate effects. This is the multivariable chain rule of lesson 046 with one shared input.
4. What multiplies `k[a]` in window u? The input value `x[u+a]`. So the effect on `y[u]` per unit of `k[a]` is `x[u+a]`, and the effect on Ψ through that output is `Δ[u]·x[u+a]`.
5. What about `dx`? Turn the question around: input entry `x[i]` appears in every window that covers position i, each time multiplied by a different kernel entry. Each appearance sends back `Δ[u]·k[a]`. Appearances add.
6. What is fixed? The index pattern (which tap meets which input in which window). The reverse pass uses the same pattern as the forward pass, with the roles of "multiplied by" swapped.
7. What is it not saying? The rule contains no division by the number of windows. If the objective is a mean, the `1/count` is already inside Δ.

**By hand, every step.** `x = (1, 2, 0, −1, 3, 1, 2)`, `k = (2, −1, 1)`, `b = 0`, `y = (0, 3, 4, −4, 7)` from section 1, `Δ = (1, −1, 2, 0, 1)`, and `Ψ = Σ_u Δ[u]·y[u]`.

The value of Ψ.

1. `Ψ = 1·0 + (−1)·3 + 2·4 + 0·(−4) + 1·7`.
2. `= 0 − 3 + 8 + 0 + 7 = 12`.

Deriving `dk`. What is to be shown: a formula for `∂Ψ/∂k[a]`. What may be assumed: the forward formula and the rules for differentiating sums and products by a constant.

1. Write every output with the kernel entries as letters: `y[u] = k0·x[u] + k1·x[u+1] + k2·x[u+2] + b`. (Forward formula, `M = 3`.)
2. Substitute into Ψ: `Ψ = Σ_u Δ[u]·(k0·x[u] + k1·x[u+1] + k2·x[u+2] + b)`. (Definition of Ψ.)
3. Multiply out each term: `Ψ = Σ_u (Δ[u]·x[u]·k0 + Δ[u]·x[u+1]·k1 + Δ[u]·x[u+2]·k2 + Δ[u]·b)`. (Distributive law.)
4. Regroup the finite sum by kernel entry: `Ψ = k0·(Σ_u Δ[u]x[u]) + k1·(Σ_u Δ[u]x[u+1]) + k2·(Σ_u Δ[u]x[u+2]) + b·(Σ_u Δ[u])`. (Reorder a finite sum; take the common factor out.)
5. Now Ψ has the form `k0·A0 + k1·A1 + k2·A2 + b·A3`, where the A's do not contain k or b. The derivative of `k0·A0` with respect to `k0` is `A0`, and the other terms do not contain `k0`. (Derivative of a constant times a variable.)
6. Therefore `dk[0] = Σ_u Δ[u]·x[u]`, `dk[1] = Σ_u Δ[u]·x[u+1]`, `dk[2] = Σ_u Δ[u]·x[u+2]`: in one line, `dk[a] = Σ_u Δ[u]·x[u+a]`. And `db = Σ_u Δ[u]`.

The numbers.

1. `dk[0] = Δ0·x0 + Δ1·x1 + Δ2·x2 + Δ3·x3 + Δ4·x4 = 1·1 + (−1)·2 + 2·0 + 0·(−1) + 1·3`.
2. `= 1 − 2 + 0 + 0 + 3 = 2`.
3. `dk[1] = Δ0·x1 + Δ1·x2 + Δ2·x3 + Δ3·x4 + Δ4·x5 = 1·2 + (−1)·0 + 2·(−1) + 0·3 + 1·1`.
4. `= 2 + 0 − 2 + 0 + 1 = 1`.
5. `dk[2] = Δ0·x2 + Δ1·x3 + Δ2·x4 + Δ3·x5 + Δ4·x6 = 1·0 + (−1)·(−1) + 2·3 + 0·1 + 1·2`.
6. `= 0 + 1 + 6 + 0 + 2 = 9`.
7. `db = 1 − 1 + 2 + 0 + 1 = 3`.
8. Result: `dk = (2, 1, 9)`, `db = 3`.

Check 1, by changing the kernel by hand. Ψ is a straight-line function of `k0` (step 4 above), so a change of `k0` by any amount h changes Ψ by exactly `h·dk[0]`.

1. Change `k0` from 2 to 3 (`h = 1`). Each output gains `1·x[u]`: `y` becomes `(0+1, 3+2, 4+0, −4−1, 7+3) = (1, 5, 4, −5, 10)`.
2. New Ψ: `1·1 + (−1)·5 + 2·4 + 0·(−5) + 1·10 = 1 − 5 + 8 + 0 + 10 = 14`.
3. Change of Ψ: `14 − 12 = 2`. That equals `dk[0] = 2`.

Check 2, by a different identity. With `b = 0`, step 4 says `Ψ = k0·dk[0] + k1·dk[1] + k2·dk[2]`: `2·2 + (−1)·1 + 1·9 = 4 − 1 + 9 = 12`. That is Ψ.

Deriving `dx` as a scatter-add. Start with `dx = (0, 0, 0, 0, 0, 0, 0)`. For every window u and tap a, the forward pass computed `k[a]·x[u+a]`; so add `Δ[u]·k[a]` into `dx[u+a]`.

| Window u | Seed Δ[u] | Adds `Δ[u]·k[0]` into | Adds `Δ[u]·k[1]` into | Adds `Δ[u]·k[2]` into |
| --- | --- | --- | --- | --- |
| 0 | 1 | `dx[0]`: 1·2 = 2 | `dx[1]`: 1·(−1) = −1 | `dx[2]`: 1·1 = 1 |
| 1 | −1 | `dx[1]`: −1·2 = −2 | `dx[2]`: −1·(−1) = 1 | `dx[3]`: −1·1 = −1 |
| 2 | 2 | `dx[2]`: 2·2 = 4 | `dx[3]`: 2·(−1) = −2 | `dx[4]`: 2·1 = 2 |
| 3 | 0 | `dx[3]`: 0 | `dx[4]`: 0 | `dx[5]`: 0 |
| 4 | 1 | `dx[4]`: 1·2 = 2 | `dx[5]`: 1·(−1) = −1 | `dx[6]`: 1·1 = 1 |

1. Add what landed on each position. `dx[0] = 2`.
2. `dx[1] = −1 + (−2) = −3`.
3. `dx[2] = 1 + 1 + 4 = 6`.
4. `dx[3] = −1 + (−2) + 0 = −3`.
5. `dx[4] = 2 + 0 + 2 = 4`.
6. `dx[5] = 0 + (−1) = −1`.
7. `dx[6] = 1`.
8. Result: `dx = (2, −3, 6, −3, 4, −1, 1)`.
9. Check: with `b = 0`, Ψ is also a straight-line function of x, so `Ψ = Σ_i x[i]·dx[i] = 1·2 + 2·(−3) + 0·6 + (−1)·(−3) + 3·4 + 1·(−1) + 2·1 = 2 − 6 + 0 + 3 + 12 − 1 + 2 = 12`. Correct.
10. Notice `dx[2] = 6` although `x[2] = 0`. The section says it: an input of value zero can have a derivative that is not zero, because the derivative multiplies k, not x.

The two-dimensional rule has the same form with two window indices and two kernel indices: `dK[a,t] = Σ_{u,v} Δ[u,v]·X[u+a, v+t]`. Problem 6 in "More practice" computes it by hand for the 5×5 image with stride 2.

**In Python, line by line.** The derived rule, then two independent checks.

<!-- run:NN13-10 -->
```python
import torch
import torch.nn.functional as F

x = [1.0, 2.0, 0.0, -1.0, 3.0, 1.0, 2.0]
k = [2.0, -1.0, 1.0]
delta = [1.0, -1.0, 2.0, 0.0, 1.0]      # the seed: d Psi / d y[u], one number per output
L, M = len(x), len(k)
n_out = L - M + 1


def forward(x, k, b=0.0):
    return [b + sum(k[a] * x[u + a] for a in range(M)) for u in range(n_out)]


def psi(x, k, b=0.0):
    """The scalar objective: sum over u of delta[u] * y[u]."""
    y = forward(x, k, b)
    return sum(delta[u] * y[u] for u in range(n_out))


print("y   =", forward(x, k))
print("Psi =", psi(x, k))

# the derived rule: dk[a] = sum over u of delta[u] * x[u + a]
dk = [0.0] * M
for a in range(M):
    for u in range(n_out):
        dk[a] += delta[u] * x[u + a]
        print(f"  dk[{a}] += delta[{u}] * x[{u + a}] = {delta[u]:+.0f} * {x[u + a]:+.0f}   running dk[{a}] = {dk[a]:+.0f}")
print("dk by the rule       :", dk)

# check 1: central finite differences, one kernel entry at a time
h = 1e-3
fd = []
for a in range(M):
    up = list(k)
    down = list(k)
    up[a] += h
    down[a] -= h
    fd.append((psi(x, up) - psi(x, down)) / (2 * h))
print("dk by finite differ. :", [round(v, 6) for v in fd])

# check 2: PyTorch autograd on the same objective
xt = torch.tensor(x, dtype=torch.float64).reshape(1, 1, L)
kt = torch.tensor(k, dtype=torch.float64).reshape(1, 1, M).requires_grad_(True)
dt = torch.tensor(delta, dtype=torch.float64)
(F.conv1d(xt, kt).reshape(-1) * dt).sum().backward()
print("dk by torch autograd :", kt.grad.reshape(-1).tolist())
print("db = sum of delta    :", sum(delta))
```
<!-- out:NN13-10 -->
```text
y   = [0.0, 3.0, 4.0, -4.0, 7.0]
Psi = 12.0
  dk[0] += delta[0] * x[0] = +1 * +1   running dk[0] = +1
  dk[0] += delta[1] * x[1] = -1 * +2   running dk[0] = -1
  dk[0] += delta[2] * x[2] = +2 * +0   running dk[0] = -1
  dk[0] += delta[3] * x[3] = +0 * -1   running dk[0] = -1
  dk[0] += delta[4] * x[4] = +1 * +3   running dk[0] = +2
  dk[1] += delta[0] * x[1] = +1 * +2   running dk[1] = +2
  dk[1] += delta[1] * x[2] = -1 * +0   running dk[1] = +2
  dk[1] += delta[2] * x[3] = +2 * -1   running dk[1] = +0
  dk[1] += delta[3] * x[4] = +0 * +3   running dk[1] = +0
  dk[1] += delta[4] * x[5] = +1 * +1   running dk[1] = +1
  dk[2] += delta[0] * x[2] = +1 * +0   running dk[2] = +0
  dk[2] += delta[1] * x[3] = -1 * -1   running dk[2] = +1
  dk[2] += delta[2] * x[4] = +2 * +3   running dk[2] = +7
  dk[2] += delta[3] * x[5] = +0 * +1   running dk[2] = +7
  dk[2] += delta[4] * x[6] = +1 * +2   running dk[2] = +9
dk by the rule       : [2.0, 1.0, 9.0]
dk by finite differ. : [2.0, 1.0, 9.0]
dk by torch autograd : [2.0, 1.0, 9.0]
db = sum of delta    : 3.0
```

- `x`, `k`, `delta`: Python lists of floats (decimal numbers), because derivatives will be compared to decimals.
- `def forward(x, k, b=0.0):` returns the list of outputs; the inner `sum(...)` is one window's dot product.
- `def psi(x, k, b=0.0):` computes the scalar objective `Σ Δ[u]·y[u]`. The finite-difference check calls this function. The hand-derived rule differentiates the same formula, while the PyTorch check independently builds the objective as `(F.conv1d(xt, kt).reshape(-1) * dt).sum()`. These expressions agree mathematically; the PyTorch check does not call `psi`.
- `dk = [0.0] * M`: the gradient starts at zero. This matters: contributions are added into it.
- The double loop `for a ... for u ...` adds `delta[u] * x[u + a]` into `dk[a]` and prints the running value. Compare the fifteen printed lines with the hand calculation: the five lines for `dk[0]` end at `+2`, those for `dk[1]` at `+1`, those for `dk[2]` at `+9`.
- Finite differences. `h = 1e-3` is the step, one thousandth. `up` and `down` are copies of k with entry a raised and lowered by h. `(psi(x, up) - psi(x, down)) / (2 * h)` is the **central difference** of chapter NN04: "psi at k plus h, minus psi at k minus h, over two h". It uses only forward evaluations, so it checks the reverse computation independently. It does not check whether that forward program computes the intended operation. For `x = (1, 2, 3)`, summing the two outputs of a length-2 cross-correlation gives `Ψ = k0·(1 + 2) + k1·(2 + 3) = 3k0 + 5k1`, with gradient `(3, 5)`. If the forward program reverses the kernel by mistake, its sum is `5k0 + 3k1`. Finite differences and a reverse rule for that wrong operation both give `(5, 3)`. Check the forward result against hand arithmetic as well. The values are rounded to six decimal places for printing.
- PyTorch. `kt = torch.tensor(...).reshape(1, 1, M).requires_grad_(True)` marks the kernel as something to differentiate. `(F.conv1d(xt, kt).reshape(-1) * dt).sum()` is the same Ψ. `.backward()` runs reverse mode. `kt.grad` then holds `dΨ/dk`.
- All three print `[2.0, 1.0, 9.0]`.

The same arrays in two library calls, which shows where the reversed kernel of section 1 naturally appears.

<!-- run:NN13-11 -->
```python
import numpy as np

x = np.array([1, 2, 0, -1, 3, 1, 2])
k = np.array([2, -1, 1])
delta = np.array([1, -1, 2, 0, 1])

dk = np.correlate(x, delta, mode="valid")       # slide the SEED over the input, unflipped
dx = np.convolve(delta, k, mode="full")         # true convolution: the kernel reversed, every overlap kept
print("dk = correlate(x, delta, valid):", dk)
print("dx = convolve(delta, k, full)  :", dx)
print("db = sum(delta)                :", delta.sum())

y = np.correlate(x, k, mode="valid")
print("Psi = sum(delta * y) =", int(delta @ y), "  k . dk =", int(k @ dk), "  x . dx =", int(x @ dx))
```
<!-- out:NN13-11 -->
```text
dk = correlate(x, delta, valid): [2 1 9]
dx = convolve(delta, k, full)  : [ 2 -3  6 -3  4 -1  1]
db = sum(delta)                : 3
Psi = sum(delta * y) = 12   k . dk = 12   x . dx = 12
```

- `np.correlate(x, delta, mode="valid")`: slide the seed over the input without reversing. Compare with the rule `dk[a] = Σ_u Δ[u]·x[u+a]`: it is the forward formula with the seed in the kernel's place. **The kernel gradient is the cross-correlation of the input with the seed.**
- `np.convolve(delta, k, mode="full")`: true convolution (kernel reversed), keeping every partial overlap; the output has `5 + 3 − 1 = 7` entries, the length of x. **The input gradient is the full convolution of the seed with the kernel.** The reversal is not a convention here; it follows from the scatter rule, because the tap that read a position from its left end sends back to that position from the other side.
- The last line prints Ψ three ways: from the outputs, as `k·dk`, and as `x·dx`. All are 12.

**Common mistake.** Writing `=` where the reverse pass needs `+=`.

<!-- run:NN13-12 -->
```python
x = [1.0, 2.0, 0.0, -1.0, 3.0, 1.0, 2.0]
k = [2.0, -1.0, 1.0]
delta = [1.0, -1.0, 2.0, 0.0, 1.0]
L, M = len(x), len(k)
n_out = L - M + 1


def psi(x):
    return sum(delta[u] * sum(k[a] * x[u + a] for a in range(M)) for u in range(n_out))


dx_add = [0.0] * L          # correct: contributions to the same x[i] add
dx_assign = [0.0] * L       # wrong: each use overwrites the last one
for u in range(n_out):
    for a in range(M):
        dx_add[u + a] += delta[u] * k[a]
        dx_assign[u + a] = delta[u] * k[a]

h = 1e-3
fd = []
for i in range(L):
    up = list(x)
    down = list(x)
    up[i] += h
    down[i] -= h
    fd.append(round((psi(up) - psi(down)) / (2 * h), 6))

print("dx with +=          :", dx_add)
print("dx with = (wrong)   :", dx_assign)
print("finite differences  :", fd)
print("uses of each x[i]   :", [sum(1 for u in range(n_out) for a in range(M) if u + a == i) for i in range(L)])
```
<!-- out:NN13-12 -->
```text
dx with +=          : [2.0, -3.0, 6.0, -3.0, 4.0, -1.0, 1.0]
dx with = (wrong)   : [2.0, -2.0, 4.0, 0.0, 2.0, -1.0, 1.0]
finite differences  : [2.0, -3.0, 6.0, -3.0, 4.0, -1.0, 1.0]
uses of each x[i]   : [1, 2, 3, 3, 3, 2, 1]
```

The wrong move: in the scatter loop, `dx_assign[u + a] = delta[u] * k[a]` stores each contribution and overwrites the one before. The result `[2.0, -2.0, 4.0, 0.0, 2.0, -1.0, 1.0]` is wrong at positions 1 to 4. Positions 0, 5 and 6 are right. Why those? The last line counts the uses of each input: `[1, 2, 3, 3, 3, 2, 1]`. Position 0 and position 6 are each used once, so there is nothing to overwrite. Position 5 is used twice, and one of its two contributions is zero because `Δ[3] = 0`: the wrong rule gets it right by accident. How to notice: compare with finite differences (third line), using a seed with mixed signs; the chapter warns that an all-ones seed can hide lost routes. The repair: initialise to zero once, then always `+=`. The same error on the kernel side (`dk[a] = ...`) would keep only the last window's contribution. A second error of the same family: adding the bias contribution inside the tap loop. Then `db` is counted once per tap, `3·3 = 9` here, where the correct value is 3.

**Why a researcher cares.** "The gradient of a shared parameter is the sum of the contributions of all its uses" is one rule with three faces in this course: a kernel used at every position (this chapter), a recurrent matrix used at every time step ([chapter NN14](14_sequence_networks_and_temporal_gradients.md)), and a Transformer whose embedding table is shared with its output layer (the paper's section 3.4; chapter NN14's worked example 8 does the arithmetic). The main tutorial derives the same kernel rule in [Foundations Part 2, section 4](../../../tutorial/00_nn_foundations_2_architectures.md#4-a-convolutional-network-by-hand-one-filter-and-its-reverse); its code is `manual_filter_grad` in `code/nn/nn2.py` (lines 110 to 113), tested against automatic differentiation with a signed seed in `code/nn/test_nn_nn2.py` (the test `test_filter_gradient_signed_seed_and_finite_difference`). Two consequences for research practice. First, more uses add more gradient contributions, but their signs can differ. For a one-tap kernel `w = 1` and squared loss `Ψ = ½Σ(wx − t)²`, the gradient is `Σ(wx − t)x`. One input `x = (1)` with target `t = (0)` gives `1`. Two inputs `x = (1, 1)` with targets `t = (0, 2)` give `1 − 1 = 0`. A larger image with a summed loss need not give a larger gradient. Averaging divides the sum by the chosen number of loss terms; apply that denominator exactly once. It controls the scale without preventing cancellation. Second, when you write a custom layer, test its gradient with a signed, non-constant seed and a non-symmetric input; a test with ones everywhere passes for several wrong rules.

<!-- NN13 mechanism 2: shared contributions and manual reverse, after section 4. -->

## 5. An adjoint has the input shape without recovering the input

With K fixed and bias omitted, the forward map is linear: Y=A_K X. Flattening in a declared order gives a generally rectangular sparse matrix A. Its entries are kernel coefficients wherever an output uses an input. Several occurrences can land on one coefficient if a future boundary rule repeats coordinates. The input reverse is `A^T Delta`, defined by

```text
<Delta,A X> = <A^T Delta,X>.
```

The inner products sum corresponding coordinates. This identity establishes the transpose rule; output enlargement does not establish inversion. A nonzero v with Av=0 cannot be reconstructed from Av. Even if A is invertible, A^T=A^{-1} requires the special orthogonal condition, not mere squareness.

**Example 8:** x=(1,2,3,4), k=(1,1), stride two gives Ax=(3,7). The adjoint sends (p,q) to (p,p,q,q). Thus A^T Ax=(3,3,7,7), not x. A(1,-1,0,0)=0 proves information loss. Input lengths four and five both produce length two; the length-five adjoint additionally has an uncovered zero fifth coordinate. A saved original input shape specifies which space this reverse belongs to.

[ConvTranspose2d](https://docs.pytorch.org/docs/2.14/generated/torch.nn.ConvTranspose2d.html) describes an input-gradient operation and explicitly distinguishes it from an inverse. Its output-padding parameter resolves shape ambiguity, not missing information. Here a conceptual transposed operation takes the exact original input shape and forward indexing metadata. A new trainable transposed layer could introduce its own bias and parameter identity; those are not supplied by the adjoint of an old biased forward. The derivative of `Ax+b` with respect to x is still A.

For symmetric padding in one dimension, the forward output length implies possible input lengths

```text
L = s*(Lo-1) - 2p + E + r,    0<=r<s.
```

The integer remainder r fixes one of the input shapes compatible with that output. This formula follows by reversing the floor inequalities. It says nothing about reconstructing pixel values. Asymmetric padding replaces 2p by pL+pR. The scatter definition remains simpler than guessing a flipped-kernel cropping recipe.

### Step by step: the layer as a matrix, its transpose, and why the transpose is not an inverse

This part slows down the section's Example 8. It writes the strided layer as a matrix A, reads the reverse rule as the transpose of that matrix, checks the defining identity `<Δ, A x> = <Aᵀ Δ, x>` with numbers, and shows with a counterexample that applying the transpose does not give the input back.

Words used. With the kernel fixed and no bias, the layer is a linear map (lesson 023), so it can be written as a matrix A acting on the flattened input. The **transpose** `Aᵀ` swaps rows and columns. The **inner product** `<p, q>` of two arrays of the same shape is the sum of the products of matching entries (the dot product of lesson 022 on the flattened arrays). The **adjoint** of A is the map that can replace A when A is moved to the other side of an inner product; for real arrays and this inner product, it is the transpose. The **nullspace** of A (lesson 025) is the set of inputs that A sends to zero.

**Say it aloud.**

- `Y = A_K X`: "Y equals A sub K applied to X": the layer with kernel K held fixed, seen as one linear map.
- `<Δ, A X> = <Aᵀ Δ, X>`: "the inner product of delta with A X equals the inner product of A transpose delta with X". By meaning: "weighting the outputs by Δ and adding gives the same number as weighting the inputs by `Aᵀ Δ` and adding".
- `Aᵀ Δ`: "A transpose delta". By meaning: "the output-shaped seed, carried back to an input-shaped array". This is the `dX` of section 4.
- Do not say "A transpose undoes A" or "deconvolution inverts the convolution". `A⁻¹` ("A inverse") is a different object, and here it does not exist.

**How to think about it.**

1. What kind of object is A? A matrix with one row per output entry and one column per input entry. Here 2 rows and 4 columns.
2. What is in row u? The kernel entries, placed in the columns that output u reads; zeros elsewhere.
3. What kind of object is `Aᵀ`? A matrix with 4 rows and 2 columns: it takes an output-shaped vector and returns an input-shaped vector. That is the only sense in which it "goes backward".
4. Why is `Aᵀ Δ` the input gradient? Because `Ψ = <Δ, A x>` and, by the identity, `Ψ = <Aᵀ Δ, x>`: the number that multiplies `x[i]` in Ψ is entry i of `Aᵀ Δ`, and that number is the derivative of Ψ with respect to `x[i]`.
5. Can A be inverted? An inverse would need each output to come from one input only. A has 4 columns and rank 2 (lesson 025), so a 2-dimensional set of inputs is sent to zero. Two different inputs with the same output cannot both be recovered.
6. What does the saved input shape do? Output length 2 comes from input length 4 and also from length 5. The shape tells the reverse pass which space to return to. It does not supply the missing values.
7. What is it not saying? It does not say that transposed convolution layers are useless. As trainable layers they increase resolution. They do so with their own learned kernel, not by recovering the old input.

**By hand, every step.** Example 8: `x = (1, 2, 3, 4)`, `k = (1, 1)`, stride 2, no padding, no bias.

1. Output length: `floor((4 − 2)/2) + 1 = 1 + 1 = 2`. Window 0 starts at 0; window 1 starts at 2.
2. `y[0] = 1·x[0] + 1·x[1] = 1 + 2 = 3`. `y[1] = 1·x[2] + 1·x[3] = 3 + 4 = 7`. So `A x = (3, 7)`.
3. Write A. Row 0 has the kernel in columns 0 and 1: `(1, 1, 0, 0)`. Row 1 has it in columns 2 and 3: `(0, 0, 1, 1)`.
4. Write `Aᵀ`: column 0 of `Aᵀ` is row 0 of A. So `Aᵀ` has rows `(1, 0)`, `(1, 0)`, `(0, 1)`, `(0, 1)`.
5. Apply `Aᵀ` to a general `(p, q)`: row by row, `1·p + 0·q = p`; `p`; `0·p + 1·q = q`; `q`. So `Aᵀ (p, q) = (p, p, q, q)`, as the section says.
6. Compare with the scatter rule of section 4: window 0 with seed p adds `p·k[0]` into `dx[0]` and `p·k[1]` into `dx[1]`; window 1 with seed q adds into `dx[2]` and `dx[3]`. The same result: the scatter loop **is** multiplication by `Aᵀ`.
7. Check the identity with `Δ = (5, −2)`. Left side: `<Δ, A x> = 5·3 + (−2)·7 = 15 − 14 = 1`.
8. Right side: `Aᵀ Δ = (5, 5, −2, −2)`; `<Aᵀ Δ, x> = 5·1 + 5·2 + (−2)·3 + (−2)·4 = 5 + 10 − 6 − 8 = 1`. Both sides are 1.
9. Is `Aᵀ` an inverse? `Aᵀ (A x) = Aᵀ (3, 7) = (3, 3, 7, 7)`. The input was `(1, 2, 3, 4)`. Not recovered.
10. Why no map at all can recover it. Take `v = (1, −1, 0, 0)`. `A v = (1 − 1, 0 + 0) = (0, 0)`. Then `A (x + v) = A x + A v = A x`. The inputs `(1, 2, 3, 4)` and `(2, 1, 3, 4)` give the same output `(3, 7)`. Any rule that reads `(3, 7)` must answer the same thing for both.

Why the identity holds in general, slowed down. What is to be shown: `<Δ, A x> = <Aᵀ Δ, x>` for every Δ and x of the right sizes. What may be assumed: the definitions of the matrix product, the transpose and the inner product; finite sums can be reordered.

1. `<Δ, A x> = Σ_u Δ[u]·(A x)[u]`. (Definition of the inner product.)
2. `(A x)[u] = Σ_i A[u,i]·x[i]`. (Definition of the matrix product.)
3. So `<Δ, A x> = Σ_u Σ_i Δ[u]·A[u,i]·x[i]`. (Substitute, distribute.)
4. `= Σ_i (Σ_u A[u,i]·Δ[u])·x[i]`. (Swap the order of two finite sums; take `x[i]` out of the inner sum.)
5. `Σ_u A[u,i]·Δ[u] = Σ_u Aᵀ[i,u]·Δ[u] = (Aᵀ Δ)[i]`. (Definition of the transpose, then of the matrix product.)
6. So `<Δ, A x> = Σ_i (Aᵀ Δ)[i]·x[i] = <Aᵀ Δ, x>`. (Definition of the inner product.)

Step 4 is the same regrouping as in section 4: there by kernel entry, here by input entry.

The shape ambiguity, with the section's formula `L = s·(Lo − 1) − 2p + E + r`, `0 ≤ r < s`. Derive it from the forward size rule before substituting numbers. All lengths and padding are integers, and stride s is positive.

1. Name the numerator `Q = L + pL + pR − E`. The forward rule is `Lo − 1 = floor(Q/s)`.
2. By the definition of floor, `Lo − 1 ≤ Q/s < Lo`.
3. Multiply each part by positive s: `s·(Lo − 1) ≤ Q < s·Lo`.
4. Define the integer remainder `r = Q − s·(Lo − 1)`. Subtraction gives `0 ≤ r < s`.
5. Rearrange: `Q = s·(Lo − 1) + r`. Substitute the definition of Q: `L + pL + pR − E = s·(Lo − 1) + r`.
6. Subtract both paddings and add E: `L = s·(Lo − 1) − pL − pR + E + r`. Equal paddings `pL = pR = p` give the stated `−2p` form. Keep only lengths allowed by the layer's input contract.

Now the example:

1. Here `Lo = 2`, `s = 2`, `p = 0`, `E = 2`: `L = 2·1 − 0 + 2 + r = 4 + r`.
2. r can be 0 or 1. So `L = 4` or `L = 5`. An input of length 5 leaves its last entry unread (the tail of section 2), and its gradient entry is zero.

**In Python, line by line.**

<!-- run:NN13-13 -->
```python
import numpy as np

# Example 8 of the chapter: L = 4, kernel (1, 1), stride 2, no padding, no bias
A = np.array([[1, 1, 0, 0],
              [0, 0, 1, 1]])            # row u holds the kernel at the columns that output u reads
x = np.array([1, 2, 3, 4])
print("A x        =", A @ x)
print("A^T (A x)  =", A.T @ (A @ x), "  (not x)")

delta = np.array([5, -2])               # any output-shaped vector
print("A^T delta  =", A.T @ delta)
print("<delta, A x> =", int(delta @ (A @ x)), "   <A^T delta, x> =", int((A.T @ delta) @ x))

v = np.array([1, -1, 0, 0])             # a direction the layer cannot see
print("A v        =", A @ v)
print("A (x + v)  =", A @ (x + v), "  same output as A x, different input")
print("rank of A  =", np.linalg.matrix_rank(A), " columns =", A.shape[1])
```
<!-- out:NN13-13 -->
```text
A x        = [3 7]
A^T (A x)  = [3 3 7 7]   (not x)
A^T delta  = [ 5  5 -2 -2]
<delta, A x> = 1    <A^T delta, x> = 1
A v        = [0 0]
A (x + v)  = [3 7]   same output as A x, different input
rank of A  = 2  columns = 4
```

- `A = np.array([[1, 1, 0, 0], [0, 0, 1, 1]])`: the matrix of step 3, shape (2, 4).
- `A @ x`: the matrix-vector product; `@` is read "at" or "matmul". It prints `[3 7]`.
- `A.T` is the transpose, shape (4, 2). `A.T @ (A @ x)` prints `[3 3 7 7]`.
- `delta @ (A @ x)` and `(A.T @ delta) @ x` are the two sides of the identity; both print 1. For two one-dimensional arrays, `@` is the dot product.
- `A @ v` prints `[0 0]`: v is in the nullspace. `A @ (x + v)` prints `[3 7]` again.
- `np.linalg.matrix_rank(A)` is 2 and there are 4 columns: `4 − 2 = 2` independent directions are lost (lesson 025).

**Common mistake.** Reading "transposed convolution" or "deconvolution" as "the inverse of convolution".

<!-- run:NN13-14 -->
```python
import torch
import torch.nn.functional as F

k = torch.tensor([1.0, 1.0]).reshape(1, 1, 2)
x = torch.tensor([1.0, 2.0, 3.0, 4.0]).reshape(1, 1, 4)

y = F.conv1d(x, k, stride=2)
back = F.conv_transpose1d(y, k, stride=2)
print("x                         :", x.reshape(-1).tolist())
print("conv1d(x), stride 2       :", y.reshape(-1).tolist())
print("conv_transpose1d of that  :", back.reshape(-1).tolist())

x5 = torch.tensor([1.0, 2.0, 3.0, 4.0, 5.0]).reshape(1, 1, 5)
y5 = F.conv1d(x5, k, stride=2)
print("length-5 input gives      :", y5.reshape(-1).tolist(), " (same length as for the length-4 input)")
print("transpose, default length :", F.conv_transpose1d(y5, k, stride=2).shape[-1])
print("transpose, output_padding=1:", F.conv_transpose1d(y5, k, stride=2, output_padding=1).reshape(-1).tolist())

# the transpose IS the input gradient: compare with autograd
xg = x.clone().requires_grad_(True)
delta = torch.tensor([5.0, -2.0])
(F.conv1d(xg, k, stride=2).reshape(-1) * delta).sum().backward()
print("autograd dX for seed (5, -2)      :", xg.grad.reshape(-1).tolist())
print("conv_transpose1d of seed (5, -2)  :", F.conv_transpose1d(delta.reshape(1, 1, 2), k, stride=2).reshape(-1).tolist())
```
<!-- out:NN13-14 -->
```text
x                         : [1.0, 2.0, 3.0, 4.0]
conv1d(x), stride 2       : [3.0, 7.0]
conv_transpose1d of that  : [3.0, 3.0, 7.0, 7.0]
length-5 input gives      : [3.0, 7.0]  (same length as for the length-4 input)
transpose, default length : 4
transpose, output_padding=1: [3.0, 3.0, 7.0, 7.0, 0.0]
autograd dX for seed (5, -2)      : [5.0, 5.0, -2.0, -2.0]
conv_transpose1d of seed (5, -2)  : [5.0, 5.0, -2.0, -2.0]
```

The wrong move: apply `conv_transpose1d` with the same kernel and expect the input back. The third line shows `[3.0, 3.0, 7.0, 7.0]`, not `[1.0, 2.0, 3.0, 4.0]`. How to notice: run this round trip on a non-constant input. The next three lines show the shape ambiguity: a length-5 input gives the same two outputs; the transposed layer returns length 4 by default and length 5 only when `output_padding=1` is given; the fifth entry is then 0, not 5. The last two lines show what the transposed operation does compute: the same array as the input gradient from automatic differentiation. The PyTorch 2.15 page for [`ConvTranspose2d`](https://docs.pytorch.org/docs/2.15/generated/torch.nn.ConvTranspose2d.html) says so: "This module can be seen as the gradient of Conv2d with respect to its input", and it adds that the layer is also known as a deconvolution "although it is not an actual deconvolution operation as it does not compute a true inverse of convolution". On `output_padding` the page says it "is provided to resolve this ambiguity by effectively increasing the calculated output shape on one side".

**Why a researcher cares.** For a fixed real linear layer `y = A x`, the input reverse is `Aᵀ Δ`. The inner-product identity is a useful numerical check: pick Δ and x, compute both sides, compare. It characterizes the transpose if it holds for **every** compatible pair; a finite set of random probes can miss an error. For example, let `A = I₂` but use the wrong reverse `B = [[3, 0], [−1, 1]]`. With `x = (1, 2)` and `Δ = (1, −1)`, both sides give `−1`: `Δ·Ax = 1 − 2`, and `(BΔ)·x = 3 − 4`. Yet `BΔ = (3, −2)` differs from `AᵀΔ = (1, −1)`. Use several probes and explicit small examples. The test needs no finite differences and can reveal missing overlaps and misplaced kernel entries; it does not by itself check parameter derivatives or the intended forward operation. The main tutorial uses transposed convolutions as trainable upsampling layers in [Foundations Part 2, section 8](../../../tutorial/00_nn_foundations_2_architectures.md#8-transposed-convolutions-and-u-nets). In research, the confusion between adjoint and inverse appears in claims such as "the decoder inverts the encoder" or "this saliency map reconstructs the input": a transposed pass moves sensitivities back to input coordinates and reconstructs nothing that the forward pass discarded.

## 6. Receptive fields, support and translation

In one spatial axis track a nominal span r, neighboring-output spacing j in original-input coordinates, and center c of the first output's span. Start `(r,j,c)=(1,1,0)`. For a layer with effective kernel extent E, stride s and left padding pL,

```text
r_new = r + (E-1)*j,
c_new = c + ((E-1)/2-pL)*j,
j_new = s*j.
```

Use the old j in the first two expressions. The midpoint may be half-integer for even spans. Repeat independently for height and width. These describe the bounding geometric window, not necessarily all used positions, nonzero derivatives or empirical influence. Zero kernel values, dilation holes, groups, max-pool winners and nonlinear zero slopes can remove paths or their current coefficients. Padding contributes constants rather than observed pixels.

**Example 9:** a size-three stride-two no-padding layer followed by size-three stride-one dilation-two no-padding has (r,j,c)=(11,2,5). Enumerating paths gives {0,1,2,4,5,6,8,9,10}, leaving holes at three and seven inside that span. A single size-three dilation-two layer instead reads offsets {0,2,4}; span five does not mean five sampled coordinates.

On the entire integer lattice, unit-stride shared correlation commutes with translation. Define `T_t x[i]=x[i-t]`; then `C(T_t x)[u]=sum_a k[a]x[u+a-t]=(T_t Cx)[u]`. Constant shared bias also commutes on the full lattice. Finite input cropping and boundary extension change the premise. Stride-s sampling aligns naturally with shifts by s times an integer, not arbitrary one-pixel shifts. Neither fact means the output is invariant to translation.

**Example 10** computes a boundary counterexample for a finite same-length correlation, and a stride-two phase counterexample. Matching interior behavior is useful, but it cannot justify a global finite-image equality. Circular boundaries would be another declared mathematical function; reflection/replication have different pullbacks because reused boundary entries acquire additional contributions.

### Step by step: which inputs an output can see, and what happens when the input is shifted

This part slows down two things: the recurrence `(r, j, c)` for the span of inputs that reach one output through several layers, and the translation statement `C(T_t x) = T_t C(x)`, shown by shifting an input and watching the output, with the two places where it fails (borders and stride).

Words used. The **receptive field** of an output is the set of input positions from which a computational path leads to it. Its **span** r is the distance from the first such position to the last, both counted. The **jump** j is how far apart, in input positions, two neighbouring outputs of the current layer sit. A **translation** `T_t` moves every entry t places: `(T_t x)[i] = x[i − t]`. **Equivariant** means: shift the input, and the output shifts in the matching way. **Invariant** means: shift the input, and the output does not change at all.

**Say it aloud.**

- `r_new = r + (E − 1)·j`: "the new span equals the old span plus, E minus one, times the old jump". By meaning: "one more layer with extent E reaches `E − 1` further outputs of the layer below, and each of those is j input positions further".
- `j_new = s·j`: "the new jump is the stride times the old jump". Strides multiply.
- `c_new = c + ((E − 1)/2 − pL)·j`: "the new centre equals the old centre plus, half of the quantity E minus one, minus left padding, times the old jump". By meaning: "find the midpoint of the first window in the previous grid, then convert that offset to input positions".
- `(T_t x)[i] = x[i − t]`: "T sub t of x, at i, equals x at i minus t". By meaning: "the value now at position i is the value that used to be t places to the left": the content moved t places to the right.
- `C(T_t x) = T_t C(x)`: "C of the shifted x equals the shifted C of x". By meaning: "shift then convolve equals convolve then shift".
- Do not say "convolution is translation invariant". The output moves; it does not stay the same. The correct word is equivariant. Invariance appears only after something that discards position, such as taking the maximum over all positions.

**How to think about it.**

1. What kind of object is the triple `(r, j, c)`? Three numbers describing geometry: a length, a spacing and a centre, all in input positions. It says nothing about values.
2. Why track j? Because after a stride-2 layer, neighbouring outputs are 2 input positions apart; a later kernel that reaches "one output further" reaches 2 inputs further.
3. What is the span not? It is not the number of positions used. Dilation and stride leave holes inside the span. And a position inside the receptive field can have zero influence (a zero kernel entry, an inactive ReLU).
4. What does the translation statement need? An input that goes on forever in both directions (the "integer lattice" of the section), stride 1, and the same kernel at every position. Weight sharing is the reason it holds: an unconstrained dense layer is not guaranteed to have this property.
5. What breaks it on a finite input? Borders. A shifted input needs a window that the original output never had, or loses one it had.
6. What breaks it with stride s? The outputs sample every s-th window. A shift by 1 moves the pattern between sample points, and different windows are sampled. Only shifts by a multiple of s map onto output shifts.
7. What is it not saying? It is not a statement about rotations, changes of size or brightness. Only shifts.

**By hand, every step.** First derive the centre update. A previous-layer position q has centre `c + q·j` in input coordinates.

1. The first new window starts at previous-layer position `−pL`. Its first selected centre is `c − pL·j`.
2. Its last kernel tap is `E − 1` positions further. Its centre is `c + (E − 1 − pL)·j`. Dilation can leave gaps between these endpoints.
3. Take their midpoint: `[c − pL·j + c + (E − 1 − pL)·j]/2`.
4. Collect terms: `c + ((E − 1)/2 − pL)·j`. This is `c_new`; left padding shifts the first window to the left, hence the minus sign.
5. Each old receptive field extends `(r − 1)/2` on each side of its centre. Subtract that from the first centre and add it to the last. Their total span, including both endpoints, is `r + (E − 1)·j`.
6. Use the **old** j for both formulas. Then moving the new window by stride s changes its centre by `s·j`, giving `j_new`. At borders, these formulas track the nominal span including padded positions; they do not claim that every position is a real input with nonzero influence.

The receptive field of Example 9: a layer with `M = 3`, stride 2, no padding, then a layer with `M = 3`, stride 1, dilation 2, no padding.

1. Start: `(r, j, c) = (1, 1, 0)`. One input sees itself; neighbours are 1 apart; the first is at position 0.
2. Layer 1: `E = 1·(3−1) + 1 = 3`. `r_new = 1 + (3−1)·1 = 3`. `c_new = 0 + ((3−1)/2 − 0)·1 = 1`. `j_new = 2·1 = 2`. Now `(3, 2, 1)`: each output of layer 1 sees 3 inputs, neighbouring outputs are 2 inputs apart, and the first output is centred on input 1.
3. Layer 2: `E = 2·(3−1) + 1 = 5`. `r_new = 3 + (5−1)·2 = 3 + 8 = 11`. `c_new = 1 + ((5−1)/2 − 0)·2 = 1 + 4 = 5`. `j_new = 1·2 = 2`. Result `(11, 2, 5)`, as the section states. The old j, 2, was used in both formulas.
4. Check by listing the paths. Output 0 of layer 2 reads layer-1 outputs at offsets 0, 2, 4 (dilation 2): outputs 0, 2, 4.
5. Layer-1 output m starts at input `2m` (stride 2) and reads inputs `2m, 2m+1, 2m+2`. For `m = 0`: inputs 0, 1, 2. For `m = 2`: 4, 5, 6. For `m = 4`: 8, 9, 10.
6. Union: `{0, 1, 2, 4, 5, 6, 8, 9, 10}`. First 0, last 10: span `10 − 0 + 1 = 11`. Centre `(0 + 10)/2 = 5`. Both agree with the recurrence.
7. But only 9 positions are used. Inputs 3 and 7 lie inside the span and have no path to the output.

Translation, with numbers. `k = (2, −1, 1)`, `x = (0, 0, 1, 3, 2, 0, 0, 0, 0, 0)` (the pattern 1, 3, 2 with zeros around it), valid windows, stride 1.

1. Outputs of x: window 0 is `(0, 0, 1)`: `0 + 0 + 1 = 1`. Window 1 is `(0, 1, 3)`: `0 − 1 + 3 = 2`. Window 2 is `(1, 3, 2)`: `2 − 3 + 2 = 1`. Window 3 is `(3, 2, 0)`: `6 − 2 + 0 = 4`. Window 4 is `(2, 0, 0)`: `4`. Windows 5, 6, 7 contain only zeros: 0. So `slide(x) = (1, 2, 1, 4, 4, 0, 0, 0)`.
2. Shift x one place to the right: `(0, 0, 0, 1, 3, 2, 0, 0, 0, 0)`.
3. Its outputs: window 0 is `(0, 0, 0)`: 0. Window 1 is `(0, 0, 1)`: 1. Window 2 is `(0, 1, 3)`: 2. Window 3 is `(1, 3, 2)`: 1. Window 4 is `(3, 2, 0)`: 4. Window 5 is `(2, 0, 0)`: 4. Windows 6, 7: 0. So `(0, 1, 2, 1, 4, 4, 0, 0)`.
4. Compare: the same numbers `1, 2, 1, 4, 4`, one place to the right. Window u of the shifted input holds the same three values as window `u − 1` of the original.

Why, in general (the section's one-line proof, slowed down). What may be assumed: x is defined at every integer position; stride 1.

1. `C(T_t x)[u] = Σ_a k[a]·(T_t x)[u + a]`. (Forward formula applied to the shifted input.)
2. `(T_t x)[u + a] = x[u + a − t]`. (Definition of the shift, with `i = u + a`.)
3. So `C(T_t x)[u] = Σ_a k[a]·x[(u − t) + a]`. (Substitute; regroup the index.)
4. The right side is the forward formula at output position `u − t`: it equals `C(x)[u − t]`. (This step uses that the kernel entries `k[a]` do not depend on the position: weight sharing.)
5. `C(x)[u − t] = (T_t C(x))[u]`. (Definition of the shift, applied to the output.)
6. Therefore `C(T_t x)[u] = (T_t C(x))[u]` for every u.

Where it fails: a border. `xb = (1, 3, 2, 0, 0, 0, 0, 0, 0, 0)`: the pattern touches the left end.

1. `slide(xb)`: window 0 is `(1, 3, 2)`: 1. Window 1 is `(3, 2, 0)`: 4. Window 2 is `(2, 0, 0)`: 4. The rest 0. So `(1, 4, 4, 0, 0, 0, 0, 0)`. The windows that gave 1 and 2 in the interior case would start at positions −2 and −1; they do not exist here.
2. Shift that output right by one: `(0, 1, 4, 4, 0, 0, 0, 0)`.
3. Shift the input instead: `(0, 1, 3, 2, 0, ...)`. Its window 0 is `(0, 1, 3)`: `0 − 1 + 3 = 2`. Its outputs: `(2, 1, 4, 4, 0, 0, 0, 0)`.
4. The two differ at position 0: 2 against 0. The shifted input brought a window into view (`(0, 1, 3)`) whose counterpart in the original, the window starting at −1, was outside the finite output. Step 4 of the proof needed `C(x)[u − t]` to exist; here `u − t = −1` does not.

Where it fails: stride 2. Back to the interior x.

1. Stride-2 outputs are windows 0, 2, 4, 6 of the full list `(1, 2, 1, 4, 4, 0, 0, 0)`: `(1, 1, 4, 0)`.
2. For x shifted by 1 the full list is `(0, 1, 2, 1, 4, 4, 0, 0)`; windows 0, 2, 4, 6 give `(0, 2, 4, 0)`.
3. `(0, 2, 4, 0)` is not a shifted copy of `(1, 1, 4, 0)`: the values 2 and 4 are the ones the original sampling skipped (its windows 1 and 3).
4. For x shifted by 2 the full list is `(0, 0, 1, 2, 1, 4, 4, 0)`; windows 0, 2, 4, 6 give `(0, 1, 1, 4)`: the original `(1, 1, 4, 0)` moved one place. An input shift by `s = 2` is an output shift by 1.

**Picture.** Three blocks, one per case. In each block the left side shows the input and the shifted input (orange cells are the pattern), and the right side shows the two outputs to compare (blue cells are non-zero). Block 1: the blue numbers are the same, one cell to the right. Block 2: the cells with a thick purple border differ. Block 3: the two outputs contain different numbers.

![Three blocks of number rows: an interior pattern whose outputs shift with the input, a border pattern whose first outputs differ, and a stride-two case whose outputs contain different numbers](../../figures/NN13_equivariance.png)

**In Python, line by line.**

<!-- run:NN13-15 -->
```python
import numpy as np

k = np.array([2, -1, 1])


def slide(x, stride=1):
    return np.array([int(k @ x[u:u + 3]) for u in range(0, len(x) - 2, stride)])


def shift_right(x, t):
    """Move every entry t places to the right; zeros enter on the left; the last t entries fall off."""
    out = np.zeros_like(x)
    out[t:] = x[:len(x) - t]
    return out


x = np.array([0, 0, 1, 3, 2, 0, 0, 0, 0, 0])        # the pattern 1, 3, 2 sits away from both ends
print("x                 :", x)
print("slide(x)          :", slide(x))
print("slide(shift x, 1) :", slide(shift_right(x, 1)))
print("shift(slide(x), 1):", shift_right(slide(x), 1))
print("equal:", np.array_equal(slide(shift_right(x, 1)), shift_right(slide(x), 1)))

print()
xb = np.array([1, 3, 2, 0, 0, 0, 0, 0, 0, 0])       # now the pattern touches the left border
print("xb                 :", xb)
print("slide(shift xb, 1) :", slide(shift_right(xb, 1)))
print("shift(slide(xb), 1):", shift_right(slide(xb), 1))
print("equal:", np.array_equal(slide(shift_right(xb, 1)), shift_right(slide(xb), 1)))

print()
print("stride 2, x            :", slide(x, 2))
print("stride 2, x shifted 1  :", slide(shift_right(x, 1), 2))
print("stride 2, x shifted 2  :", slide(shift_right(x, 2), 2))
print("shift(stride-2 out, 1) :", shift_right(slide(x, 2), 1))

print()
print("largest output, x          :", slide(x).max())
print("largest output, x shifted 1:", slide(shift_right(x, 1)).max())
```
<!-- out:NN13-15 -->
```text
x                 : [0 0 1 3 2 0 0 0 0 0]
slide(x)          : [1 2 1 4 4 0 0 0]
slide(shift x, 1) : [0 1 2 1 4 4 0 0]
shift(slide(x), 1): [0 1 2 1 4 4 0 0]
equal: True

xb                 : [1 3 2 0 0 0 0 0 0 0]
slide(shift xb, 1) : [2 1 4 4 0 0 0 0]
shift(slide(xb), 1): [0 1 4 4 0 0 0 0]
equal: False

stride 2, x            : [1 1 4 0]
stride 2, x shifted 1  : [0 2 4 0]
stride 2, x shifted 2  : [0 1 1 4]
shift(stride-2 out, 1) : [0 1 1 4]

largest output, x          : 4
largest output, x shifted 1: 4
```

- `def slide(x, stride=1):` computes the valid outputs; `range(0, len(x) - 2, stride)` lists the window starts `0, stride, 2·stride, ...` up to the last start `len(x) − 3`.
- `def shift_right(x, t):` builds a zero array of the same length and copies the first `len(x) − t` entries into positions t and later. Zeros enter on the left; the last t entries are dropped. This is the finite version of `T_t`.
- First block: `slide(shift_right(x, 1))` is "shift, then slide"; `shift_right(slide(x), 1)` is "slide, then shift". `np.array_equal` compares all entries: `True`.
- Second block: the same comparison for `xb`: `False`, and the two printed rows differ in their first entry.
- Third block: the stride-2 outputs for x, for x shifted by 1 and for x shifted by 2, then the stride-2 output of x shifted by one output position. The last two rows are equal; the row for a shift by 1 is not a shift of anything.
- Last block: `.max()` is the largest output. It is 4 before and after the shift. The list of outputs is equivariant; its maximum is invariant (as long as the pattern stays away from the borders).

The receptive field in code: the recurrence, then a direct test of which inputs reach the output.

<!-- run:NN13-16 -->
```python
import numpy as np


def receptive(layers):
    """layers: list of (M, stride, dilation, left padding). Returns (span r, jump j, centre c)."""
    r, j, c = 1, 1, 0.0
    for M, s, d, pL in layers:
        E = d * (M - 1) + 1                 # extent of the kernel's taps
        r_new = r + (E - 1) * j             # uses the OLD jump
        c_new = c + ((E - 1) / 2 - pL) * j  # uses the OLD jump
        j_new = s * j
        print(f"  layer M={M} s={s} d={d} pL={pL}: E={E}  r {r}->{r_new}  c {c}->{c_new}  j {j}->{j_new}")
        r, j, c = r_new, j_new, c_new
    return r, j, c


print("Example 9: size 3 stride 2, then size 3 dilation 2")
print("  (r, j, c) =", receptive([(3, 2, 1, 0), (3, 1, 2, 0)]))


def layer(x, M, s, d):
    E = d * (M - 1) + 1
    return np.array([sum(x[s * u + d * a] for a in range(M)) for u in range((len(x) - E) // s + 1)])


# which inputs can reach output 0? Put a 1 at one input position, zeros elsewhere, and look.
L = 15
reached = []
for i in range(L):
    x = np.zeros(L)
    x[i] = 1.0
    out = layer(layer(x, 3, 2, 1), 3, 1, 2)
    if out[0] != 0:
        reached.append(i)
print("inputs with a path to output 0:", reached)
print("span from first to last:", reached[-1] - reached[0] + 1, " positions used:", len(reached))
```
<!-- out:NN13-16 -->
```text
Example 9: size 3 stride 2, then size 3 dilation 2
  layer M=3 s=2 d=1 pL=0: E=3  r 1->3  c 0.0->1.0  j 1->2
  layer M=3 s=1 d=2 pL=0: E=5  r 3->11  c 1.0->5.0  j 2->2
  (r, j, c) = (11, 2, 5.0)
inputs with a path to output 0: [0, 1, 2, 4, 5, 6, 8, 9, 10]
span from first to last: 11  positions used: 9
```

- `def receptive(layers):` applies the three update lines to each layer `(M, s, d, pL)` and prints every step. Note the order: `r_new` and `c_new` are computed with the old `j`, and only then is `j` replaced.
- `def layer(x, M, s, d):` is a convolution with all kernel entries 1, so that nothing cancels: output u adds the inputs at `s·u + d·a`.
- The probe loop puts a single 1 at input position i, runs both layers and asks whether output 0 changed. The positions for which it did are the true support.
- The result `[0, 1, 2, 4, 5, 6, 8, 9, 10]` has span 11 and 9 members: the recurrence gave the span, and the probe shows the holes.

**Common mistake.** Saying "a CNN is translation invariant" and relying on it. The wrong move: assume that a classifier's output cannot change when the image moves by one pixel. The run above shows the result for the smallest strided layer: the stride-2 output changes from `[1 1 4 0]` to `[0 2 4 0]` under a shift by one. How to notice: test it; shift the input by one position and compare the outputs. The repair is a precise statement: stride-1 convolution on an unbounded input is equivariant; with stride s only shifts by multiples of s map to output shifts; borders break both; invariance needs an operation that discards position, and even a global maximum is invariant only while the pattern stays in view.

**Why a researcher cares.** Equivariance is the reason weight sharing is the right constraint for images and other grid data, and its limits are a research topic of their own: Zhang (2019, "Making Convolutional Networks Shift-Invariant Again") opens with the sentence "Modern convolutional networks are not shift-invariant, as small input shifts or translations can cause drastic changes in the output" and attributes it to strided and pooling layers. The main tutorial states the same theorem with its boundary conditions in [Foundations Part 2, section 2](../../../tutorial/00_nn_foundations_2_architectures.md#2-weight-sharing-translation-equivariance-and-receptive-fields). For Transformers the matching fact is about permutations, not shifts: [chapter 26, section 26.6](../../../tutorial/26_beyond_text.md#266-test-no-positions-means-a-bag-of-patches) shows that a Vision Transformer without position embeddings gives the same output when its patches are shuffled, so a Transformer has to be told about position while a convolution has position built into its windows. The receptive field matters for the same reason path length matters in sequence models (chapter NN14): an output cannot use information to which it has no path, and the paper's Table 1 lists, for convolutions, a maximum path length of `O(log_k(n))` layers with dilation. When a model fails on long-range structure, compute the receptive field before blaming the optimizer.

<!-- NN13 mechanism 3: adjoints, lost directions and receptive fields, after section 6. -->

## 7. Pooling uses the same coordinate map and a different local function

Pooling keeps sample and channel axes, reduces spatial windows, and uses no trainable kernel here. We use the same floor window-start rule; no automatic ceil-mode tail window is added. Every window must contain at least one real input coordinate. The [MaxPool2d documentation](https://docs.pytorch.org/docs/2.14/generated/torch.nn.MaxPool2d.html) specifies negative-infinity boundary padding and has a separately defined ceil-mode rule; those details cannot be replaced by a casual “take the maximum.”

For average pooling with zero boundary extension, choose explicitly between divisor equal to the full number of taps or divisor equal to the number of real sampled entries. With a fixed divisor m_u at output u, each real input use receives `Delta[u]/m_u`. Overlaps add. Out-of-range constants receive no input gradient. The [AvgPool2d documentation](https://docs.pytorch.org/docs/2.14/generated/torch.nn.AvgPool2d.html) exposes whether padding participates in its divisor. Our two local policies name that choice rather than inherit a hidden default.

For max pooling, compare only real input entries; negative-infinity boundary constants cannot win against a finite entry. At a unique maximum, return the upstream adjoint to the winner and zero to other entries, adding when one entry wins multiple windows. At a tie this chapter chooses the first real coordinate in row-major tap order and stores that winner. This is our explicit deterministic branch convention, not a claim about all framework tie policies. The function is generally nondifferentiable at a tie; the chosen reverse is one branch/subgradient choice. A central finite difference there need not match it. A downstream zero multiplier can make a composed objective smooth even though the local maximum has a tie; report the local branch rule and the composed objective separately.

**Example 11** calculates an overlapping average, both padded denominators and a negative-valued max boundary. **Example 12** calculates unique and tied max reverses, then a residual sum using the same adjoint-accumulation principle. A pooling output is not generally invertible: a saved winner permits a chosen scatter, not recovery of every discarded value.

### Step by step: max and average pooling by hand, forward and reverse

This part slows down pooling: the same window rule as convolution with a different function inside each window. It computes 2×2 max pooling and average pooling of a 4×4 table by hand, then their reverse rules, then the tie case that the section treats with care.

Words used. **Pooling** replaces each window by one number. **Max pooling** takes the largest entry of the window. **Average pooling** takes the mean: the sum of the entries divided by a divisor. The **winner** of a max-pool window is the entry that attains the maximum. A **tie** is a window in which two or more entries share the maximum.

The example table and its four windows (size 2, stride 2):

```text
P = [[1, 3, 2, 0],
     [4, 2, 1, 1],
     [0, 1, 5, 2],
     [2, 1, 3, 4]]
```

**Say it aloud.**

- `y[u,v] = max over a, t of P[s·u + a, s·v + t]`: "y at u, v is the maximum, over a and t, of P at s u plus a, s v plus t". By meaning: "the largest value in window (u, v)".
- `y[u,v] = (1/m) Σ_{a,t} P[s·u + a, s·v + t]`: "one over m times the sum over the window". By meaning: "the mean of the window", where m is the divisor (here 4, the number of entries).
- Average-pool reverse, `dP[i,j] += Δ[u,v]/m`: "each entry of the window receives the seed divided by m".
- Max-pool reverse, `dP[winner] += Δ[u,v]`: "the winner receives the whole seed; every other entry of the window receives nothing".
- Do not say "the derivative of max pooling" at a tie without naming the rule. At a tie the function has a kink, and what is returned is a chosen convention.

**How to think about it.**

1. What kind of object is the output? A table with the same batch and channel axes and smaller spatial axes. The count of windows is section 2's formula: `floor((4 − 2)/2) + 1 = 2` per axis.
2. Are there trainable numbers? None. Pooling has settings (window size, stride, padding) and no parameters.
3. What does average pooling compute, in section 3's terms? A cross-correlation with a fixed kernel whose entries are all `1/m`. Its reverse is therefore the scatter rule of section 4 with `k[a] = 1/m`.
4. What does max pooling compute? A choice. For inputs near the current one (and no tie), the output **is** the winner's value, so the output's derivative with respect to the winner is 1 and with respect to every other entry is 0.
5. What must be stored for the reverse pass? For max pooling, which entry won in each window during this forward pass. Choosing the winner again later, from changed values, differentiates a different state.
6. What happens at borders? Convolution pads with zeros. Max pooling must not: a padded zero would beat every negative entry. The PyTorch 2.15 documentation of [`MaxPool2d`](https://docs.pytorch.org/docs/2.15/generated/torch.nn.MaxPool2d.html) says: "If padding is non-zero, then the input is implicitly padded with negative infinity on both sides". For average pooling the question is whether padded zeros count in the divisor; the [`AvgPool2d`](https://docs.pytorch.org/docs/2.15/generated/torch.nn.AvgPool2d.html) page documents the option `count_include_pad`: "when True, will include the zero-padding in the averaging calculation".
7. What is it not saying? Pooling does not make a network invariant to shifts. It makes some small shifts leave the output unchanged and others not (shown below).

**By hand, every step.** Forward, window by window. Window (u, v) covers rows `2u, 2u+1` and columns `2v, 2v+1`.

1. Window (0, 0): rows 0 and 1, columns 0 and 1: entries `1, 3, 4, 2`. Maximum: compare 1 and 3, keep 3; compare 3 and 4, keep 4; compare 4 and 2, keep 4. Max = 4, at row 1, column 0. Sum: `1 + 3 = 4`, `4 + 4 = 8`, `8 + 2 = 10`. Average: `10/4 = 2.5`.
2. Window (0, 1): rows 0 and 1, columns 2 and 3: entries `2, 0, 1, 1`. Max = 2, at row 0, column 2. Sum = 4. Average = 1.
3. Window (1, 0): rows 2 and 3, columns 0 and 1: entries `0, 1, 2, 1`. Max = 2, at row 3, column 0. Sum = 4. Average = 1.
4. Window (1, 1): rows 2 and 3, columns 2 and 3: entries `5, 2, 3, 4`. Max = 5, at row 2, column 2. Sum = 14. Average = `14/4 = 3.5`.
5. Max pool: `[[4, 2], [2, 5]]`. Average pool: `[[2.5, 1], [1, 3.5]]`.
6. Check the average by a different route: the mean of all four averages must equal the mean of all sixteen entries, because the windows do not overlap and have equal size. Sum of all entries: `10 + 4 + 4 + 14 = 32`; mean `32/16 = 2`. Mean of the averages: `(2.5 + 1 + 1 + 3.5)/4 = 8/4 = 2`. Equal.

Reverse, with the seed `Δ = [[10, 20], [30, 40]]` (one number per output).

1. Average pool: each of the four entries of window (u, v) receives `Δ[u,v]/4`. Window (0, 0): `10/4 = 2.5` to each of its four entries. Window (0, 1): `20/4 = 5`. Window (1, 0): `30/4 = 7.5`. Window (1, 1): `40/4 = 10`.
2. Result: rows `(2.5, 2.5, 5, 5)`, `(2.5, 2.5, 5, 5)`, `(7.5, 7.5, 10, 10)`, `(7.5, 7.5, 10, 10)`.
3. Check: the gradient entries must add up to the sum of the seeds, because each window hands out exactly its seed. `4·2.5 + 4·5 + 4·7.5 + 4·10 = 10 + 20 + 30 + 40 = 100`. Correct.
4. Max pool: the winner of window (0, 0) is at (1, 0): it receives 10. The winner of (0, 1) is at (0, 2): 20. The winner of (1, 0) is at (3, 0): 30. The winner of (1, 1) is at (2, 2): 40. All other entries receive 0.
5. Result: rows `(0, 0, 20, 0)`, `(10, 0, 0, 0)`, `(0, 0, 40, 0)`, `(30, 0, 0, 0)`.
6. Check by a nudge: raise `P[1][0]` from 4 to 4.1. Window (0, 0) now has maximum 4.1; the output rose by 0.1; `Ψ = Σ Δ·y` rose by `10·0.1 = 1`, which is `0.1 × 10`: derivative 10. Raise `P[0][0]` from 1 to 1.1 instead: the maximum of window (0, 0) is still 4, nothing changes: derivative 0.

A tie. Window `[[5, 1], [2, 5]]`: the maximum 5 appears at (0, 0) and at (1, 1).

1. Raise the entry at (0, 0) by a small h: the maximum becomes `5 + h`. The output rises at rate 1.
2. Lower it by h: the maximum stays 5, held by the other 5. The output changes at rate 0.
3. The rate from the right is 1 and from the left is 0: the function has a kink there and no derivative, because a derivative exists only when the rates from both sides agree.
4. The chapter's convention: send the whole seed to the first maximum in row-major order (row by row, left to right), here (0, 0). This is a choice of one branch. A central finite difference at this point gives `((5 + h) − 5)/(2h) = 1/2`, which matches neither branch.

**Picture.** Four panels. Panel 1: the 4×4 input; each of the four windows has its own tint and hatch pattern, and the circled bold number in each window is its maximum. Panels 2 and 3: the max-pool and average-pool outputs, tinted like the windows they came from. Panel 4: the max-pool reverse for the seed (10, 20; 30, 40): each seed sits at its window's winner and every other cell holds 0. Check panel 4 against step 5 of the reverse calculation.

![Four panels: a four by four table split into four tinted windows with each maximum circled, the two by two max-pool output, the two by two average-pool output, and a four by four gradient table with the seeds at the winners and zeros elsewhere](../../figures/NN13_pooling.png)

**In Python, line by line.**

<!-- run:NN13-17 -->
```python
import torch
import torch.nn.functional as F

P = [[1, 3, 2, 0],
     [4, 2, 1, 1],
     [0, 1, 5, 2],
     [2, 1, 3, 4]]
size, stride = 2, 2
n = (len(P) - size) // stride + 1           # the same counting rule as for convolution
print("output side:", n)

mx = [[0] * n for _ in range(n)]
av = [[0.0] * n for _ in range(n)]
for u in range(n):
    for v in range(n):
        window = [P[stride * u + a][stride * v + t] for a in range(size) for t in range(size)]
        mx[u][v] = max(window)
        av[u][v] = sum(window) / len(window)
        print(f"(u={u}, v={v}) window {window}  max = {mx[u][v]}  sum = {sum(window)}  average = {av[u][v]}")
print("max pool:", mx)
print("avg pool:", av)

Pt = torch.tensor(P, dtype=torch.float64).reshape(1, 1, 4, 4)
print("torch max_pool2d:", F.max_pool2d(Pt, 2).reshape(2, 2).tolist())
print("torch avg_pool2d:", F.avg_pool2d(Pt, 2).reshape(2, 2).tolist())

# a small shift sometimes changes nothing after pooling, and sometimes changes the output
row = torch.tensor([0.0, 0.0, 5.0, 0.0, 0.0, 0.0]).reshape(1, 1, 6)
for name, r in [("row            ", row), ("row shifted by 1", torch.roll(row, 1, dims=2)), ("row shifted by 2", torch.roll(row, 2, dims=2))]:
    print(name, r.reshape(-1).tolist(), "-> max pool 2:", F.max_pool1d(r, 2).reshape(-1).tolist())
```
<!-- out:NN13-17 -->
```text
output side: 2
(u=0, v=0) window [1, 3, 4, 2]  max = 4  sum = 10  average = 2.5
(u=0, v=1) window [2, 0, 1, 1]  max = 2  sum = 4  average = 1.0
(u=1, v=0) window [0, 1, 2, 1]  max = 2  sum = 4  average = 1.0
(u=1, v=1) window [5, 2, 3, 4]  max = 5  sum = 14  average = 3.5
max pool: [[4, 2], [2, 5]]
avg pool: [[2.5, 1.0], [1.0, 3.5]]
torch max_pool2d: [[4.0, 2.0], [2.0, 5.0]]
torch avg_pool2d: [[2.5, 1.0], [1.0, 3.5]]
row             [0.0, 0.0, 5.0, 0.0, 0.0, 0.0] -> max pool 2: [0.0, 5.0, 0.0]
row shifted by 1 [0.0, 0.0, 0.0, 5.0, 0.0, 0.0] -> max pool 2: [0.0, 5.0, 0.0]
row shifted by 2 [0.0, 0.0, 0.0, 0.0, 5.0, 0.0] -> max pool 2: [0.0, 0.0, 5.0]
```

- `size, stride = 2, 2`: window side and stride. `n = (len(P) - size) // stride + 1` is the output side from section 2's formula: 2.
- `window = [P[stride * u + a][stride * v + t] for a in range(size) for t in range(size)]` lists the four entries of window (u, v) in row-major order.
- `max(window)` is Python's built-in maximum; `sum(window) / len(window)` is the mean.
- The four printed lines repeat steps 1 to 4 of the hand calculation.
- `F.max_pool2d(Pt, 2)` and `F.avg_pool2d(Pt, 2)`: PyTorch's pooling with window 2. The stride was not given: both documentation pages say of `stride`, "Default value is kernel_size", so it is 2.
- The last three lines pool a row of six numbers containing a single 5. Moving the 5 one place (from position 2 to 3) leaves the pooled row `[0, 5, 0]` unchanged, because both positions lie in the same window. Moving it two places changes the pooled row to `[0, 0, 5]`. Pooling absorbs some shifts and passes others on.

The reverse rules and the tie.

<!-- run:NN13-18 -->
```python
import torch
import torch.nn.functional as F

P = [[1, 3, 2, 0],
     [4, 2, 1, 1],
     [0, 1, 5, 2],
     [2, 1, 3, 4]]
delta = [[10, 20],
         [30, 40]]                          # the seed arriving at the four pooled outputs

d_max = [[0] * 4 for _ in range(4)]
d_avg = [[0.0] * 4 for _ in range(4)]
for u in range(2):
    for v in range(2):
        best, where = None, None
        for a in range(2):                  # row-major order: the first maximum met is kept
            for t in range(2):
                i, j = 2 * u + a, 2 * v + t
                d_avg[i][j] += delta[u][v] / 4
                if best is None or P[i][j] > best:
                    best, where = P[i][j], (i, j)
        d_max[where[0]][where[1]] += delta[u][v]
        print(f"window (u={u}, v={v}): winner value {best} at {where} receives {delta[u][v]}")
print("max-pool input gradient:")
for row in d_max:
    print("   ", row)
print("avg-pool input gradient:")
for row in d_avg:
    print("   ", row)

Pt = torch.tensor(P, dtype=torch.float64).reshape(1, 1, 4, 4).requires_grad_(True)
dt = torch.tensor(delta, dtype=torch.float64)
(F.max_pool2d(Pt, 2).reshape(2, 2) * dt).sum().backward()
print("torch max-pool gradient:", Pt.grad.reshape(4, 4).tolist())

# a tie: two entries of one window share the maximum
T = torch.tensor([[5.0, 1.0], [2.0, 5.0]]).reshape(1, 1, 2, 2).requires_grad_(True)
F.max_pool2d(T, 2).sum().backward()
print("tie window [[5, 1], [2, 5]], torch gradient here:", T.grad.reshape(2, 2).tolist())
```
<!-- out:NN13-18 -->
```text
window (u=0, v=0): winner value 4 at (1, 0) receives 10
window (u=0, v=1): winner value 2 at (0, 2) receives 20
window (u=1, v=0): winner value 2 at (3, 0) receives 30
window (u=1, v=1): winner value 5 at (2, 2) receives 40
max-pool input gradient:
    [0, 0, 20, 0]
    [10, 0, 0, 0]
    [0, 0, 40, 0]
    [30, 0, 0, 0]
avg-pool input gradient:
    [2.5, 2.5, 5.0, 5.0]
    [2.5, 2.5, 5.0, 5.0]
    [7.5, 7.5, 10.0, 10.0]
    [7.5, 7.5, 10.0, 10.0]
torch max-pool gradient: [[0.0, 0.0, 20.0, 0.0], [10.0, 0.0, 0.0, 0.0], [0.0, 0.0, 40.0, 0.0], [30.0, 0.0, 0.0, 0.0]]
tie window [[5, 1], [2, 5]], torch gradient here: [[1.0, 0.0], [0.0, 0.0]]
```

- `d_max` and `d_avg` start as 4×4 tables of zeros: gradients are accumulated into them.
- In the inner loops, `i, j = 2 * u + a, 2 * v + t` is the input position of tap (a, t) in window (u, v).
- `d_avg[i][j] += delta[u][v] / 4`: every entry of the window gets a quarter of the seed.
- `if best is None or P[i][j] > best:` uses a strict `>`: a later entry replaces the current winner only if it is strictly larger. So at a tie the first maximum in row-major order is kept: the chapter's convention.
- `d_max[where[0]][where[1]] += delta[u][v]`: the winner gets the whole seed. `+=` matters when windows overlap and one entry wins twice.
- The printed tables equal the hand results. The PyTorch gradient (from `.backward()`) is the same table.
- The tie: for the window `[[5, 1], [2, 5]]`, PyTorch 2.15.0 on this machine returns the gradient `[[1, 0], [0, 0]]`: the whole seed to the first 5. That is an observation of this version on this input, not a documented guarantee; the chapter's rule is stated as its own convention for the same reason.

**Common mistake.** Padding a max pool with zeros, and checking a tie with finite differences.

<!-- run:NN13-20 -->
```python
import torch
import torch.nn.functional as F

row = torch.tensor([-3.0, -1.0, -2.0]).reshape(1, 1, 3)

wrong = F.max_pool1d(F.pad(row, (1, 1), value=0.0), 2)              # zeros put in by hand, then pool
right = F.max_pool1d(row, 2, padding=1)                             # the library pads with minus infinity
print("windows after padding 1: (pad, -3) and (-1, -2)")
print("padded with zeros    :", wrong.reshape(-1).tolist())
print("torch, padding=1     :", right.reshape(-1).tolist())


def pooled_max(a):
    """Max of the tied window [[a, 1], [2, 5]] as a function of its first entry."""
    return max(a, 1.0, 2.0, 5.0)


h = 1e-3
print("central difference at the tie:", round((pooled_max(5 + h) - pooled_max(5 - h)) / (2 * h), 6))
print("one-sided, upward            :", round((pooled_max(5 + h) - pooled_max(5)) / h, 6))
print("one-sided, downward          :", round((pooled_max(5) - pooled_max(5 - h)) / h, 6))
```
<!-- out:NN13-20 -->
```text
windows after padding 1: (pad, -3) and (-1, -2)
padded with zeros    : [0.0, -1.0]
torch, padding=1     : [-3.0, -1.0]
central difference at the tie: 0.5
one-sided, upward            : 1.0
one-sided, downward          : 0.0
```

The first wrong move: reuse the convolution's zero padding for a max pool. The row `(−3, −1, −2)` with padding 1 has the windows `(pad, −3)` and `(−1, −2)`. With a zero in the padded position the first output is 0, a value that is not in the data; the library, which pads with negative infinity as the documentation quoted above says, returns −3. How to notice: test pooling on an input whose entries are all negative. The second wrong move: checking a max-pool gradient by central finite differences at a tie. For the tied window the central difference prints 0.5, the upward one-sided rate is 1 and the downward one is 0; the convention returns 1 (or, for the other tied entry, 0). None of these is a bug. How to notice: print the window; if two entries equal the maximum, a mismatch with finite differences is expected, and the test should move to an input without ties.

**Why a researcher cares.** Pooling was the standard way to reduce resolution in LeNet-5: LeCun et al. (1998, section II.A) describe a "sub-sampling" layer in which each unit "computes the average of its four inputs, multiplies it by a trainable coefficient, adds a trainable bias, and passes the result through a sigmoid function", with the stated purpose of "reducing the sensitivity of the output to shifts and distortions". Max pooling routes each window's seed to its chosen winner; average pooling spreads it over that window. With the non-overlapping 2×2 windows above, at most one of four entries per window receives a nonzero seed. With overlap, different windows can select different winners. For `x = (1, 2, 3, 4)`, window size 2 and stride 1, the winners are positions 1, 2 and 3. Seeds `(1, 1, 1)` give input gradient `(0, 1, 1, 1)`: most entries are nonzero. The fraction of zeros depends on overlap, winners and seeds. The main tutorial treats both in [Foundations Part 2, section 3](../../../tutorial/00_nn_foundations_2_architectures.md#3-pooling-and-downsampling). In a Transformer the same choice returns as "how do I turn many token vectors into one": the mean over tokens is average pooling over positions, and reading one designated token (`[CLS]`, [chapter 26, section 26.2](../../../tutorial/26_beyond_text.md#262-images-as-sequences-the-patch-trick)) is a third option. When a result depends on the pooling choice, report which one was used and where the gradient went.

## 8. From spatial layers to a residual vision block

Let F contain declared correlation, activation and perhaps normalization operations. A plain identity block `Y=X+F(X)` requires matching B,C,H,W logical coordinates. Reverse starts with `dX=Delta + reverse_F(Delta)`. For a shortcut P that changes channels or samples spatial positions, use `Y=P(X)+F(X)` and add `reverse_P(Delta)` instead of Delta. A 1-by-1 correlation can mix channels at each sampled position, with its own shared kernel/bias derivatives; using stride two changes spatial alignment as well as size.

The primary [He et al. residual paper, equations 1–2 and section 3.3](https://arxiv.org/pdf/1512.03385#page=3) describes shape-matched sums and learned projection shortcuts, including convolutional branches. Our hand examples explain their algebra, not that paper's trained benchmark outcomes. With an activation after the sum, reverse that activation before splitting. With normalization after the sum, reverse the complete normalization before splitting. The graph order matters.

Existing [Transformer code](../../documents/03_transformer/model.py) implements post-normalized residual sums. It is a useful source for accumulation order, not a convolution implementation. [NN11](11_normalization_and_state.md) derives normalization groups. On an image, channelwise spatial batch normalization would group (n,i,j) for each channel, whereas a layer-normalization choice must specify which channel/spatial axes it groups. Reusing a dense group's rule requires declaring these axes first; no image-normalization trainer is created by this chapter.

The staged NN12 source (not included in public edition) explains why the complete derivative can cancel an identity route. A spatial example can do the same: F(X)=-X gives Y=0 and dX=0. Residual structure alone proves neither preservation of gradients nor a learning advantage. Padding/stride alignment, parameter cost, normalization state, optimizer state and evaluation custody must all be settled before a fair trained vision comparison.

### Step by step: adding a convolution's output back to its input

This part slows down the residual block `Y = X + F(X)` when F contains convolutions: which shapes must agree, how to make them agree, and what the reverse pass does at the sum.

Words used. A **residual block** computes a branch `F(X)` and adds the input back: `Y = X + F(X)`. The added-back input is the **shortcut** or **identity route**. A **projection shortcut** `P` replaces the plain input by `P(X)` when the branch changes the shape.

**Say it aloud.**

- `Y = X + F(X)`: "Y equals X plus F of X". By meaning: "the block's output is its input plus a correction computed from that input".
- `dX = Δ + reverse_F(Δ)`: "d X equals delta plus the reverse of F applied to delta". By meaning: "the input receives the output's seed twice: once directly through the shortcut and once through the branch".
- `Y = P(X) + F(X)`: "Y equals P of X plus F of X": both routes now transform the input.
- Do not say "the skip connection passes the gradient unchanged" as a claim about the whole block. Only the shortcut's own contribution is unchanged. The total is a sum, and the branch's part can cancel it.

**How to think about it.**

1. What must hold for `X + F(X)` to be defined? Entry-by-entry addition needs the same shape on both sides: same batch, channels, height and width.
2. When does a convolution keep height and width? With stride 1, odd kernel side M and dilation d, symmetric padding `p = d(M − 1)/2` preserves each side length. Section 2 gives extent `E = d(M − 1) + 1`, so `Lo = L + 2p − E + 1 = L + 2p − d(M − 1)`. Set `Lo = L`: subtract L, then add `d(M − 1)`, giving `2p = d(M − 1)`; divide by 2. At dilation 1 this reduces to section 2 stage B: a 3×3 kernel needs padding 1. With `L = 5, M = 3, d = 2`, extent is 5; padding 1 gives `5 + 2 − 5 + 1 = 3`, whereas padding 2 gives `5 + 4 − 5 + 1 = 5`.
3. When does it keep the channel count? When the number of output channels equals the number of input channels.
4. What if the branch halves the resolution or changes the channels? Then the shortcut must do the same. A 1×1 kernel with stride 2 does both: it mixes channels at each kept position and keeps every second position.
5. What does the sum do in reverse? Addition copies the seed to both operands (chapter NN06: the adjoint of a sum goes to each summand). The input has two uses, so its gradient is the sum of two contributions. This is the same "uses add" rule as for a shared kernel.
6. What would break the usual intuition? A branch whose derivative is minus the identity. Then the two contributions cancel.
7. What is it not saying? A residual sum is not a guarantee that gradients survive or that training improves. The section says so and gives the counterexample `F(X) = −X`.

**By hand, every step.** Shapes first, for a 5×5 input with 2 channels. Every convolution in this calculation uses dilation 1.

1. Branch with a 3×3 kernel, padding 1, stride 1, 2 output channels. Height: `floor((5 + 2·1 − 3)/1) + 1 = 4 + 1 = 5`. Same for width. Output `(2, 5, 5)`: the sum with X is defined.
2. The same branch without padding: `floor((5 − 3)/1) + 1 = 3`. Output `(2, 3, 3)`. Adding a 5×5 table to a 3×3 table is not defined.
3. A branch that halves the resolution: 3×3 kernel, stride 2, padding 1, 4 output channels. Height: `floor((5 + 2 − 3)/2) + 1 = floor(4/2) + 1 = 3`. Output `(4, 3, 3)`.
4. A matching shortcut: 1×1 kernel, stride 2, no padding, 4 output channels. Height: `floor((5 − 1)/2) + 1 = 2 + 1 = 3`. Output `(4, 3, 3)`. The two can be added.

Values, on the smallest case. One channel, `X = [[1, 2], [3, 4]]`, and a branch that is a 1×1 convolution with the single weight w: `F(X) = w·X`.

1. With `w = 0.5`: `F(X) = [[0.5, 1], [1.5, 2]]`, and `Y = X + F(X) = [[1.5, 3], [4.5, 6]]`.
2. Reverse with a seed Δ of all ones. Shortcut: Δ arrives unchanged: `[[1, 1], [1, 1]]`. Branch: the reverse of "multiply by w" is "multiply by w": `[[0.5, 0.5], [0.5, 0.5]]`.
3. Add the two contributions: `dX = [[1.5, 1.5], [1.5, 1.5]]`.
4. Check: `Y = 1.5·X`, so each output changes by 1.5 per unit of its input. Correct.
5. Now `w = −1`: `F(X) = −X`, `Y = X − X = 0` for every input.
6. Reverse: shortcut contributes Δ, branch contributes `−Δ`, total `dX = 0`. The identity route is present and the gradient is zero.

**In Python, line by line.**

<!-- run:NN13-19 -->
```python
import torch
import torch.nn.functional as F

torch.manual_seed(0)
X = torch.randn(1, 2, 5, 5)                 # one image, 2 channels, 5 x 5
K = torch.randn(2, 2, 3, 3)                 # 2 output channels, 2 input channels, 3 x 3

F_same = F.conv2d(X, K, padding=1)          # padding 1 keeps 5 x 5
print("X:", tuple(X.shape), " F(X) with padding 1:", tuple(F_same.shape))
Y = X + F_same
print("Y = X + F(X):", tuple(Y.shape))

F_valid = F.conv2d(X, K)                    # no padding: 3 x 3
print("F(X) without padding:", tuple(F_valid.shape))
try:
    X + F_valid
except RuntimeError as e:
    print("RuntimeError:", e)

# a 1 x 1 kernel with stride 2 as the shortcut P when the branch halves the size
branch = F.conv2d(X, torch.randn(4, 2, 3, 3), stride=2, padding=1)
shortcut = F.conv2d(X, torch.randn(4, 2, 1, 1), stride=2)
print("branch:", tuple(branch.shape), " shortcut:", tuple(shortcut.shape), " sum:", tuple((branch + shortcut).shape))

# the residual sum does not protect the gradient by itself: F(X) = -X gives Y = 0 and dX = 0
Xg = torch.randn(1, 1, 4, 4, requires_grad=True)
identity_kernel = torch.zeros(1, 1, 3, 3)
identity_kernel[0, 0, 1, 1] = -1.0          # this kernel computes -X
Yg = Xg + F.conv2d(Xg, identity_kernel, padding=1)
Yg.sum().backward()
print("max |Y| =", Yg.detach().abs().max().item(), "  max |dX| =", Xg.grad.abs().max().item())
```
<!-- out:NN13-19 -->
```text
X: (1, 2, 5, 5)  F(X) with padding 1: (1, 2, 5, 5)
Y = X + F(X): (1, 2, 5, 5)
F(X) without padding: (1, 2, 3, 3)
RuntimeError: The size of tensor a (5) must match the size of tensor b (3) at non-singleton dimension 3
branch: (1, 4, 3, 3)  shortcut: (1, 4, 3, 3)  sum: (1, 4, 3, 3)
max |Y| = 0.0   max |dX| = 0.0
```

- `torch.manual_seed(0)` fixes the random numbers so that the run is repeatable. `torch.randn(1, 2, 5, 5)` is one image with 2 channels of 5×5 standard-normal draws (mean 0, standard deviation 1); `K` has shape (2 out, 2 in, 3, 3).
- `F.conv2d(X, K, padding=1)` keeps 5×5; `X + F_same` works and has the input's shape.
- `F.conv2d(X, K)` without padding gives 3×3. `X + F_valid` raises a `RuntimeError`; the message names the sizes that do not match (5 and 3) and the axis (dimension 3, the width).
- `branch` uses stride 2 and padding 1 with 4 output channels; `shortcut` uses a 1×1 kernel with stride 2 and 4 output channels. Both print `(1, 4, 3, 3)`, the shapes computed by hand, and their sum is defined.
- Last block: `identity_kernel` is a 3×3 kernel that is zero except for −1 at its centre, so with padding 1 it computes `−X`. `Yg = Xg + F.conv2d(...)` is then zero everywhere, and after `Yg.sum().backward()` the gradient `Xg.grad` is zero everywhere: the two printed maxima are both 0.0.

**Why a researcher cares.** The residual sum is the structure of every Transformer block: the paper's section 3.1 writes the output of each sub-layer as `LayerNorm(x + Sublayer(x))`, and it requires all sub-layers to produce the same dimension `d_model = 512` for the same reason as step 1 above: the sum must be defined. He, Zhang, Ren and Sun (2015) introduced the block for convolutional image networks; their abstract describes it as reformulating "the layers as learning residual functions with reference to the layer inputs". The main tutorial's convolutional version is `VisionBlock` in `code/nn/nn2.py` (line 151), which uses two 3×3 convolutions with `padding=1` so that `self.branch(x) + x` is defined, and [Foundations Part 2, section 5](../../../tutorial/00_nn_foundations_2_architectures.md) places it in the line from LeNet to ResNet. In research, the first check of any new block is this shape arithmetic; the second is to remember that "there is a skip connection" is a statement about the graph, and the size of the gradient is a statement about numbers that has to be measured.

<!-- NN13 mechanism 4: pooling, boundaries and residual routes, after section 8. -->

## Translation practice

1. “Move the filter by two” means change the output-origin stride s to two, not multiply kernel entries by two. For L=5,M=3,no padding, output starts are 0 and 2 and Lo=2.
2. “Space the taps by two” means d=2: M=3 uses offsets 0,2,4 and E=5; it still has three trainable entries. With L=5,s=1,no padding, Lo=1.
3. “Sum the contributions to a shared weight” means sum Delta times the particular sampled input over all its sample/spatial uses. It is not a mean unless the scalar objective supplies that denominator.
4. “Transpose the convolution” means construct the adjoint relative to the specified original input shape and coordinate inner products. It does not assert recovered values.
5. “The feature is translation equivariant” requires naming the domain, boundary rule, input shift and corresponding output shift; a finite stride-two output does not have a one-pixel spatial index shift.
6. “Keep the max location” means record the actual winner at the matching forward values and use the declared tie convention. Recomputing a winner after changing X differentiates another state.

## Exercises

The [24 progressive problems](convolution_mechanisms/EXERCISES.md) begin with index maps and finish with grouped reverse, pooling branches and a complete reconstruction plan. Write shapes and scalar objectives before evaluating derivatives.

## Worked solutions

Use the [12 full worked examples](convolution_mechanisms/HAND_EXAMPLES.md) while learning the equations. Read the [24 full solutions](convolution_mechanisms/SOLUTIONS.md) after your attempts. Each solution explains the index or reuse argument; a returned array by itself is not a derivation.

## Checkpoint

Can you identify the real input coordinate and shared parameter identity behind every term of one output? Can you derive all three reverse arrays without a library call, including overlapping windows and channel groups? Can you produce a nullspace counterexample, distinguish a receptive-field span from support, and state a max-tie branch policy without calling it a smooth derivative? If so, follow the [ordinary code roadmap](convolution_mechanisms/CODE_ROADMAP.md). The [Python loop guide](convolution_mechanisms/PYTHON_CODE_GUIDE.md) connects these equations to an actual finite primitive and its saved checks; the [mechanism code guide](convolution_mechanisms/CODE_GUIDE.md) explains the designed interactive functions. Neither supplies a trained vision experiment.

## Thinking like a researcher

### Questions to ask every time

Ask these in order whenever a convolution or pooling layer appears in a paper, in code or in an error message.

1. **Layout.** What does each axis of the input mean, in order? (batch, channels, height, width) in PyTorch. Say the axes aloud before the first call.
2. **Orientation.** Is the kernel used as stored (cross-correlation) or reversed (convolution)? Test with an asymmetric kernel.
3. **Window starts.** What are the kernel extent, padding, stride and dilation? Count the starts: `floor((L + pL + pR − E)/s) + 1` per axis. Is the result a whole number of at least 1?
4. **Unused inputs.** Is the tail `Q mod s` zero? Does dilation leave holes? Which inputs can never influence any output?
5. **Parameters and uses.** How many trainable numbers (`O·Cg·Kh·Kw + O`)? How many times is each one used in a forward pass (`B·Ho·Wo`)? Which axes share and which mix?
6. **Reverse.** For each array, where do contributions go and where do they collide? Initialise to zero, add every use, put the bias outside the tap loop, apply a mean's denominator once.
7. **Checks.** Signed, non-constant seed; asymmetric kernel and input; finite differences for parameters; the identity `<Δ, A x> = <Aᵀ Δ, x>` for the input side; no ties when a max pool is checked numerically.
8. **Symmetry claims.** Equivariant or invariant? To which shifts (all, or multiples of the stride)? On which domain (unbounded, zero-padded, cropped)? Has it been measured?
9. **Reach.** What is the receptive-field span after all layers, and what is the true support inside it?
10. **Evidence.** Is a statement about this layer a statement about its graph (shapes, paths, shared identities) or about numbers after training? The first can be proved by hand; the second has to be measured.

### Where this lives in real systems

Each pointer below was opened and checked on 2026-12-08.

- The same definitions with all strides, paddings and dilations, and a hand-worked filter gradient: [Neural Networks Foundations, Part 2](../../../tutorial/00_nn_foundations_2_architectures.md), sections 1 to 4. Its code is `code/nn/nn2.py`: `cnn_hand` (line 116) calls `F.conv2d(x[None, None], k[None, None])` on a 5×5 input with a 3×3 kernel (line 119), and `manual_filter_grad` (line 110) is the rule `dK[a,t] = Σ Δ[u,v]·X[u+a, v+t]` written with slices.
- A residual block made of two 3×3 convolutions with `padding=1`: `VisionBlock` in `code/nn/nn2.py` (line 151).
- The patch embedding of a Vision Transformer as a convolution with kernel = stride = patch size: [chapter 26, section 26.2](../../../tutorial/26_beyond_text.md#262-images-as-sequences-the-patch-trick) and `patch_linear_as_conv` in `code/18_vision_transformer.py` (line 139), which builds `nn.Conv2d(C, d, kernel_size=p, stride=p)` (line 142) and copies a dense layer's weights into it. Problem 7 below reproduces the equality on a 4×4 image.
- A small CNN against a Vision Transformer with little data: [chapter 26, section 26.7](../../../tutorial/26_beyond_text.md#267-little-data-the-inductive-bias-story-measured). The CNN there is built in `code/18_vision_transformer.py` with three `nn.Conv2d(..., 3, padding=1)` layers (lines 207 to 209).
- Convolutions as one of the three layer types compared in the Transformer paper: `paper/attention_is_all_you_need.txt`, Table 1 (per-layer complexity `O(k · n · d²)`, maximum path length `O(log_k(n))`) and section 4, which says "A single convolutional layer with kernel width k < n does not connect all pairs of input and output positions." The main tutorial tells that story in [chapter 5, section 5.9](../../../tutorial/05_sequences_before_transformers.md#59-convolutional-sequence-models), and [chapter NN14](14_sequence_networks_and_temporal_gradients.md) measures path length for recurrent networks and attention.
- Unmasked full attention forms a content-weighted sum over all key positions. Masked attention sums over the allowed positions, which can be a prefix or a local window; [chapter 6](../../../tutorial/06_attention_intuition.md) teaches causal and padding masks. For three tokens with a causal mask and no dropout, position 0 has weights `(1, 0, 0)` and output `v0`. An ordinary convolution uses a fixed local window and learned kernel weights that do not depend on the current input. State the attention mask before comparing the two layer types.

### A small investigation

**Question.** Does the specified convolution-plus-maximum model recognise the pattern at new positions better than the specified dense model? This compares whole models, not sharing alone.

**Prediction, written before running.** A model with one shared kernel followed by a maximum over positions will recognise the pattern at new positions almost as well as at the training positions. A dense network with a separate weight for every position will be near chance (half right) at the new positions, because its position-specific weights see only noise at those positions during training, not the added pattern. They still receive gradients. This is a prediction for this setup, not a guarantee for dense networks.

**Method.** Signals of 16 numbers: small noise, and in half of the signals the pattern `(2, −2, 2)` added at a random start. Training signals have the pattern only at starts 0 to 5. Two test sets of 200 signals each: "same positions" (starts 0 to 5 again, new noise) and "moved positions" (starts 8 to 13). Model A: one `Conv1d` kernel of length 3, the maximum over positions, one output unit (6 parameters). Model B: a dense layer from 16 inputs to 14 hidden units with ReLU, then one output unit (253 parameters). Same optimizer (Adam, learning rate 0.05), same 300 full-batch steps, fixed seeds, one thread.

Read the noise line before running: `torch.randn(n, LENGTH, generator=gen)` draws an `(n, 16)` table from a **standard normal distribution**, whose mean is 0 and standard deviation is 1. Standard deviation measures spread around the mean. Multiplying every draw by `0.3` gives the noise distribution standard deviation `0.3`; its variance, the squared standard deviation, is `0.3² = 0.09`. These are distribution settings, not a claim that one finite table has exactly those statistics. `2.0 * PATTERN` is `(2, −2, 2)`, added on top of that noise. The [official `torch.randn` definition](https://docs.pytorch.org/docs/2.15/generated/torch.randn.html) states the starting distribution.

**Criterion, decided before running.** The prediction is confirmed if model A gets at least 180 of 200 right on the moved positions and model B gets at most 130 of 200. It is refuted if model B also gets at least 180 there, or if model A fails there.

<!-- run:NN13-21 -->
```python
import torch
import torch.nn.functional as F

torch.manual_seed(0)
torch.set_num_threads(1)
LENGTH = 16
PATTERN = torch.tensor([1.0, -1.0, 1.0])


def make(n, low, high, gen):
    """n signals of small noise; half of them get the pattern added at a start position in [low, high)."""
    x = 0.3 * torch.randn(n, LENGTH, generator=gen)
    y = torch.zeros(n)
    for i in range(0, n, 2):
        p = int(torch.randint(low, high, (1,), generator=gen))
        x[i, p:p + 3] += 2.0 * PATTERN
        y[i] = 1.0
    return x, y


gen = torch.Generator().manual_seed(1)
x_train, y_train = make(200, 0, 6, gen)         # pattern only in the LEFT part
x_same, y_same = make(200, 0, 6, gen)           # new signals, same positions
x_moved, y_moved = make(200, 8, 14, gen)        # pattern only in the RIGHT part


class ConvNet(torch.nn.Module):                 # one shared kernel of 3 weights, then the maximum over positions
    def __init__(self):
        super().__init__()
        self.conv = torch.nn.Conv1d(1, 1, 3)
        self.out = torch.nn.Linear(1, 1)

    def forward(self, x):
        return self.out(self.conv(x[:, None, :]).max(dim=2).values).reshape(-1)


class DenseNet(torch.nn.Module):                # a separate weight for every position
    def __init__(self):
        super().__init__()
        self.hidden = torch.nn.Linear(LENGTH, 14)
        self.out = torch.nn.Linear(14, 1)

    def forward(self, x):
        return self.out(torch.relu(self.hidden(x))).reshape(-1)


def correct(model, x, y):
    return int(((model(x) > 0).float() == y).sum())


for name, model in [("conv ", ConvNet()), ("dense", DenseNet())]:
    opt = torch.optim.Adam(model.parameters(), lr=0.05)
    for step in range(300):
        loss = F.binary_cross_entropy_with_logits(model(x_train), y_train)
        opt.zero_grad()
        loss.backward()
        opt.step()
    n_par = sum(p.numel() for p in model.parameters())
    print(f"{name}: parameters {n_par:3d}  train {correct(model, x_train, y_train)}/200"
          f"  same positions {correct(model, x_same, y_same)}/200  moved positions {correct(model, x_moved, y_moved)}/200")
```
<!-- out:NN13-21 -->
```text
conv : parameters   6  train 200/200  same positions 200/200  moved positions 200/200
dense: parameters 253  train 200/200  same positions 200/200  moved positions 100/200
```

**In Python, line by line.** Follow `ConvNet.forward` from inside the parentheses out. B is the batch size, here 200.

1. `x` has shape `(B, 16)`: examples, then signal positions.
2. `x[:, None, :]` inserts one channel axis, giving `(B, 1, 16)`. Read it as "all examples, a new axis, all positions".
3. `self.conv(...)` uses a length-3 kernel with no padding and stride 1. It has `16 − 3 + 1 = 14` positions and one output channel: shape `(B, 1, 14)`.
4. `.max(dim=2)` reduces the position axis. `.values` takes the maxima, not their indices: shape `(B, 1)`. This step discards the response locations.
5. `self.out(...)` maps one feature to one score: shape `(B, 1)` again.
6. `.reshape(-1)` flattens that one score per example to shape `(B,)`, matching the labels. It does not mix several scores per example because the last axis has size 1.

Each score z is a **logit**, an unrestricted real number. Its probability is `σ(z) = 1/(1 + exp(−z))`. To read `correct`, work through the threshold: `σ(z) > 1/2` means `2 > 1 + exp(−z)`, hence `1 > exp(−z)`, hence `0 > −z`, hence `z > 0`. Thus `model(x) > 0` is the probability-above-one-half decision without computing the sigmoid. At z = 0 the probability is one half; the strict comparison chooses class 0. `.float()` converts the Boolean decisions to 0.0 or 1.0, `== y` compares with the labels, and `.sum()` counts matches. `binary_cross_entropy_with_logits` takes the raw logits and includes the sigmoid in its stable loss calculation; do not apply another sigmoid before this loss.

**Result.** Both models fit the training set (200/200) and both are perfect on new signals with the pattern at the training positions (200/200). On the moved positions the convolution model is still perfect (200/200) and the dense model gets 100/200: exactly the count obtained by answering "no pattern" for every signal, since half of the signals have none. The prediction is confirmed by the stated criterion.

**What this does and does not show.** On this synthetic task and seed, the specified convolution model gets 200/200 moved examples right and the specified dense model gets 100/200. The models also differ in connectivity, activation, readout and parameter count, so this result does not isolate weight sharing. The dense weights at positions 8–15 receive gradients from training noise; they see no training examples with the added pattern at those positions. Another seed, width or training setup can change the result.

Sharing keeps response locations in the feature map. It is the global maximum that discards them here. A shared one-tap kernel `k = (1)` maps `(0, 1, 0, 0)` and `(0, 0, 1, 0)` to those same, distinct maps. Reading position 1 gives 1 versus 0; taking the global maximum gives 1 for both. If labels depend on where a pattern is, a position-sensitive readout can use the convolution map. To estimate the effect of sharing alone, compare tied and untied local kernels with the same connectivity, activation, readout and training protocol, and repeat across seeds.

**What would have changed my mind.** A dense score of at least 180/200 on moved positions, or a convolution score below 180/200, would refute the stated prediction. A dense score between 131 and 179 with the convolution at or above 180 would leave the criterion undecided. These outcomes would not identify a cause by themselves. Inspect training and test construction, learned responses, readout and border effects, then repeat across seeds before drawing a wider conclusion.

### Say it in one minute

"A convolution layer slides one small kernel over the input. At each position it takes the dot product of the kernel with the window under it and adds a bias. Deep-learning libraries do not reverse the kernel, so the operation is cross-correlation; I can check that with an asymmetric kernel. The number of outputs is the number of places the window fits: padded length minus kernel extent, floor-divided by the stride, plus one, on each axis. The kernel is the same at every position. That is weight sharing: the parameter count depends on channels and kernel size, not on image size, and with one input and one output channel, a 3 by 3 kernel on a 5 by 5 image has ten parameters where a dense layer has 234. Sharing also means that if the input shifts, the output shifts the same way, exactly so only away from borders and for shifts that are multiples of the stride. In the backward pass every use of a shared weight sends back the seed times the input it met, and the contributions add; the input gradient is the transpose of the layer applied to the seed, which returns to input coordinates and does not recover the input. Pooling uses the same windows with a maximum or a mean and has no parameters; the maximum sends the gradient to the winner only. I check all of this with a signed seed, finite differences and the inner-product identity."

## More practice, fully worked

Work each problem on paper before reading its solution. Problems 1 to 3 are routine; 4 to 6 need care; 7 and 8 connect to real models.

### Problem 1 (by hand). A short input, both orientations

`x = (2, 0, 1, 3, −1)`, `k = (1, −2)`, `b = 1`. Compute the valid cross-correlation with bias. Then compute the result with the reversed kernel, also with bias.

**Solution.**

1. `L = 5`, `M = 2`. Number of windows: `5 − 2 + 1 = 4`.
2. `u = 0`, window `(2, 0)`: `1·2 = 2`; `(−2)·0 = 0`; sum 2; plus bias: `y[0] = 3`.
3. `u = 1`, window `(0, 1)`: `1·0 = 0`; `(−2)·1 = −2`; sum −2; plus bias: `y[1] = −1`.
4. `u = 2`, window `(1, 3)`: `1·1 = 1`; `(−2)·3 = −6`; sum −5; plus bias: `y[2] = −4`.
5. `u = 3`, window `(3, −1)`: `1·3 = 3`; `(−2)·(−1) = 2`; sum 5; plus bias: `y[3] = 6`.
6. Cross-correlation: `y = (3, −1, −4, 6)`.
7. Reversed kernel `(−2, 1)`. `u = 0`: `(−2)·2 + 1·0 = −4`; plus 1: `−3`. `u = 1`: `(−2)·0 + 1·1 = 1`; plus 1: `2`. `u = 2`: `(−2)·1 + 1·3 = 1`; plus 1: `2`. `u = 3`: `(−2)·3 + 1·(−1) = −7`; plus 1: `−6`.
8. With the reversed kernel: `(−3, 2, 2, −6)`.
9. Check by the regrouping of section 1: without the bias the first result sums to `2 − 2 − 5 + 5 = 0`. By taps: tap 0 met `x[0..3]`, sum `2+0+1+3 = 6`; tap 1 met `x[1..4]`, sum `0+1+3−1 = 3`; total `1·6 + (−2)·3 = 0`. Agrees.

### Problem 2 (by hand). The sizes of LeNet-5's first four layers

An input of 32×32 goes through: a convolution with a 5×5 kernel (no padding, stride 1); a 2×2 pooling with stride 2; a second 5×5 convolution; a second 2×2 pooling with stride 2. Give the side length after each layer. Then count the parameters of a 5×5 convolution layer that reads 6 channels and writes 16, every output channel connected to every input channel.

**Solution.**

1. First convolution: `floor((32 − 5)/1) + 1 = 27 + 1 = 28`.
2. First pooling: `floor((28 − 2)/2) + 1 = 13 + 1 = 14`.
3. Second convolution: `floor((14 − 5)/1) + 1 = 9 + 1 = 10`.
4. Second pooling: `floor((10 − 2)/2) + 1 = 4 + 1 = 5`.
5. Sides: 28, 14, 10, 5. Figure 2 of LeCun et al. (1998) labels the first three maps "C1: feature maps 6@28x28", "S2: f. maps 6@14x14" and "C3: f. maps 16@10x10".
6. Parameters of the fully connected 6-to-16 layer: weights `O·C·Kh·Kw = 16·6·5·5`. `16·6 = 96`; `5·5 = 25`; `96·25 = 2400`. Biases: 16. Total `2416`. (This is the count for the layer as stated in this problem.)

### Problem 3 (find and repair the error). An output-size function

A colleague writes this function and reports that it "works for the plain case":

```python
def out_size(L, M, p, s):
    return (L + p - M) / s + 1
```

Find every error, say for which settings each one shows, and repair the function. Assume integer lengths and padding, `L ≥ 1`, `M ≥ 1`, `p ≥ 0`, `s ≥ 1`, dilation 1, and `L + 2p ≥ M` so at least one window fits.

**Solution.**

1. Error 1: the padding is counted once. Padding p adds p positions on **each** side, so the padded length is `L + 2p`. Omitting one side subtracts p from the numerator, but this need not change the final numerical count. For `(L, M, p, s) = (7, 3, 1, 1)` the buggy function gives 6 instead of 7. For `(6, 3, 1, 2)`, it gives `4/2 + 1 = 3.0`, while the correct count is `5//2 + 1 = 3`: the two mistakes cancel numerically. Even replacing `/` alone leaves `4//2 + 1 = 3`, so floor division can hide the omitted padding.
2. Error 2: `/` on integer arguments returns a float. After correcting the padding, its numerical result differs from the window count when `L + 2p − M` is not a multiple of s. Even when the quotient is a whole number, the returned float is unsuitable for `range`. Use `//` on these integer arguments to floor the quotient and return an integer.
3. With `p = 0` and `s = 1`, the numerical values agree, but the types differ: for `L = 7, M = 3`, the buggy function gives `5.0` and the repaired one gives `5`. `range(5.0)` raises `TypeError`; `range(5)` works.
4. Repaired under the stated input contract: `return (L + 2 * p - M) // s + 1`.

<!-- run:NN13-22 -->
```python
import torch
import torch.nn.functional as F


def out_size_buggy(L, M, p, s):
    return (L + p - M) / s + 1


def out_size_fixed(L, M, p, s):
    return (L + 2 * p - M) // s + 1


print(" L  M  p  s   buggy  fixed  torch")
for L, M, p, s in [(7, 3, 0, 1), (7, 3, 1, 1), (8, 3, 0, 2), (9, 4, 2, 3), (6, 3, 1, 2)]:
    torch_len = F.conv1d(torch.zeros(1, 1, L), torch.zeros(1, 1, M), padding=p, stride=s).shape[-1]
    print(f"{L:2d} {M:2d} {p:2d} {s:2d}  {out_size_buggy(L, M, p, s):6.2f} {out_size_fixed(L, M, p, s):6d} {torch_len:6d}")

wrong = out_size_buggy(7, 3, 0, 1)
right = out_size_fixed(7, 3, 0, 1)
print("plain types:", type(wrong).__name__, type(right).__name__)
try:
    range(wrong)
except TypeError as e:
    print(type(e).__name__ + ":", str(e))
print("fixed range:", list(range(right)))
print("hidden padding error with //:", (6 + 1 - 3) // 2 + 1,
      "correct:", out_size_fixed(6, 3, 1, 2))
```
<!-- out:NN13-22 -->
```text
 L  M  p  s   buggy  fixed  torch
 7  3  0  1    5.00      5      5
 7  3  1  1    6.00      7      7
 8  3  0  2    3.50      3      3
 9  4  2  3    3.33      4      4
 6  3  1  2    3.00      3      3
plain types: float int
TypeError: 'float' object cannot be interpreted as an integer
fixed range: [0, 1, 2, 3, 4]
hidden padding error with //: 3 correct: 3
```

5. Row 1 (plain): the numerical values agree; the following type check exposes the float. Row 2 (padding 1): the buggy value is 6, the right one 7. Row 3 (stride 2, `L = 8`): 3.5 against 3. Row 4 (both): the buggy value is printed as 3.33 to two decimal places, against 4. Row 5 shows numerical agreement despite positive padding. A test set must check the integer return type, a padded case with a visible difference, a case with a remainder, and a case where wrong rules happen to agree. The `try` block catches the real `TypeError`; the last line shows why correcting division alone is insufficient.

### Problem 4 (explain aloud). Why so few parameters, and at what price?

Explain to a colleague, in under a minute and without notes, why a convolution layer has far fewer parameters than a dense layer on the same input, and what is assumed in exchange.

**Model answer.** "A dense layer gives every pair of one input and one output its own weight, so it has inputs times outputs weights, plus one bias per output if biases are used. A convolution layer makes two restrictions. First, each output reads only a small window of the input, so most of those weights are fixed at zero. Second, every output uses the same kernel on its own window, so the remaining weights are tied together in groups. The biases are tied across positions within each output channel too. What is left is one kernel per connected pair of channels. With G groups dividing C input channels and O output channels, each output reads C divided by G inputs. The count is `O·(C/G)·Kh·Kw` weights, plus O biases if used. For an ungrouped layer G is one, giving `O·C·Kh·Kw + O` with biases. That count does not depend on the image size. The price is an assumption about the data: that a pattern means the same thing wherever it appears, and that what matters for one output is nearby. When that assumption fits the task, reusing the same detector can help it learn from fewer examples; this is not a guarantee about data needs. The output remains a grid of responses. A later readout can use their positions, or discard them by taking a global maximum."

For a numerical check with biases, take `C = O = 4`, `Kh = Kw = 3`. With `G = 2`, each output reads `4/2 = 2` input channels: `4·2·3·3 = 72` weights, then `72 + 4 = 76` parameters. With `G = 1`, there are `4·4·3·3 = 144` weights, then `144 + 4 = 148` parameters.

Points a listener should be able to check: the two restrictions are named separately (locality and sharing); the count formula is stated; the independence from image size is stated; the assumption and its failure case are both stated.

### Problem 5 (coding). Convolution with stride and padding, checked against PyTorch

Write a function that computes the cross-correlation of one channel with zero padding p on all four sides and stride s in both directions, using loops over output positions. Check it against `torch.nn.functional.conv2d` for several settings.

**Solution.** The plan: build the padded table, compute the output shape with the counting formula, and for each output position take the window whose top-left corner is at `(s·u, s·v)` in padded coordinates.

<!-- run:NN13-23 -->
```python
import numpy as np
import torch
import torch.nn.functional as F


def conv2d_loops(X, K, b=0.0, stride=1, padding=0):
    """Cross-correlation of one channel X (H, W) with K (Kh, Kw): zero padding, then strided windows."""
    H, W = X.shape
    Kh, Kw = K.shape
    Xp = np.zeros((H + 2 * padding, W + 2 * padding))
    Xp[padding:padding + H, padding:padding + W] = X       # the stored image sits inside a frame of zeros
    Ho = (H + 2 * padding - Kh) // stride + 1
    Wo = (W + 2 * padding - Kw) // stride + 1
    Y = np.zeros((Ho, Wo))
    for u in range(Ho):
        for v in range(Wo):
            top, left = stride * u, stride * v              # window origin in padded coordinates
            Y[u, v] = b + np.sum(K * Xp[top:top + Kh, left:left + Kw])
    return Y


rng = np.random.default_rng(0)
X = rng.integers(-3, 4, size=(7, 6)).astype(float)
K = rng.integers(-2, 3, size=(3, 3)).astype(float)
for stride, padding in [(1, 0), (1, 1), (2, 0), (2, 1), (3, 2)]:
    mine = conv2d_loops(X, K, b=0.5, stride=stride, padding=padding)
    ref = F.conv2d(torch.tensor(X)[None, None], torch.tensor(K)[None, None], bias=torch.tensor([0.5], dtype=torch.float64),
                   stride=stride, padding=padding)[0, 0].numpy()
    print(f"stride {stride} padding {padding}: shape {mine.shape}  largest difference from torch {np.abs(mine - ref).max():.1f}")
```
<!-- out:NN13-23 -->
```text
stride 1 padding 0: shape (5, 4)  largest difference from torch 0.0
stride 1 padding 1: shape (7, 6)  largest difference from torch 0.0
stride 2 padding 0: shape (3, 2)  largest difference from torch 0.0
stride 2 padding 1: shape (4, 3)  largest difference from torch 0.0
stride 3 padding 2: shape (3, 3)  largest difference from torch 0.0
```

1. `Xp = np.zeros((H + 2 * padding, W + 2 * padding))` is the frame of zeros; `Xp[padding:padding + H, padding:padding + W] = X` places the stored image inside it. Padded coordinate `(r, c)` is stored coordinate `(r − p, c − p)`: the section's `i = sh·u − pt + dh·a` with the `− pt` absorbed by the frame.
2. `Ho` and `Wo` use the formula of section 2 with `2 * padding`.
3. `top, left = stride * u, stride * v`: the window origin. `Xp[top:top + Kh, left:left + Kw]` is the window.
4. `rng = np.random.default_rng(0)` makes repeatable random whole numbers for X (7×6) and K (3×3). A non-square input is used on purpose: a function that swaps height and width would pass on a square one.
5. For each setting the shape is printed with the largest difference from PyTorch: 0.0 in every row. Check one shape by hand: stride 2, padding 1: `floor((7 + 2 − 3)/2) + 1 = 4` rows, `floor((6 + 2 − 3)/2) + 1 = floor(5/2) + 1 = 3` columns.

### Problem 6 (by hand, harder). The kernel gradient with stride 2

Use the chapter's 5×5 image X and 3×3 kernel K with stride 2 and no padding. The seed is `Δ = [[1, −1], [2, 3]]`. (a) Give the output. (b) Derive the rule for `dK[a,t]`. (c) Compute `dK[0,0]`, `dK[1,1]` and `dK[2,1]` by hand.

**Solution.**

1. Output shape: `floor((5 − 3)/2) + 1 = 2` per axis. Window (u, v) has its top-left corner at row `2u`, column `2v`: corners (0,0), (0,2), (2,0), (2,2).
2. These four windows are four of the nine stride-1 windows of section 3, whose outputs were `Y[0,0] = 1`, `Y[0,2] = 3`, `Y[2,0] = 8`, `Y[2,2] = 4`. So the stride-2 output is `[[1, 3], [8, 4]]`.
3. The forward formula with stride 2: `Y[u,v] = Σ_{a,t} K[a,t]·X[2u + a, 2v + t]`.
4. The objective: `Ψ = Σ_{u,v} Δ[u,v]·Y[u,v] = Σ_{u,v} Δ[u,v]·Σ_{a,t} K[a,t]·X[2u + a, 2v + t]`.
5. Regroup by kernel entry (finite sums can be reordered): `Ψ = Σ_{a,t} K[a,t]·(Σ_{u,v} Δ[u,v]·X[2u + a, 2v + t])`.
6. The coefficient of `K[a,t]` is its derivative: `dK[a,t] = Σ_{u,v} Δ[u,v]·X[2u + a, 2v + t]`. The stride appears inside the index of X and nowhere else.
7. `dK[0,0]`: the inputs at `(2u, 2v)`: `X[0,0] = 1`, `X[0,2] = 0`, `X[2,0] = 2`, `X[2,2] = 1`. `1·1 + (−1)·0 + 2·2 + 3·1 = 1 + 0 + 4 + 3 = 8`.
8. `dK[1,1]`: the inputs at `(2u + 1, 2v + 1)`: `X[1,1] = 1`, `X[1,3] = 3`, `X[3,1] = 3`, `X[3,3] = 2`. `1·1 + (−1)·3 + 2·3 + 3·2 = 1 − 3 + 6 + 6 = 10`.
9. `dK[2,1]`: the inputs at `(2u + 2, 2v + 1)`: `X[2,1] = 0`, `X[2,3] = 1`, `X[4,1] = 1`, `X[4,3] = 0`. `1·0 + (−1)·1 + 2·1 + 3·0 = 0 − 1 + 2 + 0 = 1`.
10. Check with code: the rule in four loops, and automatic differentiation.

<!-- run:NN13-24 -->
```python
import torch
import torch.nn.functional as F

X = torch.tensor([[1.0, 2, 0, 1, 3],
                  [0, 1, 2, 3, 1],
                  [2, 0, 1, 1, 0],
                  [1, 3, 0, 2, 2],
                  [0, 1, 1, 0, 1]], dtype=torch.float64)
K = torch.tensor([[1.0, 0, -1],
                  [0, 2, 0],
                  [-1, 1, 0]], dtype=torch.float64, requires_grad=True)
delta = torch.tensor([[1.0, -1], [2, 3]], dtype=torch.float64)

Y = F.conv2d(X[None, None], K[None, None], stride=2)[0, 0]      # windows start at rows 0, 2 and columns 0, 2
print("Y =", Y.tolist())
(Y * delta).sum().backward()

dK = torch.zeros(3, 3, dtype=torch.float64)
for a in range(3):
    for t in range(3):
        for u in range(2):
            for v in range(2):
                dK[a, t] += delta[u, v] * X[2 * u + a, 2 * v + t]   # the input that kernel entry (a, t) met at output (u, v)
print("dK by the rule :", dK.tolist())
print("dK by autograd :", K.grad.tolist())
```
<!-- out:NN13-24 -->
```text
Y = [[1.0, 3.0], [8.0, 4.0]]
dK by the rule : [[8.0, 4.0, -1.0], [0.0, 10.0, 7.0], [4.0, 1.0, 6.0]]
dK by autograd : [[8.0, 4.0, -1.0], [0.0, 10.0, 7.0], [4.0, 1.0, 6.0]]
```

11. Both print `[[8, 4, −1], [0, 10, 7], [4, 1, 6]]`; the three entries computed by hand are 8 (top left), 10 (centre) and 1 (bottom middle).

### Problem 7 (connects to machine learning). A patch embedding is a convolution

A Vision Transformer cuts an image into non-overlapping p×p patches, flattens each patch and applies one dense layer to every patch. Show on a 4×4 image with `p = 2` that this equals one convolution with a p×p kernel and stride p, and explain why.

**Solution.**

1. Number of patches per side: `floor((4 − 2)/2) + 1 = 2`. Four patches, each with `2·2 = 4` pixels.
2. With the image `0, 1, ..., 15` written row by row, the patches in row-major order are `(0, 1, 4, 5)`, `(2, 3, 6, 7)`, `(8, 9, 12, 13)`, `(10, 11, 14, 15)`.
3. A dense layer with weight matrix W (3 rows of 4 numbers) and bias b computes, for each patch q, the three numbers `W q + b`: three dot products of a row of W with the four pixels.
4. A convolution with stride 2 and a 2×2 kernel visits the same four windows, and for each output channel takes the dot product of its 2×2 kernel with the window, then adds that channel's bias. If output channel o's kernel is row o of W reshaped to 2×2 in the same row-major order, the two dot products have the same terms. Reuse `b[o]` too so the full affine outputs agree.
5. The dense layer on patches is weight sharing across patches; the convolution is weight sharing across window positions; with kernel = stride the windows **are** the patches.

<!-- run:NN13-25 -->
```python
import torch
import torch.nn.functional as F

torch.manual_seed(0)
p = 2                                        # patch side
X = torch.arange(16.0, dtype=torch.float64).reshape(1, 1, 4, 4)   # one 4 x 4 image, one channel
W = torch.randn(3, p * p, dtype=torch.float64)                    # a dense layer: 4 pixels of a patch -> 3 features
b = torch.randn(3, dtype=torch.float64)

# route 1: cut the image into 4 patches of 2 x 2, flatten each, apply the dense layer to each
patches = X.reshape(1, 1, 2, p, 2, p).permute(0, 2, 4, 1, 3, 5).reshape(4, p * p)
print("patches (one per row):")
print(patches)
dense_out = patches @ W.T + b                # (4 patches, 3 features)

# route 2: one convolution with kernel p x p and stride p, using the SAME numbers as its kernel
conv_out = F.conv2d(X, W.reshape(3, 1, p, p), bias=b, stride=p)      # (1, 3, 2, 2)
conv_as_rows = conv_out.reshape(3, 4).T      # (4 patches, 3 features)

print("dense on patches shape:", tuple(dense_out.shape), " conv shape:", tuple(conv_out.shape))
print("equal to 12 decimal places:", bool((dense_out - conv_as_rows).abs().max() < 1e-12))
```
<!-- out:NN13-25 -->
```text
patches (one per row):
tensor([[ 0.,  1.,  4.,  5.],
        [ 2.,  3.,  6.,  7.],
        [ 8.,  9., 12., 13.],
        [10., 11., 14., 15.]], dtype=torch.float64)
dense on patches shape: (4, 3)  conv shape: (1, 3, 2, 2)
equal to 12 decimal places: True
```

6. `X.reshape(1, 1, 2, p, 2, p)` splits each spatial axis into (patch index, position inside the patch); `.permute(0, 2, 4, 1, 3, 5)` brings the two patch indices together; `.reshape(4, p * p)` gives one row per patch. The printed rows are the patches of step 2.
7. `patches @ W.T + b` applies the dense layer to every patch at once. `W.reshape(3, 1, p, p)` reuses the same numbers as a convolution kernel with 3 output channels and 1 input channel.
8. The outputs agree to 12 decimal places. The main tutorial's `patch_linear_as_conv` (`code/18_vision_transformer.py`, line 139) is this construction for 7×7 patches of a 28×28 digit.

### Problem 8 (hard). Three small kernels or one large one

(a) Compute the receptive-field span of three stacked convolution layers, each with a 3×3 kernel, stride 1, no dilation. (b) Compare with a single layer with a 7×7 kernel. (c) Assume one channel at every layer and omit biases. Compare the weight counts. Then give the formula for channel counts `C0 → C1 → C2 → C3`. (d) Say what else differs.

**Solution.**

1. Use the recurrence `r_new = r + (E − 1)·j`, `j_new = s·j`, starting from `(r, j) = (1, 1)`. Every layer has `E = 3`, `s = 1`.
2. Layer 1: `r = 1 + 2·1 = 3`, `j = 1`. Layer 2: `r = 3 + 2·1 = 5`. Layer 3: `r = 5 + 2·1 = 7`.
3. A single 7×7 layer: `r = 1 + 6·1 = 7`. The spans are equal: both see a 7×7 square of the input.
4. With one channel at every layer and no biases, three 3×3 kernels have `3·9 = 27` weights. One 7×7 kernel has 49. The stack uses `27/49`, a little over half. For ordinary ungrouped layers with channel counts `C0 → C1 → C2 → C3`, the stack has `9(C0C1 + C1C2 + C2C3)` weights; one 7×7 layer from C0 to C3 has `49C0C3`. For `1 → 2 → 2 → 1`, the stack has `9(2 + 4 + 2) = 72`, not 27. An original input/output channel pair can connect through several intermediate channels.
5. What else differs. (i) Between the three layers there can be nonlinear functions, so the stack can compute functions that one linear 7×7 layer cannot. (ii) In the one-channel, no-bias case, without nonlinear functions, the interior effective kernel is the composition of three 3×3 kernels. Its 49 entries are polynomial functions of 27 parameters, a restricted family rather than an arbitrary 49-parameter kernel. Intermediate channel counts change that parameter argument; do not apply the 27-number count to a wider stack. (iii) The stack is three steps deep, so the path from input to output is longer and the gradient passes through more layers. (iv) With padding 1 per layer the stack meets the border three times, the single layer once with padding 3.
6. Check of (a) by direct reasoning: an output of layer 3 reads 3 neighbouring outputs of layer 2; those read `3 + 2 = 5` neighbouring outputs of layer 1 (three windows of length 3, each one place further); those read `5 + 2 = 7` inputs. Agrees.

## Notebook

The companion notebook is the chapter's workbench: [pqNN13_convolutions_shared_weights_and_pooling.ipynb](../../../notebooks/prereq_steps/pqNN13_convolutions_shared_weights_and_pooling.ipynb). It follows the chapter's order. Before each code cell it says what the cell does, gives a "Say it aloud" line and a "Predict first" prompt; after the cell, "What to notice". You can change the input, the kernel, the padding, the stride and the shift (every value marked `# <- edit me`) and watch the window pictures, the outputs and the gradients change. It draws this chapter's figures live from your numbers, and it ends with five "Try it" exercises with worked answer cells. The notebook uses NumPy and Matplotlib only, so it runs without PyTorch; the PyTorch comparisons are the snippets in this chapter. Its source is the text file `pqNN13_convolutions_shared_weights_and_pooling.py` beside it.

## Sources

Accessed 2026-12-08. Each entry was opened and the quoted words were read on the page or in the file.

**Primary sources**

1. PyTorch 2.15 documentation, `torch.nn.Conv2d`. https://docs.pytorch.org/docs/2.15/generated/torch.nn.Conv2d.html . States the output formula, "where ⋆ is the valid 2D cross-correlation operator", and the output-shape formula. Used in the step-by-step parts of sections 1, 2 and 3.
2. PyTorch 2.15 documentation, `torch.nn.functional.conv2d`. https://docs.pytorch.org/docs/2.15/generated/torch.nn.functional.conv2d.html . Signature, argument shapes `(minibatch, in_channels, iH, iW)` and `(out_channels, in_channels/groups, kH, kW)`, and the opening words "Applies a 2D convolution". Used in sections 1 and 3.
3. PyTorch 2.15 documentation, `torch.nn.MaxPool2d`. https://docs.pytorch.org/docs/2.15/generated/torch.nn.MaxPool2d.html . Padding with negative infinity; stride "Default value is kernel_size". Used in section 7.
4. PyTorch 2.15 documentation, `torch.nn.AvgPool2d`. https://docs.pytorch.org/docs/2.15/generated/torch.nn.AvgPool2d.html . The option `count_include_pad`; default stride. Used in section 7.
5. PyTorch 2.15 documentation, `torch.nn.ConvTranspose2d`. https://docs.pytorch.org/docs/2.15/generated/torch.nn.ConvTranspose2d.html . "This module can be seen as the gradient of Conv2d with respect to its input"; not "a true inverse of convolution"; the purpose of `output_padding`. Used in section 5.
6. NumPy 2.5 manual, `numpy.convolve`. https://numpy.org/doc/stable/reference/generated/numpy.convolve.html . The formula `(a * v)_n = Σ_m a_m v_{n−m}` and mode `'valid'`. Used in section 1.
7. NumPy 2.5 manual, `numpy.correlate`. https://numpy.org/doc/stable/reference/generated/numpy.correlate.html . "Cross-correlation of two 1-dimensional sequences" and the formula `c_k = Σ_n a_{n+k} · conj(v_n)`. Used in sections 1 and 4.
8. NumPy 2.5 manual, `numpy.lib.stride_tricks.sliding_window_view`. https://numpy.org/doc/stable/reference/generated/numpy.lib.stride_tricks.sliding_window_view.html . The shape rule of the returned view. Used in section 3.
9. Y. LeCun, L. Bottou, Y. Bengio and P. Haffner, "Gradient-Based Learning Applied to Document Recognition", Proceedings of the IEEE, November 1998 (title, authors and date as printed on page 1 of the copy). http://yann.lecun.com/exdb/publis/pdf/lecun-98.pdf . Section II.A (the three architectural ideas; 340,908 connections and 60,000 parameters; the sub-sampling layer) and section II.B (C1: 156 parameters, 122,304 connections), read on pages 6 and 7 of the copy; Figure 2 for the map sizes. Used in sections 3 and 7 and in problem 2.
10. V. Dumoulin and F. Visin, "A guide to convolution arithmetic for deep learning", arXiv:1603.07285v2 (11 January 2018). https://arxiv.org/pdf/1603.07285v2 . Relationships 1, 5 and 6 (output sizes) and footnote 2 (convolution and cross-correlation "become interchangeable when the kernel is learned"). Used in sections 1 and 2. The chapter's original text already cites this guide.
11. A. Vaswani and others, "Attention Is All You Need", the repository's copy `paper/attention_is_all_you_need.txt`: Table 1 and section 4 (convolutional layers and path length), section 3.1 (`LayerNorm(x + Sublayer(x))`, `d_model = 512`), section 3.4 (shared embedding weights). Used in sections 4, 6 and 8 and in "Where this lives in real systems".
12. K. He, X. Zhang, S. Ren and J. Sun, "Deep Residual Learning for Image Recognition", arXiv:1512.03385. https://arxiv.org/abs/1512.03385 . The abstract's description of residual functions. Used in section 8. (The chapter's original text cites the paper's equations 1 and 2 and section 3.3; only the abstract was re-read for this layer.)
13. R. Zhang, "Making Convolutional Networks Shift-Invariant Again", arXiv:1904.11486 (2019). https://arxiv.org/abs/1904.11486 . The abstract's first sentences. Used in section 6.

14. PyTorch 2.15 documentation, `torch.nn.functional.scaled_dot_product_attention`. https://docs.pytorch.org/docs/2.15/generated/torch.nn.functional.scaled_dot_product_attention.html . Opened 2026-12-08 for this repair. The mask note says "True indicates values to participate in attention"; the causal implementation uses a lower triangular mask. Used in "Where this lives in real systems" to distinguish full from masked attention.
15. PyTorch 2.15 documentation, `torch.nn.BCEWithLogitsLoss`. https://docs.pytorch.org/docs/2.15/generated/torch.nn.BCEWithLogitsLoss.html . Opened 2026-12-08 for this repair: "combines a Sigmoid layer and the BCELoss" Used in the investigation's explanation of logits and the loss.

16. Python 3.13 documentation, "Binary arithmetic operations". https://docs.python.org/3.13/reference/expressions.html#binary-arithmetic-operations . Opened 2026-12-08 for the second review: "Division of integers yields a float". The same paragraph specifies that floor division on integer arguments returns an integer. Used in problem 3.
17. Python 3.13 documentation, "Ranges". https://docs.python.org/3.13/library/stdtypes.html#ranges . Opened 2026-12-08 for the second review: "The arguments to the range constructor must be integers". Used in problem 3's type check.
18. PyTorch 2.15 documentation, `torch.randn`. https://docs.pytorch.org/docs/2.15/generated/torch.randn.html . Opened 2026-12-08 for the second review: "a normal distribution with mean 0 and variance 1". Used for the random inputs in section 8 and the investigation's noise scale.

**Secondary sources to expand with**

1. Stanford CS231n notes, "Convolutional Neural Networks (CNNs / ConvNets)". https://cs231n.github.io/convolutional-networks/ . A second derivation of the output-size formula, written there as `(W − F + 2P)/S + 1`, with many worked layer-sizing examples and case studies of well-known networks.
2. A. Zhang, Z. Lipton, M. Li and A. Smola, "Dive into Deep Learning", chapter 6, "Convolutional Neural Networks". https://d2l.ai/chapter_convolutional-neural-networks/index.html . Sections 6.1 to 6.6 go from dense layers to convolutions, then padding, stride, channels, pooling and LeNet, each with runnable code.
3. The main tutorial of this repository: [Foundations Part 2](../../../tutorial/00_nn_foundations_2_architectures.md) (sections 1 to 8) and [chapter 26](../../../tutorial/26_beyond_text.md), for the same material at the level of whole networks and measured experiments.

**Unverified**

- The volume, issue and page range of the LeCun et al. article in the Proceedings of the IEEE are not printed on the pages that were read; only "PROC. OF THE IEEE, NOVEMBER 1998" is. They are therefore not given here.
- I. Goodfellow, Y. Bengio and A. Courville, "Deep Learning" (2016), chapter 9, is the standard textbook treatment. Its web page did not load in a readable form on 2026-12-08, so nothing in this chapter relies on it.
- The behaviour of `max_pool2d` at a tie (the gradient goes to the first maximum in row-major order) was observed in PyTorch 2.15.0 on one input. The documentation pages that were read do not state a tie rule.
