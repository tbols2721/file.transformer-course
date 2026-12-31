# Reconstruct spatial forward and reverse from ordinary arrays

Start with [the mathematical chapter](../13_convolutions_shared_weights_and_pooling.md) and [worked example 1](HAND_EXAMPLES.md). The learning task is to write the coordinate uses yourself. The loops below remain pseudocode for reconstruction; compare them with the [actual Python loop guide](PYTHON_CODE_GUIDE.md) and convolution.py (not included in public edition) after deriving the coordinates. You may build separate practice implementations with your own arrays.

## Read the existing ideas in their actual code

| Actual source | Read these actual definitions | Idea to transfer; boundary |
| --- | --- | --- |
| [Array tape](../array_autodiff/engine.py) | `_unbroadcast`, `Tape._binary`, `Tape._reduce`, `Tape.matmul`, `Tape.backward` | Reverse reuses accumulate, bias broadcasting reduces, matrix products have exact-shaped pullbacks. There is no convolution, general indexed gather/scatter or pooling method in this tape. `transpose` and `matmul` are restricted to rank two. |
| [Array chapter](../06_array_reverse_mode.md) | Differential/seed and repeated-parent derivations | A scalar seed determines the reverse request; an operation does not add a mean denominator. |
| NN09 model (not included in public edition) | `Network`, `Cache`, module functions `forward`, `objective`, `reverse` | An immutable parameter version and owned intermediate cache connect a matching forward/reverse. It accepts rank-two dense inputs; it is not a spatial network. `forward` returns a Cache whose logits are a field, not a `(Y,cache)` tuple. |
| NN11 core (not included in public edition) | `group_forward/backward`, `layer_norm_forward/backward`, `batch_norm_train_forward/backward`, `cache_values` | Exact group axes, full statistics derivative, detached diagnostics. Dense BN is explicitly rank two; last-axis LN groups whatever layout the caller deliberately supplies. NCHW's last axis is width, so directly applying it does not mean normalize channels. |
| [Transformer model](../../../documents/03_transformer/model.py) | `_feedforward_backward`, `_forward`, `loss_and_grad` | Shared feature biases sum over leading axes; postnorm residual reverse reverses the norm then adds routes. Token attention is not spatial correlation. |
| [Transformer reconstruction notebook](../../../documents/03_transformer/notebooks/04_residual_ffn_postnorm_dropout.ipynb) | Visible residual/feed-forward/normalization and fixed-mask teaching cells | Compare graph order and branch accumulation with a spatial residual sum. No image convolution is implemented there. |
| Staged residual teaching (not included in public edition) | Shape matching, projection derivatives and path cancellation | An independently reviewed source route that is not yet a canonical NN12 chapter; transfer the equations without assuming a convolution trainer. |

## A progressive implementation route

1. **Write shape and coordinate helpers on paper.** Start with a positive length L and finite list x. Compute E and Lo, then list each tap's original coordinate. Refuse zero/bool/noninteger stride and dilation, negative padding, nonexistent output and invalid groups explicitly. The contract must say whether empty outputs are supported; our first-scope teaching refuses them.
2. **Write one-dimensional forward using ordinary loops.** Set each output's accumulator to b once. For each tap, read zero if the original coordinate is outside x; otherwise multiply the input by the corresponding unflipped kernel entry. Calculate examples 1–4 without clever slicing. A direct loop is inspectable even when a later implementation optimizes it.
3. **Write input/kernel/bias reverse in those same coordinates.** Allocate fresh zero arrays. Sum each contribution; return arrays in original shapes. Verify signed seeds and boundary cases, rather than only an all-ones image. Do not update weights while evaluating a derivative.
4. **Add batch/channel axes and groups.** Compute g=floor(o/Og), global input channel g*Cg+c. Only then add the two spatial axes. Read every summation bound aloud. Use examples 5–7 to catch swapped channels, spatial axes and groups. Group validation belongs before computing any result.
5. **Make the cache an owned forward snapshot.** Retain parameter layout/version, copied X,K,b, padding/stride/dilation/groups, original shape and output shape. Return values detached from private cache arrays. A reverse must reject a mismatched parameter/version/cache rather than quietly read changed values. Diagnostics should return copies, not mutable handles. These are ordinary programming contracts, not security against a hostile interpreter.
6. **Implement the adjoint as scatter-add first.** A separate fixed-kernel adjoint takes the intended original input shape and uses the saved forward index map. Check example 8 and exercise 13. Do not implement an inverse by renaming the input reverse. A future transposed trainable layer requires its own parameter and bias declarations.
7. **Add pooling as another local function.** Average retains fixed divisor policy and counts; max retains real winner coordinates and a tie rule. Refuse windows with no real samples. Reverse only the matching cached winners. Separate smooth unique-winner checks from nonsmooth tie checks.
8. **Compose only after the primitive is understood.** Chain spatial layers, activations and deliberate reshapes. Residual addition requires equal logical coordinates or a specified shortcut. Channel/spatial normalization needs its own grouping and state contract. A classifier's objective, sampler, optimizer, checkpoint and held-out evaluation are later components; they are not solved by a correct kernel loop.

## Readable forward and reverse pseudocode

The following is an algorithm description; it is not a registered executable example. `inside(i,j)` tests real input bounds. Shapes, output extents and group widths have already been validated. `at` indexes by the named logical coordinates.

```text
for n, o, u, v in legal output coordinates:
    Y[n,o,u,v] = b[o]
    group = floor(o / output_channels_per_group)
    for c, a, t in legal local-channel/kernel coordinates:
        global_c = group*input_channels_per_group + c
        i = stride_h*u - pad_top + dilation_h*a
        j = stride_w*v - pad_left + dilation_w*t
        if inside(i,j):
            Y[n,o,u,v] += K[o,c,a,t] * X[n,global_c,i,j]

dX, dK, db = fresh zeros with X, K, b shapes
for n, o, u, v in legal output coordinates:
    q = Delta[n,o,u,v]
    db[o] += q
    group = floor(o / output_channels_per_group)
    for c, a, t in legal local-channel/kernel coordinates:
        global_c = group*input_channels_per_group + c
        i = stride_h*u - pad_top + dilation_h*a
        j = stride_w*v - pad_left + dilation_w*t
        if inside(i,j):
            dX[n,global_c,i,j] += q*K[o,c,a,t]
            dK[o,c,a,t] += q*X[n,global_c,i,j]
```

The outer output iteration sums all sample/spatial reuses of b. Putting that update inside the tap loop is a mathematical bug. The two inner accumulations use the same indices as forward; no reverse needs to guess stride divisibility or flip/crop conventions. When a parameter is deliberately tied across multiple calls, add those returned gradients at its common identity in the surrounding graph.

## Independent checks to design before numerical implementation

Use independent scalar sums for individual outputs, an explicitly assembled small matrix for the input adjoint, and hand-derived kernel/bias values. Finite differences of a fixed scalar probe should vary each input/kernel/bias coordinate separately with the same shape metadata. Multiple step sizes and absolute/relative tolerances must be fixed before accepting a runnable implementation; this packet supplies no executed numerical tolerance claim. A two-dimensional grouped/strided/padded fixture is necessary because one-dimensional unit-stride success does not cover those indexing paths.

An adjoint dot identity alone can pass when both forward and reverse consistently use the wrong flipped kernel or channel ordering. Hand outputs and parameter derivatives provide independent checks. For unique max pooling, certify positive winner gaps under both perturbations. At ties, test the selected branch and its directional counterexample. Refuse malformed/ragged/sparse/unsupported arrays and nonfinite calculations rather than silently replacing them. Preserve caller arrays, old caches and complete results on failed calls.

Later acceleration by patch matrices or library calls must match this coordinate function. A patch extraction map duplicates entries; its reverse scatters and adds, not reshapes. A framework comparison additionally requires matching layout, padding asymmetry, groups, kernel orientation, dtype, reduction order and tie/ceil policies. No framework installation, accelerated execution or training experiment is part of this packet.
