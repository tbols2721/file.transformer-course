# 09 Trainable deep dense networks

<!-- steps-layer: 2026-12-08 -->

This chapter has a step-by-step layer added on 2026-12-08. The original text is unchanged. After each numbered section there is a "Step by step" part that slows the section down: how to say each formula aloud, the questions to ask about it, the arithmetic by hand with one operation per step, the same calculation in Python explained line by line, and a picture. One experiment runs through the whole layer: a ten-bank network that does not train is trained under a sequence of configurations (starting scale, activation, step size, optimizer). Some stages change two settings together; the sequence compares configurations without proving that each change is necessary. Those runs are practice runs for this layer; they are separate from the chapter's recorded 25-run study. Run every snippet yourself, and predict its output before you run it.

This chapter reconstructs a dense model, its scalar objective and complete training state. The construction contract (not included in public edition), teaching, runnable implementation, first scientific outcome, report and four designed desktop mechanisms have separate independent acceptances. The recorded-results explorer has separate independent acceptance; canonical reader publication is independently accepted. Hand calculations below are stipulated examples; the observed report (not included in public edition) contains every outcome of the one prespecified 25-run study. Start with these derivations, then use the [code-reading guide](deep_training/README.md). The release rules govern only the immutable, prespecified 25-run evidence protocol. You may use the public `Network` and `Dataset` interfaces with your own arrays to build and train a separate practice network without agent approval; keep its outputs separate from the accepted evidence.

## Prerequisites

Read [NN06 array reverse mode](06_array_reverse_mode.md), [NN07 batches and evaluation](07_minibatches_and_held_out_evaluation.md), and the [NN08 initialization and signal propagation](08_initialization_and_signal_propagation.md). NN08 supplies initialization and local signal interpretation; this chapter adds an objective and update state. Use [072 finite information](../../lessons/09_information_and_learning/072_finite_entropy_cross_entropy_and_kl_divergence.md), [073 stable logits](../../lessons/09_information_and_learning/073_stable_log_sum_exp_softmax_and_log_loss.md) and [074 finite-class selection guarantees](../../lessons/09_information_and_learning/074_finite_hypothesis_classes_uniform_convergence_and_erm.md). Their assumptions remain in force; a finite number of labels does not create a finite hypothesis class.

Use [046 reverse mode](../../lessons/05_calculus/046_multivariable_chain_rule_and_reverse_mode.md), [062 reductions](../../lessons/07_scientific_python/062_broadcasting_reductions_and_matrix_derivatives.md), [064 ownership](../../lessons/07_scientific_python/064_numpy_dtypes_ownership_and_numerical_contracts.md) and [Adam's full derivation](../../documents/02_adam/TUTORIAL.md). Predict shapes and state changes before inspecting an implementation. First-order derivatives, mean losses and finite arrays suffice here; there is no second-order tape, GPU framework, regularization or general convergence theorem supplied by this unit.

## Learning goals

Reconstruct an arbitrary-depth dense forward/cache/reverse assembly; differentiate a stable categorical batch mean using the actual batch size; state the ReLU kink convention and audit only valid smooth branches; pack named banks without changing coordinate meaning; distinguish a derivative from an optimizer transition; identify every state needed for exact continuation; and trace complete, failed and missing candidates through a held-out selection. Explain what a diagnostic, fixed-budget comparison and retained failure establish.

## Mental model

A model maps inputs to scores at fixed parameters. A scalar loss says which changes in those scores matter. Reverse mode accumulates the loss derivatives of shared parameters. An optimizer and sampler turn those derivatives into a transition from one complete state to another. Validation chooses among completed candidates; a sealed test evaluates a fixed bundle. Those are different functions. A correct derivative does not itself promise a good update, a useful classifier or a transferable result.

## Speaking the language

| Object | Spoken reading and meaning |
| --- | --- |
| B, C, D | Actual batch row count, class count, number of hidden banks |
| H₀=X | “H zero equals X”: input rows, shape (B,n₀) |
| W_l, b_l | Weight bank and bias of layer l, shapes (n_(l−1),n_l) and (n_l,) |
| Z_l, H_l | Affine preactivation and activated hidden rows |
| O, P, Y | Linear output logits, class probabilities and fixed one-hot targets, shape (B,C) |
| L=(1/B)Σ_iℓ_i | Scalar mean loss: divide by examples, not classes |
| dH, dZ | Entrywise derivatives ∂L/∂H and ∂L/∂Z, also called reverse adjoints |
| δh | A forward perturbation; it is not the same object as dH |
| layout | Names, shapes, offsets and row-major order assigning meaning to each flat coordinate |
| cache version | Identity of the parameter state used to produce cached forward values |
| θ,m,v,t | Adam parameters, first moment, second raw moment and accepted optimizer-step count |
| proposed / accepted transition | Computed candidate next state / transition whose commit event has been retained |
| diagnostic / update | Measurement at a committed state / change determined by the training transition |
| slot / valid predictor | A prespecified reporting position / an available finite completed model eligible for evaluation |

Read ∂L/∂W_l,ij as “the derivative of scalar L with respect to incoming coordinate i, outgoing coordinate j of layer l.” The sample index is separate: the same W_l,ij is used in every row, so its derivative sums their contributions. Distinguish a sum over sample reuse from the mean normalization already supplied by L.

## 1. Forward composition comes before training

For l=1,…,D, form Z_l=H_(l−1)W_l+b_l, then H_l=f_l(Z_l). The final bank is linear: O=H_DW_(D+1)+b_(D+1). If D=0, O=XW₁+b₁ is an affine classifier. There is no output ReLU or sigmoid hidden inside this definition; the categorical objective performs normalization of logits. Hidden activations may differ by bank, although the proposed study uses one shared activation name per model.

For B=5 and widths 3→4→2→3, the three W shapes are (3,4), (4,2), (2,3), with bias lengths 4,2,3. The hidden arrays have shapes (5,4), (5,2); O has shape (5,3). There are (12+4)+(8+2)+(6+3)=35 parameters. B affects reuse and reduction, not the parameter count.

Cache the owned X, each Z/H and local slope, and O at one parameter version. A cache is a table from that particular forward map. It is not a promise that recomputing after an update would produce the same table. Input copies prevent later caller mutation from changing the derivative question. A stale-cache guard prevents pairing old hidden values with new banks merely because shapes still match.

### Step by step: the forward pass, its shapes, and what the starting weights do to the signal

This part slows down four things in the section: the forward formulas, the count of shapes and parameters, the cache, and one fact the section does not measure: whether any signal reaches the last hidden bank at all. That measurement starts the comparison that runs through this chapter.

**The repair that runs through this chapter.** We take one network that does not train and compare a sequence of changes to its settings. The network has ten hidden banks of width 16 (so `D=10`), the activation tanh, starting weights drawn with standard deviation 0.01, and plain gradient descent with step size 0.001. The task is the chapter's own (section 9): the 625 integer pairs `(a,b)` with `a,b∈{−12,…,12}`, input `x=(a/12,b/12)`, and three classes by distance from the origin. We train on all 625 points at once (a **full batch**: every row is in the batch, so `B=625`). Each configuration gets a measurement. The settings considered, in order, are: the scale of the starting weights (this section and section 3), the saturation of the activation (section 4), the step size against the largest curvature (section 6), and the optimizer (section 6). Section 10 puts the whole ladder in one table. These runs are practice runs written for this layer. They are not part of the chapter's recorded 25-run study, and no number from them belongs in that record.

**Say it aloud.** Read `Z_l=H_(l−1)W_l+b_l` in two ways.

- Symbol by symbol: "Z sub l equals H sub l minus one, times W sub l, plus b sub l."
- By meaning: "take the rows that came out of the previous bank, mix their coordinates with this bank's weights, then shift every row by this bank's bias."
- Read `H_l=f_l(Z_l)` as "H sub l equals f sub l of Z sub l": apply the activation to every entry, one entry at a time.
- Read `O=H_DW_(D+1)+b_(D+1)` as "O equals H sub D times W sub D plus one, plus b sub D plus one". Say "the output bank is linear". Do not say "the output layer has a softmax": in this chapter the normalisation belongs to the loss (section 2), not to the model.
- A **bank** is this chapter's word for one layer's weight matrix together with its bias vector. A **preactivation** is the value `Z` before the activation is applied. A **logit** is one entry of `O`: an unconstrained score for one class.
- The product `H_(l−1)W_l` is a matrix product, not an entrywise product. Say "H times W" and check that the number of columns of H equals the number of rows of W.

**How to think about it.**

1. What kind of object is each symbol? `H_(l−1)` is an array with one row per example, shape `(B,n_(l−1))`. `W_l` is an array of shape `(n_(l−1),n_l)`. `b_l` is a vector of length `n_l`. `Z_l` and `H_l` have shape `(B,n_l)`.
2. What is fixed and what varies? During one forward pass the parameters are fixed and the rows vary. During training the parameters change between passes. A cache belongs to one parameter version.
3. Why does the shape `(B,n_(l−1))` times `(n_(l−1),n_l)` work? The inner sizes agree, so the product has the outer sizes `(B,n_l)`: one row per example, one column per unit of the new bank.
4. How does a vector of length `n_l` get added to an array of shape `(B,n_l)`? By broadcasting (lesson 062): the same bias row is added to every example row.
5. Does `B` change the number of parameters? No. `B` is the number of rows that reuse the same parameters.
6. What would break it? A width mismatch between consecutive banks; an activation applied to the output bank by mistake; a cache from an older parameter version.
7. What is the smallest example? `D=0`: no hidden bank, `O=XW₁+b₁`, an affine classifier (a matrix product plus a shift).
8. What does the formula not say? It does not say that the numbers in `H_l` have a useful size. The formula is correct for any weights, including weights that make every `H_10` entry `10⁻¹⁵`. Correct shapes do not imply a trainable network.

**By hand, every step.** Task A: the shapes and the parameter count for `B=5` and widths `3→4→2→3`.

1. List the widths: `n₀=3`, `n₁=4`, `n₂=2`, `n₃=3`. There are two hidden banks (`D=2`) and one output bank.
2. Bank 1: `W₁` has shape `(n₀,n₁)=(3,4)`, so `3·4=12` weights. `b₁` has length `n₁=4`. Subtotal `12+4=16`.
3. Bank 2: `W₂` has shape `(4,2)`, so `4·2=8` weights. `b₂` has length 2. Subtotal `8+2=10`.
4. Output bank: `W₃` has shape `(2,3)`, so `2·3=6` weights. `b₃` has length 3. Subtotal `6+3=9`.
5. Add the subtotals: `16+10=26`, then `26+9=35` parameters.
6. Shapes of the values: `H₀=X` is `(5,3)`; `Z₁` and `H₁` are `(5,4)`; `Z₂` and `H₂` are `(5,2)`; `O` is `(5,3)`.
7. Check by a different route. Count all weights first, then all biases: `12+8+6=26` weights and `4+2+3=9` biases, `26+9=35`. The same total.
8. General rule: bank `l` holds `n_(l−1)·n_l+n_l=(n_(l−1)+1)·n_l` parameters. Check with bank 1: `(3+1)·4=16`.

Task B: one forward pass with numbers. This is the chapter's own hand example from "Translation practice", used again in sections 2 and 3. One input `x=2`. Two hidden ReLU banks with one unit each: `w₁=0.5`, `b₁=0`; `w₂=2`, `b₂=0`. Output weights `(1,−1)` and output biases `(−2,2)`.

1. `z₁=x·w₁+b₁=2·0.5+0=1`. (Definition of the affine preactivation.)
2. `h₁=ReLU(z₁)=max(0,1)=1`. (Definition of ReLU.)
3. `z₂=h₁·w₂+b₂=1·2+0=2`.
4. `h₂=max(0,2)=2`.
5. First logit: `O₀=h₂·1+(−2)=2−2=0`.
6. Second logit: `O₁=h₂·(−1)+2=−2+2=0`.
7. So `O=(0,0)`. The cache now holds `x=2`, `z₁=1`, `h₁=1`, `z₂=2`, `h₂=2`, `O=(0,0)`. Section 3 reads this cache backwards.

Task C: how large is the signal at the last hidden bank? Use the broken network: tanh, starting weights with standard deviation `s=0.01`, zero biases. The **root mean square** (rms) of an array is the square root of the mean of its squared entries; it measures the typical size of an entry.

1. For a tiny input `z`, `tanh(z)` is very close to `z` (the slope of tanh at 0 is 1, section 4). So while the values are tiny, each bank acts almost as `H_l≈H_(l−1)W_l`.
2. One entry of `Z_l` is a sum of `n_(l−1)` terms `h·w`. If the weights are independent with mean 0 and variance `s²`, and independent of the inputs, the mean square of that entry is `n_(l−1)·s²·(mean square of an input entry)`. (This is the one-step law of NN08 section 5; it holds for the average over random weights, not for one draw.)
3. Take square roots: `rms(Z_l)≈s·√n_(l−1)·rms(H_(l−1))`. Each bank multiplies the typical size by `s·√n_(l−1)`.
4. Bank 1 has `n₀=2` inputs: factor `0.01·√2≈0.01414`.
5. Banks 2 to 10 have 16 inputs: factor `0.01·√16=0.01·4=0.04` each, nine times.
6. The input has rms 0.6009 (measured below). Prediction: `rms(H₁₀)≈0.6009·0.01414·0.04⁹`.
7. `0.04⁹=4⁹·10⁻¹⁸=262144·10⁻¹⁸≈2.62·10⁻¹³`.
8. `0.6009·0.01414=0.008496726`. Then `0.008496726·2.62·10⁻¹³≈2.2·10⁻¹⁵` (two significant digits). Retaining `√2` instead of its rounded value gives `2.228·10⁻¹⁵` to four significant digits in the snippet.
9. Check against the run below: the measured value is `2.210·10⁻¹⁵`. The signal has shrunk by fourteen powers of ten. The last hidden bank sends almost the same row, a row of numbers near zero, for every input. The rows still differ; small amplitude is not loss of all input information. The measured difficulty is making useful updates at the stated scales and rates.
10. The repair is a scale that makes the factor close to 1. With `s=√(2/(n_in+n_out))` (the **Xavier** or **Glorot** scale: the variance `2/(n_in+n_out)` of NN08 section 5) and widths 16 and 16, `s=√(2/32)=0.25` and the factor is `0.25·4=1`.

**In Python, line by line.** First the shapes: plain Python for the count, then NumPy for a forward pass, then the hand example.

<!-- run:NN09-01 -->
```python
# Part A: plain Python. Count shapes and parameters for widths 3 -> 4 -> 2 -> 3.
widths = [3, 4, 2, 3]
total = 0
for layer in range(1, len(widths)):
    n_in = widths[layer - 1]
    n_out = widths[layer]
    n_weights = n_in * n_out
    n_biases = n_out
    total = total + n_weights + n_biases
    print(f"bank {layer}: W shape ({n_in},{n_out}) = {n_weights} weights, b length {n_biases}, running total {total}")
print("parameters:", total)

# Part B: NumPy. One forward pass for B = 5 rows; print every shape.
import numpy as np

rng = np.random.default_rng(0)
B = 5
X = rng.standard_normal((B, widths[0]))
Ws = [rng.standard_normal((widths[i], widths[i + 1])) for i in range(len(widths) - 1)]
bs = [np.zeros(widths[i + 1]) for i in range(len(widths) - 1)]

H = X
print("H0 = X shape:", H.shape)
for layer in range(len(Ws) - 1):                 # hidden banks only
    Z = H @ Ws[layer] + bs[layer]
    H = np.maximum(Z, 0.0)
    print(f"Z{layer + 1} shape: {Z.shape}   H{layer + 1} shape: {H.shape}")
O = H @ Ws[-1] + bs[-1]                          # the output bank is linear: no activation
print("O shape:", O.shape)
print("parameters counted from the arrays:", sum(W.size for W in Ws) + sum(b.size for b in bs))

# Part C: the chapter's hand example, one input, two ReLU banks, two classes.
x = 2.0
w1, b1 = 0.5, 0.0
w2, b2 = 2.0, 0.0
w_out, b_out = (1.0, -1.0), (-2.0, 2.0)
z1 = x * w1 + b1
h1 = max(z1, 0.0)
z2 = h1 * w2 + b2
h2 = max(z2, 0.0)
O_hand = tuple(h2 * w_out[j] + b_out[j] for j in range(2))
print("hand example: z1 =", z1, " h1 =", h1, " z2 =", z2, " h2 =", h2, " O =", O_hand)
```
<!-- out:NN09-01 -->
```text
bank 1: W shape (3,4) = 12 weights, b length 4, running total 16
bank 2: W shape (4,2) = 8 weights, b length 2, running total 26
bank 3: W shape (2,3) = 6 weights, b length 3, running total 35
parameters: 35
H0 = X shape: (5, 3)
Z1 shape: (5, 4)   H1 shape: (5, 4)
Z2 shape: (5, 2)   H2 shape: (5, 2)
O shape: (5, 3)
parameters counted from the arrays: 35
hand example: z1 = 1.0  h1 = 1.0  z2 = 2.0  h2 = 2.0  O = (0.0, 0.0)
```

- `widths = [3, 4, 2, 3]` holds `n₀` to `n₃`. Say: "widths is the list three, four, two, three".
- `for layer in range(1, len(widths)):` runs `layer` over 1, 2, 3: one pass per bank. `range(1, 4)` stops before 4.
- `n_in = widths[layer - 1]` and `n_out = widths[layer]` pick the two sizes that the bank connects.
- `total = total + n_weights + n_biases` keeps a running total. After the three passes it holds 16, then 26, then 35.
- `rng = np.random.default_rng(0)` makes a NumPy random generator with seed 0, so the numbers repeat on every run. From here the code is NumPy.
- `X = rng.standard_normal((B, widths[0]))` draws a `(5,3)` array from the standard normal distribution (mean 0, standard deviation 1).
- `Ws = [...]` is a list of three weight arrays with shapes `(3,4)`, `(4,2)`, `(2,3)`. `bs` is the list of three zero bias vectors.
- `Z = H @ Ws[layer] + bs[layer]`: `@` is the matrix product. Say: "Z is H matmul W, plus b". The bias vector is broadcast over the five rows.
- `H = np.maximum(Z, 0.0)` applies ReLU to every entry. After this line `H` holds the new hidden rows and the old ones are gone; a real implementation keeps them in a cache.
- `O = H @ Ws[-1] + bs[-1]`: index `-1` is the last bank. No activation follows: the output bank is linear.
- Part C repeats Task B with plain Python numbers; `max(z1, 0.0)` is ReLU for one number. The output `O = (0.0, 0.0)` matches the hand calculation.

Now the first measurement of the repair: the size of the signal at every hidden bank of the ten-bank network, for three scales of the starting weights.

<!-- run:NN09-02 -->
```python
import numpy as np


def grid_task():
    """The chapter's task: 625 integer pairs (a, b), three classes by distance from the origin."""
    a = np.arange(-12, 13)
    A, Bb = np.meshgrid(a, a, indexing="ij")
    r2 = (A ** 2 + Bb ** 2).ravel()
    X = np.stack([A.ravel() / 12, Bb.ravel() / 12], axis=1)
    y = np.where(r2 <= 16, 0, np.where(r2 <= 64, 1, 2))
    return X, y


def make_banks(widths, std, seed):
    """Normal weights with standard deviation `std` ('xavier' = sqrt(2 / (fan_in + fan_out))), zero biases."""
    rng = np.random.default_rng(seed)
    Ws, bs = [], []
    for n_in, n_out in zip(widths[:-1], widths[1:]):
        s = np.sqrt(2.0 / (n_in + n_out)) if std == "xavier" else std
        Ws.append(rng.standard_normal((n_in, n_out)) * s)
        bs.append(np.zeros(n_out))
    return Ws, bs


X, y = grid_task()
widths = [2] + [16] * 10 + [3]                    # ten hidden banks of width 16
print("rows:", X.shape[0], " class counts:", np.bincount(y).tolist())
print("rms of the input X:", round(float(np.sqrt((X ** 2).mean())), 4))
print()
print("layer   std=0.01      std=3.0       xavier")
table = {}
for std in (0.01, 3.0, "xavier"):
    Ws, bs = make_banks(widths, std, seed=0)
    H = X
    rms = []
    for W, b in zip(Ws[:-1], bs[:-1]):
        H = np.tanh(H @ W + b)
        rms.append(float(np.sqrt((H ** 2).mean())))
    table[std] = rms
for layer in range(10):
    print(f"H{layer + 1:<5d} {table[0.01][layer]:.3e}    {table[3.0][layer]:.3e}    {table['xavier'][layer]:.3e}")
ratio = table[0.01][9] / table[0.01][8]
print()
print("std=0.01: rms(H10) / rms(H9) =", round(ratio, 4), "  compare 0.01 * sqrt(16) =", 0.01 * 4)
predicted = 0.6009 * (0.01 * np.sqrt(2)) * (0.01 * np.sqrt(16)) ** 9
print("std=0.01: predicted rms(H10) = 0.6009 * (0.01 sqrt 2) * 0.04^9 =", f"{predicted:.3e}", "  measured:", f"{table[0.01][9]:.3e}")
```
<!-- out:NN09-02 -->
```text
rows: 625  class counts: [49, 148, 428]
rms of the input X: 0.6009

layer   std=0.01      std=3.0       xavier
H1     6.908e-03    7.769e-01    2.165e-01
H2     3.306e-04    9.652e-01    2.433e-01
H3     1.537e-05    9.644e-01    2.539e-01
H4     5.804e-07    9.627e-01    2.229e-01
H5     1.576e-08    9.524e-01    1.456e-01
H6     7.080e-10    9.683e-01    1.576e-01
H7     2.612e-11    9.608e-01    1.472e-01
H8     1.184e-12    9.630e-01    1.616e-01
H9     5.302e-14    9.606e-01    1.699e-01
H10    2.210e-15    9.648e-01    1.738e-01

std=0.01: rms(H10) / rms(H9) = 0.0417   compare 0.01 * sqrt(16) = 0.04
std=0.01: predicted rms(H10) = 0.6009 * (0.01 sqrt 2) * 0.04^9 = 2.228e-15   measured: 2.210e-15
```

- `grid_task()` builds the 625 inputs and their classes. `np.meshgrid(a, a, indexing="ij")` makes two `(25,25)` arrays holding every pair `(a,b)`; `.ravel()` flattens each to length 625. `np.where(r2 <= 16, 0, np.where(r2 <= 64, 1, 2))` writes the class rule of section 9.
- `make_banks(widths, std, seed)` draws the weights. `rng.standard_normal((n_in, n_out)) * s` draws from a normal distribution with mean 0 and standard deviation `s` (multiplying a standard normal draw by `s` scales its standard deviation to `s`).
- `widths = [2] + [16] * 10 + [3]` is the list `[2, 16, 16, …, 16, 3]` with ten 16s.
- In the loop `H = np.tanh(H @ W + b)` is one hidden bank. `rms.append(...)` records `√(mean of H²)` after each bank.
- Read the table by columns. With `std=0.01` each row is about 0.04 times the row above it, and bank 10 holds `2.2·10⁻¹⁵`. With `std=3.0` the activation rms is 0.7769 at bank 1 and about 0.95–0.97 at later banks. An rms describes the whole array; it does not say that every entry is near tanh’s limit. Section 4 counts entries with slope below 0.01: 13.72%, 73.42% and 80.64% at banks 1, 5 and 10. Since the slope is `1−H²`, this threshold means `|H|>√0.99≈0.994987` (six decimal places). With the Xavier scale the values stay between 0.14 and 0.26 through all ten banks.
- The last two printed lines check the hand prediction of Task C: the measured ratio between consecutive banks is 0.0417 against the predicted 0.04, and the measured `rms(H₁₀)` is `2.210·10⁻¹⁵` against the predicted `2.228·10⁻¹⁵`.

**Picture.**

![Two panels for a ten-bank tanh network before training. Left: the root mean square of the activations at each hidden bank on a logarithmic axis; the line for standard deviation 0.01 falls steadily from about 0.007 to about 2e-15, the line for standard deviation 3.0 stays near 1, and the Xavier line stays near 0.2. Right: the norm of the loss derivative for each bank's weights; the 0.01 line lies near 1e-31, the 3.0 line falls from about 200 to about 1, and the Xavier line is level near 0.07.](../../figures/NN09_signal_by_layer.png)

Look at the left panel first. The horizontal axis is the hidden bank, from 1 (next to the input) to 10. The vertical axis is the rms of that bank's activations on a logarithmic scale, so a straight falling line means "multiplied by the same factor at every bank". The orange-red line with circles (standard deviation 0.01) is that straight falling line: the factor is 0.04. The orange dashed line with squares (standard deviation 3.0) lies at the top, near 1. The blue line with triangles (Xavier) stays level. Conclude: only the level line carries a signal of usable size to the last bank without pressing tanh against its limit. The right panel is the same network read backwards; section 3 explains it.

**Common mistake.** Keeping the caller's input array in the cache instead of a copy. The section says: "Input copies prevent later caller mutation from changing the derivative question." Here the caller reuses its buffer after the forward pass, and the reverse pass reads the changed array.

<!-- run:NN09-03 -->
```python
import numpy as np

X = np.array([[1.0, 2.0], [3.0, 4.0]])
W = np.array([[1.0], [1.0]])

cache_alias = {"X": X}            # wrong: the cache holds the caller's array itself
cache_owned = {"X": X.copy()}     # right: the cache owns a copy

O = X @ W                         # forward pass at the original X
print("O at forward time:", O.ravel().tolist())

X *= 10.0                         # the caller reuses its buffer for the next batch

dO = np.array([[1.0], [1.0]])
print("dW from the aliased cache:", (cache_alias["X"].T @ dO).ravel().tolist())
print("dW from the owned cache:  ", (cache_owned["X"].T @ dO).ravel().tolist())
print("same object as the caller's X?", cache_alias["X"] is X, cache_owned["X"] is X)
```
<!-- out:NN09-03 -->
```text
O at forward time: [3.0, 7.0]
dW from the aliased cache: [40.0, 60.0]
dW from the owned cache:   [4.0, 6.0]
same object as the caller's X? True False
```

The forward pass saw `X=[[1,2],[3,4]]`, so the correct `dW` for `dO=(1,1)ᵀ` is `Xᵀ·dO=(1+3, 2+4)=(4,6)`. The aliased cache returns `(40,60)`: ten times too large, with no error message, because `X *= 10.0` changed the one array that both names point to. How to notice it: `cache["X"] is X` is `True`. The repair: store `X.copy()`. NumPy's `copy` method returns a new array that owns its own memory (lesson 064).

**Why a researcher cares.** The scale of the starting weights decides whether a deep network can start learning, and it is set by one line that is easy to overlook. In this project's Transformer, `_init_weights` in [`code/transformer.py`](../../../code/transformer.py) (lines 288 to 297) applies `nn.init.xavier_uniform_` to non-embedding weight matrices and draws the embeddings with standard deviation `d_model^-0.5`. [Chapter 18, section 18.8](../../../tutorial/18_optimization_deep_dive.md#188-initialization-in-depth-block-g) derives the variance of a signal through one linear layer, the same factor `n_in·s²` as Task C. When a new architecture "does not train", measure the rms of every layer's output on one batch before you change the optimizer: a value near `10⁻¹⁵` or a layer pinned at its limit flags a possible scale problem. It does not by itself establish why training failed.

## 2. Stable categorical loss and its one mean denominator

A class logit is an unconstrained score. For an observed integer class y_i, define the one-hot target Y_ij=1 when j=y_i and zero otherwise. Predict the index of the largest stored logit (argmax); if stored logits tie exactly, choose the smallest class index. This stored tie convention does not claim that exact real-valued scores tied before rounding. For row i, let m_i=max_jO_ij and c_ij=O_ij−m_i. Write a_i=log Σ_jexp(c_ij) and log P_ij=c_ij−a_i. For a fixed one-hot target, ℓ_i=−Σ_jY_ij log P_ij=a_i−Σ_jY_ij c_ij. The centering keeps every exponent at most one. It does not change the exact mathematical probabilities, because a common score shift cancels.

Differentiate the exponential normalization: ∂a/∂c_j=P_j. The fixed target derivative is −Y_j, so ∂ℓ/∂O_j=P_j−Y_j. The centering derivative cancels because Σ_j(P_j−Y_j)=0. A reference may therefore hold its current centering constant fixed while differentiating a smooth log-sum-exp expression. It still must calculate the correct scalar value and target axis.

For the batch mean L=(1/B)Σ_iℓ_i, dO=(P−Y)/B. There is no division by C. Each target row represents one observed class, not C independent labels whose losses should be averaged. With a short last batch, B is its actual row count. Once dO includes that denominator, later shared-bias sums do not divide again.

**Calculated B=2, C=3 example:** use O rows (log 2,0,0), (0,log 2,0), target classes 0 and 2. P rows are (1/2,1/4,1/4), (1/4,1/2,1/4). The losses are log 2 and log 4; their mean is 3 log 2 / 2. dO rows are (−1/4,1/8,1/8) and (1/8,1/4,−3/8). Their row sums are zero. Dividing by C would scale the whole derivative by 2/3 and answer a different objective.

For O=(0,−1000) and target class 1, the stable loss is log(1+exp(−1000))+1000. Float64 stores the small exponential as zero, yielding stored loss 1000 and rounded derivative (1,−1). The exact finite-logit probability remains positive. Computing −log(stored P_1) instead would create an infinity from the rounded zero. Stable loss and stored-probability support answer different questions; [project09](../../projects/09_stable_logits/README.md) makes that boundary explicit.

### Step by step: from logits to one mean loss and its derivative `dO`

This part slows down the centred log-sum-exp, the loss of one row, the derivative `P−Y`, the single division by `B`, and the two numerical examples of the section. Lesson 073 derived the stable formulas; here they are applied row by row.

**Say it aloud.**

- `m_i=max_jO_ij`: "m sub i equals the maximum over j of O sub i j": the largest logit in row i.
- `c_ij=O_ij−m_i`: "c sub i j equals O sub i j minus m sub i": every logit of the row, measured down from the largest one. Every `c_ij` is zero or negative.
- `a_i=log Σ_jexp(c_ij)`: "a sub i equals the log of the sum over j of e to the c sub i j". By meaning: the log of the normaliser of row i, after centring.
- `log P_ij=c_ij−a_i`: "log P sub i j equals c sub i j minus a sub i": the log of the probability the model gives class j for example i.
- `ℓ_i=−Σ_jY_ij log P_ij`: "ell sub i equals minus the sum over j of Y sub i j times log P sub i j". Because `Y` is one-hot, only the observed class survives: "minus the log of the probability of the class that was observed".
- `L=(1/B)Σ_iℓ_i`: "L equals one over B times the sum over i of ell sub i": the mean of the row losses.
- `dO=(P−Y)/B`: "d O equals P minus Y, all over B". By meaning: "for every example and class, predicted probability minus target, shared out over the B examples".
- Do not read `dO` as "a small change in O". In this chapter `dO` names the array of derivatives `∂L/∂O_ij` (a **reverse adjoint**). A small forward change is written `δ`.

**How to think about it.**

1. What kind of object is `L`? One number for the whole batch. Reverse mode needs one scalar at the end.
2. What kind of object is `dO`? An array with the same shape as `O`, `(B,C)`. Entry `(i,j)` says how much `L` changes per unit change of logit `(i,j)`.
3. What is fixed? The targets `Y` and, during one derivative, the parameters.
4. Why subtract the maximum first? `exp` of a large number overflows. After centring, the largest exponent is `exp(0)=1`, so nothing overflows, and the probabilities are unchanged because a common shift of a row's logits cancels in the ratio.
5. Where does the one division by `B` come from? From the word "mean" in the definition of `L`, and from nowhere else.
6. Why is there no division by `C`? Each row has one observed class, not `C` separate labels. The sum over `j` in `ℓ_i` has one nonzero term.
7. What would break it? Dividing by a nominal batch size when the last batch is shorter; dividing the bias gradient by `B` a second time; computing `−log` of a stored probability that has rounded to zero.
8. What is the smallest check? Every row of `dO` sums to zero, because both `P_i` and `Y_i` sum to one.

**By hand, every step.** The section's example: `B=2`, `C=3`, logit rows `(log 2,0,0)` and `(0,log 2,0)`, target classes 0 and 2.

Row 0.

1. Largest logit: `m₀=log 2` (since `log 2≈0.693>0`).
2. Centred logits: `c₀=(log 2−log 2, 0−log 2, 0−log 2)=(0,−log 2,−log 2)`.
3. Exponentials: `exp(0)=1`, `exp(−log 2)=1/2`, `exp(−log 2)=1/2`. (Rule: `exp(−log 2)=1/exp(log 2)=1/2`.)
4. Their sum: `1+1/2+1/2=2`. So `a₀=log 2`.
5. Probabilities: `P₀=(1/2, (1/2)/2, (1/2)/2)=(1/2,1/4,1/4)`. They sum to 1.
6. Target class 0, so `Y₀=(1,0,0)` and `ℓ₀=−log P₀₀=−log(1/2)=log 2`.

Row 1.

7. `m₁=log 2`; `c₁=(−log 2,0,−log 2)`; exponentials `(1/2,1,1/2)`; sum 2; `P₁=(1/4,1/2,1/4)`.
8. Target class 2, so `Y₁=(0,0,1)` and `ℓ₁=−log(1/4)=log 4=2 log 2`.

The mean and the derivative.

9. `L=(ℓ₀+ℓ₁)/B=(log 2+2 log 2)/2=3 log 2/2≈1.039721`.
10. `P₀−Y₀=(1/2−1, 1/4−0, 1/4−0)=(−1/2,1/4,1/4)`. Divide by `B=2`: `dO₀=(−1/4,1/8,1/8)`.
11. `P₁−Y₁=(1/4,1/2,1/4−1)=(1/4,1/2,−3/4)`. Divide by 2: `dO₁=(1/8,1/4,−3/8)`.
12. Check: row sums `−1/4+1/8+1/8=0` and `1/8+1/4−3/8=0`.
13. Check by a different route, without centring: row 0 has exponentials `(2,1,1)` with sum 4, so `P₀=(2/4,1/4,1/4)=(1/2,1/4,1/4)`. The same probabilities: centring changed the arithmetic, not the answer.

Why `∂ℓ/∂O_j=P_j−Y_j`, slowed down (one row, index i dropped).

- To show: the derivative of `ℓ=a−Σ_jY_jc_j` with respect to logit `O_j` is `P_j−Y_j`.
- May be assumed: `Y` is fixed and sums to 1; the chain rule; `d/du log u=1/u`; `d/du exp(u)=exp(u)`.

1. Write the loss without centring: `ℓ=log Σ_kexp(O_k)−Σ_kY_kO_k`. (Centring subtracts `m` inside the log-sum and adds it back through `Σ_kY_k·m=m`; the two cancel.)
2. Differentiate the first term with respect to `O_j`: `(1/Σ_kexp(O_k))·exp(O_j)`. (Chain rule: derivative of log, then of the sum, in which only the term `k=j` depends on `O_j`.)
3. That quotient is `P_j`. (Definition of the softmax probability.)
4. Differentiate the second term: `−Y_j`. (Only the term `k=j` contains `O_j`.)
5. Add: `∂ℓ/∂O_j=P_j−Y_j`.
6. Where each hypothesis is used: "Y fixed" in step 4; "Y sums to 1" in step 1.

The extreme row `O=(0,−1000)` with target class 1.

1. `m=0`; `c=(0,−1000)`; `a=log(1+exp(−1000))`.
2. `ℓ=a−c₁=log(1+exp(−1000))+1000`.
3. In float64, `exp(−1000)` is stored as 0 (it is far below the smallest positive float64, the subnormal `2⁻¹⁰⁷⁴≈4.94·10⁻³²⁴`; the smallest positive normal value is `2⁻¹⁰²²≈2.23·10⁻³⁰⁸`). So the stored `a` is `log(1)=0` and the stored loss is `1000`.
4. Stored probabilities `(1,0)`; `dO=(1−0, 0−1)/1=(1,−1)`.
5. The other route, `−log(stored P₁)=−log(0)`, is infinite. The loss is finite; that route's rounding is not.

**In Python, line by line.** Exact fractions first, then the stable NumPy function, then the extreme row.

<!-- run:NN09-04 -->
```python
import math
from fractions import Fraction

# Part A: exact probabilities for the chapter's B = 2, C = 3 example.
# Logits (log 2, 0, 0) mean exponentials (2, 1, 1); logits (0, log 2, 0) mean (1, 2, 1).
exps = [[2, 1, 1], [1, 2, 1]]
targets = [0, 2]
B, C = 2, 3
P = [[Fraction(e, sum(row)) for e in row] for row in exps]
for i in range(B):
    print(f"row {i}: P =", [str(p) for p in P[i]], " sum =", sum(P[i]))

losses = [-math.log(P[i][targets[i]]) for i in range(B)]
print("row losses:", [round(v, 6) for v in losses], " log 2 =", round(math.log(2), 6), " log 4 =", round(math.log(4), 6))
print("mean loss:", round(sum(losses) / B, 6), " 3 log 2 / 2 =", round(3 * math.log(2) / 2, 6))

dO = [[(P[i][j] - (1 if j == targets[i] else 0)) / B for j in range(C)] for i in range(B)]
for i in range(B):
    print(f"row {i}: dO =", [str(d) for d in dO[i]], " row sum =", sum(dO[i]))
wrong = [[d / C * B for d in row] for row in dO]          # the mistake: divide by C instead of B
print("divided by C instead of B, row 0:", [str(d) for d in wrong[0]], " ratio to correct:", wrong[0][0] / dO[0][0])

# Part B: NumPy, the stable route for a whole batch.
import numpy as np


def stable_loss_and_dO(O, y):
    m = O.max(axis=1, keepdims=True)                  # m_i, the largest logit of each row
    c = O - m                                         # centred logits: every entry <= 0
    a = np.log(np.exp(c).sum(axis=1, keepdims=True))  # a_i = log sum_j exp(c_ij)
    logP = c - a
    rows = np.arange(len(y))
    L = -logP[rows, y].mean()                         # one division, by the number of rows
    dO = np.exp(logP)
    dO[rows, y] -= 1.0
    return L, dO / len(y)


O = np.array([[math.log(2), 0.0, 0.0], [0.0, math.log(2), 0.0]])
L, dO_np = stable_loss_and_dO(O, np.array(targets))
print("NumPy mean loss:", round(float(L), 6))
print("NumPy dO:", np.round(dO_np, 6).tolist())

# Part C: the extreme row O = (0, -1000) with target class 1.
O2 = np.array([[0.0, -1000.0]])
L2, dO2 = stable_loss_and_dO(O2, np.array([1]))
print("stable loss:", float(L2), " dO:", dO2.tolist())
with np.errstate(divide="ignore"):
    naive_P = np.exp(O2) / np.exp(O2).sum()
    print("naive P:", naive_P.tolist(), " naive loss -log(P[1]):", float(-np.log(naive_P[0, 1])))
```
<!-- out:NN09-04 -->
```text
row 0: P = ['1/2', '1/4', '1/4']  sum = 1
row 1: P = ['1/4', '1/2', '1/4']  sum = 1
row losses: [0.693147, 1.386294]  log 2 = 0.693147  log 4 = 1.386294
mean loss: 1.039721  3 log 2 / 2 = 1.039721
row 0: dO = ['-1/4', '1/8', '1/8']  row sum = 0
row 1: dO = ['1/8', '1/4', '-3/8']  row sum = 0
divided by C instead of B, row 0: ['-1/6', '1/12', '1/12']  ratio to correct: 2/3
NumPy mean loss: 1.039721
NumPy dO: [[-0.25, 0.125, 0.125], [0.125, 0.25, -0.375]]
stable loss: 1000.0  dO: [[1.0, -1.0]]
naive P: [[1.0, 0.0]]  naive loss -log(P[1]): inf
```

- `from fractions import Fraction` gives exact rational arithmetic; `Fraction(e, sum(row))` is the exact probability `e/sum`.
- `exps = [[2, 1, 1], [1, 2, 1]]` holds `exp` of each logit, written exactly: `exp(log 2)=2` and `exp(0)=1`.
- `P = [[Fraction(e, sum(row)) for e in row] for row in exps]` is a list of two rows of three exact probabilities. Say: "P is each exponential over its row sum".
- `losses = [-math.log(P[i][targets[i]]) for i in range(B)]` picks, for each row, the probability of the observed class and takes minus its log. `math.log` is the natural logarithm and returns a float.
- `dO = [[(P[i][j] - (1 if j == targets[i] else 0)) / B ...]]` is `(P−Y)/B`, with the one-hot target written as `1 if j == targets[i] else 0`.
- `wrong = [[d / C * B for d in row] for row in dO]` undoes the division by `B` and divides by `C` instead: the mistake the section warns about. The printed ratio `2/3` is `B/C`.
- In `stable_loss_and_dO`, `O.max(axis=1, keepdims=True)` takes the maximum along each row and keeps the result as a column of shape `(B,1)`, so that `O - m` subtracts each row's own maximum.
- `logP[rows, y]` uses two index arrays: it picks entry `(i, y[i])` from every row i. `.mean()` is the one division by the number of rows.
- `dO[rows, y] -= 1.0` subtracts the one-hot target in place. `dO / len(y)` applies the mean's denominator.
- Part C: `np.errstate(divide="ignore")` silences the warning NumPy would print for `log(0)`. The naive route prints `inf`; the stable route prints `1000.0`.

**Common mistake.** Dividing `P−Y` by `C` instead of `B`, or dividing by `B·C`. These are two different errors. Replacing `B` with `C` multiplies the correct gradient by `B/C`: Part A gives `2/3` for `B=2, C=3`, and `B=2, C=10` gives `1/5`. Adding an extra division by `C` multiplies the correct gradient by `1/C`: for ten classes that is `1/10`. Under plain gradient descent each factor also rescales the step. How to notice it: compare a coordinate with a centred difference of the declared mean loss. The repair: divide once, by the actual number of rows.

**Why a researcher cares.** A language model can use categorical cross-entropy over vocabulary logits, but the target distribution matters. In [`code/transformer.py`](../../../code/transformer.py), `label_smoothed_loss` (lines 336 to 349) uses **label smoothing**: it replaces the one-hot target with probabilities `Q_y=1−ε_ls` for the observed token and `Q_j=ε_ls/(V−1)` for each other token. Here `V>1` is vocabulary size and `ε_ls` is the smoothing amount. For `K>0` non-padding positions, its loss is `L=−(1/K)Σ_iΣ_j Q_ij log P_ij`, and its derivative at those positions is `(P−Q)/K`; padding positions contribute zero. Say: "average the target-weighted negative log probabilities over the kept positions." The derivation above still works because each fixed target row sums to one. The one-hot case is `ε_ls=0`. The function uses the stable `logits.log_softmax(dim=-1)` and `loss[keep].mean()`. [The Transformer, line by line, part 6, sections 6.3 and 6.4](../../../tutorial/00_transformer_line_by_line_6_loss_schedule_training_step.md) walk through those lines.

**By hand, every step.** For one kept position with `P=(3/4,1/4)`, observed token 0 and `ε_ls=0.1`, the one-hot target is `(1,0)` and the smoothed target is `(0.9,0.1)`. The one-hot loss is `−log(3/4)≈0.287682`; the smoothed loss is `−0.9 log(3/4)−0.1 log(1/4)≈0.397543` (six decimal places). Subtract the respective target from `P`: the logit derivatives are `(−0.25,0.25)` and `(−0.15,0.15)`.

A denominator error also needs a precise description. Replacing `B` by `C` in a summed row loss multiplies the mean loss by `B/C`, so its scale changes with batch size. Dividing an already averaged loss by a fixed `C` scales every batch equally. If only the derivative uses a wrong denominator, the reported scalar loss stays unchanged while the updates change. Ask both "which mean is this?" and "does the derivative match it?"

**In Python, line by line.** Check the two targets and then the two loss-denominator errors on identical row losses.

<!-- run:NN09-27 -->
```python
import math
from fractions import Fraction as F

P = [F(3, 4), F(1, 4)]
for name, Q in (("one-hot", [F(1), F(0)]), ("smoothed", [F(9, 10), F(1, 10)])):
    loss = -sum(float(q) * math.log(p) for p, q in zip(P, Q))
    gradient = [str(p - q) for p, q in zip(P, Q)]
    print(f"{name}: loss {loss:.6f}, logit derivative {gradient}")

C = 2
for B in (2, 4):
    total = sum(math.log(2) for _ in range(B))
    print(f"B={B}, C={C}: mean {total / B:.6f}, replace B by C {total / C:.6f}, extra /C {total / (B * C):.6f}")
```
<!-- out:NN09-27 -->
```text
one-hot: loss 0.287682, logit derivative ['-1/4', '1/4']
smoothed: loss 0.397543, logit derivative ['-3/20', '3/20']
B=2, C=2: mean 0.693147, replace B by C 0.693147, extra /C 0.346574
B=4, C=2: mean 0.693147, replace B by C 1.386294, extra /C 0.346574
```

- `P` holds exact fractions. Each `Q` is a different target distribution on the same probabilities. The sum computes its cross-entropy; `p - q` computes its logit derivative because there is one kept position.
- `total` adds `B` identical row losses. `total / B` is their mean; `total / C` replaces its denominator; `total / (B * C)` adds another division. Only the replacement changes the printed scale between the two batch sizes.

## 3. Reverse every bank at the same old state

Start from dO. The linear output supplies dW_(D+1)=H_DᵀdO, db_(D+1)=Σ_examplesdO and dH_D=dOW_(D+1)ᵀ. For l=D,…,1, apply

```text
dZ_l = dH_l * f′_l(Z_l)
dW_l = H_(l−1)ᵀ dZ_l
db_l = sum_examples(dZ_l)
dH_(l−1) = dZ_l W_lᵀ.
```

The star is elementwise multiplication. In indices, dW_l,ij=Σ_sH_(l−1),si dZ_l,sj. This sum is forced by shared use. The input derivative dH₀ is useful for audits even when inputs themselves are not trainable. Every expression uses banks and cached values from the same forward version. Updating W_D before calculating an earlier dH would differentiate a mixture of two maps.

A generic loop needs no separate formula for depth three, six or twelve: cache forward in increasing bank order, then reverse hidden banks in decreasing order. Independent fixtures at D≥2 remain necessary; a loop that repeats a correct one-layer formula can still use the wrong cache, index or transpose. Compare each intermediate adjoint and parameter coordinate, not only a single forward/reverse dot identity.

<div data-nn09-panel="assembly"></div>

### Step by step: the reverse pass, one bank at a time, and what it does to the gradient's size

This part slows down the four reverse formulas, the index form of `dW`, a full reverse pass by hand, an audit by centred differences, the mistake of mixing two parameter versions, and the second measurement of the repair: how large a gradient each bank receives.

**Say it aloud.**

- `dW_(D+1)=H_DᵀdO`: "d W of the output bank equals H sub D transpose times d O". By meaning: "for each weight, add up over the examples: the value that entered the weight times the derivative that arrived at its exit".
- `db_(D+1)=Σ_examplesdO`: "d b equals d O summed over the examples": add the rows, keep the class coordinate.
- `dH_D=dOW_(D+1)ᵀ`: "d H sub D equals d O times W transpose": send each derivative back along the weights it came through.
- `dZ_l=dH_l * f′_l(Z_l)`: "d Z sub l equals d H sub l times f prime of Z sub l, entry by entry". The star is an entrywise product. Say "times, entry by entry". Do not say "matrix product".
- `dW_l,ij=Σ_sH_(l−1),si dZ_l,sj`: "d W sub l, i j, equals the sum over the samples s of H sub l minus one at s, i, times d Z sub l at s, j".
- Each `d`-quantity is an array of partial derivatives of the one scalar `L`. `dW_l` has the shape of `W_l`; `dH_l` has the shape of `H_l`. Say "the adjoint of W" or "the gradient with respect to W".

**How to think about it.**

1. What goes in and what comes out? In: the cache of one forward pass (`X`, every `Z_l`, every `H_l`, `O`), the banks of that same version, and the targets. Out: one array per parameter array, with the same shape, and `dH₀` for audits.
2. What order? The forward pass ran bank 1 to the output. The reverse pass runs the output bank first, then bank `D` down to bank 1. Each step needs the result of the step after it in forward order.
3. Why is `dW` a sum over samples? The same weight is used by every row. A change in that weight changes every row's output, so its derivative adds every row's contribution. The mean's `1/B` is already inside `dO`; do not divide again.
4. Why a transpose? Shapes force it. `H_(l−1)` is `(B,n_(l−1))` and `dZ_l` is `(B,n_l)`; the only product that gives `(n_(l−1),n_l)`, the shape of `W_l`, is `H_(l−1)ᵀdZ_l`. Likewise `dZ_lW_lᵀ` has shape `(B,n_(l−1))`, the shape of `H_(l−1)`.
5. What is fixed? All parameters, at the version that made the cache. No parameter may change until every derivative has been computed.
6. What would break it? A stale cache; a missing transpose that happens to have a legal shape when two widths are equal; a second division by `B`; an activation slope evaluated at the wrong `Z`.
7. What is it not saying? A correct `dW` says how `L` changes for a small change of `W`. It does not say that a step along `−dW` of a given size will lower `L` (section 6).
8. How does the size of `dW_l` depend on depth? `dW_l` is a product of two things: the forward value `H_(l−1)` that arrives from the input side, and the adjoint `dZ_l` that arrives from the output side. Each has passed through several banks. If each bank shrinks what passes through it, both factors are small.

**By hand, every step.** The reverse pass for the hand example. From section 1: `x=2`, `z₁=h₁=1`, `z₂=h₂=2`, `O=(0,0)`; `w₁=0.5`, `w₂=2`, output weights `(1,−1)`. Target class 0, `B=1`.

1. `P=(1/2,1/2)`, because two equal logits share the probability equally. `L=−log(1/2)=log 2`.
2. `dO=(P−Y)/B=(1/2−1, 1/2−0)/1=(−1/2,+1/2)`. (Section 2.)
3. Output weights: `dW_out=h₂·dO=2·(−1/2,+1/2)=(−1,+1)`. (`H_DᵀdO` with one row and one hidden unit.)
4. Output biases: `db_out=dO=(−1/2,+1/2)`. (Sum over one example.)
5. Back to the hidden value: `dh₂=dO·W_outᵀ=(−1/2)·1+(+1/2)·(−1)=−1/2−1/2=−1`.
6. Through ReLU at `z₂=2>0`: slope 1, so `dz₂=dh₂·1=−1`.
7. Bank 2: `dw₂=h₁·dz₂=1·(−1)=−1`; `db₂=dz₂=−1`; `dh₁=dz₂·w₂=(−1)·2=−2`.
8. Through ReLU at `z₁=1>0`: slope 1, so `dz₁=−2`.
9. Bank 1: `dw₁=x·dz₁=2·(−2)=−4`; `db₁=dz₁=−2`; `dx=dz₁·w₁=(−2)·0.5=−1`.
10. Flat gradient in the order `(w₁,b₁,w₂,b₂,W_out,b_out)`: `(−4,−2,−1,−1,−1,+1,−1/2,+1/2)`. This is the vector the chapter states in "Translation practice".
11. Check one coordinate by a different route. Raise `w₂` from 2 to 2.01. Then `z₂=h₂=2.01`, `O=(0.01,−0.01)`, and `L=log(1+exp(O₁−O₀))=log(1+exp(−0.02))≈0.683197`. Using six-decimal rounded losses, the estimated change is `0.683197−0.693147=−0.009950`, and `−0.009950/0.01=−0.995`. That is close to `dw₂=−1`, and it moves closer as the change in `w₂` shrinks.

Why `dW_l,ij=Σ_sH_(l−1),si dZ_l,sj`, slowed down.

- To show: the derivative of `L` with respect to one weight `W_l,ij` is that sum.
- May be assumed: `Z_l,sj=Σ_kH_(l−1),sk W_l,kj+b_l,j` for every sample s; the multivariable chain rule (lesson 046); `dZ_l,sj` already holds `∂L/∂Z_l,sj`.

1. `W_l,ij` appears in `Z_l,sj` for every sample s, and in no other entry of `Z_l`. (It multiplies input coordinate i and feeds output coordinate j only.)
2. `∂Z_l,sj/∂W_l,ij=H_(l−1),si`. (In the sum over k, only the term `k=i` contains this weight.)
3. Chain rule: `∂L/∂W_l,ij=Σ_s(∂L/∂Z_l,sj)·(∂Z_l,sj/∂W_l,ij)`. (One term per place the weight is used.)
4. Substitute: `=Σ_sdZ_l,sj·H_(l−1),si`.
5. In matrix form this is entry `(i,j)` of `H_(l−1)ᵀdZ_l`. (Row i of the transpose is column i of `H_(l−1)`.)
6. Where each hypothesis is used: the affine form in steps 1 and 2; the chain rule in step 3; the same parameter version in every step, because `H_(l−1)` and `dZ_l` must belong to one forward pass.

A scalar chain: what ten banks do to an adjoint.

1. With one unit per bank, `dh_(l−1)=dh_l·f′(z_l)·w_l`. Each bank multiplies the adjoint by `(weight · slope)`.
2. Ten banks multiply it by the product of ten such factors.
3. Weight 0.5, slope 1: `0.5¹⁰=1/1024≈0.000977`.
4. Weight 1, slope 1: `1¹⁰=1`.
5. Weight 1.5, slope 1: `1.5¹⁰≈57.67`.
6. Weight 1.5, slope 0.1 (a saturated unit): `0.15¹⁰≈5.8·10⁻⁹`.
7. A factor a little below 1 makes the gradient vanish with depth; a factor a little above 1 makes it grow. This is the reverse-side twin of Task C in section 1.

**In Python, line by line.** One forward function, one loss, one reverse function for any depth; then the hand example, an audit, and the mistake.

<!-- run:NN09-05 -->
```python
import numpy as np


def forward(Ws, bs, X, kind):
    """Cache every H (H[0] is X) and every Z at the current banks. The output bank is linear."""
    H, Z = [X.copy()], []
    for W, b in zip(Ws[:-1], bs[:-1]):
        Z.append(H[-1] @ W + b)
        H.append(np.tanh(Z[-1]) if kind == "tanh" else np.maximum(Z[-1], 0.0))
    return H, Z, H[-1] @ Ws[-1] + bs[-1]


def mean_loss(O, y):
    c = O - O.max(axis=1, keepdims=True)
    logP = c - np.log(np.exp(c).sum(axis=1, keepdims=True))
    return -logP[np.arange(len(y)), y].mean(), logP


def reverse(Ws, H, Z, logP, y, kind):
    """Every derivative from one cache: dW and db for each bank, and dH0 for audits."""
    B = len(y)
    dO = np.exp(logP)
    dO[np.arange(B), y] -= 1.0
    dO /= B
    gW, gb = [None] * len(Ws), [None] * len(Ws)
    gW[-1] = H[-1].T @ dO
    gb[-1] = dO.sum(axis=0)
    dH = dO @ Ws[-1].T
    for l in range(len(Ws) - 2, -1, -1):
        slope = 1.0 - H[l + 1] ** 2 if kind == "tanh" else (Z[l] > 0).astype(float)
        dZ = dH * slope
        gW[l] = H[l].T @ dZ
        gb[l] = dZ.sum(axis=0)
        dH = dZ @ Ws[l].T
    return gW, gb, dH


# Part A: the chapter's hand example (one row, widths 1 -> 1 -> 1 -> 2, ReLU, target class 0).
Ws = [np.array([[0.5]]), np.array([[2.0]]), np.array([[1.0, -1.0]])]
bs = [np.array([0.0]), np.array([0.0]), np.array([-2.0, 2.0])]
X, y = np.array([[2.0]]), np.array([0])
H, Z, O = forward(Ws, bs, X, "relu")
L, logP = mean_loss(O, y)
gW, gb, dX = reverse(Ws, H, Z, logP, y, "relu")
print("O =", O.tolist(), " L =", round(float(L), 6), " log 2 =", round(float(np.log(2)), 6))
flat = np.concatenate([np.concatenate([gW[l].ravel(), gb[l]]) for l in range(3)])
print("flat gradient (w1, b1, w2, b2, w_out0, w_out1, b_out0, b_out1):")
print(flat.tolist())
print("dx =", dX.tolist())

# Part B: audit a random tanh network (widths 3 -> 4 -> 2 -> 3, B = 5) by centred differences.
rng = np.random.default_rng(1)
widths = [3, 4, 2, 3]
Ws = [rng.standard_normal((widths[i], widths[i + 1])) for i in range(3)]
bs = [rng.standard_normal(widths[i + 1]) for i in range(3)]
X, y = rng.standard_normal((5, 3)), np.array([0, 2, 1, 1, 0])
H, Z, O = forward(Ws, bs, X, "tanh")
L, logP = mean_loss(O, y)
gW, gb, _ = reverse(Ws, H, Z, logP, y, "tanh")

h = 1e-6
worst = 0.0
for l in range(3):
    for arrays, grads in ((Ws, gW), (bs, gb)):
        for index in np.ndindex(arrays[l].shape):
            old = arrays[l][index]
            arrays[l][index] = old + h
            L_plus = mean_loss(forward(Ws, bs, X, "tanh")[2], y)[0]
            arrays[l][index] = old - h
            L_minus = mean_loss(forward(Ws, bs, X, "tanh")[2], y)[0]
            arrays[l][index] = old
            worst = max(worst, abs((L_plus - L_minus) / (2 * h) - grads[l][index]))
print("coordinates audited:", sum(W.size for W in Ws) + sum(b.size for b in bs))
print("largest |centred difference - reverse value| below 1e-8:", worst < 1e-8)

# Part C: the mistake. Update the output bank BEFORE computing the earlier adjoints.
dO = np.exp(logP)
dO[np.arange(5), y] -= 1.0
dO /= 5
W_out_new = Ws[-1] - 0.5 * (H[-1].T @ dO)             # an update applied too early
dH_mixed = dO @ W_out_new.T                           # new bank, old cache: a mixture of two maps
dZ_mixed = dH_mixed * (1.0 - H[2] ** 2)
gW2_mixed = H[1].T @ dZ_mixed
print("largest change in dW2 caused by the early update:", round(float(np.abs(gW2_mixed - gW[1]).max()), 6))
```
<!-- out:NN09-05 -->
```text
O = [[0.0, 0.0]]  L = 0.693147  log 2 = 0.693147
flat gradient (w1, b1, w2, b2, w_out0, w_out1, b_out0, b_out1):
[-4.0, -2.0, -1.0, -1.0, -1.0, 1.0, -0.5, 0.5]
dx = [[-1.0]]
coordinates audited: 35
largest |centred difference - reverse value| below 1e-8: True
largest change in dW2 caused by the early update: 0.016456
```

- `forward` returns three things. `H` is a list: `H[0]` is a copy of `X`, `H[l]` is the output of hidden bank l. `Z` is a list of preactivations: `Z[l-1]` belongs to bank l. The third value is `O`.
- `zip(Ws[:-1], bs[:-1])` pairs each hidden bank's weights with its bias; `[:-1]` leaves out the output bank.
- `mean_loss` is the stable loss of section 2. It also returns `logP`, which `reverse` turns into `P`.
- In `reverse`, `gW[-1] = H[-1].T @ dO` is `dW_(D+1)=H_DᵀdO`. `.T` is the transpose. `dO.sum(axis=0)` adds over the examples (axis 0 is the row axis).
- `for l in range(len(Ws) - 2, -1, -1):` counts down from the last hidden bank to index 0. With three banks it visits 1, then 0.
- `slope = 1.0 - H[l + 1] ** 2` is the tanh slope `1−tanh²(z)`, read from the cached output. `(Z[l] > 0).astype(float)` is the ReLU slope: 1 where `z>0`, else 0.
- `dZ = dH * slope` is the entrywise product. `gW[l] = H[l].T @ dZ`, `gb[l] = dZ.sum(axis=0)`, `dH = dZ @ Ws[l].T` are the three remaining formulas. Note that `Ws[l]` is read, never written.
- Part A prints the flat gradient `[-4, -2, -1, -1, -1, 1, -0.5, 0.5]` and `dx = -1`: the hand result.
- Part B is an **audit**. For every one of the 35 coordinates it adds `h`, recomputes `L`, subtracts `h`, recomputes `L`, restores the old value, and compares `(L₊−L₋)/(2h)` with the reverse value. `np.ndindex(shape)` yields every index of an array. The audit uses tanh, which is smooth, so no kink can spoil the difference (section 4).
- Part C applies an update to the output bank and then computes the earlier adjoints with the new bank and the old cache. `dW₂` changes by up to 0.016. Nothing fails; the numbers are those of no function.

**Picture.**

![A chain of eight boxes for the hand example. The top row, with solid arrows pointing right, holds the forward values x = 2, z1 = 1, h1 = 1, z2 = 2, h2 = 2, O = (0, 0), P = (1/2, 1/2), L = log 2. The bottom row, with dashed arrows pointing left, holds the reverse values dL = 1, dO = (-1/2, +1/2), dh2 = -1, dz2 = -1, dh1 = -2, dz1 = -2, dx = -1. A caption lists dw1 = -4, db1 = -2, dw2 = -1, db2 = -1.](../../figures/NN09_forward_reverse_chain.png)

Read the top row from left to right: each box is a cached value, and the label above each arrow is the operation that produced the next box. Then read the bottom row from right to left: each dashed box holds the derivative of `L` with respect to the value directly above it. A parameter's derivative is the product of the forward value that enters it (top row) and the reverse value at its exit (bottom row): `dw₂=h₁·dz₂=1·(−1)`. Conclude: the reverse pass needs every box of the top row, unchanged, which is why the cache and the parameters must stay at one version.

**In Python, line by line.** The second measurement of the repair: the gradient each bank of the ten-bank network receives before any training.

<!-- run:NN09-06 -->
```python
import numpy as np


def grid_task():
    a = np.arange(-12, 13)
    A, Bb = np.meshgrid(a, a, indexing="ij")
    r2 = (A ** 2 + Bb ** 2).ravel()
    X = np.stack([A.ravel() / 12, Bb.ravel() / 12], axis=1)
    return X, np.where(r2 <= 16, 0, np.where(r2 <= 64, 1, 2))


def make_banks(widths, std, seed):
    rng = np.random.default_rng(seed)
    Ws, bs = [], []
    for n_in, n_out in zip(widths[:-1], widths[1:]):
        s = np.sqrt(2.0 / (n_in + n_out)) if std == "xavier" else std
        Ws.append(rng.standard_normal((n_in, n_out)) * s)
        bs.append(np.zeros(n_out))
    return Ws, bs


def loss_and_grads(Ws, bs, X, y):
    """tanh hidden banks, linear output, mean categorical loss; returns L, dW list, db list."""
    H, B = [X], len(y)
    for W, b in zip(Ws[:-1], bs[:-1]):
        H.append(np.tanh(H[-1] @ W + b))
    O = H[-1] @ Ws[-1] + bs[-1]
    c = O - O.max(axis=1, keepdims=True)
    logP = c - np.log(np.exp(c).sum(axis=1, keepdims=True))
    L = -logP[np.arange(B), y].mean()
    dO = np.exp(logP)
    dO[np.arange(B), y] -= 1.0
    dO /= B
    gW, gb = [None] * len(Ws), [None] * len(Ws)
    gW[-1], gb[-1], dH = H[-1].T @ dO, dO.sum(axis=0), dO @ Ws[-1].T
    for l in range(len(Ws) - 2, -1, -1):
        dZ = dH * (1.0 - H[l + 1] ** 2)
        gW[l], gb[l], dH = H[l].T @ dZ, dZ.sum(axis=0), dZ @ Ws[l].T
    return L, gW, gb


# Part A: a scalar chain by hand. Ten banks, each multiplies the adjoint by (weight * slope).
for w, slope in ((0.5, 1.0), (1.0, 1.0), (1.5, 1.0), (1.5, 0.1)):
    factor = 1.0
    for _ in range(10):
        factor = factor * w * slope
    print(f"weight {w}, slope {slope}: product over 10 banks = {factor:.6g}")

# Part B: the real 10-bank network. Norm of dW for each bank at three weight scales.
X, y = grid_task()
widths = [2] + [16] * 10 + [3]
print()
print("bank    std=0.01     std=3.0      xavier")
cols = {}
for std in (0.01, 3.0, "xavier"):
    Ws, bs = make_banks(widths, std, seed=0)
    L, gW, gb = loss_and_grads(Ws, bs, X, y)
    cols[std] = [float(np.linalg.norm(g)) for g in gW] + [float(np.linalg.norm(gb[-1])), float(L)]
for l in range(11):
    name = f"W{l + 1}" if l < 10 else "W_out"
    print(f"{name:<7s} {cols[0.01][l]:.2e}     {cols[3.0][l]:.2e}     {cols['xavier'][l]:.2e}")
print(f"b_out   {cols[0.01][11]:.2e}     {cols[3.0][11]:.2e}     {cols['xavier'][11]:.2e}")
print(f"loss    {cols[0.01][12]:.4f}       {cols[3.0][12]:.4f}       {cols['xavier'][12]:.4f}")

# Part C: why 1e-31 and not 1e-15? Move every input by 0.3 so that the data are no longer symmetric about the origin.
Ws, bs = make_banks(widths, 0.01, seed=0)
_, gW_shifted, _ = loss_and_grads(Ws, bs, X + 0.3, y)
print()
print("std=0.01, inputs shifted by 0.3: norm of dW1 =", f"{np.linalg.norm(gW_shifted[0]):.2e}",
      "  norm of dW10 =", f"{np.linalg.norm(gW_shifted[9]):.2e}")
```
<!-- out:NN09-06 -->
```text
weight 0.5, slope 1.0: product over 10 banks = 0.000976562
weight 1.0, slope 1.0: product over 10 banks = 1
weight 1.5, slope 1.0: product over 10 banks = 57.665
weight 1.5, slope 0.1: product over 10 banks = 5.7665e-09

bank    std=0.01     std=3.0      xavier
W1      6.28e-31     1.91e+02     5.72e-02
W2      7.63e-31     1.08e+02     6.56e-02
W3      8.68e-31     1.54e+02     7.14e-02
W4      9.74e-31     1.25e+02     1.14e-01
W5      9.71e-31     3.40e+01     1.16e-01
W6      5.12e-31     2.89e+01     6.43e-02
W7      4.73e-31     9.87e+00     7.14e-02
W8      5.88e-31     5.77e+00     7.98e-02
W9      5.55e-31     1.91e+00     8.95e-02
W10     5.44e-31     1.38e+00     1.04e-01
W_out   6.27e-31     8.03e-01     7.46e-02
b_out   4.45e-01     4.04e-01     4.41e-01
loss    1.0986       9.6549       1.1213

std=0.01, inputs shifted by 0.3: norm of dW1 = 2.72e-15   norm of dW10 = 2.33e-15
```

- `loss_and_grads` is the forward and reverse pass of the previous snippet, written compactly for tanh. The three assignments on one line, `gW[l], gb[l], dH = ...`, compute all three right-hand sides from the old `dH` before any name is rebound.
- Part A is the scalar chain by hand: ten multiplications by `w * slope`.
- Part B prints `‖dW_l‖` for each bank: `np.linalg.norm` of an array is the square root of the sum of its squared entries.
- Read the `std=0.01` column: every weight gradient is near `10⁻³¹`, while `b_out` has gradient 0.445. Gradient descent will move the output biases and nothing else that matters. The loss column shows `1.0986=log 3`: all logits are near zero, so every class gets probability 1/3.
- Read the `std=3.0` column: the gradient at bank 1 is about 240 times the gradient at the output bank (`191/0.803`), and the starting loss is 9.65. The adjoint grows on its way back because the weights are large, even though most slopes are near zero (section 4).
- Read the Xavier column: every bank receives a gradient between 0.057 and 0.116. No bank is starved and none is flooded.
- Part C answers a fair question: the forward signal shrank to `10⁻¹⁵`, so why is the gradient `10⁻³¹`, about the square of that? Two effects multiply. The first is depth: `dW_l` is (a forward value that shrank on its way in) times (an adjoint that shrank on its way back), and together they pass through all the banks, which gives about `10⁻¹⁵` at every bank. The second is special to this task: with tiny weights the network is almost linear, a linear function of `x` changes sign when `x` does, and the ring classes do not change when `x` changes sign, so the leading term of the sum over the 625 examples cancels. Shifting every input by 0.3 breaks that symmetry, and the gradient becomes `2.7·10⁻¹⁵`: the depth effect alone. Either number produces tiny first-bank updates under the plain gradient-descent rates used here; it is not a universal impossibility result for all update rules.

The right panel of the figure in section 1 draws these three columns. The line for standard deviation 0.01 lies at the bottom of the plot, about 29 powers of ten below the Xavier line.

**Common mistake.** Dividing the bias gradient by `B` again because "it is a mean". The chapter's Translation practice has the numbers: with `dZ` rows `(1,−2)`, `(−1,4)`, `(2,−1)`, the correct `db` is the column sum `(1−1+2, −2+4−1)=(2,1)`. Dividing by 3 gives `(2/3,1/3)`: every bias then learns three times more slowly than every weight, with no error. How to notice it: the audit of Part B fails on exactly the bias coordinates, by the factor `B`. The repair: the `1/B` enters once, in `dO`, and every later formula is a plain sum.

**Why a researcher cares.** Per-layer gradient norms at the start are the standard first diagnostic of a deep model. [Chapter 18, section 18.5](../../../tutorial/18_optimization_deep_dive.md#185-pre-ln-versus-post-ln-where-the-gradients-are-at-initialization-blocks-d-e) measures the gradient norm per layer of a Transformer at initialization to explain why the two placements of layer normalization train differently, and [Chapter 15](../../../tutorial/15_backprop_by_hand.md) works a reverse pass by hand for an attention block. If you can read the right panel of the figure above, you can read those plots: a line that falls or rises steadily with depth means a per-layer factor away from 1.

## 4. ReLU is smooth on branches, not at zero

Tanh has slope 1−tanh²(z). ReLU is max(0,z); its classical derivative is zero for z<0 and one for z>0, and does not exist at zero. The new training convention selects slope zero at z=0. That is an explicit rule for a reverse signal, not a claim that the kink became differentiable.

With scalar reverse seed five, the selected ReLU reverse value at zero is zero. The centered difference [5 max(0,h)−5 max(0,−h)]/(2h) is 5/2 for every h>0. Its disagreement is expected: it straddles two branches. For z=.00005 and h=.0001, the centered difference of ReLU is .75, whereas its local derivative is one. Reduce h so all traversed preactivations stay away from zero, or declare the comparison invalid. Do not widen a tolerance to make an invalid comparison pass.

For a fixed away-from-zero fixture, a tape reference may freeze independently calculated ReLU masks and multiply each Z by its mask. On that branch the map is linear, so it supplies the correct local derivative. It is not a general ReLU primitive added to the accepted tape. At zero, test the chosen rule directly. The construction fixture (not included in public edition) checks every perturbed hidden preactivation, including suffix-cut graphs, at each declared h.

<div data-nn09-panel="branches"></div>

### Step by step: the slope an activation hands to the reverse pass

This part slows down the ReLU convention at zero and the two finite-difference examples of the section. It then measures another possible obstacle to training: **saturation**, the state in which an activation's slope is close to zero, so that the reverse pass multiplies the adjoint by almost nothing.

**Say it aloud.**

- `ReLU(z)=max(0,z)`: "ReLU of z is the larger of zero and z". ReLU is said "rell-you"; it stands for rectified linear unit.
- Its slope: "zero for z below zero, one for z above zero, and not defined at zero". The chapter's convention: "at exactly zero we use slope zero". Say "we choose" or "by convention". Do not say "the derivative of ReLU at zero is zero": no derivative exists there, because the slope from the left is 0 and the slope from the right is 1.
- `tanh′(z)=1−tanh²(z)`: "the slope of tanh at z is one minus tanh of z, squared". By meaning: the slope is 1 at the origin and falls toward 0 as `|z|` grows.
- `[f(z+h)−f(z−h)]/(2h)`: "f at z plus h, minus f at z minus h, over two h": the **centred difference**, an estimate of the slope from two nearby values.
- "The unit is saturated": its preactivation is so far from zero that its slope is nearly zero. For ReLU say "the unit is inactive for this input" when `z≤0`; a ReLU unit never saturates on the positive side.

**How to think about it.**

1. What kind of object is the slope? A number per unit and per example: an array with the shape of `Z_l`. The reverse pass multiplies `dH_l` by it, entry by entry.
2. Why does one multiplication matter so much? It happens at every bank. Ten banks multiply an adjoint by ten slopes (and ten weights). Slopes of 0.01 would multiply it by `10⁻²⁰`.
3. What decides the slope? The preactivation `z`, which depends on the input and on the weights. Large weights make large preactivations.
4. What is different about ReLU? Its slope is exactly 1 for every positive `z`, however large. It does not shrink the adjoint on the active side. Its cost is the other side: slope exactly 0 for `z<0`, and a kink at 0.
5. What is the kink's practical effect? None on the training rule, once a convention is chosen. It matters for audits: a centred difference whose two points lie on opposite sides of zero measures a mixture of two slopes.
6. What would break an audit? A parameter perturbation that changes a ReLU branch. Its effect on a preactivation can be much larger than `h`; check the perturbed forward passes.
7. What is this section not saying? It does not say ReLU is better than tanh in general. It says where each one's slope is small.

**By hand, every step.** Task A: the centred difference of `5·ReLU` at `z=0`.

1. The function is `g(z)=5·max(0,z)`. Take any `h>0`.
2. `g(0+h)=5·max(0,h)=5h`. (Because `h>0`.)
3. `g(0−h)=5·max(0,−h)=5·0=0`. (Because `−h<0`.)
4. Centred difference: `(5h−0)/(2h)=5/2`. (The `h` cancels: the answer is the same for every `h`.)
5. The chosen reverse value at zero is `5·0=0`. The two disagree, and making `h` smaller does not help. The comparison is invalid at the kink; it does not show a bug.

Task B: `z=0.00005`, `h=0.0001`, plain ReLU.

1. `z+h=0.00015`, so `ReLU(z+h)=0.00015`.
2. `z−h=−0.00005`, so `ReLU(z−h)=0`. The lower point crossed zero.
3. Centred difference: `(0.00015−0)/(2·0.0001)=0.00015/0.0002=3/4`.
4. The true slope at `z=0.00005>0` is 1.
5. Repair: choose `h<z`. With `h=0.00001`: `z+h=0.00006`, `z−h=0.00004`, difference `0.00002/0.00002=1`. Correct.
6. The rule: every preactivation that the perturbation moves must keep its sign. If you cannot make `h` that small, declare the comparison invalid. Do not widen the tolerance until `0.75` counts as "close to 1".

Task C: the slope of tanh at three inputs.

1. `tanh(0)=0`, so the slope is `1−0²=1`.
2. `tanh(1)≈0.761594`, and `1−tanh(1)²≈0.419974` (six decimal places, computed before rounding).
3. `tanh(3)≈0.995055`, and `1−tanh(3)²≈0.009866` (six decimal places, computed before rounding).
4. Ten banks of slope 0.0099 multiply an adjoint by `0.0099¹⁰≈9·10⁻²¹`.
5. Check by a different route: a centred difference of tanh at 3 with `h=0.001` is `(tanh(3.001)−tanh(2.999))/0.002`, and tanh has no kink, so this estimate is valid. The snippet prints the formula's values; the audit of section 3 already confirmed the formula on a whole network.

Task D: the scale that suits ReLU. ReLU sets about half of its inputs to zero (those with `z<0`) when the preactivations are symmetric about zero.

1. With weights of variance `s²`, one preactivation has mean square `n_in·s²·(mean square of an input)`. (Section 1, Task C.)
2. ReLU keeps `z²` for positive `z` and replaces it by 0 for negative `z`. For a distribution symmetric about zero this halves the mean square: `mean(ReLU(z)²)=mean(z²)/2`.
3. So one ReLU bank multiplies the mean square by `n_in·s²/2`.
4. Set that factor to 1: `s²=2/n_in`, so `s=√(2/n_in)`. This is the **He** scale (He, Zhang, Ren and Sun, 2015; see Sources).
5. For width 16: `s=√(2/16)=√0.125≈0.3536`. The Xavier scale for the same bank is `√(2/32)=0.25`: smaller by the factor `√2`, the factor that the halving costs.

**In Python, line by line.** Exact fractions for the kink, then the tanh slopes.

<!-- run:NN09-07 -->
```python
import math
from fractions import Fraction


def relu(z):
    return max(z, 0)


# Part A: a centred difference of 5 * ReLU at z = 0 straddles the kink.
for h in (Fraction(1, 10), Fraction(1, 1000), Fraction(1, 10 ** 6)):
    estimate = (5 * relu(0 + h) - 5 * relu(0 - h)) / (2 * h)
    print(f"z = 0, h = {h}: centred difference = {estimate}   chosen reverse value = 5 * 0 = 0")

# Part B: z = 0.00005 is on the positive branch, but h = 0.0001 crosses zero.
z = Fraction(5, 100000)
for h in (Fraction(1, 10000), Fraction(1, 100000), Fraction(1, 1000000)):
    lo, hi = z - h, z + h
    estimate = (relu(hi) - relu(lo)) / (2 * h)
    print(f"z = {float(z)}, h = {float(h)}: z-h = {float(lo):+.6f}  estimate = {estimate}  crosses zero: {lo < 0 < hi}")

# Part C: the slope of tanh, 1 - tanh(z)^2, at a few inputs.
for z in (0.0, 0.5, 1.0, 2.0, 3.0, 5.0):
    t = math.tanh(z)
    print(f"z = {z}: tanh = {t:.6f}   slope = 1 - tanh^2 = {1 - t * t:.6f}")
print("ten banks at slope 0.0099 multiply an adjoint by", f"{0.0099 ** 10:.3e}")
```
<!-- out:NN09-07 -->
```text
z = 0, h = 1/10: centred difference = 5/2   chosen reverse value = 5 * 0 = 0
z = 0, h = 1/1000: centred difference = 5/2   chosen reverse value = 5 * 0 = 0
z = 0, h = 1/1000000: centred difference = 5/2   chosen reverse value = 5 * 0 = 0
z = 5e-05, h = 0.0001: z-h = -0.000050  estimate = 3/4  crosses zero: True
z = 5e-05, h = 1e-05: z-h = +0.000040  estimate = 1  crosses zero: False
z = 5e-05, h = 1e-06: z-h = +0.000049  estimate = 1  crosses zero: False
z = 0.0: tanh = 0.000000   slope = 1 - tanh^2 = 1.000000
z = 0.5: tanh = 0.462117   slope = 1 - tanh^2 = 0.786448
z = 1.0: tanh = 0.761594   slope = 1 - tanh^2 = 0.419974
z = 2.0: tanh = 0.964028   slope = 1 - tanh^2 = 0.070651
z = 3.0: tanh = 0.995055   slope = 1 - tanh^2 = 0.009866
z = 5.0: tanh = 0.999909   slope = 1 - tanh^2 = 0.000182
ten banks at slope 0.0099 multiply an adjoint by 9.044e-21
```

- `relu(z)` is `max(z, 0)` on exact `Fraction` values, so no rounding hides the effect.
- Part A: the estimate is `5/2` for `h=1/10`, `1/1000` and `1/1000000`. A smaller `h` does not move it.
- Part B: `lo < 0 < hi` tests whether the two points straddle zero. With `h=0.0001` they do and the estimate is `3/4`; with the two smaller steps they do not and the estimate is 1.
- Part C: `math.tanh(z)` is the hyperbolic tangent of one float. `1 - t * t` is the slope. Read down the column: 1, 0.79, 0.42, 0.07, 0.0099, 0.0002.

Now the measurement on the ten-bank network: the slopes that each bank would hand to the reverse pass, before any training.

<!-- run:NN09-08 -->
```python
import numpy as np


def grid_task():
    a = np.arange(-12, 13)
    A, Bb = np.meshgrid(a, a, indexing="ij")
    r2 = (A ** 2 + Bb ** 2).ravel()
    X = np.stack([A.ravel() / 12, Bb.ravel() / 12], axis=1)
    return X, np.where(r2 <= 16, 0, np.where(r2 <= 64, 1, 2))


def make_banks(widths, std, seed):
    rng = np.random.default_rng(seed)
    Ws = []
    for n_in, n_out in zip(widths[:-1], widths[1:]):
        if std == "xavier":
            s = np.sqrt(2.0 / (n_in + n_out))
        elif std == "he":
            s = np.sqrt(2.0 / n_in)
        else:
            s = std
        Ws.append(rng.standard_normal((n_in, n_out)) * s)
    return Ws


X, y = grid_task()
widths = [2] + [16] * 10 + [3]
cases = (("tanh", 3.0), ("tanh", 0.01), ("tanh", "xavier"), ("relu", 0.01), ("relu", "he"), ("relu", 1.0))
print("activation  std      bank   mean slope   share of slopes below 0.01")
for kind, std in cases:
    Ws = make_banks(widths, std, seed=0)
    H = X
    for bank in range(10):
        Z = H @ Ws[bank]
        if kind == "tanh":
            H = np.tanh(Z)
            slope = 1.0 - H ** 2
        else:
            H = np.maximum(Z, 0.0)
            slope = (Z > 0).astype(float)
        if bank + 1 in (1, 5, 10):
            print(f"{kind:<11s} {str(std):<8s} {bank + 1:<6d} {slope.mean():.4f}       {(slope < 0.01).mean():.4f}")
    print(f"{'':<11s} {'':<8s} rms of H10 = {np.sqrt((H ** 2).mean()):.3e}")
```
<!-- out:NN09-08 -->
```text
activation  std      bank   mean slope   share of slopes below 0.01
tanh        3.0      1      0.3964       0.1372
tanh        3.0      5      0.0930       0.7342
tanh        3.0      10     0.0691       0.8064
                     rms of H10 = 9.648e-01
tanh        0.01     1      1.0000       0.0000
tanh        0.01     5      1.0000       0.0000
tanh        0.01     10     1.0000       0.0000
                     rms of H10 = 2.210e-15
tanh        xavier   1      0.9531       0.0000
tanh        xavier   5      0.9788       0.0000
tanh        xavier   10     0.9698       0.0000
                     rms of H10 = 1.738e-01
relu        0.01     1      0.4992       0.5008
relu        0.01     5      0.3744       0.6256
relu        0.01     10     0.5942       0.4058
                     rms of H10 = 4.703e-17
relu        he       1      0.4992       0.5008
relu        he       5      0.3744       0.6256
relu        he       10     0.5942       0.4058
                     rms of H10 = 4.059e-01
relu        1.0      1      0.4992       0.5008
relu        1.0      5      0.3744       0.6256
relu        1.0      10     0.5942       0.4058
                     rms of H10 = 4.703e+03
```

- `cases` lists six networks: tanh with standard deviations 3.0 and 0.01 and with the Xavier scale, then ReLU with standard deviation 0.01, with the He scale and with standard deviation 1.0.
- Inside the loop, `slope` is the array of local slopes for all 625 examples and all 16 units of the bank. `slope.mean()` is its average; `(slope < 0.01).mean()` is the share of entries below 0.01 (the mean of an array of True/False values counts True as 1).
- **Before the repair** (tanh, standard deviation 3.0): at bank 1, 14% of the slopes are below 0.01; at bank 5, 73%; at bank 10, 81%. The mean slope at bank 10 is 0.069. The network is saturated.
- Tanh with standard deviation 0.01 has no slope below 0.01, yet its final activation rms is `2.210·10⁻¹⁵`. Large local slopes do not prevent contraction by small weights.
- **After the repair of the scale** (tanh, Xavier): no slope is below 0.01 at any bank, and the mean slope is above 0.95.
- ReLU: the share of zero slopes is the same for all three scales (0.5008, 0.6256, 0.4058). The reason: with zero biases, multiplying all weights by a positive number multiplies every preactivation by a positive number and changes no sign, and the ReLU slope depends only on the sign. ReLU does not saturate when the weights grow. What the scale changes is the size of the signal: `rms(H₁₀)` is `4.7·10⁻¹⁷` at standard deviation 0.01, 0.41 at the He scale, and `4.7·10³` at standard deviation 1.0.
- So the two activations fail differently at a bad scale. Tanh with large weights loses its slopes. ReLU keeps its slopes and loses or explodes the size of its signal instead: a factor of `10²⁰` between the two ends of the scales tried here.

**Picture.**

![Two panels. Left: tanh and its slope 1 - tanh squared, and ReLU and its 0-or-1 slope, against the preactivation z from -5 to 5; the regions beyond z = 3 and below z = -3 are shaded and labelled saturated, slope below 0.01; the tanh slope is marked 0.4200 at z = 1 and 0.0099 at z = 3. Right: a bar chart of the share of slopes below 0.01 at each of the ten hidden banks; the bars for tanh with standard deviation 3.0 rise from 0.14 at bank 1 to about 0.8 from bank 2 on; the bars for tanh with the Xavier scale have height 0.](../../figures/NN09_activation_slopes.png)

Look at the left panel first. The solid blue curve is tanh and the dashed blue curve is its slope: a bump of height 1 at `z=0` that is almost flat on the axis beyond `|z|=3` (the grey regions). The solid orange-red line is ReLU, drawn at one fifth of its height so that it fits, and the dotted orange-red line is its slope, a step from 0 to 1. Then the right panel: the horizontal axis is the hidden bank, the vertical axis is the share of slopes below 0.01. Hatched orange bars are the saturated network; the blue bars of the Xavier network have height 0. Conclude: with standard deviation 3.0 about four fifths of all units sit in the grey regions of the left panel from bank 2 onward.

**Common mistake.** Reading an audit failure at a kink as a wrong derivative, or "fixing" it by loosening the tolerance. Part B of the first snippet is the real output: the estimate `3/4` against the correct slope 1, an error of 25%, produced by a correct function and a correct formula. A tolerance loose enough to accept `3/4` also accepts a reverse pass that is wrong by 25%. How to notice it: recompute every hidden preactivation at the base parameters and at both perturbed vectors; compare their ReLU masks. A change invalidates this smooth derivative check. For example, `z(w)=100w`, `w=5·10⁻⁷`, `h=10⁻⁵`: although `h<|z|=5·10⁻⁵`, the endpoints are `0.00105` and `−0.00095`, and the centred difference is `52.5` instead of `100`. Here the valid bound is `h<|z|/100`. Shrink the perturbation and recheck the masks, choose another test point, or mark the comparison invalid. Test the convention at zero separately. Task B perturbs `z` itself, where sensitivity is one; a parameter audit need not have that property.

**Why a researcher cares.** The activation and its slope are a design choice in every architecture. The Transformer's feed-forward sublayer uses ReLU: `self.w_2(self.dropout(F.relu(self.w_1(x))))` at line 123 of [`code/transformer.py`](../../../code/transformer.py), explained in [The Transformer, line by line, part 4](../../../tutorial/00_transformer_line_by_line_4_feed_forward_residual_norm_encoder.md). Saturation is not special to tanh: [Chapter 8](../../../tutorial/08_math_deep_dive.md) derives the softmax Jacobian `diag(p)−ppᵀ` and notes that it tends to zero as `p` approaches a one-hot vector, the same disease in a different function. When a deep model stalls, the share of near-zero slopes measures saturation or inactive branches. It cannot diagnose the gradient or step size alone. With `std=3.0`, 80.64% of bank-10 slopes are below 0.01, yet NN09-06 prints `‖dW₁‖=1.91·10²`. With `std=0.01`, the tanh slopes are near one and none is below 0.01, yet `‖dW₁‖=6.28·10⁻³¹`. Combine slopes with weight scales, propagated adjoints, gradient norms and update norms before explaining a stalled run.

## 5. Flat vectors need a layout and one parameter owner

Adam owns a flat float64 vector. A banked model needs a reversible adapter: W₁ row-major, b₁, W₂ row-major, b₂, through the output. The layout records names, shapes and offsets. Restore rejects a wrong configuration/layout digest; the same vector length can describe another map.

For widths 2→1→2, let W₁=(1,2)ᵀ, b₁=3, W₂=(4,5), b₂=(6,7), and hidden ReLU. The flat vector is (1,2,3,4,5,6,7). Input (1,1) gives hidden six and O=(30,37). Swapping flat positions 2 and 3 changes b₁ to four and the first output weight to three, producing hidden seven and O=(27,42). Length seven and finite values still pass superficial checks; semantic layout prevents the swap.

The trainer's authoritative parameters are Adam's owned θ. Construct a model/cache from those parameters for the current step; do not maintain another independently updated bank registry. Export fresh values, or explicitly immutable owned copies. Cloning state means owning new arrays, not copying a dictionary whose values still alias the old buffers.

### Step by step: one flat vector, one layout, one owner

**A correction to the text above.** The sentence “semantic layout prevents the swap” overstates what metadata can check. Both example vectors have the same names, shapes and offsets. The layout assigns meaning to each coordinate; it cannot detect an accidental swap of values under that same layout. Check packing against independently known bank values and outputs, or compare a saved vector with its expected contents. The snippet below accepts both vectors and produces `(30,37)` and `(27,42)`.

This part slows down the packing of named banks into one flat vector, the swap example of the section, and the difference between copying a container and owning the arrays inside it.

**Say it aloud.**

- "Flat vector": one array with a single axis that holds every parameter of the model, one after another. Written `θ` ("theta").
- "Layout": the table that says, for each name, its shape and the position (**offset**) where its numbers start in the flat vector.
- A **configuration/layout digest** is a fixed-length fingerprint computed from a fixed byte encoding of the model settings and coordinate layout. The settings specify such choices as widths and activations; the layout specifies ordered names, shapes, offsets and row-major order. Save that fingerprint with the checkpoint. On restore, compute it for the requested model and compare: a mismatch rejects the restore. For example, the seven-number `2→1→2` model below has a different map if its hidden activation changes from ReLU to tanh, even though its layout and vector length stay the same. A configuration digest checks that description, not the numerical parameter values; the same-layout swap below still needs a value check. SHA-256 is one way to compute such a digest from bytes (see Sources).
- "Row-major": write a matrix row after row. For `W=[[a,b],[c,d]]` the row-major order is `a, b, c, d`. NumPy's `ravel()` and `reshape` use this order by default.
- `θ=(W₁ row-major, b₁, W₂ row-major, b₂, …)`: "theta is W one flattened, then b one, then W two flattened, then b two, and so on".
- "The optimizer owns theta": exactly one object holds the array that training changes; every other user receives a copy.
- Do not say "the vector has the right length, so it is the right vector". Length is necessary and far from sufficient.

**How to think about it.**

1. Why flatten at all? An optimizer such as Adam treats the parameters as one vector and keeps two more vectors of the same length (section 6). It does not need to know about banks.
2. What kind of object is the layout? A list of `(name, shape)` pairs in a fixed order. Offsets follow from the sizes. It is part of the model's identity, like the widths.
3. What is fixed and what varies? The layout is fixed for the life of a run. The numbers in `θ` change at every update.
4. What would break it? Unpacking with a different order than packing; two layouts with the same total length; restoring a saved `θ` into a model with other widths that happen to need the same count.
5. What is the smallest example? The section's: widths `2→1→2`, seven numbers.
6. What does "one owner" protect against? Two copies of the parameters that are each updated by different code and drift apart; and a "saved" state that changes later because it shares memory with the live one.
7. What is it not saying? It does not say copies are forbidden. It says every copy must be a real copy, and only one array is the authority.

**By hand, every step.** The section's example: widths `2→1→2`, `W₁=(1,2)ᵀ`, `b₁=3`, `W₂=(4,5)`, `b₂=(6,7)`, hidden ReLU, input `(1,1)`.

1. Shapes: `W₁` is `(2,1)`: two inputs, one hidden unit. `b₁` has length 1. `W₂` is `(1,2)`: one hidden unit, two outputs. `b₂` has length 2.
2. Sizes: `2+1+2+2=7`.
3. Offsets, counting positions from 0: `W₁` at 0 and 1; `b₁` at 2; `W₂` at 3 and 4; `b₂` at 5 and 6.
4. Flat vector: `θ=(1,2,3,4,5,6,7)`.
5. Forward: `z=1·1+1·2+3=6`; `h=max(0,6)=6`.
6. `O=(6·4+6, 6·5+7)=(30,37)`.
7. Now swap positions 2 and 3: `θ′=(1,2,4,3,5,6,7)`.
8. Unpack with the same layout: `W₁=(1,2)ᵀ`, `b₁=4`, `W₂=(3,5)`, `b₂=(6,7)`. The bias took the value that was a weight, and the first output weight took the value that was the bias.
9. Forward: `z=1+2+4=7`; `h=7`; `O=(7·3+6, 7·5+7)=(27,42)`.
10. Both vectors have length 7 and only finite entries. A check of length and finiteness passes for both. Their layout is also identical. An independent check of the values or packing operation must tell them apart.
11. Check by a different route: the change in the second output is `42−37=5`. It comes from `h` rising from 6 to 7 (one unit) times the unchanged weight 5: `1·5=5`. Correct.

**In Python, line by line.**

<!-- run:NN09-09 -->
```python
import numpy as np

# The layout: names, shapes and offsets, in one fixed order. Widths 2 -> 1 -> 2.
layout = [("W1", (2, 1)), ("b1", (1,)), ("W2", (1, 2)), ("b2", (2,))]


def pack(banks):
    """Dictionary of named arrays -> one flat float64 vector, row-major inside each array."""
    return np.concatenate([np.asarray(banks[name], dtype=np.float64).ravel() for name, _ in layout])


def unpack(theta):
    """Flat vector -> dictionary of named arrays that own their memory."""
    banks, offset = {}, 0
    for name, shape in layout:
        size = int(np.prod(shape))
        banks[name] = theta[offset:offset + size].reshape(shape).copy()
        print(f"  {name}: offset {offset}, size {size}, shape {shape}, values {banks[name].ravel().tolist()}")
        offset += size
    if offset != theta.size:
        raise ValueError(f"layout needs {offset} numbers, vector has {theta.size}")
    return banks


def forward(banks, x):
    h = np.maximum(x @ banks["W1"] + banks["b1"], 0.0)
    return h, h @ banks["W2"] + banks["b2"]


banks = {"W1": [[1.0], [2.0]], "b1": [3.0], "W2": [[4.0, 5.0]], "b2": [6.0, 7.0]}
theta = pack(banks)
print("flat vector:", theta.tolist())
print("unpack:")
restored = unpack(theta)
x = np.array([[1.0, 1.0]])
h, O = forward(restored, x)
print("hidden:", h.tolist(), " O:", O.tolist())

swapped = theta.copy()
swapped[[2, 3]] = swapped[[3, 2]]                 # swap flat positions 2 and 3 (counting from 0)
print("swapped vector:", swapped.tolist())
print("unpack:")
h2, O2 = forward(unpack(swapped), x)
print("hidden:", h2.tolist(), " O:", O2.tolist())
print("same length:", swapped.size == theta.size, "  all finite:", bool(np.isfinite(swapped).all()))

# The mistake: a 'copy' of the state dictionary that still shares the arrays.
state = {"theta": theta.copy(), "t": 0}
shallow = dict(state)                             # new dictionary, same array object inside
owned = {"theta": state["theta"].copy(), "t": state["t"]}
state["theta"] -= 1.0                             # an in-place update of the live state
print("live   :", state["theta"].tolist())
print("shallow:", shallow["theta"].tolist(), " shares memory with live:", np.shares_memory(shallow["theta"], state["theta"]))
print("owned  :", owned["theta"].tolist(), " shares memory with live:", np.shares_memory(owned["theta"], state["theta"]))
```
<!-- out:NN09-09 -->
```text
flat vector: [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0]
unpack:
  W1: offset 0, size 2, shape (2, 1), values [1.0, 2.0]
  b1: offset 2, size 1, shape (1,), values [3.0]
  W2: offset 3, size 2, shape (1, 2), values [4.0, 5.0]
  b2: offset 5, size 2, shape (2,), values [6.0, 7.0]
hidden: [[6.0]]  O: [[30.0, 37.0]]
swapped vector: [1.0, 2.0, 4.0, 3.0, 5.0, 6.0, 7.0]
unpack:
  W1: offset 0, size 2, shape (2, 1), values [1.0, 2.0]
  b1: offset 2, size 1, shape (1,), values [4.0]
  W2: offset 3, size 2, shape (1, 2), values [3.0, 5.0]
  b2: offset 5, size 2, shape (2,), values [6.0, 7.0]
hidden: [[7.0]]  O: [[27.0, 42.0]]
same length: True   all finite: True
live   : [0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0]
shallow: [0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0]  shares memory with live: True
owned  : [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0]  shares memory with live: False
```

- `layout` is a list of `(name, shape)` pairs. Its order is the order of the flat vector.
- `pack`: for each name in the layout's order, `np.asarray(banks[name], dtype=np.float64)` makes a float64 array, `.ravel()` flattens it row-major, and `np.concatenate` joins the pieces end to end.
- `unpack`: `offset` starts at 0. For each name, `size = int(np.prod(shape))` is the number of entries; `theta[offset:offset + size]` takes that slice; `.reshape(shape)` gives it the bank's shape; `.copy()` makes the bank own its memory. Then `offset += size` moves on.
- The final check `if offset != theta.size` rejects a vector whose length does not match the layout. It cannot reject the swapped vector: the length is right.
- `swapped[[2, 3]] = swapped[[3, 2]]` swaps two positions with index lists: the right side is read first (as a new array), then written.
- The printed unpacking shows `b1` holding 4 and `W2` holding `[3, 5]` after the swap, and the output changes from `[30, 37]` to `[27, 42]`: the hand result.
- The last block is the ownership test. `dict(state)` builds a new dictionary whose `"theta"` entry is the same array object. `state["theta"] -= 1.0` changes that array in place, so `shallow` changes too. `owned` was built with `.copy()` and keeps the old values. `np.shares_memory(a, b)` reports whether two arrays overlap in memory.

**Common mistake.** Saving a checkpoint with `dict(state)` or `state.copy()` on a dictionary and believing the old values are safe. The output above shows the result: after one in-place update the "saved" copy reads `[0, 1, 2, 3, 4, 5, 6]`, the new values, and `np.shares_memory` is `True`. A "best checkpoint" kept this way silently becomes the latest state, and every comparison between best and last then compares a thing with itself. How to notice it: `np.shares_memory(saved["theta"], live["theta"])`. The repair: copy each array (`.copy()`), or use `copy.deepcopy(state)`, which copies the arrays inside the container as well.

**Why a researcher cares.** Every training framework has this flat view and this ownership rule. In PyTorch, `model.parameters()` yields the tensors that the optimizer updates in place, and the tensors in `model.state_dict()` share memory with them (checked here with torch 2.15: after an in-place update of a weight, the dictionary obtained earlier shows the new value), so keeping a "best" state in memory needs a deep copy. This project's Transformer shares one embedding matrix between the encoder input, the decoder input and the output projection; `count_parameters` in [`code/transformer.py`](../../../code/transformer.py) (lines 412 to 414) notes that `.parameters()` counts the shared matrix once. Sharing by design and sharing by accident look the same in memory, which is why the layout and the owner are written down. [Chapter 45](../../../tutorial/45_reading_real_code.md) makes the same point about loading weights: a strict load checks names and shapes, and it cannot detect an accidental transpose of a square matrix. That is this section's swap, at full size.

## 6. A derivative is an input to the optimizer

Adam's declared corrected-moment recurrence is m_t=β₁m_(t−1)+(1−β₁)g_t, v_t=β₂v_(t−1)+(1−β₂)g_t²; m̂_t=m_t/(1−β₁ᵗ), v̂_t=v_t/(1−β₂ᵗ); θ_t=θ_(t−1)−αm̂_t/(√v̂_t+ε). The square and division act by coordinate. Epsilon is outside the square root. Reuse [the accepted implementation](../../documents/02_adam/adam.py) instead of silently substituting another convention.

At a first step with zero moments, corrected moments are g and g² mathematically. For θ=(1,−1), g=(−2,.5), α=.01 and ε=.0001, the new parameters are (1+200/20001, −1−50/5001). Their updates are approximately opposite signs with similar magnitudes despite gradients differing by a factor of four. This is a hand recurrence; a gradient norm alone does not specify an Adam update norm.

Exact continuation needs θ,m,v,t and hyperparameters, plus the data/configuration/layout, current permutation, cursor, epoch, random-generator state, target budget and partial online-loss accumulators. A deterministic PRNG seed describes its beginning, not its current position. Saving θ alone restarts rather than resumes an optimizer. All expected equality claims are scoped to the declared source/runtime/order; the four serialized construction payloads matching two NumPy versions are not a general cross-version training guarantee.

### Step by step: from a gradient to an update: gradient descent, momentum, Adam, the step size, and the state

The section states Adam's recurrence in one sentence and one first step. This part builds up to it. It writes three update rules as equations, computes two steps of each by hand on one two-parameter problem, derives the convergence bound for a fixed positive-definite quadratic, then measures local curvature on the ten-bank network, runs a learning-rate sweep, derives Adam's bias correction and shows it mattering at step 1, and ends with the state that exact continuation needs. These are settings three and four of the comparison: the step size and the optimizer.

Throughout, `g_t` is the gradient computed at the old parameters `θ_(t−1)`, and `t` counts accepted updates starting at 1.

**Say it aloud.** The three update rules.

- Gradient descent: `θ_t=θ_(t−1)−ηg_t`. "Theta at step t equals theta at step t minus one, minus eta times g at step t." By meaning: "move against the gradient, by a fixed fraction `η` of it". `η` ("eta") is the **step size**, also called the **learning rate**.
- Momentum (heavy ball): `v_t=βv_(t−1)+g_t`, then `θ_t=θ_(t−1)−ηv_t`. "v at t equals beta times the old v, plus the new gradient; then theta moves against v." By meaning: "keep a running sum of past gradients in which each older gradient counts `β` times less, and move along that sum". `v` is the **velocity**; `β` ("beta") is the **momentum coefficient**, here 0.9. (This is the form used by [Chapter 18](../../../tutorial/18_optimization_deep_dive.md) and by PyTorch. Some texts write `v_t=βv_(t−1)+(1−β)g_t`; that form rescales `η` by `1−β`.)
- Adam, five lines:
  - `m_t=β₁m_(t−1)+(1−β₁)g_t`: "m at t is beta one times the old m plus one minus beta one times the gradient": a running average of the gradient, the **first moment**.
  - `v_t=β₂v_(t−1)+(1−β₂)g_t²`: the same average for the squared gradient, coordinate by coordinate: the **second raw moment**. In Adam `v` is not a velocity; it is this average of squares.
  - `m̂_t=m_t/(1−β₁ᵗ)`: "m hat at t equals m at t over one minus beta one to the power t". The **bias correction**.
  - `v̂_t=v_t/(1−β₂ᵗ)`: the same for `v`.
  - `θ_t=θ_(t−1)−αm̂_t/(√v̂_t+ε)`: "theta moves against m hat, divided by the square root of v hat plus epsilon, times alpha". By meaning: "step in the direction of the average gradient, with a length measured in units of that coordinate's typical gradient size".
- Say "beta one to the power t" for `β₁ᵗ`. Do not say "beta one t" or read the `t` as an index: it is an exponent.
- Say "epsilon outside the square root". `√v̂+ε` and `√(v̂+ε)` are different formulas.
- Do not say "Adam uses the gradient's variance". `v` averages `g²`, not `(g−mean)²` (the Adam tutorial's section "Second raw moment is not variance").

**How to think about it.**

1. What kind of object is an optimizer? A rule that takes the current state and a gradient and returns the next state. The gradient is one input; it does not determine the update by itself.
2. What is the state? For gradient descent: `θ`. For momentum: `θ` and `v`. For Adam: `θ`, `m`, `v` and the count `t`. Plus the settings `η` or `α`, `β`s, `ε`.
3. What has units? In gradient descent the update `ηg` scales with the gradient: double the loss and every step doubles. At the first Adam step its magnitude is `α|g|/(|g|+ε)`, about `α` only when `|g|≫ε`. Later steps also depend on the gradient history. So `η=0.1` and `α=0.1` mean very different things.
4. What limits the step size? The curvature of the loss: how fast the gradient itself changes as you move. Where the gradient changes fast, a long step overshoots.
5. What does momentum add? Memory. Past gradients contribute with decreasing weights. Same-sign contributions add; opposite-sign contributions can partly cancel. Their magnitudes and history decide the step size, so sign alone gives no fixed multiplier (Problem 6).
6. What does Adam add? A separate step length for every coordinate, and a correction for the fact that its averages start at zero.
7. What would break it? A step size too large for the objective and trajectory; resuming with `θ` and without the rest of the state; mixing two conventions for `ε` or for momentum.
8. What is it not saying? No rule here promises a lower loss after one step, or a good model at the end. Those depend on the function.

**By hand, every step.** The two-parameter problem: `L(x,y)=(x²+10y²)/2`. Its gradient is `(x,10y)` (differentiate `x²/2` to get `x` and `10y²/2` to get `10y`). Its minimum is at `(0,0)`. The **curvature** along `x` is 1 and along `y` is 10: the second derivatives. Start at `(10,1)`, where `L=(100+10)/2=55` and the gradient is `(10,10)`.

Task A: gradient descent, `η=3/20=0.15`, two steps.

1. Step 1: `g=(10,10)`. `x←10−0.15·10=10−1.5=8.5`. `y←1−0.15·10=1−1.5=−0.5`.
2. Loss: `(8.5²+10·0.25)/2=(72.25+2.5)/2=37.375`.
3. Step 2: `g=(8.5, 10·(−0.5))=(8.5,−5)`. `x←8.5−0.15·8.5=8.5−1.275=7.225`. `y←−0.5−0.15·(−5)=−0.5+0.75=0.25`.
4. Loss: `(7.225²+10·0.0625)/2=(52.200625+0.625)/2=26.4128125`.
5. Notice the pattern: `x` was multiplied by `0.85` each step (`10→8.5→7.225`) and `y` by `−0.5` (`1→−0.5→0.25`). `y` changes sign at every step: it jumps across the minimum and lands closer on the other side.

Task B: the step factor and the limit `η<2/λ`. Take one parameter with `L(θ)=λθ²/2`, curvature `λ>0`.

1. The gradient is `λθ`.
2. One step: `θ_new=θ−η·λθ=(1−ηλ)θ`. (Factor out `θ`.) Every step multiplies `θ` by the same **step factor** `1−ηλ`.
3. After `t` steps: `θ_t=(1−ηλ)ᵗθ₀`.
4. For a nonzero start, this shrinks toward 0 exactly when `|1−ηλ|<1`.
5. `|1−ηλ|<1` means `−1<1−ηλ<1`. (Definition of absolute value.)
6. Right inequality: `1−ηλ<1` gives `ηλ>0`, true for any positive step.
7. Left inequality: `−1<1−ηλ` gives `ηλ<2`, so `η<2/λ`. (Divide by the positive number `λ`.)
8. So gradient descent on this function converges from every start exactly when `0<η<2/λ`. At `η=1/λ` the factor is 0 and one step reaches the minimum. Between `1/λ` and `2/λ` the factor is negative: `θ` overshoots and still shrinks. Above `2/λ` it overshoots by more than it started with, and grows.
9. With two parameters each coordinate has its own factor: `1−η·1` for `x` and `1−η·10` for `y`. To converge from every start, both must have size below 1, so the largest curvature sets the limit: `η<2/10=0.2`.
10. Check with Task A: `η=0.15` gives factors `0.85` and `1−1.5=−0.5`. Both match the pattern seen there.
11. The price: `η` is capped by the largest curvature, and the direction with the smallest curvature then moves slowly. At `η=0.19` the `x` factor is `0.81`; at `η=0.01` it is `0.99`. The ratio of largest to smallest curvature (here 10) is the **condition number**; the larger it is, the slower gradient descent.

Task C: momentum, `η=1/20=0.05`, `β=0.9`, velocity starting at `(0,0)`, two steps.

1. Step 1: `g=(10,10)`. `v=0.9·(0,0)+(10,10)=(10,10)`.
2. `x←10−0.05·10=9.5`. `y←1−0.05·10=0.5`.
3. Step 2: `g=(9.5, 10·0.5)=(9.5,5)`. `v=0.9·(10,10)+(9.5,5)=(9+9.5, 9+5)=(18.5,14)`.
4. `x←9.5−0.05·18.5=9.5−0.925=8.575`. `y←0.5−0.05·14=0.5−0.7=−0.2`.
5. The second step moved `x` by 0.925, almost twice the first step's 0.5, although the gradient was smaller (9.5 against 10). The velocity added the two gradients. With a constant gradient the velocity tends to `g/(1−β)=10g`: ten times a plain step.

Task D: Adam, `α=0.1`, `β₁=0.9`, `β₂=0.999`, `ε=10⁻⁸`, moments starting at 0, two steps. Follow the `x` coordinate.

1. Step 1 (`t=1`): `g=10`. `m=0.9·0+0.1·10=1`. `v=0.999·0+0.001·10²=0.1`.
2. Corrections: `1−0.9¹=0.1`, so `m̂=1/0.1=10`. `1−0.999¹=0.001`, so `v̂=0.1/0.001=100`.
3. `√v̂=10`. Update: `0.1·10/(10+10⁻⁸)≈0.10000000`; thus `x≈9.90000000` (eight decimal places).
4. The `y` coordinate has the same first gradient, so `y≈0.90000000`.
5. Step 2 uses the unrounded state. For `x`, `g≈9.9`, `m≈0.9·1+0.1·9.9=1.89`, and `v≈0.999·0.1+0.001·9.9²=0.19791`.
6. The divisors are exact: `1−0.9²=0.19` and `1−0.999²=0.001999`. From the unrounded moments, `m̂≈9.947368` and `v̂≈99.004502` (six decimal places).
7. `√v̂≈9.950101`. Including epsilon, `0.1·m̂/(√v̂+10⁻⁸)≈0.099973`; hence `x≈9.800027`.
8. For `y`, the unrounded state gives `g≈9`, `m≈1.8`, `v≈0.1809`, `m̂≈9.473684`, `v̂≈90.495248`, `√v̂≈9.512899`, update `≈0.099588`, and `y≈0.800412`. Each displayed result is rounded to six decimal places. The snippet retains the unrounded values between operations.
9. Notice: each coordinate moved by almost exactly `α=0.1` at each step. Gradient descent moved `y` by 1.5 and then 0.75. Adam does not see that `y` has ten times the curvature; it sees that both gradients have kept one sign and one size, and takes its standard step.

Task E: the section's first-step example, exactly. `θ=(1,−1)`, `g=(−2,1/2)`, `α=1/100`, `ε=1/10000`, zero moments.

1. At `t=1`: `m=(1−β₁)g` and `m̂=m/(1−β₁)=g`. The `β₁` cancels.
2. Likewise `v=(1−β₂)g²` and `v̂=g²`, so `√v̂=|g|`.
3. Update for coordinate 1: `α·g/(|g|+ε)=(1/100)·(−2)/(2+1/10000)`.
4. `2+1/10000=20001/10000`. So the update is `(−2/100)·(10000/20001)=−200/20001`.
5. `θ₁←1−(−200/20001)=1+200/20001≈1.0099995`.
6. Coordinate 2: `(1/100)·(1/2)/(1/2+1/10000)=(1/200)·(10000/5001)=50/5001`. `θ₂←−1−50/5001≈−1.0099980`.
7. The two gradients differ by a factor of four in size; the two updates are `0.0099995` and `0.0099980`, almost equal, with opposite signs. That is the section's remark: a gradient norm alone does not tell you an Adam update norm.

Task F: where the bias correction comes from.

- To show: if every gradient equals the same number `g`, then `m_t=g(1−β₁ᵗ)`, so that `m_t/(1−β₁ᵗ)=g` exactly.
- May be assumed: `m₀=0`; the recurrence; the sum of a geometric series, `1+β+…+β^(t−1)=(1−βᵗ)/(1−β)` for `β≠1` (lesson 015).

1. `m₁=β₁·0+(1−β₁)g₁=(1−β₁)g₁`. (Recurrence with `m₀=0`.)
2. `m₂=β₁m₁+(1−β₁)g₂=(1−β₁)(β₁g₁+g₂)`. (Substitute step 1.)
3. `m₃=(1−β₁)(β₁²g₁+β₁g₂+g₃)`. The pattern: `m_t=(1−β₁)Σ_(i=1)^t β₁^(t−i)g_i`. Each older gradient is multiplied by one more factor `β₁`.
4. Add the weights: `(1−β₁)(1+β₁+…+β₁^(t−1))=(1−β₁)·(1−β₁ᵗ)/(1−β₁)=1−β₁ᵗ`. (Geometric series.)
5. The weights sum to `1−β₁ᵗ`, not to 1. So `m_t` is a weighted sum that is too small by that factor. With `β₁=0.9`: at `t=1` the weights sum to 0.1; at `t=2` to 0.19; at `t=10` to 0.651.
6. If all `g_i=g`: `m_t=g(1−β₁ᵗ)`. Dividing by `1−β₁ᵗ` returns `g`. In general, dividing makes the weights sum to 1, so `m̂_t` is a true weighted average of the gradients seen so far.
7. The same steps with `g²` and `β₂` give `v̂_t`.
8. Where the hypotheses are used: `m₀=0` in step 1 (a nonzero start would add a term `β₁ᵗm₀`); `β₁≠1` in step 4. The Adam paper states the result for random gradients as `E[v_t]=E[g_t²]·(1−β₂ᵗ)+ζ`, where `ζ` is zero when the true second moment does not change over time (its equation 4).

Task G: what the correction changes at step 1.

1. With the correction (Task E): the first step is `α·g/(|g|+ε)`, magnitude `α|g|/(|g|+ε)`. It is zero for `g=0`, `α/2` for `|g|=ε`, and approximately `α` only for `|g|≫ε`.
2. For the remaining ratios assume `g≠0` and set `ε=0` to isolate the bias-correction factor. Without it: `m₁=(1−β₁)g` and `v₁=(1−β₂)g²`, so the step is `α(1−β₁)g/(√(1−β₂)|g|)`, size `α(1−β₁)/√(1−β₂)`.
3. With `β₁=0.9`, `β₂=0.999`: `0.1/√0.001≈3.1623`. The first step is 3.16 times the size you asked for.
4. With `β₂=0.98` (the Transformer paper's value): `0.1/√0.02≈0.7071`. The first step is too small instead.
5. Check: `3.1623²≈10.000` and `0.1²/0.001=10`. Correct.

Task H: continuation needs the whole state. The chapter's Translation practice: one parameter, `θ₀=0`, gradients `+1` then `−1`, `α=0.1`, `β₁=0.9`, `β₂=0.999`, `ε=10⁻⁸`. Write `η=0.1/(1+ε)`.

1. Step 1: `m₁=0.1`, `v₁=0.001`; `m̂₁=1`, `v̂₁=1`; `θ₁=0−0.1·1/(1+ε)=−η`.
2. Step 2, continued state, `g=−1`: `m₂=0.9·0.1+0.1·(−1)=0.09−0.1=−0.01`. `m̂₂=−0.01/0.19=−1/19`.
3. `v₂=0.999·0.001+0.001·1=0.001999`; `v̂₂=0.001999/0.001999=1`.
4. `θ₂=−η−0.1·(−1/19)/(1+ε)=−η+η/19=−(18/19)η≈−0.0947`.
5. Step 2, restarted state (`m=v=0`, `t=0`, same `θ₁`, same `g=−1`): this is a first step: `m̂=−1`, `v̂=1`, `θ₂=−η+η=0`.
6. Same parameter, same gradient, two different results: `−0.0947` and `0`. A checkpoint that holds only `θ` restarts the optimizer; it does not resume it.

**In Python, line by line.** The hand calculations of Tasks A, C, D and E.

<!-- run:NN09-10 -->
```python
import math
from fractions import Fraction as F

# The two-parameter problem: L(x, y) = (x^2 + 10 y^2) / 2, gradient (x, 10 y), minimum at (0, 0).


def grad(theta):
    return (theta[0], 10 * theta[1])


def loss(theta):
    return (theta[0] ** 2 + 10 * theta[1] ** 2) / 2


start = (F(10), F(1))
print("start:", [str(c) for c in start], " loss:", loss(start), " gradient:", [str(c) for c in grad(start)])

# 1. Plain gradient descent, eta = 3/20.
eta = F(3, 20)
theta = start
print("gradient descent, eta = 3/20")
for t in (1, 2):
    g = grad(theta)
    theta = tuple(theta[i] - eta * g[i] for i in range(2))
    print(f"  step {t}: g = {[str(c) for c in g]}  theta = {[str(c) for c in theta]}  loss = {loss(theta)} = {float(loss(theta)):.6f}")

# 2. Momentum (heavy ball): v = beta v + g, theta = theta - eta v. beta = 9/10, eta = 1/20.
eta, beta = F(1, 20), F(9, 10)
theta, v = start, (F(0), F(0))
print("momentum, eta = 1/20, beta = 9/10")
for t in (1, 2):
    g = grad(theta)
    v = tuple(beta * v[i] + g[i] for i in range(2))
    theta = tuple(theta[i] - eta * v[i] for i in range(2))
    print(f"  step {t}: g = {[str(c) for c in g]}  v = {[str(c) for c in v]}  theta = {[str(c) for c in theta]}  loss = {float(loss(theta)):.6f}")

# 3. Adam, alpha = 1/10, beta1 = 0.9, beta2 = 0.999, epsilon = 1e-8. Floats, every intermediate printed.
alpha, b1, b2, eps = 0.1, 0.9, 0.999, 1e-8
theta, m, v = [10.0, 1.0], [0.0, 0.0], [0.0, 0.0]
print("Adam, alpha = 0.1, beta1 = 0.9, beta2 = 0.999, epsilon = 1e-8")
for t in (1, 2):
    g = grad(theta)
    print(f"  step {t}: g = ({g[0]:.6f}, {g[1]:.6f})")
    for i, name in ((0, "x"), (1, "y")):
        m[i] = b1 * m[i] + (1 - b1) * g[i]
        v[i] = b2 * v[i] + (1 - b2) * g[i] ** 2
        m_hat = m[i] / (1 - b1 ** t)
        v_hat = v[i] / (1 - b2 ** t)
        update = alpha * m_hat / (math.sqrt(v_hat) + eps)
        theta[i] = theta[i] - update
        print(f"    {name}: m = {m[i]:.6f}  v = {v[i]:.6f}  m_hat = {m_hat:.6f}  v_hat = {v_hat:.6f}"
              f"  sqrt(v_hat) = {math.sqrt(v_hat):.6f}  update = {update:.6f}  new {name} = {theta[i]:.6f}")
    print(f"    loss = {loss(theta):.6f}")

# 4. The chapter's first-step example, exact: theta = (1, -1), g = (-2, 1/2), alpha = 1/100, epsilon = 1/10000.
alpha, eps = F(1, 100), F(1, 10000)
for th, g in ((F(1), F(-2)), (F(-1), F(1, 2))):
    update = alpha * g / (abs(g) + eps)          # at step 1: m_hat = g and sqrt(v_hat) = |g|
    print(f"chapter example: theta = {th}, g = {g}: update = {update}, new theta = {th - update} = {float(th - update):.8f}")
```
<!-- out:NN09-10 -->
```text
start: ['10', '1']  loss: 55  gradient: ['10', '10']
gradient descent, eta = 3/20
  step 1: g = ['10', '10']  theta = ['17/2', '-1/2']  loss = 299/8 = 37.375000
  step 2: g = ['17/2', '-5']  theta = ['289/40', '1/4']  loss = 84521/3200 = 26.412813
momentum, eta = 1/20, beta = 9/10
  step 1: g = ['10', '10']  v = ['10', '10']  theta = ['19/2', '1/2']  loss = 46.375000
  step 2: g = ['19/2', '5']  v = ['37/2', '14']  theta = ['343/40', '-1/5']  loss = 36.965313
Adam, alpha = 0.1, beta1 = 0.9, beta2 = 0.999, epsilon = 1e-8
  step 1: g = (10.000000, 10.000000)
    x: m = 1.000000  v = 0.100000  m_hat = 10.000000  v_hat = 100.000000  sqrt(v_hat) = 10.000000  update = 0.100000  new x = 9.900000
    y: m = 1.000000  v = 0.100000  m_hat = 10.000000  v_hat = 100.000000  sqrt(v_hat) = 10.000000  update = 0.100000  new y = 0.900000
    loss = 53.055000
  step 2: g = (9.900000, 9.000000)
    x: m = 1.890000  v = 0.197910  m_hat = 9.947368  v_hat = 99.004502  sqrt(v_hat) = 9.950101  update = 0.099973  new x = 9.800027
    y: m = 1.800000  v = 0.180900  m_hat = 9.473684  v_hat = 90.495248  sqrt(v_hat) = 9.512899  update = 0.099588  new y = 0.800412
    loss = 51.223568
chapter example: theta = 1, g = -2: update = -200/20001, new theta = 20201/20001 = 1.00999950
chapter example: theta = -1, g = 1/2: update = 50/5001, new theta = -5051/5001 = -1.00999800
```

- `from fractions import Fraction as F` gives exact arithmetic for gradient descent and momentum. Adam needs a square root, so it uses floats and prints every intermediate value.
- `grad(theta)` returns `(x, 10y)`; `loss(theta)` returns `(x²+10y²)/2`.
- Gradient descent: `theta = tuple(theta[i] - eta * g[i] for i in range(2))` builds the new pair from the old pair and the old gradient. The printed `17/2, -1/2` and `289/40, 1/4` are 8.5, −0.5 and 7.225, 0.25.
- Momentum: `v = tuple(beta * v[i] + g[i] ...)` updates the velocity first; the next line moves `theta` along the new `v`. The printed `343/40, -1/5` are 8.575 and −0.2.
- Adam: the inner loop over `(0, "x"), (1, "y")` treats one coordinate at a time, in the order of the five equations. `b1 ** t` is `β₁` to the power `t`. `math.sqrt(v_hat) + eps` puts epsilon outside the square root.
- Compare the printed line for step 2 with Task D: `m = 1.890000`, `v = 0.197910`, `m_hat = 9.947368`, `v_hat = 99.004502`, `update = 0.099973`.
- The last loop is Task E with exact fractions: `update = alpha * g / (abs(g) + eps)`. It prints `-200/20001` and `50/5001`.

Two steps do not show which rule is faster. Run each for 100 steps, on this problem and on a harder one with curvatures 1 and 100.

<!-- run:NN09-11 -->
```python
import numpy as np


def run(lam, name, eta, beta=0.9, steps=100):
    """Minimise L = (lam[0] x^2 + lam[1] y^2) / 2 from (10, 1); return the loss after every step."""
    theta = np.array([10.0, 1.0])
    m = np.zeros(2)
    v = np.zeros(2)
    losses = [float((lam * theta ** 2).sum() / 2)]
    for t in range(1, steps + 1):
        g = lam * theta                           # the gradient at the old theta
        if name == "gradient descent":
            theta = theta - eta * g
        elif name == "momentum":
            m = beta * m + g
            theta = theta - eta * m
        else:                                     # Adam
            m = 0.9 * m + 0.1 * g
            v = 0.999 * v + 0.001 * g * g
            theta = theta - eta * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)
        losses.append(float((lam * theta ** 2).sum() / 2))
    return losses


settings = {
    (1.0, 10.0): (("gradient descent", 0.15, 0.0), ("momentum", 0.05, 0.9), ("Adam", 0.5, 0.0)),
    (1.0, 100.0): (("gradient descent", 0.019, 0.0), ("momentum", 0.015, 0.8), ("Adam", 0.5, 0.0)),
}
for curvatures, rows in settings.items():
    lam = np.array(curvatures)
    print(f"curvatures {curvatures}: gradient descent needs eta < 2 / {curvatures[1]:g} = {2 / curvatures[1]:g}")
    print("  optimizer          eta     beta   step 2       step 10      step 30      step 100")
    for name, eta, beta in rows:
        L = run(lam, name, eta, beta)
        print(f"  {name:<18s} {eta:<7g} {beta:<6g} {L[2]:<12.6f} {L[10]:<12.6f} {L[30]:<12.3e} {L[100]:.3e}")
```
<!-- out:NN09-11 -->
```text
curvatures (1.0, 10.0): gradient descent needs eta < 2 / 10 = 0.2
  optimizer          eta     beta   step 2       step 10      step 30      step 100
  gradient descent   0.15    0      26.412812    1.937981     2.911e-03    3.826e-13
  momentum           0.05    0.9    36.965312    4.872131     2.113e+00    1.284e-03
  Adam               0.5     0      40.513242    13.284836    6.196e-01    9.812e-04
curvatures (1.0, 100.0): gradient descent needs eta < 2 / 100 = 0.02
  optimizer          eta     beta   step 2       step 10      step 30      step 100
  gradient descent   0.019   0      79.111935    40.147108    1.591e+01    1.078e+00
  momentum           0.015   0.8    91.034758    18.574523    7.803e-02    3.197e-08
  Adam               0.5     0      40.564987    14.748317    1.450e+00    1.831e-03
```

- `run` holds the three rules in one function. `g = lam * theta` is the gradient `(λ₁x, λ₂y)`, computed before `theta` changes.
- `settings` is a dictionary from a pair of curvatures to three rows `(name, step size, beta)`.
- Curvatures `(1, 10)`: gradient descent at `η=0.15` reaches `3.8·10⁻¹³` in 100 steps; momentum and Adam are near `10⁻³`. On a problem this easy the plain rule wins, and momentum with `β=0.9` overshoots back and forth.
- Curvatures `(1, 100)`: the limit drops to `η<0.02`. Gradient descent at `η=0.019` has loss 1.08 after 100 steps, because the `x` factor is `1−0.019=0.981` per step. Momentum (`η=0.015`, `β=0.8`) reaches `3.2·10⁻⁸`. Adam at `α=0.5`, the same setting as before, reaches `1.8·10⁻³` and did not need to be retuned.
- The honest reading: no rule is best everywhere. Momentum and Adam earn their place when the curvatures are far apart, which is the usual case in a deep network.

**Picture.**

![Two panels. Left: contour lines of L = (x squared + 10 y squared) / 2 with three paths from the start (10, 1) toward the minimum (0, 0): gradient descent zigzags across the x axis with shrinking jumps, with its first two points labelled (8.5, -0.5) and (7.225, 0.25); momentum swings in wide loops past the minimum; Adam moves in small equal steps and oscillates gently. Right: the loss along each path over 100 steps on a logarithmic axis; gradient descent is a straight falling line, momentum and Adam fall in bumps.](../../figures/NN09_two_parameter_paths.png)

Look at the left panel first. The grey ovals are contour lines: every point on one oval has the same loss. They are narrow in `y` because the curvature along `y` is ten times larger. The black star is the start and the red cross is the minimum. The blue line with circles is gradient descent: its first two points are the hand results of Task A, and it hops across the `x` axis because the `y` factor is negative. The orange dashed line with squares is momentum: it builds up speed along `x` and overshoots the minimum. The green dash-dot line with triangles is Adam: equal-sized steps at first, then a slow spiral. The right panel plots the loss along each path on a logarithmic axis. Conclude: the three rules reach the same place by different routes, and which is fastest depends on the curvatures.

**In Python, line by line.** Task B, the limit `η<2/λ`, with exact fractions.

<!-- run:NN09-12 -->
```python
from fractions import Fraction as F

# Gradient descent on L(theta) = lam * theta^2 / 2 multiplies theta by (1 - eta * lam) every step.
lam = 10
print("curvature lam = 10, so the limit is eta < 2 / lam =", F(2, lam))
for eta in (F(1, 20), F(1, 10), F(3, 20), F(19, 100), F(1, 5), F(21, 100), F(1, 4)):
    factor = 1 - eta * lam
    theta = F(1)
    trace = [theta]
    for _ in range(4):
        theta = factor * theta
        trace.append(theta)
    verdict = "shrinks" if abs(factor) < 1 else ("stays the same size" if abs(factor) == 1 else "grows")
    print(f"eta = {str(eta):<7s} factor = {str(factor):<7s} theta: {', '.join(str(x) for x in trace)}   {verdict}")

# Two parameters, curvatures 1 and 10: one eta must serve both.
print()
print("eta      factor for x (lam=1)   factor for y (lam=10)   steps until loss < 1e-6 from (10, 1)")
for eta in (F(1, 100), F(1, 20), F(3, 20), F(19, 100), F(21, 100)):
    fx, fy = 1 - eta * 1, 1 - eta * 10
    x, y, steps = F(10), F(1), 0
    while (x * x + 10 * y * y) / 2 >= F(1, 10 ** 6) and steps < 5000:
        x, y, steps = fx * x, fy * y, steps + 1
        if abs(y) > 10 ** 6:
            break
    result = steps if (x * x + 10 * y * y) / 2 < F(1, 10 ** 6) else f"never (|y| = {float(abs(y)):.3g} after {steps} steps)"
    print(f"{str(eta):<8s} {str(fx):<22s} {str(fy):<23s} {result}")
```
<!-- out:NN09-12 -->
```text
curvature lam = 10, so the limit is eta < 2 / lam = 1/5
eta = 1/20    factor = 1/2     theta: 1, 1/2, 1/4, 1/8, 1/16   shrinks
eta = 1/10    factor = 0       theta: 1, 0, 0, 0, 0   shrinks
eta = 3/20    factor = -1/2    theta: 1, -1/2, 1/4, -1/8, 1/16   shrinks
eta = 19/100  factor = -9/10   theta: 1, -9/10, 81/100, -729/1000, 6561/10000   shrinks
eta = 1/5     factor = -1      theta: 1, -1, 1, -1, 1   stays the same size
eta = 21/100  factor = -11/10  theta: 1, -11/10, 121/100, -1331/1000, 14641/10000   grows
eta = 1/4     factor = -3/2    theta: 1, -3/2, 9/4, -27/8, 81/16   grows

eta      factor for x (lam=1)   factor for y (lam=10)   steps until loss < 1e-6 from (10, 1)
1/100    99/100                 9/10                    882
1/20     19/20                  1/2                     173
3/20     17/20                  -1/2                    55
19/100   81/100                 -9/10                   74
21/100   79/100                 -11/10                  never (|y| = 1e+06 after 145 steps)
```

- The first loop tries seven step sizes on the curvature `λ=10`. `factor = 1 - eta * lam` is the step factor; `trace` holds `θ` after 0 to 4 steps.
- Read the factors: `1/2` (steady shrink), `0` (done in one step), `−1/2` and `−9/10` (alternating sign, shrinking), `−1` (alternating for ever, never shrinking), `−11/10` and `−3/2` (alternating and growing). The change from "shrinks" to "grows" happens at `η=1/5=2/λ`.
- The second table uses both curvatures. For each `η` it counts the steps until the loss is below `10⁻⁶`. At `η=1/100` the count is 882; at `3/20` it is 55; at `19/100` it rises to 74 because the `y` factor `−9/10` is now the slow one; at `21/100` the loop stops when `|y|` passes a million.
- The best `η` here is neither the smallest nor the largest allowed: it balances the slow shrink of `x` against the overshoot of `y`.

The network's loss is not a quadratic. Its **Hessian** is the matrix of second derivatives (lessons 047 and 048); the largest eigenvalue is its largest local curvature. The fixed positive-definite quadratic rule guarantees convergence from every start when `0<η<2/λ_max`. A network's current Hessian gives only a local diagnostic. For example, `L(x)=x+x²/2+100x⁴` at zero has gradient 1 and curvature 1. The step `η=1<2` takes it to `−1`, raising the loss from 0 to `99.5`. A sufficient descent bound needs an upper Hessian bound `M` along the entire step, with `0<η<2/M`. Nor is the quadratic bound necessary for every particular start: on `(x²+100y²)/2`, `(1,0)` reaches zero in one step with `η=1`, because the sharp coordinate is already zero.

We estimate the largest eigenvalue without forming the full Hessian. A product `Hv≈(g(θ+εv)−g(θ−εv))/(2ε)` uses two gradient evaluations. Plain power iteration keeps one direction and can select a large negative eigenvalue. For example, the diagonal matrix with entries `−10,2,1` has largest eigenvalue 2; repeated multiplication instead amplifies its first coordinate most because `|−10|>2>1`. Here we keep a **Krylov subspace**: an orthonormal set of directions built from repeated Hessian products. Project the Hessian into those directions, solve that smaller symmetric eigenproblem with `np.linalg.eigh`, and choose its last (largest algebraic) eigenvalue. Finally check the **residual**, the length of `Hv−λv`; a small residual checks the eigenpair approximation. This is a numerical estimate, not a certified upper bound. Changing the number of directions and the difference step checks its numerical stability.

**By hand, every step.** A small projection makes those operations concrete. Here `H` names the Hessian, not a hidden activation array. Take `H=[[-10,0,0],[0,2,1],[0,1,2]]` and two orthonormal directions `q₁=(0,1,0)ᵀ`, `q₂=(0,0,1)ᵀ`.

1. Put the directions in columns: `Q=[[0,0],[1,0],[0,1]]`. Their dot products give `QᵀQ=I₂`. For coordinates `u=(u₁,u₂)ᵀ`, `Qu=(0,u₁,u₂)ᵀ` is the corresponding direction in the full space.
2. Multiply each column by `H`: `Hq₁=(0,2,1)ᵀ` and `Hq₂=(0,1,2)ᵀ`. Thus `HQ=[[0,0],[2,1],[1,2]]`.
3. Project back: `QᵀHQ=[[2,1],[1,2]]`, because entry `(i,j)` is `q_iᵀHq_j`. Say: "Q transpose H Q is the Hessian expressed along the saved directions."
4. Its eigenvalues solve `det(QᵀHQ−λI)=(2−λ)²−1=(1−λ)(3−λ)=0`. They are 1 and 3. For the larger, `[[−1,1],[1,−1]]u=0` requires `u₁=u₂`. Normalize to length one: `u=(1,1)ᵀ/√2`.
5. Map back: `v=Qu=(0,1,1)ᵀ/√2`. Check by a different route: `Hv=(0,3,3)ᵀ/√2=3v`, so the residual `‖Hv−3v‖` is zero in exact arithmetic.
6. This example kept a subspace that contains the largest eigenvector. If the omitted diagonal entry were 10 instead of −10, the same projection and zero residual would miss the true largest eigenvalue 10. A small residual checks an eigenpair; it does not prove that no larger eigenvalue lies outside the chosen directions.

**In Python, line by line.** Build the small matrix explicitly before using Hessian products on the network.

<!-- run:NN09-28 -->
```python
import numpy as np

H = np.array([[-10., 0., 0.], [0., 2., 1.], [0., 1., 2.]])
Q = np.array([[0., 0.], [1., 0.], [0., 1.]])
small = Q.T @ H @ Q
values, vectors = np.linalg.eigh(small)
v = Q @ vectors[:, -1]
if v[1] < 0:
    v = -v
print("Q.T @ Q:", (Q.T @ Q).tolist())
print("H @ Q:", (H @ Q).tolist())
print("Q.T @ H @ Q:", small.tolist())
print("projected eigenvalues:", values.tolist())
print("mapped vector:", np.round(v, 6).tolist())
print("residual below 1e-12:", np.linalg.norm(H @ v - values[-1] * v) < 1e-12)
H[0, 0] = 10.0
print("change omitted curvature to 10: projected largest", values[-1], "full largest", np.linalg.eigvalsh(H)[-1])
print("residual still below 1e-12:", np.linalg.norm(H @ v - values[-1] * v) < 1e-12)
```
<!-- out:NN09-28 -->
```text
Q.T @ Q: [[1.0, 0.0], [0.0, 1.0]]
H @ Q: [[0.0, 0.0], [2.0, 1.0], [1.0, 2.0]]
Q.T @ H @ Q: [[2.0, 1.0], [1.0, 2.0]]
projected eigenvalues: [1.0, 3.0]
mapped vector: [0.0, 0.707107, 0.707107]
residual below 1e-12: True
change omitted curvature to 10: projected largest 3.0 full largest 10.0
residual still below 1e-12: True
```

- `Q.T @ H @ Q` computes the two matrix products of the hand calculation. `eigh` returns ascending eigenvalues and corresponding eigenvectors as columns.
- `vectors[:, -1]` is the two-coordinate vector for the larger eigenvalue; `Q @ ...` maps it to three coordinates. Either eigenvector sign is valid; the `if` fixes the displayed sign.
- The residual uses the full `H`, so it checks the mapped vector in the original space. Changing the omitted entry leaves this eigenpair intact while making a larger eigenvalue invisible to the projection.

The network calculation below builds its directions from Hessian products rather than choosing coordinate directions by hand.

<!-- run:NN09-13 -->
```python
import numpy as np

WIDTHS = [2] + [16] * 10 + [3]                    # ten hidden banks of width 16, three classes


def grid_task():
    a = np.arange(-12, 13)
    A, Bb = np.meshgrid(a, a, indexing="ij")
    r2 = (A ** 2 + Bb ** 2).ravel()
    X = np.stack([A.ravel() / 12, Bb.ravel() / 12], axis=1)
    return X, np.where(r2 <= 16, 0, np.where(r2 <= 64, 1, 2))


def start_vector(std, seed):
    """Flat parameters in the layout W1, b1, W2, b2, ...: normal weights, zero biases."""
    rng = np.random.default_rng(seed)
    parts = []
    for n_in, n_out in zip(WIDTHS[:-1], WIDTHS[1:]):
        s = {"xavier": np.sqrt(2.0 / (n_in + n_out)), "he": np.sqrt(2.0 / n_in)}.get(std, std)
        parts += [(rng.standard_normal((n_in, n_out)) * s).ravel(), np.zeros(n_out)]
    return np.concatenate(parts)


def loss_and_gradient(theta, X, y, kind="tanh"):
    """Mean categorical loss, its flat gradient (same layout as theta) and the accuracy."""
    Ws, bs, offset = [], [], 0
    for n_in, n_out in zip(WIDTHS[:-1], WIDTHS[1:]):
        Ws.append(theta[offset:offset + n_in * n_out].reshape(n_in, n_out))
        offset += n_in * n_out
        bs.append(theta[offset:offset + n_out])
        offset += n_out
    H, Z, B = [X], [], len(y)
    for W, b in zip(Ws[:-1], bs[:-1]):
        Z.append(H[-1] @ W + b)
        H.append(np.tanh(Z[-1]) if kind == "tanh" else np.maximum(Z[-1], 0.0))
    O = H[-1] @ Ws[-1] + bs[-1]
    c = O - O.max(axis=1, keepdims=True)
    logP = c - np.log(np.exp(c).sum(axis=1, keepdims=True))
    L = -logP[np.arange(B), y].mean()
    dO = np.exp(logP)
    dO[np.arange(B), y] -= 1.0
    dO /= B
    parts = [(H[-1].T @ dO).ravel(), dO.sum(axis=0)]
    dH = dO @ Ws[-1].T
    for l in range(len(Ws) - 2, -1, -1):
        dZ = dH * ((1.0 - H[l + 1] ** 2) if kind == "tanh" else (Z[l] > 0))
        parts = [(H[l].T @ dZ).ravel(), dZ.sum(axis=0)] + parts
        dH = dZ @ Ws[l].T
    return L, np.concatenate(parts), float((O.argmax(axis=1) == y).mean())


def largest_curvature(theta, X, y, iterations=40, eps=1e-4):
    """Estimate the largest algebraic Hessian eigenvalue in a Krylov subspace.

    Keep orthogonal directions instead of just the last power-iteration vector.
    Check the residual of the largest projected eigenpair; raise if unresolved.
    This is a numerical estimate, not a certified upper bound on the Hessian.
    """
    def product(v):
        return (loss_and_gradient(theta + eps * v, X, y)[1]
                - loss_and_gradient(theta - eps * v, X, y)[1]) / (2 * eps)

    q = np.random.default_rng(0).standard_normal(theta.size)
    q /= np.linalg.norm(q)
    basis, products = [], []
    for k in range(min(iterations, theta.size)):
        basis.append(q)
        Hq = product(q)
        products.append(Hq)
        Q = np.column_stack(basis)
        r = Hq.copy()
        for _ in range(2):                         # reorthogonalize against every saved direction
            r -= Q @ (Q.T @ r)
        length = np.linalg.norm(r)
        if length < 1e-12 or k + 1 == min(iterations, theta.size):
            break
        q = r / length
    HQ = np.column_stack(products)
    small = Q.T @ HQ
    values, vectors = np.linalg.eigh((small + small.T) / 2)
    lam, v = float(values[-1]), Q @ vectors[:, -1]   # last means largest algebraically
    residual = np.linalg.norm(product(v) - lam * v)
    if residual > 1e-5 * max(1.0, abs(lam)):
        raise ValueError("curvature estimate unresolved; increase iterations or check eps")
    return lam


X, y = grid_task()
theta0 = start_vector("xavier", seed=0)
print("parameters:", theta0.size)
lam = largest_curvature(theta0, X, y)
limit = 2.0 / lam
print(f"largest curvature at the start: {lam:.3f}   2 / lam = {limit:.4f}")
print()
print("eta/limit   eta      loss after 300 steps   largest loss seen   steps where the loss rose")
for multiple in (0.03, 0.3, 3.0, 30.0):
    eta = multiple * limit
    theta = theta0.copy()
    losses = []
    for _ in range(301):
        L, g, _ = loss_and_gradient(theta, X, y)
        losses.append(float(L))
        if not np.isfinite(L) or L > 50:
            break
        theta -= eta * g
    rises = sum(b > a for a, b in zip(losses, losses[1:]))
    end = f"{losses[-1]:.4f}" if len(losses) == 301 else f"stopped at step {len(losses) - 1}"
    print(f"{multiple:<11g} {eta:<8.4f} {end:<22s} {max(losses):<19.3f} {rises}")

# Follow the curvature during the run at 0.3 of the starting limit.
eta = 0.3 * limit
theta = theta0.copy()
print()
print(f"eta = {eta:.4f}: local quadratic comparison line 2 / eta = {2 / eta:.2f}")
losses = []
for step in range(301):
    L, g, _ = loss_and_gradient(theta, X, y)
    losses.append(float(L))
    if step in (0, 25, 50, 75, 100, 150, 300):
        print(f"  step {step:<4d} loss {L:.4f}   largest curvature {largest_curvature(theta, X, y):.2f}")
    theta -= eta * g
print(f"  largest loss between steps 76 and 110: {max(losses[76:111]):.4f}")
```
<!-- out:NN09-13 -->
```text
parameters: 2547
largest curvature at the start: 8.101   2 / lam = 0.2469

eta/limit   eta      loss after 300 steps   largest loss seen   steps where the loss rose
0.03        0.0074   0.8000                 1.121               0
0.3         0.0741   0.2833                 1.292               65
3           0.7407   0.4201                 1.185               109
30          7.4069   stopped at step 10     55.996              7

eta = 0.0741: local quadratic comparison line 2 / eta = 27.00
  step 0    loss 1.1213   largest curvature 8.10
  step 25   loss 0.8042   largest curvature 5.73
  step 50   loss 0.7877   largest curvature 7.49
  step 75   loss 0.7061   largest curvature 34.26
  step 100  loss 1.1728   largest curvature 1.92
  step 150  loss 0.7520   largest curvature 8.51
  step 300  loss 0.2833   largest curvature 41.72
  largest loss between steps 76 and 110: 1.2917

```

- The first 50 lines are a helper that this chapter's later snippets reuse: `grid_task` (the data), `start_vector` (flat starting parameters in the layout `W₁, b₁, W₂, b₂, …` of section 5), and `loss_and_gradient` (unpack the flat vector, run the forward and reverse passes of section 3, return the loss, the flat gradient and the accuracy). `{"xavier": ..., "he": ...}.get(std, std)` looks up a named scale and falls back to the number itself.
- `largest_curvature` starts with a random unit vector. `basis` saves each orthogonal direction; `products` saves its Hessian product. The two projection passes remove components along all saved directions. `Q.T @ HQ` is the Hessian restricted to that subspace; averaging it with its transpose removes finite-difference asymmetry. `eigh` returns eigenvalues in ascending order, so `values[-1]` selects the largest algebraic one. `Q @ vectors[:, -1]` maps its eigenvector back to parameter space. The final residual check raises if that estimate is unresolved. Increasing `iterations` and halving `eps` are independent numerical checks.
- The network here is the one whose scale is already repaired: tanh, Xavier. (Tanh is smooth, so the difference of gradients is a valid estimate; with ReLU the kinks of section 4 would spoil it.) It has 2547 parameters.
- Result: the largest curvature at the start is 8.10, so the starting quadratic comparison value is `2/8.10≈0.247`.
- The table tests multiples of the starting quadratic comparison value. Small steps can be slow, and large ones can diverge. The middle rows rise and fall: one initial Hessian measurement does not predict their full trajectories.
- The last block follows the local curvature during the run. It rises above the comparison line near step 75, around a later loss jump. That is an observed association, not a necessary or sufficient rule for loss decrease. Step 100 is included because ordinary power iteration returned a negative value there on the earlier trajectory even though a positive-curvature direction existed.
- The later printed results differ between machines. The note below records the differences and explains how training can amplify rounding.

**On another machine.** The present program of NN09-13, with the largest-algebraic-eigenvalue repair, ran on aarch64 (the 64-bit ARM processor family) on 2026-12-08. The record is spark_head_prereq_23_snippets_after_a71ed439.txt (local/historical artifact omitted), made from commit `a71ed439`. Six lines differed from the x86_64 recording machine (the 64-bit Intel and AMD family). These are the exact aarch64 lines, in output order:

```text
0.3         0.0741   0.3040                 1.293               54
3           0.7407   0.6370                 1.724               109
  step 100  loss 1.1789   largest curvature 1.92
  step 150  loss 0.7450   largest curvature 8.98
  step 300  loss 0.3040   largest curvature 42.90
  largest loss between steps 76 and 110: 1.2931
```

Every unlisted line was identical. Both runs print 2547 parameters, starting curvature `8.101`, and comparison value `0.2469`. Both print final loss `0.8000` with no rises for multiplier `0.03`, and stop at step 10 with largest loss `55.996` for multiplier `30`. The sampled losses and curvatures through step 75 agree. The middle trajectories differ: for multiplier `0.3`, x86_64 prints final loss `0.2833`, largest loss `1.292` and 65 rises; aarch64 prints `0.3040`, `1.293` and 54. For multiplier `3` (`eta = 0.7407`), x86_64 prints final loss `0.4201` and largest loss `1.185`; aarch64 prints `0.6370` and `1.724`. Both count 109 rises in that row. The statement that the middle runs rise and fall holds on both machines; their final losses and largest losses do not carry over.

**Earlier program.** Before the largest-algebraic-eigenvalue repair, the two runs on 2026-12-08 differed in five lines:

| line | x86_64 (earlier program) | aarch64 (earlier program) |
|---|---|---|
| row `0.3`: loss after 300 steps, largest loss, steps where it rose | 0.3528, 1.508, 66 | 0.2764, 1.289, 73 |
| row `3`: the same three numbers | 0.5740, 1.388, 115 | 0.5009, 1.338, 113 |
| step 150: loss, largest curvature | 0.7453, 8.98 | 0.6806, 16.38 |
| step 300: loss, largest curvature | 0.3528, 13.12 | 0.2764, 40.63 |
| largest loss between steps 76 and 110 | 1.2908 | 1.2890 |

The earlier routine could select a negative eigenvalue of larger magnitude, so that record cannot validate all its "largest curvature" labels. Keep it separate from the present program's six differing lines. The mechanism below explains how training can amplify small differences and applies to the chapter's training snippets. The cause of the first difference between these two current runs was not investigated; the output record does not compare their starting arrays or individual operations.

1. Both comparisons use the same seed and generator setup. A seed reproduces draws within a fixed implementation, version, dtype and call sequence; it does not promise identical arrays everywhere. NumPy explicitly gives `Generator` no version compatibility guarantee. Compare starting arrays before claiming bitwise equality across environments.
2. Every step computes matrix products such as `H[-1] @ W`. NumPy hands these to a linear-algebra library that splits each product into blocks sized for the processor and may fuse a multiply and an add into one rounded operation. Every partial sum is rounded to the nearest float64. A different order of additions can change the result's last bit, and that difference can enter the updated weights. The record does not measure this first-step difference.
3. Training is a feedback loop. Step t + 1 starts from the weights that step t produced, so a last-bit difference made at step 1 is inside every later step's input.
4. For the fixed quadratic of NN09-12, a coordinate and the gap between two trajectories are multiplied by `1−ηλ` each step. For a smooth network, `I−ηH` approximates how small perturbations change locally; its Hessian can change along the path and can have negative eigenvalues. Agreement of printed values in the present runs through step 75 is an observation, not proof that every perturbation contracted.
5. When a positive eigenvalue passes `2/η`, the linearized update stretches a perturbation aligned with that eigenvector at that point. This does not mean every finite gap grows at every later step. At step 75 it is about `1 − 0.0741 · 34.26 ≈ −1.54`. If that factor held, a gap of `10⁻¹⁶` would grow to `10⁻²` in about 75 steps (`1.54⁷⁵ ≈ 10¹⁴`). The curvature does not hold still, so this is a size estimate, not a prediction; it shows how an unstable stretch can amplify a small difference. In the present runs, the largest losses between steps 76 and 110 are `1.2917` and `1.2931`. At step 150 the curvature estimates are `8.51` and `8.98`; at step 300 they are `41.72` and `42.90`, respectively.
6. The present runs show different later trajectories, with loss jumps followed by decreases. Local stretching explains a way that rounding differences can grow. It does not establish how soon a particular run will differ or how large that difference will become.

The plot below uses the corrected estimate on the x86_64 recording machine. The aarch64 rerun supplies the printed checkpoints quoted above, not a second measured curve for that figure. Neither the shared early measurements nor the differing later ones make the local curvature diagnostic a guarantee about the next loss.

**Picture.**

![Two panels. Left: theta against the step for a fixed quadratic, showing smooth decay, alternating decay and alternating growth at three learning rates. Right: estimated largest algebraic Hessian eigenvalue of the ten-bank tanh network sampled every five steps, with a dashed local quadratic comparison line at 2 / eta and the loss on a second axis.](../../figures/NN09_step_size_and_curvature.png)

Left panel: the horizontal axis counts updates and the vertical axis is `θ`. Blue circles decay smoothly, green squares alternate and shrink, and orange-red triangles alternate and grow. These follow the fixed quadratic factors exactly. Right panel: blue dots estimate the largest algebraic Hessian eigenvalue (left axis), the red dashed line is `2/η`, and the black dotted line is loss (right axis). Curvature and loss change during training; crossing the line is a local warning, not a theorem about the next loss. Negative estimates are not clipped to zero. The plot is one machine’s trajectory.

**In Python, line by line.** The learning-rate sweep: one network, one optimizer, nine step sizes, everything else fixed. The network is the repaired one of the ladder (ReLU banks, He scale, seed 0), trained by plain gradient descent for 300 full-batch steps.

**By hand, every step.** Why the best constant probabilities are the class frequencies.

1. A constant prediction assigns the same positive probabilities `q₀,q₁,q₂` to every row, with sum 1. Let `p_k` be the fraction of rows in class `k`.
2. Its mean loss is `L(q)=−Σ_k p_k log q_k`: group the row losses by class.
3. Compare it with `q=p`: `L(q)−L(p)=Σ_k p_k log(p_k/q_k)`.
4. The inequality `log u≤u−1` for `u>0` gives `−log(q_k/p_k)≥1−q_k/p_k`. Multiply by `p_k` and sum: the difference is at least `Σp_k−Σq_k=0`. Equality requires `q_k=p_k` for every class. To check the inequality, differentiate `u−1−log u`: its derivative `1−1/u` is negative below 1 and positive above 1, so its minimum is zero at 1.
5. Here `p=(49,148,428)/625=(0.0784,0.2368,0.6848)`. Substitution gives `−Σp_k log p_k≈0.8000055`, or `0.8000` to four decimal places. Section 9 counts the points. This probability vector predicts class 2 by argmax, but its probabilities are not a one-hot class-2 vector.

<!-- run:NN09-14 -->
```python
import numpy as np

WIDTHS = [2] + [16] * 10 + [3]                    # ten hidden banks of width 16, three classes


def grid_task():
    a = np.arange(-12, 13)
    A, Bb = np.meshgrid(a, a, indexing="ij")
    r2 = (A ** 2 + Bb ** 2).ravel()
    X = np.stack([A.ravel() / 12, Bb.ravel() / 12], axis=1)
    return X, np.where(r2 <= 16, 0, np.where(r2 <= 64, 1, 2))


def start_vector(std, seed):
    """Flat parameters in the layout W1, b1, W2, b2, ...: normal weights, zero biases."""
    rng = np.random.default_rng(seed)
    parts = []
    for n_in, n_out in zip(WIDTHS[:-1], WIDTHS[1:]):
        s = {"xavier": np.sqrt(2.0 / (n_in + n_out)), "he": np.sqrt(2.0 / n_in)}.get(std, std)
        parts += [(rng.standard_normal((n_in, n_out)) * s).ravel(), np.zeros(n_out)]
    return np.concatenate(parts)


def loss_and_gradient(theta, X, y, kind="tanh"):
    """Mean categorical loss, its flat gradient (same layout as theta) and the accuracy."""
    Ws, bs, offset = [], [], 0
    for n_in, n_out in zip(WIDTHS[:-1], WIDTHS[1:]):
        Ws.append(theta[offset:offset + n_in * n_out].reshape(n_in, n_out))
        offset += n_in * n_out
        bs.append(theta[offset:offset + n_out])
        offset += n_out
    H, Z, B = [X], [], len(y)
    for W, b in zip(Ws[:-1], bs[:-1]):
        Z.append(H[-1] @ W + b)
        H.append(np.tanh(Z[-1]) if kind == "tanh" else np.maximum(Z[-1], 0.0))
    O = H[-1] @ Ws[-1] + bs[-1]
    c = O - O.max(axis=1, keepdims=True)
    logP = c - np.log(np.exp(c).sum(axis=1, keepdims=True))
    L = -logP[np.arange(B), y].mean()
    dO = np.exp(logP)
    dO[np.arange(B), y] -= 1.0
    dO /= B
    parts = [(H[-1].T @ dO).ravel(), dO.sum(axis=0)]
    dH = dO @ Ws[-1].T
    for l in range(len(Ws) - 2, -1, -1):
        dZ = dH * ((1.0 - H[l + 1] ** 2) if kind == "tanh" else (Z[l] > 0))
        parts = [(H[l].T @ dZ).ravel(), dZ.sum(axis=0)] + parts
        dH = dZ @ Ws[l].T
    return L, np.concatenate(parts), float((O.argmax(axis=1) == y).mean())


def run(theta_start, eta):
    """300 steps of gradient descent; the loss before every step, and the final accuracy."""
    theta = theta_start.copy()
    losses = []
    for step in range(301):
        L, g, acc = loss_and_gradient(theta, X, y, "relu")
        losses.append(float(L))
        if not np.isfinite(L) or L > 50:
            break
        theta -= eta * g
    return losses, acc


def region_of(losses):
    if len(losses) < 301:
        return "diverges"
    if losses[300] < 0.4:
        return "good"
    if max(losses) <= losses[0]:
        return "too small"                          # never rose, but did not get far in 300 steps
    return "too large"                              # rose above its starting value on the way


X, y = grid_task()
theta0 = start_vector("he", seed=0)                # the repaired start: ReLU banks, He scale
nudges = [np.random.default_rng(100 + k).standard_normal(theta0.size) * 1e-12 for k in range(1, 5)]
print("loss at the start:", round(float(loss_and_gradient(theta0, X, y, "relu")[0]), 4))
print("loss of the best constant prediction: 0.8000; 'good' below means a final loss under half of that, 0.4")
print("every eta is run again from 4 starts moved by 1e-12; if the 5 regions differ, the verdict is 'borderline'")
print()
print("eta       step 10   step 50   step 300   accuracy   largest loss   region      verdict over 5 starts")
for eta in (0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0):
    losses, acc = run(theta0, eta)
    region = region_of(losses)
    regions = [region] + [region_of(run(theta0 + nudge, eta)[0]) for nudge in nudges]
    names = [r for r in ("good", "too small", "too large", "diverges") if r in regions]
    verdict = names[0] if len(names) == 1 else "borderline: " + ", ".join(f"{regions.count(r)} {r}" for r in names)
    if region == "diverges":
        print(f"{eta:<9g} the loss passed 50 at step {len(losses) - 1:<32d} {region:<11s} {verdict}")
    else:
        print(f"{eta:<9g} {losses[10]:<9.4f} {losses[50]:<9.4f} {losses[300]:<10.4f} {acc:<10.3f} {max(losses):<14.4f} "
              f"{region:<11s} {verdict}")
```
<!-- out:NN09-14 -->
```text
loss at the start: 1.238
loss of the best constant prediction: 0.8000; 'good' below means a final loss under half of that, 0.4
every eta is run again from 4 starts moved by 1e-12; if the 5 regions differ, the verdict is 'borderline'

eta       step 10   step 50   step 300   accuracy   largest loss   region      verdict over 5 starts
0.001     1.1714    1.0262    0.7837     0.685      1.2380         too small   too small
0.003     1.0842    0.8787    0.6017     0.685      1.2380         too small   too small
0.01      0.9343    0.7049    0.3812     0.829      1.2380         good        good
0.03      0.7857    0.5106    0.2053     0.914      1.2380         good        good
0.1       0.6073    0.3939    0.0856     0.973      1.2380         good        good
0.3       0.8119    0.4182    0.5662     0.765      1.2577         too large   borderline: 4 good, 1 too large
1         0.8001    0.7804    0.8000     0.685      3.2110         too large   too large
3         the loss passed 50 at step 3                                diverges    diverges
10        the loss passed 50 at step 1                                diverges    diverges
```

- The criterion is written before the loop: "good" means a loss under 0.4 after 300 steps, half of the 0.80 that a constant prediction reaches.
- `run(theta_start, eta)` copies the start, records the loss before every step, stops early if the loss passes 50, and returns the list of losses and the last accuracy.
- `region_of(losses)` is decided by four tests in order: diverges if the run stopped early; good if the final loss is under 0.4; otherwise too small if the loss never rose above its starting value; otherwise too large.
- `nudges` holds four vectors of 2547 tiny numbers: `standard_normal(...) * 1e-12` draws normal numbers and scales them to a typical size of `10⁻¹²`. `theta0 + nudge` is a start that differs from `theta0` by about `10⁻¹²` in every weight. The weights themselves are of size 0.1 to 1, so no meaningful property of the network changes; but the change is far larger than one rounding (about `10⁻¹⁶` of a weight). A nudge of this size stands in for what another machine's rounding does to a run after a few steps: it asks "would a different rounding give the same verdict?"
- For each `eta` the loop runs from `theta0` (the columns up to `region`) and from the four nudged starts, and collects the five regions. `names` lists the regions that occur, in a fixed order. If only one occurs, the verdict is that region; otherwise it is `borderline`, followed by how many runs fell in each region (`regions.count(r)` counts the occurrences of `r` in the list).
- Read the table from the top. `η=0.001` and `0.003`: the loss falls steadily and is still at 0.78 and 0.60. Too small: every step is safe and does little. `η=0.01` to `0.1`: good, and better as `η` grows, 0.38, 0.21, 0.086. `η=0.3`: the loss falls fast at first (0.42 at step 50); in this run from `theta0` it then rises again to 0.57, so this run alone says too large. But the four nudged runs all end good. The verdict column says what that means: at 0.3 the outcome depends on rounding-sized details of the run, and no single run can be trusted to classify it. `η=1`: it collapses to the constant prediction, 0.8000 with accuracy 0.685, in all five runs. Too large. `η=3` and `10`: the loss passes 50 within four steps. Diverges.
- The best tested step size, 0.1, sits one factor of three below 0.3, the first step size whose outcome is no longer reliable, and a factor of ten below 1, the first that fails in every run. That is typical: the best learning rate is usually close to the largest one that is still reliably stable.

**On another machine.** The table above, and especially the `0.3` row, belongs to the machine that recorded it: an x86_64 processor with torch 2.15.0 installed, 2026-12-08. The program as it stood before the "verdict over 5 starts" column was added (one run per step size, from `theta0` only) was also run that day on an aarch64 machine with the same NumPy version. Every row agreed except one:

```text
x86_64:  0.3       0.8119    0.4182    0.5662     0.765      1.2577         too large
aarch64: 0.3       0.8119    0.4182    0.0994     0.970      1.2380         good
```

Same code, same seed, same start, same step size; one machine called 0.3 too large and the other called it good, and on the other machine it was the second-best run of the table. The steps 10 and 50 agree to four decimals; the runs part somewhere after step 50. The reason is the one explained after NN09-13: the seed fixes the starting weights, not the rounding; training feeds each step's weights into the next; and at 0.3 the run is close to its curvature limit, where some local directions can amplify a small difference. The experiment did not measure every perturbation direction at every step. The nudged runs in the new column show the same thing on one machine: four starts moved by `10⁻¹²` end with losses that are all under 0.4, and the exact start ends at 0.57.

What is the same on both machines: rows 0.001 to 0.1 and 1 to 10, every digit, so the regions too small, good, too large and diverges, and the best step size 0.1 (0.0856 on both; the aarch64 run at 0.3 ended at 0.0994, not below it). What is not: the verdict for 0.3. That is why the snippet no longer reads a verdict off one run. A researcher never reads a verdict off one run near a threshold. They repeat the run, from several seeds or (as here) from slightly moved starts, and report the spread; a step size whose repeats disagree is reported as borderline, which is itself a finding: it marks the edge of the stable range. The repaired program was then run on the aarch64 machine too (2026-12-08). Every row agreed with the table above except, again, the `0.3` row:

```text
x86_64:  0.3       0.8119    0.4182    0.5662     0.765      1.2577         too large   borderline: 4 good, 1 too large
aarch64: 0.3       0.8119    0.4182    0.0994     0.970      1.2380         good        good
```

On that machine all five starts end below 0.4, so its row says good and the word borderline does not appear. Count the runs on both machines together: ten runs at 0.3, nine good, one too large. Five runs are a small sample, and one machine's five happened to contain the one that failed. So even a verdict over five starts can differ between machines. What holds on both is the weaker statement, and it is the one to report: 0.3 is the first step size at which a run can fail, and 0.1 is the largest at which none did.

**Picture.**

![Two panels for a learning-rate sweep. Left: loss histories, with eta 0.3 in purple and eta 1 in orange. Right: final loss of each original run and four nudged starts at eta 0.3, over five schematic bands labelled too small, good, borderline, too large and diverges. The purple borderline band contains 0.3; a dashed line marks the good-loss threshold 0.4.](../../figures/NN09_learning_rate_sweep.png)

Look at the right panel first. The horizontal axis is the learning rate on a logarithmic scale; the vertical axis is loss after 300 updates. Black circles show the original starts. Purple crosses at `η=0.3` show the four nudged starts on this machine: they end below 0.4 while the original start ends above it. The five shaded bands are schematic groups of tested rates, not measured boundaries. Purple cross-hatching marks 0.3 as borderline; orange stripes mark 1 as too large. The left panel shows each original loss history with matching colours. The table and its historical second-machine note explain the spread: all five starts at 0.3 were good on that machine. The tested rate 0.1 had no failed repeats; the best rate need not transfer to another task or budget.

**In Python, line by line.** The bias correction: first the arithmetic of Tasks F and G, then the network. NN09-15 deliberately sets epsilon to zero in its ratios and uses nonzero gradients. For positive epsilon use `α|g|/(|g|+ε)` for the corrected first-step magnitude and `α(1−β₁)|g|/(√(1−β₂)|g|+ε)` without correction; their ratio depends on `g`.

<!-- run:NN09-15 -->
```python
import math

# Part A: a constant gradient g = 1. The average m_t starts at 0, so it underestimates g.
b1, b2 = 0.9, 0.999
m = v = 0.0
print(" t    m_t        1 - b1^t   m_t / (1 - b1^t)    v_t         1 - b2^t    v_t / (1 - b2^t)")
for t in range(1, 6):
    m = b1 * m + (1 - b1) * 1.0
    v = b2 * v + (1 - b2) * 1.0
    print(f"{t:2d}    {m:.6f}   {1 - b1 ** t:.6f}   {m / (1 - b1 ** t):.6f}            {v:.6f}    {1 - b2 ** t:.6f}    {v / (1 - b2 ** t):.6f}")

# Part B: the size of the very first step, for a gradient g, with and without the correction.
print()
for b1, b2 in ((0.9, 0.999), (0.9, 0.98)):
    for g in (100.0, 1.0, 0.01):
        m1, v1 = (1 - b1) * g, (1 - b2) * g * g
        with_correction = (m1 / (1 - b1)) / math.sqrt(v1 / (1 - b2))
        without = m1 / math.sqrt(v1)
        print(f"b1 = {b1}, b2 = {b2}, g = {g:<6g}: step / alpha with correction = {with_correction:.4f}, without = {without:.4f}")
    print(f"   (1 - b1) / sqrt(1 - b2) = {(1 - b1) / math.sqrt(1 - b2):.4f}")

# Part C: how many steps until the uncorrected step is within 10 percent of the corrected one (constant gradient)?
b1, b2 = 0.9, 0.999
for t in (1, 2, 5, 10, 30, 100, 300, 1000, 3000):
    ratio = (1 - b1 ** t) / math.sqrt(1 - b2 ** t)
    print(f"t = {t:<5d} uncorrected step / corrected step = {ratio:.4f}")
```
<!-- out:NN09-15 -->
```text
 t    m_t        1 - b1^t   m_t / (1 - b1^t)    v_t         1 - b2^t    v_t / (1 - b2^t)
 1    0.100000   0.100000   1.000000            0.001000    0.001000    1.000000
 2    0.190000   0.190000   1.000000            0.001999    0.001999    1.000000
 3    0.271000   0.271000   1.000000            0.002997    0.002997    1.000000
 4    0.343900   0.343900   1.000000            0.003994    0.003994    1.000000
 5    0.409510   0.409510   1.000000            0.004990    0.004990    1.000000

b1 = 0.9, b2 = 0.999, g = 100   : step / alpha with correction = 1.0000, without = 3.1623
b1 = 0.9, b2 = 0.999, g = 1     : step / alpha with correction = 1.0000, without = 3.1623
b1 = 0.9, b2 = 0.999, g = 0.01  : step / alpha with correction = 1.0000, without = 3.1623
   (1 - b1) / sqrt(1 - b2) = 3.1623
b1 = 0.9, b2 = 0.98, g = 100   : step / alpha with correction = 1.0000, without = 0.7071
b1 = 0.9, b2 = 0.98, g = 1     : step / alpha with correction = 1.0000, without = 0.7071
b1 = 0.9, b2 = 0.98, g = 0.01  : step / alpha with correction = 1.0000, without = 0.7071
   (1 - b1) / sqrt(1 - b2) = 0.7071
t = 1     uncorrected step / corrected step = 3.1623
t = 2     uncorrected step / corrected step = 4.2496
t = 5     uncorrected step / corrected step = 5.7971
t = 10    uncorrected step / corrected step = 6.5279
t = 30    uncorrected step / corrected step = 5.5689
t = 100   uncorrected step / corrected step = 3.2408
t = 300   uncorrected step / corrected step = 1.9638
t = 1000  uncorrected step / corrected step = 1.2576
t = 3000  uncorrected step / corrected step = 1.0258
```

- Part A feeds a constant gradient 1 into both averages. The column `m_t` reads 0.1, 0.19, 0.271: far below 1. The column `1 - b1^t` holds the same numbers, and the quotient is 1.000000 at every step. The same holds for `v_t`.
- Part B computes the first step in units of `α` for three gradient sizes. In this zero-epsilon calculation it is 1.0000 for each positive gradient tested. Without it, 3.1623 for `β₂=0.999` and 0.7071 for `β₂=0.98`, in the same zero-epsilon calculation: the formula `(1−β₁)/√(1−β₂)` of Task G.
- Part C asks how long the error lasts for a constant gradient. For nonzero constant gradients and zero epsilon, the ratio of uncorrected to corrected step is `(1−β₁ᵗ)/√(1−β₂ᵗ)`. It is 3.16 at step 1, rises to 6.5 at step 10 (the first average has warmed up, the second has not), and is still 1.26 at step 1000. The second average, with `β₂=0.999`, needs a few thousand steps to forget its zero start.

<!-- run:NN09-16 -->
```python
import numpy as np

WIDTHS = [2] + [16] * 10 + [3]                    # ten hidden banks of width 16, three classes


def grid_task():
    a = np.arange(-12, 13)
    A, Bb = np.meshgrid(a, a, indexing="ij")
    r2 = (A ** 2 + Bb ** 2).ravel()
    X = np.stack([A.ravel() / 12, Bb.ravel() / 12], axis=1)
    return X, np.where(r2 <= 16, 0, np.where(r2 <= 64, 1, 2))


def start_vector(std, seed):
    """Flat parameters in the layout W1, b1, W2, b2, ...: normal weights, zero biases."""
    rng = np.random.default_rng(seed)
    parts = []
    for n_in, n_out in zip(WIDTHS[:-1], WIDTHS[1:]):
        s = {"xavier": np.sqrt(2.0 / (n_in + n_out)), "he": np.sqrt(2.0 / n_in)}.get(std, std)
        parts += [(rng.standard_normal((n_in, n_out)) * s).ravel(), np.zeros(n_out)]
    return np.concatenate(parts)


def loss_and_gradient(theta, X, y, kind="tanh"):
    """Mean categorical loss, its flat gradient (same layout as theta) and the accuracy."""
    Ws, bs, offset = [], [], 0
    for n_in, n_out in zip(WIDTHS[:-1], WIDTHS[1:]):
        Ws.append(theta[offset:offset + n_in * n_out].reshape(n_in, n_out))
        offset += n_in * n_out
        bs.append(theta[offset:offset + n_out])
        offset += n_out
    H, Z, B = [X], [], len(y)
    for W, b in zip(Ws[:-1], bs[:-1]):
        Z.append(H[-1] @ W + b)
        H.append(np.tanh(Z[-1]) if kind == "tanh" else np.maximum(Z[-1], 0.0))
    O = H[-1] @ Ws[-1] + bs[-1]
    c = O - O.max(axis=1, keepdims=True)
    logP = c - np.log(np.exp(c).sum(axis=1, keepdims=True))
    L = -logP[np.arange(B), y].mean()
    dO = np.exp(logP)
    dO[np.arange(B), y] -= 1.0
    dO /= B
    parts = [(H[-1].T @ dO).ravel(), dO.sum(axis=0)]
    dH = dO @ Ws[-1].T
    for l in range(len(Ws) - 2, -1, -1):
        dZ = dH * ((1.0 - H[l + 1] ** 2) if kind == "tanh" else (Z[l] > 0))
        parts = [(H[l].T @ dZ).ravel(), dZ.sum(axis=0)] + parts
        dH = dZ @ Ws[l].T
    return L, np.concatenate(parts), float((O.argmax(axis=1) == y).mean())


def adam_losses(theta0, X, y, alpha, steps, correct, b1=0.9, b2=0.999, eps=1e-8, report=True):
    theta, m, v, losses = theta0.copy(), np.zeros_like(theta0), np.zeros_like(theta0), []
    for t in range(1, steps + 1):
        L, g, _ = loss_and_gradient(theta, X, y)
        losses.append(float(L))
        m = b1 * m + (1 - b1) * g
        v = b2 * v + (1 - b2) * g * g
        m_hat = m / (1 - b1 ** t) if correct else m
        v_hat = v / (1 - b2 ** t) if correct else v
        step = alpha * m_hat / (np.sqrt(v_hat) + eps)
        if t == 1 and report:
            print(f"  correction {correct}: largest |first step| = {np.abs(step).max():.5f}, "
                  f"norm of the first step = {np.linalg.norm(step):.4f}")
        theta -= step
    losses.append(float(loss_and_gradient(theta, X, y)[0]))
    return losses


X, y = grid_task()
theta0 = start_vector("xavier", seed=0)
for alpha in (0.003, 0.01):
    print(f"alpha = {alpha}")
    with_c = adam_losses(theta0, X, y, alpha, 300, correct=True)
    without = adam_losses(theta0, X, y, alpha, 300, correct=False)
    print("  step:              ", "  ".join(f"{t:6d}" for t in range(7)))
    print("  loss, corrected:   ", "  ".join(f"{v:6.4f}" for v in with_c[:7]))
    print("  loss, uncorrected: ", "  ".join(f"{v:6.4f}" for v in without[:7]))
    print(f"  largest loss in the first 30 steps: corrected {max(with_c[:31]):.4f}, uncorrected {max(without[:31]):.4f}")
    print(f"  loss after 300 steps: corrected {with_c[300]:.4f}, uncorrected {without[300]:.4f}")
    finals = [(adam_losses(start_vector("xavier", seed), X, y, alpha, 300, True, report=False)[300],
               adam_losses(start_vector("xavier", seed), X, y, alpha, 300, False, report=False)[300])
              for seed in range(6)]
    lower = sum(u < c for c, u in finals)
    print(f"  seeds 0 to 5, loss after 300 steps: corrected median {np.median([c for c, _ in finals]):.4f}, "
          f"uncorrected median {np.median([u for _, u in finals]):.4f}; uncorrected lower for {lower} of 6 seeds")
```
<!-- out:NN09-16 -->
```text
alpha = 0.003
  correction True: largest |first step| = 0.00300, norm of the first step = 0.1514
  correction False: largest |first step| = 0.00949, norm of the first step = 0.4783
  step:                    0       1       2       3       4       5       6
  loss, corrected:    1.1213  1.0581  1.0082  0.9587  0.9074  0.8640  0.8406
  loss, uncorrected:  1.1213  0.9995  0.8576  0.8290  0.8142  0.8516  0.8087
  largest loss in the first 30 steps: corrected 1.1213, uncorrected 1.1213
  loss after 300 steps: corrected 0.0422, uncorrected 0.0208
  seeds 0 to 5, loss after 300 steps: corrected median 0.0329, uncorrected median 0.0190; uncorrected lower for 6 of 6 seeds
alpha = 0.01
  correction True: largest |first step| = 0.01000, norm of the first step = 0.5047
  correction False: largest |first step| = 0.03162, norm of the first step = 1.5942
  step:                    0       1       2       3       4       5       6
  loss, corrected:    1.1213  0.9975  0.8812  0.8175  0.8176  0.8111  0.8223
  loss, uncorrected:  1.1213  0.9305  0.8463  0.8934  1.5538  0.8305  0.8850
  largest loss in the first 30 steps: corrected 1.1213, uncorrected 1.5538
  loss after 300 steps: corrected 0.0415, uncorrected 0.0571
  seeds 0 to 5, loss after 300 steps: corrected median 0.0263, uncorrected median 0.0315; uncorrected lower for 3 of 6 seeds
```

- `adam_losses` is Adam on the flat parameter vector, with a switch `correct` that turns the two divisions on or off.
- The network is tanh with the Xavier scale; `alpha` is 0.003 and then 0.01.
- First step: with the correction the largest coordinate step is approximately `alpha` (0.00300 and 0.01000 at the printed precision). Without it the largest step is 0.00949 and 0.03162: `3.162·alpha`, as derived.
- At `alpha=0.01` the uncorrected run's loss jumps to 1.55 at step 4, above its starting value 1.12, while the corrected run never rises above its start in the first 30 steps. This is the correction mattering: the first steps are over three times longer than the setting says.
- The last line for each `alpha` repeats both runs from six different starting draws, `start_vector("xavier", seed)` for seeds 0 to 5, with `report=False` so that the first-step lines are not printed again. `finals` is a list of six pairs (corrected, uncorrected) of losses after 300 steps; `np.median` is the middle value of a list (for six values, the mean of the third and fourth smallest); `lower` counts the seeds for which the uncorrected run ended lower.
- The honest part, in two layers. Seed 0 alone: after 300 steps the uncorrected run is better at `alpha=0.003` (0.021 against 0.042) and, in this run, worse at `alpha=0.01` (0.057 against 0.042). Six seeds: at `alpha=0.003` the uncorrected run ends lower for all six (medians 0.019 against 0.033). Longer early steps act like a larger learning rate, and that helps when the rate was low. At `alpha=0.01` it ends lower for three of the six (medians 0.032 against 0.026): no consistent difference. The seed-0 gap at `alpha=0.01` was one draw from a spread of final losses that is wider than the gap. So these runs support "longer early steps help when the rate is low" and do not support "they hurt when the rate is already high"; at the higher rate the advantage disappears. The correction does not promise a better final loss. It removes the zero-start bias from both averages. At step 1 the update magnitude is near `alpha` only for gradients large relative to epsilon.

**On another machine.** The program as it stood before the six-seed lines were added was run on 2026-12-08 on the recording machine (an x86_64 processor with torch 2.15.0 installed) and on an aarch64 machine with the same NumPy version. Every line agreed except the last one for `alpha = 0.01`:

```text
x86_64:    loss after 300 steps: corrected 0.0415, uncorrected 0.0571
aarch64:   loss after 300 steps: corrected 0.0415, uncorrected 0.0419
```

On the second machine the gap that seed 0 shows here (0.057 against 0.042) nearly vanishes. The mechanism is the one explained after NN09-13: the same start, rounding that differs in the last bit, and 300 steps of a feedback loop. The uncorrected run at `alpha = 0.01` is the most unstable of the four (its loss jumps to 1.55 at step 4), and it is the one whose final digits differed. What is the same on both machines: the first-step lengths, the early losses including the jump to 1.5538 at step 4, and every number at `alpha = 0.003`. So the conclusions "the first steps are over three times longer than the setting says" and "at a low rate the uncorrected run ended lower" hold on both machines. The conclusion "at `alpha = 0.01` the uncorrected run ends worse" does not: it was a property of one run on one machine. That is why the snippet now also compares six seeds and reports how many favour each side. Reporting a comparison over several seeds, with the spread or the count, is what a researcher does whenever the difference between two methods is not much larger than the run-to-run variation. The six-seed lines were then run on the aarch64 machine too (2026-12-08):

```text
alpha = 0.003
x86_64:   seeds 0 to 5, loss after 300 steps: corrected median 0.0329, uncorrected median 0.0190; uncorrected lower for 6 of 6 seeds
aarch64:  seeds 0 to 5, loss after 300 steps: corrected median 0.0329, uncorrected median 0.0160; uncorrected lower for 6 of 6 seeds
alpha = 0.01
x86_64:   seeds 0 to 5, loss after 300 steps: corrected median 0.0263, uncorrected median 0.0315; uncorrected lower for 3 of 6 seeds
aarch64:  seeds 0 to 5, loss after 300 steps: corrected median 0.0301, uncorrected median 0.0426; uncorrected lower for 1 of 6 seeds
```

At the low rate the two machines agree on the conclusion: the uncorrected run ends lower for 6 of 6 seeds on each. At the higher rate they give 3 of 6 and 1 of 6. Together that is 4 of 12 comparisons in which the uncorrected run ended lower. This is a descriptive count. For an illustrative model of twelve independent comparisons, each with uncorrected-win probability exactly `1/2`, four or fewer wins has probability `(1+12+66+220+495)/4096=794/4096≈0.19385` (five decimal places). Equal expected losses alone do not justify that fair-coin model. These comparisons also reuse six seeds across the two machines, so the count does not establish twelve independent trials. The report is: all observed low-rate comparisons favour the uncorrected run; the higher-rate evidence does not settle a general ranking.

**By hand, every step.** Equal means need not imply equal win probabilities. Let corrected loss always be 10, and uncorrected loss be 9 with probability `9/10` or 19 with probability `1/10`. Its mean is `(9/10)·9+(1/10)·19=81/10+19/10=10`, equal to the corrected mean. Yet uncorrected wins whenever it takes value 9, with probability `9/10`. For fair independent coins instead, exactly `k` wins can occur in `comb(12,k)` sequences out of `2¹²`; adding counts for `k=0,…,4` gives the illustrative probability above.

**In Python, line by line.** Check the counterexample and the separate fair-coin calculation.

<!-- run:NN09-29 -->
```python
from fractions import Fraction as F
from math import comb

mean_uncorrected = F(9, 10) * 9 + F(1, 10) * 19
print("expected losses: corrected", 10, "uncorrected", mean_uncorrected)
print("uncorrected win probability:", F(9, 10))
counts = [comb(12, k) for k in range(5)]
probability = F(sum(counts), 2 ** 12)
print("fair-coin counts for 0 to 4 wins:", counts)
print("probability of at most 4 wins:", probability, "=", float(probability))
```
<!-- out:NN09-29 -->
```text
expected losses: corrected 10 uncorrected 10
uncorrected win probability: 9/10
fair-coin counts for 0 to 4 wins: [1, 12, 66, 220, 495]
probability of at most 4 wins: 397/2048 = 0.19384765625
```

`mean_uncorrected` weights the two losses by their probabilities. `counts` enumerates how many fair-coin sequences have each permitted win count; `Fraction` divides their sum by all sequences exactly. This calculation checks the stated model, not independence of the training comparisons.

**Picture.**

![Two panels. Left: the ratio of the uncorrected Adam step to the corrected step against the step number on a logarithmic axis, for a nonzero constant gradient with epsilon set to zero; with beta2 = 0.999 the curve starts at 3.162, peaks near 6.5 around step 12 and returns to 1 after a few thousand steps; with beta2 = 0.98 it starts at 0.707, peaks near 1.5 and returns to 1 after about 200 steps. Right: the training loss of the ten-bank tanh network over its first 30 Adam steps at alpha 0.01; the curve with bias correction falls smoothly; the curve without it spikes to 1.55 at step 4 and is jagged afterwards.](../../figures/NN09_bias_correction.png)

Left panel uses the zero-epsilon approximation for a nonzero constant gradient. The horizontal axis is the step number on a logarithmic scale; the vertical axis is how many times too long the uncorrected step is; the dotted line at 1 is "no error". The solid blue curve is the default `β₂=0.999`, the dashed orange curve is `β₂=0.98`; the two marked points are the step-1 values 3.162 and 0.707 of Task G. Right panel: the loss of the network over its first 30 steps, solid blue with the correction and dashed red without. Conclude: without the correction the early steps have the wrong length for hundreds of steps, and on the network that shows as a spike at step 4.

**In Python, line by line.** Task H: continue against restart, with exact fractions.

<!-- run:NN09-17 -->
```python
from fractions import Fraction as F

# One parameter. Gradients +1 then -1. alpha = 1/10, beta1 = 9/10, beta2 = 999/1000, epsilon = 1e-8.
alpha, b1, b2, eps = F(1, 10), F(9, 10), F(999, 1000), F(1, 10 ** 8)
eta = alpha / (1 + eps)


def adam_step(theta, m, v, t, g):
    """One Adam step. v_hat is 1 in every call below (g = +1 or -1), so its square root is exactly 1."""
    t = t + 1
    m = b1 * m + (1 - b1) * g
    v = b2 * v + (1 - b2) * g * g
    m_hat = m / (1 - b1 ** t)
    v_hat = v / (1 - b2 ** t)
    assert v_hat == 1
    theta = theta - alpha * m_hat / (1 + eps)
    return theta, m, v, t, m_hat


theta, m, v, t, m_hat = adam_step(F(0), F(0), F(0), 0, F(1))
print("after step 1: theta =", theta, " equals -eta:", theta == -eta, "  m =", m, " v =", v, " t =", t)

# Route A: continue with the full state (theta, m, v, t).
theta_a, m_a, v_a, t_a, m_hat_a = adam_step(theta, m, v, t, F(-1))
print("continued:  m_hat =", m_hat_a, " theta =", theta_a, " equals -18 eta / 19:", theta_a == -18 * eta / 19)

# Route B: 'resume' from theta alone, so the moments and the step count restart at zero.
theta_b, m_b, v_b, t_b, m_hat_b = adam_step(theta, F(0), F(0), 0, F(-1))
print("restarted:  m_hat =", m_hat_b, " theta =", theta_b)
print("same theta before the step:", True, "  same gradient:", True, "  same result:", theta_a == theta_b)
print("as decimals: continued", float(theta_a), "  restarted", float(theta_b))
```
<!-- out:NN09-17 -->
```text
after step 1: theta = -10000000/100000001  equals -eta: True   m = 1/10  v = 1/1000  t = 1
continued:  m_hat = -1/19  theta = -180000000/1900000019  equals -18 eta / 19: True
restarted:  m_hat = -1  theta = 0
same theta before the step: True   same gradient: True   same result: False
as decimals: continued -0.09473684115789474   restarted 0.0
```

- `adam_step` takes the whole state `(theta, m, v, t)` and one gradient and returns the whole next state. `assert v_hat == 1` checks the claim that lets us avoid a square root: with gradients `+1` and `−1`, `v̂` is exactly 1.
- After step 1 the state is `theta = −10000000/100000001` (which is `−η`), `m = 1/10`, `v = 1/1000`, `t = 1`.
- Route A passes all four values on. `m_hat = −1/19` and `theta = −18η/19`.
- Route B passes `theta` and zeros. `m_hat = −1` and `theta = 0`.
- The last lines print the two results as decimals: `−0.0947…` and `0.0`.

**Common mistake.** Saving only the parameters and calling the reload "resuming". The output above is the real effect: the continued run and the restarted run receive the same parameter and the same gradient and produce different next parameters. In a long run the restart also resets the bias correction to `t=1`, so the first step after the reload has magnitude `α|g|/(|g|+ε)` per coordinate, rather than the update implied by the saved history. This can produce a loss jump. How to notice it: the loss curve has a spike at each checkpoint boundary, or the first step after a reload differs from the step the uninterrupted run took. The repair: save `θ`, `m`, `v`, `t`, the settings, and the sampler's state (section 7 and section 8), and verify a resume by comparing against an uninterrupted run.

**Common mistake.** Judging an update by the gradient norm. Task E has the numbers: gradients `−2` and `1/2` give Adam updates `0.0099995` and `0.0099980`. A reader who sees "the gradient of this layer is four times larger" and concludes "this layer moves four times as far" is right for gradient descent and wrong for Adam. The repair: log the update norm `‖θ_t−θ_(t−1)‖` beside the gradient norm.

**Why a researcher cares.** Every training run of a Transformer is these equations. `make_optimizer_and_scheduler` in [`code/transformer.py`](../../../code/transformer.py) (lines 324 to 330) creates `torch.optim.Adam(..., betas=(0.9, 0.98), eps=1e-9)` and a schedule that scales the step size; [The Transformer, line by line, part 6, sections 6.9 and 6.10](../../../tutorial/00_transformer_line_by_line_6_loss_schedule_training_step.md) derive Adam slowly and read those lines. [Chapter 10, sections 10.4 and 10.5](../../../tutorial/10_training_and_inference.md) explain the paper's `β₂=0.98` and its warmup, and [Chapter 18, sections 18.2 to 18.4](../../../tutorial/18_optimization_deep_dive.md) run the three optimizers on a toy surface and show a run that collapses without warmup. Warmup is a practical precaution, not a guarantee from the local curvature measurement: start with small steps while the curvature and Adam's averages are unsettled. The course's [Adam tutorial](../../documents/02_adam/TUTORIAL.md) derives the moving average and its correction in full, and [`adam.py`](../../documents/02_adam/adam.py) is the implementation whose `step` method computes exactly the five lines above. In research, a claim such as "method A trains faster than method B" is only as good as the learning-rate sweep behind each: a comparison at one shared step size mostly measures which method that step size happens to suit.

## 7. Commit a complete state and retain its first observations

The trainer previews a batch on owned cloned sampler state and runs Adam on an owned clone. It computes a proposed complete next state while the live state remains committed at the old step. Retain its immutable payload, append the commit event, update the derived manifest and then replace the live state. In this proposed contract an accepted transition is one whose commit event is retained.

Failure before that event leaves the previous accepted state intact; computed values are retained as uncommitted observations. Failure after the event but before replacing the manifest still has an accepted transition in the event history. An error envelope must report its count truthfully. Exception fixtures demonstrate those specified code paths, not power-loss or general filesystem durability. Recording logic follows the model derivation because its purpose is preserving which calculation actually happened.

An uninterrupted trajectory must be retained before starting its resume verifier. A later verification failure cannot erase already observed updates or make an aggregation envelope claim zero completed runs. Reading a checkpoint, recreating state and comparing the whole suffix is stronger evidence than successful deserialization alone.

<div data-nn09-panel="continuation"></div>

### Step by step: propose on copies, record, then commit

This part slows down the order of operations inside one training step so that a failure can never leave a half-updated state.

**Say it aloud.**

- "Live state": the one complete state that the trainer currently holds as true: parameters, moments, counters, sampler position.
- "Proposed state": a complete next state computed on copies, not yet accepted.
- An **immutable payload** is the saved content of one proposed state: the parameters, moments, step count and other continuation fields listed in section 6, together with its observations. "Immutable" means that later updates do not overwrite that saved content. The commit event identifies which saved payload was accepted.
- A **derived manifest** is a compact index or summary reconstructed from the retained records: for example, the last accepted step and the identifier of its payload. It helps locate the state; it does not decide acceptance. In the small hand example below, a saved payload would hold `θ=(0.98,−1.96)`, `m=(0.2,−0.4)`, `t=1`. A commit event would point to that payload, and the manifest would then point to accepted step 1. If the manifest update failed after the event was retained, the event would still establish that step 1 was accepted. These example fields illustrate the order; they are not a claim about the frozen writer’s file format.
- "Commit event": the single record that turns a proposed state into an accepted one.
- "Accepted transition": "the step from state t minus one to state t whose commit event has been retained".
- Say "the step was computed and not accepted" for a failure before the commit. Do not say "the step did not happen": the computation happened and its values are kept as uncommitted observations.

**How to think about it.**

1. What kind of object is a training step here? A transaction: either the whole state moves from one complete version to the next, or nothing moves.
2. What is the state made of? Several arrays and counters (section 6): `θ`, `m`, `v`, `t`, the sampler's permutation and cursor, the random generator's state, the online-loss accumulators.
3. What can go wrong in the middle? A nonfinite value, a full disk, an interrupt. If the code updates the pieces one after another in place, a failure between two pieces leaves a state that matches no step.
4. What is the smallest example? Two pieces: `θ` and the count `t`. Update `θ`, fail, and `t` still shows the old count.
5. What order makes this impossible? Copy, compute everything on the copies, write the record, then swap the live reference in one assignment.
6. What does the record prove? That this calculation was done from this state. It lets a later reader replay the run and compare.
7. What is it not saying? The section is explicit: these fixtures show the code paths under exceptions. They do not prove survival of a power cut or of a failing disk.

**By hand, every step.** One parameter pair `θ=(1,−2)`, gradient `2θ`, a running average `m` with `m←0.9m+0.1g` starting at `(0,0)`, update `θ←θ−0.1m`, counter `t=0`. Trace a careless step that fails after the parameter update.

1. `g=2θ=(2,−4)`.
2. `m←0.9·(0,0)+0.1·(2,−4)=(0.2,−0.4)`. The live `m` has changed.
3. `θ←(1,−2)−0.1·(0.2,−0.4)=(1−0.02, −2+0.04)=(0.98,−1.96)`. The live `θ` has changed.
4. Failure here, before `t←t+1`.
5. The live state is now `θ=(0.98,−1.96)`, `m=(0.2,−0.4)`, `t=0`. The parameters are those of step 1 and the counter says step 0. If Adam's bias correction read this `t`, the next step would divide by `1−β¹` a second time.

The transactional version of the same step.

1. Copy the live state: `θ′=(1,−2)`, `m′=(0,0)`, `t′=0`.
2. Compute on the copies: `m′=(0.2,−0.4)`, `θ′=(0.98,−1.96)`, `t′=1`.
3. Failure here: the copies are discarded (or kept as uncommitted observations). The live state is still `θ=(1,−2)`, `m=(0,0)`, `t=0`: a complete, true state.
4. No failure: append the commit event `("commit", 1)` to the log, then replace the live state by the proposed one.
5. Check by a different route: in both versions a successful step ends at `θ=(0.98,−1.96)`, `m=(0.2,−0.4)`, `t=1`. The transaction changes what a failure leaves behind, not what a success computes.

**In Python, line by line.**

<!-- run:NN09-18 -->
```python
import copy

import numpy as np


def gradient(theta):
    return 2.0 * theta                             # gradient of the sum of squares


def careless_step(state, fail):
    """Updates the live state in place, one piece at a time."""
    g = gradient(state["theta"])
    state["m"] = 0.9 * state["m"] + 0.1 * g
    state["theta"] -= 0.1 * state["m"]             # in place: the live array changes here
    if fail:
        raise RuntimeError("disk full while writing the record")
    state["t"] += 1


def transactional_step(state, log, fail):
    """Computes a complete proposed state on copies, records it, and only then replaces the live state."""
    proposed = copy.deepcopy(state)                # owned copies of every array
    g = gradient(proposed["theta"])
    proposed["m"] = 0.9 * proposed["m"] + 0.1 * g
    proposed["theta"] = proposed["theta"] - 0.1 * proposed["m"]
    proposed["t"] += 1
    if fail:
        raise RuntimeError("disk full while writing the record")
    log.append(("commit", proposed["t"]))          # the commit event: from here the step is accepted
    return proposed


def show(label, state):
    print(f"{label}: theta = {state['theta'].tolist()}  m = {state['m'].tolist()}  t = {state['t']}")


start = {"theta": np.array([1.0, -2.0]), "m": np.zeros(2), "t": 0}

live = copy.deepcopy(start)
try:
    careless_step(live, fail=True)
except RuntimeError as e:
    print("careless step failed:", e)
show("careless, after the failure", live)
print("  theta moved but t did not: the state belongs to no step")

live, log = copy.deepcopy(start), []
try:
    live = transactional_step(live, log, fail=True)
except RuntimeError as e:
    print("transactional step failed:", e)
show("transactional, after the failure", live)
print("  log:", log)
live = transactional_step(live, log, fail=False)
show("transactional, after a good step", live)
print("  log:", log)
```
<!-- out:NN09-18 -->
```text
careless step failed: disk full while writing the record
careless, after the failure: theta = [0.98, -1.96]  m = [0.2, -0.4]  t = 0
  theta moved but t did not: the state belongs to no step
transactional step failed: disk full while writing the record
transactional, after the failure: theta = [1.0, -2.0]  m = [0.0, 0.0]  t = 0
  log: []
transactional, after a good step: theta = [0.98, -1.96]  m = [0.2, -0.4]  t = 1
  log: [('commit', 1)]
```

- `careless_step` changes `state["m"]`, then `state["theta"]` in place (`-=`), then raises if `fail` is true, and only then increments `state["t"]`.
- `transactional_step` starts with `copy.deepcopy(state)`: a new dictionary with new arrays. Every later line touches `proposed` only. The `raise` comes before the log entry, so a failure returns nothing and leaves `state` as it was.
- `log.append(("commit", proposed["t"]))` is the commit event. The caller then rebinds `live` to the returned state: one assignment.
- Output, careless: after the failure `theta = [0.98, -1.96]`, `m = [0.2, -0.4]`, `t = 0`. Three pieces from two different steps.
- Output, transactional: after the failure the state is the starting state and the log is empty. After a good step the state is complete and the log holds `('commit', 1)`.

**Common mistake.** Updating in place inside a `try` block and "handling" the exception by continuing. The careless output above is what the next iteration then starts from: parameters one step ahead of their counter. Nothing crashes later; the run is no longer the algorithm you think it is, and it cannot be reproduced. How to notice it: after any caught exception, compare the counter with the number of commit events, and compare a hash of the state with the last recorded one. The repair: compute on copies and commit once.

**Why a researcher cares.** Long training runs are interrupted: a job is preempted, a node fails, a time limit ends. Whether an interrupted and resumed run can be trusted depends on this discipline. [Chapter 44](../../../tutorial/44_debugging_training_runs.md) resumes one training run three ways (an optimizer still attached to the old model object, the right model with fresh Adam moments, the right model with restored moments) and compares each next step with uninterrupted training; its checklist says to "save a checkpoint and compare its next update with an uninterrupted continuation". [Chapter 37](../../../tutorial/37_capstone_training_runs.md) resumes a run that reached its time limit and warns that an interrupted write may leave metrics and checkpoints that need reconciling. A published number from a run with an unverified resume is a number from an unknown algorithm.

## 8. A short batch is a full update under this declared algorithm

With 257 rows and batch size 32, an epoch has eight full batches and one one-row batch. Every mean uses its actual row count. At fixed θ, means 1.5 for a two-row batch and nine for a one-row batch combine as (2·1.5+1·9)/3=4. The unweighted mean of batch means is 5.25. Those are different finite averages.

Sequential optimizer steps do not preserve the fixed-θ identity because θ and moments change after every batch. Size-weighted **online** loss describes values along that path. Recomputed end-of-epoch loss describes one fixed final θ. Neither is silently substituted for the other. The one-row batch gets one full update in the proposed algorithm; reweighting or accumulating it into another update would be a different protocol.

At update 137, fifteen epochs account for 135 updates; two batches of epoch 16 have consumed 64 rows. The checkpoint's current cursor is 64. Seven updates remain in that epoch and 34 later epochs supply 306 more, totaling 313 to reach update 450. Future randomness and the current permutation both matter for the next row IDs.

<div data-nn09-panel="reductions"></div>

### Step by step: counting batches, weighting means, and locating one update

This part slows down the arithmetic of the section: how rows split into batches, why two averages of batch means differ, why a loss measured along a path is not a loss at one state, and how to find update 137 inside its epoch.

**Say it aloud.**

- "An epoch": one pass over all training rows, in the order of that epoch's permutation.
- "257 rows in batches of 32": "eight full batches and one batch of one row; nine updates per epoch".
- "Size-weighted mean": "multiply each batch mean by its number of rows, add, divide by the total number of rows". Written `(Σ_kB_k·mean_k)/(Σ_kB_k)`.
- "Online loss": "the loss values seen along the way, each computed at the parameters of its own moment". "Recomputed loss": "the loss of all rows at one fixed set of parameters".
- "The cursor": the position in the current permutation where the next batch starts.
- Do not say "the average loss of the epoch" without saying which of the two it is.

**How to think about it.**

1. What kind of number is the count of updates per epoch? The ceiling of rows divided by batch size: full batches plus one more if rows are left over.
2. What is fixed and what varies? Rows and batch size are fixed. The order of the rows changes every epoch. The parameters change after every batch.
3. Why weight by size? The mean over all rows gives every row the same weight. A batch of one row is one row; an unweighted mean of batch means would give that row the weight of 32 rows.
4. When is the size-weighted mean of batch means equal to the mean over all rows? When all batch means were computed at the same parameters. During training they are not.
5. What is the short batch's update? In this algorithm, a full update: one gradient, one optimizer step, from one row. Its mean divides by 1.
6. What would break the bookkeeping? Dividing by the nominal 32 on the short batch; counting epochs from the number of rows seen without the cursor; resuming at "epoch 16" without knowing how far into it the run was.
7. What is it not saying? It does not say the one-row update is a good idea. It says the declared algorithm does it, and that a different treatment would be a different algorithm.

**By hand, every step.** Task A: batches per epoch.

1. `257÷32`: `32·8=256`, remainder `257−256=1`.
2. So 8 full batches and a last batch of 1 row.
3. Updates per epoch: `8+1=9`.
4. Fifty epochs: `9·50=450` updates. (The study's budget.)

Task B: two averages. At one fixed `θ`, a two-row batch has mean loss `3/2` and a one-row batch has mean loss `9`.

1. The two-row batch's losses sum to `2·(3/2)=3`.
2. The one-row batch's loss sums to `1·9=9`.
3. All three rows: `(3+9)/3=12/3=4`. This is the mean over rows, and it equals the size-weighted mean of the batch means.
4. Unweighted mean of the two batch means: `(3/2+9)/2=(21/2)/2=21/4=5.25`.
5. The two differ because the unweighted version gives the single row half of the total weight instead of one third.

Task C: where is update 137, and how many remain to 450?

1. `137÷9`: `9·15=135`, remainder 2.
2. So 15 complete epochs account for 135 updates, and 2 updates of epoch 16 are done.
3. Those two batches were full ones: `2·32=64` rows consumed. The cursor is at row 64 of epoch 16's permutation.
4. Updates left in epoch 16: `9−2=7`.
5. Epochs after epoch 16: `50−16=34`, with `34·9=306` updates.
6. Remaining: `7+306=313`.
7. Check by a different route: `450−137=313`. The same.

Task D: an online loss is not a loss at one state. One parameter `θ`, row loss `(θ−x)²/2`, three rows `x=0,2,7`, batches of sizes 2 and 1, plain steps with `η=1/2`, start `θ=0`.

1. Batch 1 (rows 0 and 2) at `θ=0`: losses `0²/2=0` and `(0−2)²/2=2`. Mean `(0+2)/2=1`.
2. Its gradient: mean of `(θ−x)`, which is `(0+(−2))/2=−1`.
3. Step: `θ←0−(1/2)(−1)=1/2`.
4. Batch 2 (row 7) at `θ=1/2`: loss `(1/2−7)²/2=(−13/2)²/2=(169/4)/2=169/8`. Gradient `1/2−7=−13/2`. One division, by `B=1`.
5. Step: `θ←1/2−(1/2)(−13/2)=1/2+13/4=15/4`.
6. Size-weighted online loss: `(2·1+1·169/8)/3=(16/8+169/8)/3=(185/8)/3=185/24≈7.708`.
7. Recomputed loss at the final `θ=15/4`: rows give `(15/4)²/2=225/32`, `(15/4−2)²/2=(7/4)²/2=49/32`, `(15/4−7)²/2=(−13/4)²/2=169/32`. Mean: `(225+49+169)/(32·3)=443/96≈4.615`.
8. `7.708` and `4.615` describe the same epoch. The first is a history of a moving state; the second is a measurement of one state.

**In Python, line by line.**

<!-- run:NN09-19 -->
```python
from fractions import Fraction as F

# Part A: how 257 rows split into batches of 32.
rows, batch = 257, 32
full, last = divmod(rows, batch)
updates_per_epoch = full + (1 if last else 0)
print(f"{rows} rows, batch size {batch}: {full} full batches and a last batch of {last} row(s) -> {updates_per_epoch} updates per epoch")

# Part B: two ways to average batch means at one fixed theta.
sizes, means = [2, 1], [F(3, 2), F(9)]
weighted = sum(s * m for s, m in zip(sizes, means)) / sum(sizes)
unweighted = sum(means) / len(means)
print("size-weighted mean of batch means:", weighted, "  unweighted mean of batch means:", unweighted, "=", float(unweighted))

# Part C: where is update 137, and how many updates remain to 450?
done, target, epochs = 137, 450, 50
completed_epochs, in_epoch = divmod(done, updates_per_epoch)
cursor = in_epoch * batch
left_in_epoch = updates_per_epoch - in_epoch
later_epochs = epochs - completed_epochs - 1
print(f"update {done}: {completed_epochs} complete epochs ({completed_epochs * updates_per_epoch} updates), "
      f"{in_epoch} batches into epoch {completed_epochs + 1}, cursor at row {cursor}")
print(f"remaining: {left_in_epoch} in this epoch + {later_epochs} epochs x {updates_per_epoch} = "
      f"{left_in_epoch + later_epochs * updates_per_epoch}   check: {target} - {done} = {target - done}")

# Part D: online loss along a path against the loss recomputed at the final theta.
# One parameter theta, row loss (theta - x)^2 / 2, three rows, batches of sizes 2 and 1, plain steps with eta = 1/2.
xs = [F(0), F(2), F(7)]
theta, eta = F(0), F(1, 2)
online_sum, seen = F(0), 0
for rows_in_batch in ([0, 1], [2]):
    B = len(rows_in_batch)
    batch_loss = sum((theta - xs[i]) ** 2 / 2 for i in rows_in_batch) / B
    grad = sum(theta - xs[i] for i in rows_in_batch) / B          # one division, by the actual B
    online_sum += B * batch_loss
    seen += B
    print(f"batch of {B}: theta = {theta}, batch mean loss = {batch_loss}, gradient = {grad}")
    theta = theta - eta * grad
online = online_sum / seen
final = sum((theta - x) ** 2 / 2 for x in xs) / len(xs)
print("final theta:", theta)
print("size-weighted online loss:", online, "=", float(online))
print("loss recomputed at the final theta:", final, "=", float(final))
```
<!-- out:NN09-19 -->
```text
257 rows, batch size 32: 8 full batches and a last batch of 1 row(s) -> 9 updates per epoch
size-weighted mean of batch means: 4   unweighted mean of batch means: 21/4 = 5.25
update 137: 15 complete epochs (135 updates), 2 batches into epoch 16, cursor at row 64
remaining: 7 in this epoch + 34 epochs x 9 = 313   check: 450 - 137 = 313
batch of 2: theta = 0, batch mean loss = 1, gradient = -1
batch of 1: theta = 1/2, batch mean loss = 169/8, gradient = -13/2
final theta: 15/4
size-weighted online loss: 185/24 = 7.708123456789005
loss recomputed at the final theta: 443/96 = 4.614583333333333
```

- `full, last = divmod(rows, batch)` returns the quotient and the remainder together: `divmod(257, 32)` is `(8, 1)`.
- `updates_per_epoch = full + (1 if last else 0)` adds one update when rows are left over.
- Part B uses exact fractions: `weighted` is 4 and `unweighted` is `21/4`.
- Part C: `completed_epochs, in_epoch = divmod(done, updates_per_epoch)` gives `(15, 2)`; the cursor is `in_epoch * batch`. The printed check `450 - 137 = 313` is the second route.
- Part D: `for rows_in_batch in ([0, 1], [2]):` runs the two batches. `B = len(rows_in_batch)` is the actual size, used for both the loss and the gradient. `online_sum += B * batch_loss` accumulates the size-weighted sum; dividing by `seen` at the end gives the online loss.
- The last two lines print `185/24` and `443/96`: the two numbers of Task D.

**Common mistake.** Reporting the unweighted mean of batch means as "the epoch loss". With 8 batches of 32 rows and one batch of 1 row, the single row then carries one ninth of the weight instead of `1/257`. Task B shows the size of the effect in the smallest case: 5.25 instead of 4. On a loss curve this appears as noise that depends on which row happened to land in the short batch. How to notice it: recompute the mean from row sums and compare. The repair: accumulate `B·mean` and divide by the number of rows, as Part D does.

**Why a researcher cares.** The same arithmetic governs every real training loop. In [`code/transformer.py`](../../../code/transformer.py), `label_smoothed_loss` ends with `loss[keep].mean()`: the mean is over the positions that are not padding, so the denominator changes from batch to batch, as with a short last batch. [Chapter 10, section 10.7](../../../tutorial/10_training_and_inference.md) quotes the paper: sentence pairs are batched by approximate length, about 25000 source and 25000 target tokens per batch, so the number of sentences and of non-padding positions differs from batch to batch on purpose. And every learning curve you will read is one of two kinds: an online training loss (a history of a moving model) or an evaluation at fixed parameters. The size-weighted online loss of the first epoch is usually well above the recomputed loss at the epoch's end, because the early batches were scored by a worse model. Comparing a training curve of one kind with a validation curve of the other is a common source of a false "the validation loss is lower than the training loss, something is wrong".

## 9. Select completed candidates and make absence visible

Training-role data supply updates. Validation compares completed valid candidates. Testing evaluates a sealed bundle after choice. These roles are a workflow protocol, not protection against a person intentionally regenerating a public seed. Repeated coordinate values under sampling with replacement remain possible; copying an observation and assigning another ID is a different operation.

The prespecified task is uniform on the 25×25 integer pairs a,b∈{−12,…,12}, with input x=(a/12,b/12). Its class is 0 when a²+b²≤16, 1 when 16<a²+b²≤64, and 2 when a²+b²>64. The mathematical sampling premise is iid draws with replacement from these 625 pairs. The fixed PCG seed streams specify a reproducible pseudorandom implementation; reproducibility alone is not a proof of mathematical independence. The retained study uses one shared training, validation and test draw across all five initialization/shuffle seeds; its outcomes are reported separately.

The prespecified task has five seed-specific dense selections, five prespecified affine baselines and one frequency baseline: eleven prespecified reporting slots; all eleven are valid predictors only in the all-complete case. A failed run stays in the outcome inventory but is ineligible for selection. A seed without an eligible dense candidate has a null selection; no affine fallback is invented. An invalid affine or frequency baseline also has an unavailable slot. With no valid slots, test generation is skipped. Otherwise one delayed test-factory call supplies one sample to all sealed valid slots. One factory call does not mean one predictor.

For a stipulated seed's validation table (.7, failed, .7, .9) in the declared order, the first candidate wins the exact tie. That says nothing about a nonexistent test result. A missing slot's metric is null with a reason, not zero. Test data never repairs a failure or chooses a different candidate. Partial test outcomes and the failed stage remain if a later predictor evaluation raises.

### Step by step: who may choose, what a failure looks like in a table, and how absence is recorded

This part slows down the roles of the three data sets, the class counts of the task, the selection rule with its tie and its failed candidate, and the rule that a missing result is recorded as missing.

**Say it aloud.**

- "Training rows supply updates; validation rows compare finished candidates; test rows evaluate what was chosen, once."
- "A candidate": one trained model that the selection rule may pick. "Eligible": finished, with a finite validation value.
- "A reporting slot": a position in the results table decided before any result exists, such as "the dense model for seed 3".
- "Null with a reason": the entry of a slot that has no result, written as an explicit "no value, because the run failed". Say "missing". Do not say "zero".
- `a²+b²≤16`: "a squared plus b squared is at most sixteen": the point lies within distance 4 of the origin.
- "The first candidate wins an exact tie": the declared order decides, and it was declared before the results existed.

**How to think about it.**

1. What kind of object is the selection rule? A function from a table of validation results to one name, or to "nobody". It is written down before the table is filled.
2. What are its inputs? The declared order of candidates, each one's status (completed or failed), and each completed one's validation loss. Test results are not among its inputs.
3. What does it do with a failure? It keeps the row in the table and skips it in the comparison.
4. What does it do with a tie? It needs a rule, because "the smallest" is then not unique. Here: the earlier candidate in the declared order.
5. What would break it? Coding a failure as a number: `0.0` wins every comparison of losses; `inf` loses every one and hides that the run failed; `nan` makes comparisons return False in ways that depend on the order.
6. Why seal the choice before the test? If the test result can change which model is reported, the test has become a second validation set, and its number no longer estimates performance on new data.
7. What is it not saying? "First wins the tie" says nothing about which model is better. It only makes the procedure reproducible.

**By hand, every step.** Task A: the class counts. A pair `(a,b)` with `a,b∈{−12,…,12}` has class 0 if `a²+b²≤16`, class 1 if `16<a²+b²≤64`, class 2 otherwise.

1. Total pairs: `25·25=625`.
2. Class 0: count pairs with `a²+b²≤16`. For `a=0`: `b²≤16`, so `b∈{−4,…,4}`: 9 values. For `a=±1`: `b²≤15`, `|b|≤3`: 7 values each, 14 together. For `a=±2`: `b²≤12`, `|b|≤3`: 7 each, 14. For `a=±3`: `b²≤7`, `|b|≤2`: 5 each, 10. For `a=±4`: `b²≤0`, `b=0`: 1 each, 2.
3. Sum: `9+14+14+10+2=49`.
4. Count the disk of radius 8. At `a=0`, `b` runs from −8 to 8: 17 values. At `|a|=1,2,3,4,5,6,7,8`, the largest allowed `|b|=floor(√(64−a²))` is respectively `7,7,7,6,6,5,3,0`. The column counts are `15,15,15,13,13,11,7,1`. Each nonzero `|a|` occurs twice. Thus the disk contains `17+2(15+15+15+13+13+11+7+1)=197` points. Class 2 has `625−197=428`; class 1 has `197−49=148`.
5. Check: `49+148+428=625`.
6. Always predicting class 2 is right for 428 of 625 rows: `428/625=0.6848`. Its recall (the share of a class's rows that are predicted correctly) is 0 for class 0, 0 for class 1 and 1 for class 2.

Task B: the selection. Validation table in the declared order: `tanh_1: 0.7`, `tanh_3: failed`, `relu_1: 0.7`, `relu_3: 0.9`.

1. Start with no best.
2. `tanh_1`, value 0.7, eligible. No best yet, so best is `tanh_1` at 0.7.
3. `tanh_3`, failed. Not eligible. Skip; best is unchanged. The row stays in the table with its reason.
4. `relu_1`, value 0.7. Is `0.7<0.7`? No. A tie does not replace the earlier candidate.
5. `relu_3`, value 0.9. Is `0.9<0.7`? No.
6. Selected: `tanh_1`.
7. If instead every candidate had failed, the result is "nobody", the slot's test metric is null with a reason, and no fallback model is invented.

**In Python, line by line.**

<!-- run:NN09-20 -->
```python
import math

# Part A: the class counts of the task, by enumeration of all 625 integer pairs.
counts = [0, 0, 0]
for a in range(-12, 13):
    for b in range(-12, 13):
        r2 = a * a + b * b
        counts[0 if r2 <= 16 else (1 if r2 <= 64 else 2)] += 1
print("class counts:", counts, " total:", sum(counts))
print("accuracy of always predicting class 2:", counts[2], "/", sum(counts), "=", counts[2] / sum(counts))
print("its recall for classes 0, 1, 2:", [0 / counts[0], 0 / counts[1], counts[2] / counts[2]])


def select(candidates):
    """First eligible candidate with the smallest finite validation loss; None when nobody is eligible."""
    best_name, best_value = None, None
    for name, value in candidates:                 # the declared order
        if value is None or not math.isfinite(value):
            continue                               # failed or nonfinite: stays in the inventory, not eligible
        if best_value is None or value < best_value:     # strict '<': an exact tie keeps the earlier one
            best_name, best_value = name, value
    return best_name, best_value


table = [("tanh_1", 0.7), ("tanh_3", None), ("relu_1", 0.7), ("relu_3", 0.9)]
print("validation table:", table)
print("selected:", select(table))
print("all failed:", select([("tanh_1", None), ("tanh_3", float("nan"))]))

# The mistake: a failed run recorded as 0.0 wins every comparison of losses.
wrong_table = [(name, 0.0 if value is None else value) for name, value in table]
print("failure stored as 0.0:", wrong_table)
print("selected:", select(wrong_table), " <- a run that produced no model")
```
<!-- out:NN09-20 -->
```text
class counts: [49, 148, 428]  total: 625
accuracy of always predicting class 2: 428 / 625 = 0.6848
its recall for classes 0, 1, 2: [0.0, 0.0, 1.0]
validation table: [('tanh_1', 0.7), ('tanh_3', None), ('relu_1', 0.7), ('relu_3', 0.9)]
selected: ('tanh_1', 0.7)
all failed: (None, None)
failure stored as 0.0: [('tanh_1', 0.7), ('tanh_3', 0.0), ('relu_1', 0.7), ('relu_3', 0.9)]
selected: ('tanh_3', 0.0)  <- a run that produced no model
```

- Part A counts by brute force: two nested loops over all 625 pairs, and `counts[...] += 1` at the index given by the class rule. The inline expression `0 if r2 <= 16 else (1 if r2 <= 64 else 2)` is the three-way rule.
- `select` walks the candidates in their declared order. `value is None or not math.isfinite(value)` catches both a recorded failure and a nonfinite number; `continue` skips to the next candidate.
- `value < best_value` is strict, so a tie keeps the earlier candidate.
- `select(table)` returns `('tanh_1', 0.7)`. With every candidate failed it returns `(None, None)`: no model.
- The last block rewrites the failure as `0.0`. The same function now returns `('tanh_3', 0.0)`: the run that produced no model wins.

**Common mistake.** Storing a failed run's metric as a number. The output above is the real consequence: with `0.0` in place of the failure, the selection picks `tanh_3`, a run that has no model to evaluate. With `float("inf")` instead, the selection would pick correctly, and the summary statistics (a mean over runs, a count of runs "worse than 0.9") would then be wrong in other ways. How to notice it: every metric column needs a separate status column, and every aggregate needs to print how many runs it covers. The repair: `None` (or an explicit status) for "no value", and code that must handle it.

**Why a researcher cares.** Missing runs are the easiest way to make a result look better than it is: a method whose unstable runs are dropped reports only its successes. The honest table keeps every prespecified slot and says which are empty and why. [Chapter 42](../../../tutorial/42_evaluation.md) treats evaluation and its pitfalls, and [Chapter 47](../../../tutorial/47_how_research_works.md) the discipline of deciding the analysis before seeing the results. The chapter's own recorded study (not included in public edition) is a worked example: 25 prespecified runs, a selection rule fixed in advance, eleven sealed slots, one call to the test data.

## 10. Diagnostics and comparisons require their own questions

A snapshot measures the committed state on fixed train IDs 0–15 at updates 0,137,450. Its mean-loss gradient belongs to that sixteen-row objective, not necessarily to the current update batch. It supplies no update. Layer means, within-unit variation, derivative masks and gradient norms are measurements; a causal account of success needs separately controlled evidence.

For unit columns (−1,0,1) and (2,2,2), pooled mean is one, second moment 7/3 and variance 4/3. Mean within-unit variance is 1/3 and variance of unit means is one. Most pooled spread is an offset between units, although the second unit is constant across examples. A curve cannot be interpreted by its label “variance” alone.

The prespecified population has 49/148/428 of 625 points in its three bands. Always predicting class 2 has accuracy 428/625=.6848 but recalls zero, zero and one. Accuracy alone can conceal both smaller classes. The prespecified one-hidden 2→16→3 and three-hidden 2→16→16→16→3 networks have (2·16+16)+(16·3+3)=99 and (2·16+16)+2(16·16+16)+(16·3+3)=643 parameters. Equal 450-update budgets compare these specified algorithms under equal update counts, not equal capacity, arithmetic or wall time. Neither depth superiority nor a universal initializer preference is presupposed.

A categorical label set of size three does not make the continuous parameter family finite. [074](../../lessons/09_information_and_learning/074_finite_hypothesis_classes_uniform_convergence_and_erm.md) requires a class fixed before the relevant sample and a bounded loss; unrestricted log loss is unbounded. After conditioning on training, a fixed finite candidate bundle may permit an appropriate held-out bounded-error argument. That is a separate theorem and sampling interpretation, not a confidence guarantee inherited by a plotted training loss or five dependent seed outcomes.

### Step by step: what a diagnostic measures, what a comparison compares, and the whole repair in one table

This part slows down the section's three calculations (the two kinds of variance, the accuracy that hides two classes, the two parameter counts). It then assembles the repair of the ten-bank network into one ordered comparison and says what that ladder does and does not show.

**Say it aloud.**

- "A diagnostic": a measurement taken at a committed state. It changes nothing. "An update": a change of the state.
- "Pooled variance": the variance of all entries of an array taken together. "Within-unit variance": for one unit (one column), the variance across the examples. "Variance of unit means": the variance, across units, of each unit's average.
- `pooled variance = mean within-unit variance + variance of unit means`: "the total spread splits into spread inside the columns plus spread between the column averages". (This holds when every column has the same number of rows.)
- "Recall of class k": "of the rows whose true class is k, the share predicted as k".
- "Equal update budget": both runs took the same number of optimizer steps. Do not say "a fair comparison" without saying what was made equal: steps, parameters, arithmetic or time.

**How to think about it.**

1. What question does this number answer? Write the question before the number. "How spread are the activations?" has at least two readings, and the two variances answer different ones.
2. On which rows and at which state was it measured? A gradient norm on sixteen fixed rows at update 137 is a fact about that small objective at that state, not about the batch being trained on.
3. What would the number be for a trivial model? Accuracy 0.6848 sounds like learning until you know that "always class 2" scores exactly that.
4. What was held equal in the comparison, and what was not? Depth changes the parameter count from 99 to 643. Equal steps are not equal capacity or equal time.
5. What changed between two runs? If two things changed, the difference belongs to the pair, not to either one.
6. How many seeds, and do they agree? One seed is an anecdote about one starting point.
7. What is it not saying? A diagnostic that moves together with success has not been shown to cause it.

**By hand, every step.** Task A: two unit columns over three examples, `(−1,0,1)` and `(2,2,2)`.

1. All six values: `−1,0,1,2,2,2`. Add them in two groups: `−1+0+1=0` and `2+2+2=6`. The sum is 6 and the pooled mean is `6/6=1`.
2. Squares: `1,0,1,4,4,4`, sum 14. Second moment `14/6=7/3`.
3. Pooled variance: second moment minus squared mean, `7/3−1²=4/3`.
4. Unit 1: mean `0`; squared deviations `1,0,1`; variance `2/3`.
5. Unit 2: mean `2`; all deviations 0; variance `0`.
6. Mean within-unit variance: `(2/3+0)/2=1/3`.
7. Variance of the unit means `0` and `2` about their mean `1`: `((0−1)²+(2−1)²)/2=(1+1)/2=1`.
8. Check: `1/3+1=4/3`, the pooled variance.
9. Reading: three quarters of the pooled spread (`1` of `4/3`) is an offset between the two units. The second unit does not vary across examples at all: it carries no information about the input. A plot labelled "activation variance: 1.33" would hide that.

Task B: the parameter counts.

1. Widths `2→16→3`: bank 1 has `2·16+16=48`; the output bank has `16·3+3=51`. Total `99`.
2. Widths `2→16→16→16→3`: `48`, then two banks of `16·16+16=272` each, then `51`. Total `48+272+272+51=643`.
3. Ratio `643/99≈6.5`. The deeper network has six and a half times the parameters. "Equal 450 updates" compares two algorithms at equal step counts and nothing else.

Task C: accuracy against recall for "always class 2".

1. Correct rows: `0` of 49 in class 0, `0` of 148 in class 1, `428` of 428 in class 2.
2. Accuracy: `428/625=0.6848`.
3. Recalls: `0/49=0`, `0/148=0`, `428/428=1`. Their mean is `1/3`.
4. The ladder rounds accuracy to three decimals. A value `0.685` matches the majority baseline; accuracy alone does not prove that every prediction is class 2. Check the predicted labels or per-class recalls. Nor does unchanged argmax accuracy imply unchanged probabilities or loss.

**In Python, line by line.**

<!-- run:NN09-21 -->
```python
from fractions import Fraction as F

import numpy as np

# Part A: two unit columns over three example rows: (-1, 0, 1) and (2, 2, 2).
columns = [[F(-1), F(0), F(1)], [F(2), F(2), F(2)]]
values = [x for col in columns for x in col]
pooled_mean = sum(values) / len(values)
second_moment = sum(x * x for x in values) / len(values)
pooled_var = second_moment - pooled_mean ** 2
unit_means = [sum(col) / len(col) for col in columns]
within = [sum((x - mu) ** 2 for x in col) / len(col) for col, mu in zip(columns, unit_means)]
mean_within = sum(within) / len(within)
between = sum((mu - pooled_mean) ** 2 for mu in unit_means) / len(unit_means)
print("pooled mean:", pooled_mean, " second moment:", second_moment, " pooled variance:", pooled_var)
print("unit means:", [str(m) for m in unit_means], " within-unit variances:", [str(w) for w in within])
print("mean within-unit variance:", mean_within, " variance of unit means:", between, " their sum:", mean_within + between)

H = np.array([[-1.0, 2.0], [0.0, 2.0], [1.0, 2.0]])          # rows = examples, columns = units
print("NumPy: pooled variance", round(float(H.var()), 6), " mean within", round(float(H.var(axis=0).mean()), 6),
      " between", round(float(H.mean(axis=0).var()), 6))

# Part B: parameter counts of the two networks the study compares.
for widths in ([2, 16, 3], [2, 16, 16, 16, 3]):
    per_bank = [n_in * n_out + n_out for n_in, n_out in zip(widths[:-1], widths[1:])]
    print("widths", widths, "-> per bank", per_bank, "-> total", sum(per_bank))

# Part C: accuracy hides the small classes. Confusion counts of 'always predict class 2'.
counts = [49, 148, 428]
correct = [0, 0, 428]
print("accuracy:", sum(correct), "/", sum(counts), "=", sum(correct) / sum(counts))
print("recall per class:", [c / n for c, n in zip(correct, counts)])
print("mean of the three recalls:", round(sum(c / n for c, n in zip(correct, counts)) / 3, 4))
```
<!-- out:NN09-21 -->
```text
pooled mean: 1  second moment: 7/3  pooled variance: 4/3
unit means: ['0', '2']  within-unit variances: ['2/3', '0']
mean within-unit variance: 1/3  variance of unit means: 1  their sum: 4/3
NumPy: pooled variance 1.333333  mean within 0.333333  between 1.0
widths [2, 16, 3] -> per bank [48, 51] -> total 99
widths [2, 16, 16, 16, 3] -> per bank [48, 272, 272, 51] -> total 643
accuracy: 428 / 625 = 0.6848
recall per class: [0.0, 0.0, 1.0]
mean of the three recalls: 0.3333
```

- Part A uses exact fractions. `values` flattens the two columns into six numbers. `second_moment - pooled_mean ** 2` is the variance by the identity "mean of squares minus square of the mean".
- `within` holds each unit's variance across its three examples; `between` is the variance of the two unit means.
- The NumPy lines repeat it on an array with rows as examples and columns as units: `H.var()` pools everything, `H.var(axis=0)` is one variance per column (axis 0 runs down the rows), `H.mean(axis=0).var()` is the variance of the column means.
- Part B: `per_bank` lists `n_in * n_out + n_out` for each pair of consecutive widths.
- Part C prints the accuracy 0.6848, the three recalls and their mean 0.3333.

Now the whole repair. One network, six configurations in a declared order, three seeds each, 400 full-batch steps. Stage 2 changes activation and scale; stages 4 and 5 change optimizer and rate. The table does not isolate those paired changes.

<!-- run:NN09-22 -->
```python
import numpy as np

WIDTHS = [2] + [16] * 10 + [3]                    # ten hidden banks of width 16, three classes


def grid_task():
    a = np.arange(-12, 13)
    A, Bb = np.meshgrid(a, a, indexing="ij")
    r2 = (A ** 2 + Bb ** 2).ravel()
    X = np.stack([A.ravel() / 12, Bb.ravel() / 12], axis=1)
    return X, np.where(r2 <= 16, 0, np.where(r2 <= 64, 1, 2))


def start_vector(std, seed):
    """Flat parameters in the layout W1, b1, W2, b2, ...: normal weights, zero biases."""
    rng = np.random.default_rng(seed)
    parts = []
    for n_in, n_out in zip(WIDTHS[:-1], WIDTHS[1:]):
        s = {"xavier": np.sqrt(2.0 / (n_in + n_out)), "he": np.sqrt(2.0 / n_in)}.get(std, std)
        parts += [(rng.standard_normal((n_in, n_out)) * s).ravel(), np.zeros(n_out)]
    return np.concatenate(parts)


def loss_and_gradient(theta, X, y, kind="tanh"):
    """Mean categorical loss, its flat gradient (same layout as theta) and the accuracy."""
    Ws, bs, offset = [], [], 0
    for n_in, n_out in zip(WIDTHS[:-1], WIDTHS[1:]):
        Ws.append(theta[offset:offset + n_in * n_out].reshape(n_in, n_out))
        offset += n_in * n_out
        bs.append(theta[offset:offset + n_out])
        offset += n_out
    H, Z, B = [X], [], len(y)
    for W, b in zip(Ws[:-1], bs[:-1]):
        Z.append(H[-1] @ W + b)
        H.append(np.tanh(Z[-1]) if kind == "tanh" else np.maximum(Z[-1], 0.0))
    O = H[-1] @ Ws[-1] + bs[-1]
    c = O - O.max(axis=1, keepdims=True)
    logP = c - np.log(np.exp(c).sum(axis=1, keepdims=True))
    L = -logP[np.arange(B), y].mean()
    dO = np.exp(logP)
    dO[np.arange(B), y] -= 1.0
    dO /= B
    parts = [(H[-1].T @ dO).ravel(), dO.sum(axis=0)]
    dH = dO @ Ws[-1].T
    for l in range(len(Ws) - 2, -1, -1):
        dZ = dH * ((1.0 - H[l + 1] ** 2) if kind == "tanh" else (Z[l] > 0))
        parts = [(H[l].T @ dZ).ravel(), dZ.sum(axis=0)] + parts
        dH = dZ @ Ws[l].T
    return L, np.concatenate(parts), float((O.argmax(axis=1) == y).mean())


def train(std, kind, optimizer, rate, seed, steps=400):
    theta = start_vector(std, seed)
    m, v = np.zeros_like(theta), np.zeros_like(theta)
    first_gradient = None
    for t in range(1, steps + 1):
        L, g, _ = loss_and_gradient(theta, X, y, kind)
        if first_gradient is None:
            first_gradient = float(np.linalg.norm(g[:32]))       # the 32 entries of W1
        if optimizer == "gd":
            theta -= rate * g
        elif optimizer == "momentum":
            m = 0.9 * m + g
            theta -= rate * m
        else:
            m = 0.9 * m + 0.1 * g
            v = 0.999 * v + 0.001 * g * g
            theta -= rate * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)
    L, _, accuracy = loss_and_gradient(theta, X, y, kind)
    return float(L), accuracy, first_gradient


X, y = grid_task()
stages = (
    ("0 broken: tanh, std 0.01, GD 0.001", 0.01, "tanh", "gd", 0.001),
    ("1 scale: Xavier", "xavier", "tanh", "gd", 0.001),
    ("2 activation: ReLU with He scale", "he", "relu", "gd", 0.001),
    ("3 learning rate: GD 0.1", "he", "relu", "gd", 0.1),
    ("4 optimizer: momentum 0.9, rate 0.01", "he", "relu", "momentum", 0.01),
    ("5 optimizer: Adam 0.003", "he", "relu", "adam", 0.003),
)
print("loss after 400 full-batch steps (seeds 0, 1, 2), accuracy for seed 0,")
print("norm of dW1 at the start for seed 0, to the nearest power of ten")
for label, std, kind, optimizer, rate in stages:
    results = [train(std, kind, optimizer, rate, seed) for seed in (0, 1, 2)]
    losses = "  ".join(f"{r[0]:.4f}" for r in results)
    print(f"{label:<38s} {losses}   acc {results[0][1]:.3f}   |dW1| ~1e{round(np.log10(results[0][2])):+03d}")
print()
print("one repair applied to the broken start, without the others (seed 0):")
for label, std, optimizer, rate in (("GD 0.1, tanh, std 0.01", 0.01, "gd", 0.1),
                                    ("Adam 0.003, tanh, std 0.01", 0.01, "adam", 0.003),
                                    ("Adam 0.003, tanh, std 3.0", 3.0, "adam", 0.003)):
    L, accuracy, g1 = train(std, "tanh", optimizer, rate, seed=0)
    print(f"{label:<38s} {L:.4f}   acc {accuracy:.3f}   |dW1| ~1e{round(np.log10(g1)):+03d}")
```
<!-- out:NN09-22 -->
```text
loss after 400 full-batch steps (seeds 0, 1, 2), accuracy for seed 0,
norm of dW1 at the start for seed 0, to the nearest power of ten
0 broken: tanh, std 0.01, GD 0.001     1.0292  1.0292  1.0292   acc 0.685   |dW1| ~1e-30
1 scale: Xavier                        0.8439  0.8450  0.8459   acc 0.685   |dW1| ~1e-01
2 activation: ReLU with He scale       0.7389  0.7498  0.9867   acc 0.685   |dW1| ~1e-01
3 learning rate: GD 0.1                0.0609  0.0909  0.1088   acc 0.984   |dW1| ~1e-01
4 optimizer: momentum 0.9, rate 0.01   0.0195  0.0093  0.0490   acc 0.997   |dW1| ~1e-01
5 optimizer: Adam 0.003                0.0003  0.0000  0.0002   acc 1.000   |dW1| ~1e-01

one repair applied to the broken start, without the others (seed 0):
GD 0.1, tanh, std 0.01                 0.8000   acc 0.685   |dW1| ~1e-30
Adam 0.003, tanh, std 0.01             0.8000   acc 0.685   |dW1| ~1e-30
Adam 0.003, tanh, std 3.0              1.9031   acc 0.610   |dW1| ~1e+02
```

- `train` runs one configuration: starting scale, activation, optimizer, rate, seed. It records the norm of the first bank's gradient at the first step (`g[:32]` is the 32 entries of `W₁`), runs 400 steps of the chosen rule, and returns the final loss, the accuracy and that first gradient norm.
- The print lines show that norm to the nearest power of ten: `np.log10(x)` is the exponent `e` with `10ᵉ = x` (for `6.28e-31` it is −30.2), `round` takes the nearest whole number (−30), and the format `+03d` writes it with its sign and at least two digits (`-30`, `+02`). The norm itself is a rounding-sensitive number here (see the note after the list), and its power of ten is all the ladder needs.
- `stages` lists the six configurations in order. Some rows change two settings together, as listed above.
- Stage 0, the broken network: loss 1.0292 for all three seeds, accuracy 0.685, first-bank gradient about `10⁻³⁰` (`6.28e-31` in full; NN09-06 prints the same norm). The three seeds agree to four digits because the output-bias updates dominate at this scale and budget; the weight updates are tiny, not identically zero.
- Stage 1, the scale repaired: the gradient at bank 1 is now about `10⁻¹` (`0.057` in full, the Xavier column of NN09-06), 29 powers of ten larger. The loss after 400 steps is 0.84 and the accuracy is unchanged. The gradient flows; the steps are too small to use it.
- Stage 2, the activation: ReLU with the He scale. Loss 0.74, 0.75, 0.99. Seeds 0 and 1 improve the probability-based loss below the constant baseline 0.8000; seed 2 does not. Seed 0’s rounded accuracy stays at 0.685.
- Stage 3, the step size: `η` from 0.001 to 0.1 (the floor of the sweep's valley in section 6). Loss 0.06 to 0.11, accuracy 0.984. This is the stage at which the earlier repairs pay off.
- Stage 4, momentum: loss 0.009 to 0.049, accuracy 0.997.
- Stage 5, Adam: loss at most 0.0003 on all three seeds, accuracy 1.000.
- The last three rows apply one repair to a bad start without the others. The good step size 0.1 on the broken start ends at 0.8000, the constant prediction. Adam on the same start also ends at 0.8000. Adam on the saturated start (standard deviation 3.0) ends at 1.90 in this run (2.13 on another machine, see below), worse than a constant on both. These particular rate or optimizer changes did not rescue these bad starts within 400 updates.

**On another machine.** On 2026-12-08 the program as it stood before the `|dW1|` column was rounded to a power of ten was run on the recording machine (an x86_64 processor with torch 2.15.0 installed) and on an aarch64 machine with the same NumPy version. Every loss and accuracy agreed except one row, and the `|dW1|` value of the broken start differed in its third digit:

```text
x86_64:  0 broken: tanh, std 0.01, GD 0.001     1.0292  1.0292  1.0292   acc 0.685   |dW1| 6.28e-31
aarch64: 0 broken: tanh, std 0.01, GD 0.001     1.0292  1.0292  1.0292   acc 0.685   |dW1| 6.40e-31
x86_64:  Adam 0.003, tanh, std 3.0              1.9031   acc 0.610   |dW1| 1.91e+02
aarch64: Adam 0.003, tanh, std 3.0              2.1278   acc 0.606   |dW1| 1.91e+02
```

Two different reasons. The `|dW1|` of the broken start is computed once, before any training, and still differs by 2 %. Part C of NN09-06 explains why it is so fragile: with tiny weights the leading term of the sum over the 625 examples cancels, and what is printed is the small remainder of sums that nearly cancel. Every term of those sums is rounded in the last bit, and the order in which the library adds them depends on the processor, so the rounding is a large fraction of a small remainder. The digits after the first are therefore not a property of the network; the power of ten is, which is why the column now prints only that. (The printed `~1e-30` would change only for a value below `3.2e-31`, the point halfway between `10⁻³¹` and `10⁻³⁰` on a logarithmic scale; both machines' values are about twice that.) The last row is a training result: 400 Adam steps from a saturated start, where the mechanism explained after NN09-13 (last-bit differences, fed back step after step) has had time to grow. What is the same on both machines: all six stages for all three seeds, every digit; the first two repair-alone rows; and the conclusion of the last row, a final loss far above the constant prediction's 0.80 (1.90 or 2.13). The exact final loss of that row is the recording machine's.

**Picture.**

![Six training-loss curves against the step on a logarithmic axis, one per stage of the repair. Stages 0 and 1 end above the dotted constant-prediction line 0.80; stage 2 ends below it at about 0.74. Stage 3 falls to about 0.06 with regular spikes. Stage 4 falls smoothly to about 0.02. Stage 5 falls fastest, to about 0.0003.](../../figures/NN09_repair_ladder.png)

Look at the right edge first: each curve ends at a bold number, its stage. The horizontal axis is the full-batch step; the vertical axis is the training loss on a logarithmic scale; the dotted grey line is the loss of the best constant prediction, 0.80. Curves 0 and 1 (dotted orange-red and dashed orange) stay above that line. Curve 2 (dash-dot purple) crosses below it. Curve 3 (solid green) breaks away and shows repeated loss spikes. Curve 4 (dashed blue) is smooth and lower. Curve 5 (solid black) is lowest by two powers of ten. Conclude: the largest drop in this ordered sequence happens at stage 3. The sequence does not establish that stages 1 and 2 were both necessary.

**What the ladder shows and what it does not.**

1. It compares these configurations on this task at this budget. Stage 3 already learns without momentum or Adam. The table does not show that reverting every individual change stops learning.
2. It does not isolate the necessity of ReLU. Keeping tanh and Xavier while raising gradient descent’s rate is a separate comparison, absent from this ladder. The failed rate-only change on the tiny start does not answer that question.
3. Stage 2 changes activation and initialization together. Stages 4 and 5 change optimizer and rate together. Their differences belong to those pairs of settings; an isolated ablation would hold the other settings fixed.
4. It is a statement about training loss on 625 points seen in full at every step. It says nothing about held-out data; chapter NN10 takes that up.
5. Three seeds agree here. That supports "not an accident of one draw" and no more. The chapter's recorded study, with its own protocol, found ReLU depth 3 selected in all five seeds and tanh runs stuck at the frequency baseline at its settings; those are its observations, and these are separate practice runs.

**Common mistake.** Concluding from a single diagnostic that moved. Stage 1 is the example: the first-bank gradient rose from `10⁻³¹` to `10⁻¹`, and the loss after 400 steps barely changed. A reader who stops there writes "initialization does not matter for this task". The opposite error is as easy: seeing stage 3 jump and writing "the learning rate was the problem". Both read one row of a table whose meaning is in the whole column. How to notice it: ask what the result would be with the same change made in a different order. The repair: change one thing at a time, keep every row, and state the order.

**Why a researcher cares.** This comparison motivates an ablation study: vary one component while controlling the others, and give each optimizer an appropriate tuning budget. The paired changes here do not isolate a component’s effect. The Transformer paper's Table 3 is one, and [Chapter 21](../../../tutorial/21_the_annotated_paper.md) reads the paper section by section. [Chapter 48](../../../tutorial/48_research_taste.md) and [Chapter 47](../../../tutorial/47_how_research_works.md) discuss what makes such a comparison convincing: a tuned baseline, more than one seed, and a budget stated for every arm. When you read an ablation, ask the three questions of this section: what was held equal, what else changed with the named component, and in what order.

## Translation practice

**A complete two-hidden-bank reverse pass.** Take one input x=2, ReLU hidden banks w₁=.5,b₁=0 and w₂=2,b₂=0. The linear output weights are (1,−1), output biases (−2,2), target class 0. The forward values are z₁=h₁=1, z₂=h₂=2, O=(0,0), P=(1/2,1/2), L=log 2. Since B=1, dO=(−1/2,+1/2). The output-weight derivative is (−1,+1), output-bias derivative (−1/2,+1/2), and dH₂=−1. Both ReLU masks are one, so dZ₂=−1; dw₂=−1, db₂=−1 and dH₁=−2. Then dZ₁=−2, dw₁=−4, db₁=−2 and dx=−1. In the declared flat order the complete eight-coordinate gradient is (−4,−2,−1,−1,−1,+1,−1/2,+1/2). Every stage follows from its parent table at the old parameters.

**Translate “same parameters” into “different next state.”** Starting at θ₀=0, use scalar gradients +1 then −1 with α=.1, β₁=.9, β₂=.999 and ε=10⁻⁸. Let η=.1/(1+ε). Mathematically the first parameter is −η. Continued second-step moments give m̂₂=−1/19, v̂₂=1, hence θ₂=−18η/19. Resetting moments and time at θ₁ makes the next gradient a fresh first step and instead returns θ₂=0. Both see the same current parameter and next gradient; their state differs. Floating expressions need the actual accepted operation order for bitwise continuation.

**Translate “the bias is shared” into a sum.** With three example rows dZ=(1,−2),(−1,4),(2,−1), db=(2,1). The class/feature coordinate survives; the three uses are summed. Dividing by three again changes the answer to (2/3,1/3). Whether a mean normalization belongs in the derivative was already decided by the scalar objective upstream.

## Exercises

Attempt the [sixteen substantial exercises](deep_training/EXERCISES.md) before reading their answers. Trace the complete maps and state, calculate at least one wrong-control result, and state which assertion is mathematical, numerical or workflow-based. The hand scenarios are separate from recorded study outcomes. These exercises do not repeat the frozen evidence protocol; separate learner practice is welcome.

## Worked solutions

The [complete solutions](deep_training/SOLUTIONS.md) show intermediate calculations, branches, counters and interpretation limits. Use them to diagnose a failed prediction, not just match a final scalar. Correct answers and reference payloads do not substitute for independent model/state/writer tests or authorize another principal attempt under the frozen evidence protocol.

## Checkpoint

Without notes, derive dO, every bank derivative and the bias reuse sum. Explain the ReLU zero convention and an invalid finite difference. Pack a model and name its layout/cache version. Predict one Adam transition and give a counterexample to parameter-only resume. Locate update 137 inside its epoch; distinguish the online loss from a fixed-state metric. Trace a failed dense/affine slot through selection and count actual test-factory calls. Finally explain why a correct derivative, one-use test and equal update budget answer different questions. The panel specification (not included in public edition) turns those mechanisms into hand-sized desktop views; model, designed UI and scientific reviews are separately accepted; the recorded explorer has separate independent acceptance, and canonical reader integration is independently accepted.

Continue with the [dense trainer supplement](dense_training_extensions/README.md) to connect normalization, regularization and complete training state in one fixed forward/reverse/update/continuation path. Its saved views inspect retained development values rather than running a new learning study.

## Thinking like a researcher

### Questions to ask every time

When a deep network does not train, ask these in order. Each has a one-line measurement.

1. **Is the model's forward pass what I think it is?** Print every shape and the parameter count. Check that the output bank is linear and that the loss normalises the logits.
2. **Is the derivative right?** Audit a small instance by centred differences, on a smooth activation or with every preactivation kept away from zero. Check `dO` row sums are zero and the loss divides once, by the actual number of rows.
3. **Does a signal reach the last hidden bank?** Print the rms of every bank's activations on one batch. A steady fall flags possible contraction; an rms near tanh’s limit calls for measuring the share of saturated entries. An rms alone does not describe every entry.
4. **Does a gradient reach the first bank?** Print the norm of `dW` for every bank. Look for a steady fall or rise with depth.
5. **Are the slopes alive?** Print the share of slopes below 0.01 per bank (tanh) or the share of units that are zero for every input (ReLU).
6. **Is the step size inside the stable range?** Run a sweep over powers of ten. Read each curve's shape: slow and smooth, fast, jagged, or exploding.
7. **What does the optimizer do with this gradient?** Log the update norm beside the gradient norm. For Adam, the first-step magnitude is `α|g|/(|g|+ε)`, near `α` only when `|g|≫ε`.
8. **Is the state complete?** Parameters, moments, step count, sampler position, random-generator state. Verify a resume against an uninterrupted run.
9. **Which loss is on the plot?** Online along the path, or recomputed at one state; weighted by batch size or not.
10. **What does the trivial model score?** Here: loss 0.80 and accuracy 0.685 for a constant prediction. Compare every result with it.
11. **What was held equal in the comparison, and how many seeds agree?**

### Where this lives in real systems

- Initialization: `_init_weights` in [`code/transformer.py`](../../../code/transformer.py), lines 288 to 297, uses `nn.init.xavier_uniform_`; [Chapter 18, section 18.8](../../../tutorial/18_optimization_deep_dive.md) derives the variance through a layer and discusses GPT-2's scaled residual initialization.
- The loss and its mean: `label_smoothed_loss`, lines 336 to 349 of the same file; [The Transformer, line by line, part 6](../../../tutorial/00_transformer_line_by_line_6_loss_schedule_training_step.md), sections 6.3 to 6.5.
- The optimizer and the schedule: `noam_lr` (lines 318 to 321) and `make_optimizer_and_scheduler` (lines 324 to 330); part 6, sections 6.8 to 6.10 and 6.13 ("One complete training step, every number, for one parameter"); [Chapter 10, sections 10.4 and 10.5](../../../tutorial/10_training_and_inference.md).
- Optimizers side by side, warmup, gradient norms per layer, and reading loss curves: [Chapter 18](../../../tutorial/18_optimization_deep_dive.md), sections 18.2 to 18.5 and 18.10. The NumPy versions `sgd_step`, `momentum_step` and `adam_step` are in [`code/12_optimization_experiments.py`](../../../code/12_optimization_experiments.py) (lines 181, 185 and 208).
- Adam derived from the paper, with an owned implementation: [the Adam tutorial](../../documents/02_adam/TUTORIAL.md) and [`adam.py`](../../documents/02_adam/adam.py).
- Resuming and debugging: [Chapter 44](../../../tutorial/44_debugging_training_runs.md).

### A small investigation

**Question.** Adam’s first step is about `α` per coordinate when `|g|≫ε`. The broken network of this chapter has weight gradients near `10⁻³¹`. Does Adam's rescaling rescue it without repairing the scale?

**Prediction, written before running.** "Yes, at least partly. Gradient descent fails because the gradients are tiny, and Adam divides each gradient by its own typical size. So the weights should move by about 0.003 per step, grow out of the tiny regime within a few hundred steps, and the loss should fall below the constant-prediction value 0.80."

**Method.** The broken start (tanh, standard deviation 0.01, seed 0), Adam with `α=0.003`, the default `β₁=0.9`, `β₂=0.999`, `ε=10⁻⁸`, 1500 full-batch steps. Record the loss, the accuracy, the gradient norm of the first bank, the rms of the first bank's weights, and the largest step taken by any first-bank weight.

**Criterion, decided before running.** The prediction counts as confirmed if the loss after 1500 steps is below 0.75 and the accuracy is above 0.685. Otherwise it is refuted.

<!-- run:NN09-23 -->
```python
import numpy as np

WIDTHS = [2] + [16] * 10 + [3]                    # ten hidden banks of width 16, three classes


def grid_task():
    a = np.arange(-12, 13)
    A, Bb = np.meshgrid(a, a, indexing="ij")
    r2 = (A ** 2 + Bb ** 2).ravel()
    X = np.stack([A.ravel() / 12, Bb.ravel() / 12], axis=1)
    return X, np.where(r2 <= 16, 0, np.where(r2 <= 64, 1, 2))


def start_vector(std, seed):
    """Flat parameters in the layout W1, b1, W2, b2, ...: normal weights, zero biases."""
    rng = np.random.default_rng(seed)
    parts = []
    for n_in, n_out in zip(WIDTHS[:-1], WIDTHS[1:]):
        s = {"xavier": np.sqrt(2.0 / (n_in + n_out)), "he": np.sqrt(2.0 / n_in)}.get(std, std)
        parts += [(rng.standard_normal((n_in, n_out)) * s).ravel(), np.zeros(n_out)]
    return np.concatenate(parts)


def loss_and_gradient(theta, X, y, kind="tanh"):
    """Mean categorical loss, its flat gradient (same layout as theta) and the accuracy."""
    Ws, bs, offset = [], [], 0
    for n_in, n_out in zip(WIDTHS[:-1], WIDTHS[1:]):
        Ws.append(theta[offset:offset + n_in * n_out].reshape(n_in, n_out))
        offset += n_in * n_out
        bs.append(theta[offset:offset + n_out])
        offset += n_out
    H, Z, B = [X], [], len(y)
    for W, b in zip(Ws[:-1], bs[:-1]):
        Z.append(H[-1] @ W + b)
        H.append(np.tanh(Z[-1]) if kind == "tanh" else np.maximum(Z[-1], 0.0))
    O = H[-1] @ Ws[-1] + bs[-1]
    c = O - O.max(axis=1, keepdims=True)
    logP = c - np.log(np.exp(c).sum(axis=1, keepdims=True))
    L = -logP[np.arange(B), y].mean()
    dO = np.exp(logP)
    dO[np.arange(B), y] -= 1.0
    dO /= B
    parts = [(H[-1].T @ dO).ravel(), dO.sum(axis=0)]
    dH = dO @ Ws[-1].T
    for l in range(len(Ws) - 2, -1, -1):
        dZ = dH * ((1.0 - H[l + 1] ** 2) if kind == "tanh" else (Z[l] > 0))
        parts = [(H[l].T @ dZ).ravel(), dZ.sum(axis=0)] + parts
        dH = dZ @ Ws[l].T
    return L, np.concatenate(parts), float((O.argmax(axis=1) == y).mean())


X, y = grid_task()
theta = start_vector(0.01, seed=0)                 # the broken start: tanh, std 0.01
m, v = np.zeros_like(theta), np.zeros_like(theta)
alpha, b1, b2, eps = 0.003, 0.9, 0.999, 1e-8
print("before update   loss     accuracy   |dW1|       rms of W1    largest |proposed step| in W1")
for t in range(1, 1501):
    L, g, accuracy = loss_and_gradient(theta, X, y)
    m = b1 * m + (1 - b1) * g
    v = b2 * v + (1 - b2) * g * g
    step = alpha * (m / (1 - b1 ** t)) / (np.sqrt(v / (1 - b2 ** t)) + eps)
    if t in (1, 10, 50, 200, 800, 1500):
        print(f"{t:<6d} {L:.4f}   {accuracy:.3f}      {np.linalg.norm(g[:32]):.2e}    {np.sqrt((theta[:32] ** 2).mean()):.2e}     {np.abs(step[:32]).max():.2e}")
    theta -= step
p = np.bincount(y) / len(y)
L_final, _, accuracy_final = loss_and_gradient(theta, X, y)
confirmed = (L_final < 0.75) and (accuracy_final > 0.685)
print(f"after 1500 completed updates: loss {L_final:.6f}, accuracy {accuracy_final:.4f}, criterion met: {confirmed}")
print("loss of the best constant prediction, -sum p log p over the class frequencies:", round(float(-(p * np.log(p)).sum()), 4))
```
<!-- out:NN09-23 -->
```text
before update   loss     accuracy   |dW1|       rms of W1    largest |proposed step| in W1
1      1.0986   0.448      6.28e-31    8.13e-03     8.18e-26
10     1.0691   0.685      3.46e-17    8.13e-03     9.14e-13
50     0.8005   0.685      4.17e-09    8.37e-03     4.76e-04
200    0.8000   0.685      9.81e-10    8.67e-03     5.95e-05
800    0.8000   0.685      2.04e-10    2.65e-03     1.81e-05
1500   0.8000   0.685      4.74e-11    7.66e-04     5.47e-06
after 1500 completed updates: loss 0.800006, accuracy 0.6848, criterion met: False
loss of the best constant prediction, -sum p log p over the class frequencies: 0.8

```

**Result.** Refuted. The loss settles at 0.8000, which is the loss of the best constant prediction to four decimal places, and the accuracy stays at 0.685. Two parts of the prediction were wrong. First, the steps were not `α`: at step 1 the largest first-bank step is `8·10⁻²⁶`, because the gradient (`10⁻³¹`) is far below `ε=10⁻⁸` and the update `αm̂/(√v̂+ε)` is then about `α·g/ε`. Epsilon, usually ignored, decided the step. Second, when the steps did grow (`5·10⁻⁴` at step 50), they did not carry the weights out of the tiny regime: the rms of the first bank's weights went from `8.1·10⁻³` to `7.7·10⁻⁴` before update 1500. The final-state line separately tests the declared criterion after all 1500 updates. The weights shrank. One reading, not derived here: the model had already found the constant prediction through its biases, and from that state the gradients pulled the weights toward zero, not away from it.

**What would have changed my mind.** Both a loss below 0.75 and accuracy above 0.685 after 1500 completed updates would confirm the prediction. An earlier low loss alone does not meet that criterion. A smaller epsilon, another seed, or a task without this symmetry would be separate follow-up experiments. This run refutes the prediction for this start, task and budget; it does not prove that no optimizer or rate can ever rescue a small start.

### Say it in one minute

"A dense network is a chain of banks: multiply by weights, add a bias, apply an activation, and leave the last bank linear. The loss is the mean over the rows of minus the log probability of the observed class, and its derivative with respect to the logits is the probabilities minus the one-hot targets, divided once by the number of rows. The reverse pass reads the cache backwards at the same parameter version: each bank's weight gradient is the incoming values transposed times the adjoint at its exit. Whether such a network trains depends on four things I can measure. The starting scale must carry the signal forward and the gradient back; I check the rms of each bank and the gradient norm of each bank. I measure the share of small activation slopes together with weight scales and propagated adjoints; slopes alone do not decide whether a gradient gets through. For a fixed positive-definite quadratic, the convergence bound uses two over the largest curvature. For a network that local value is a diagnostic; I find a usable rate with repeated sweeps. And the optimizer turns a gradient into an update using its own state: gradient descent uses the gradient as it is, momentum adds up past gradients, Adam divides an average gradient by the root of an average squared gradient and corrects both averages for starting at zero, so its first-step magnitude is alpha times the absolute gradient divided by the absolute gradient plus epsilon. Because the optimizer has state, a checkpoint must hold all of it. And every number I report says which rows, which state, which mean, and what a constant prediction would score."

## More practice, fully worked

### Problem 1 (routine, by hand)

A dense network has widths `4→8→8→3` and receives a batch of `B=10` rows. Give the shape of every bank, the shape of every cached array, and the parameter count.

**Solution.**

1. Bank 1: `W₁` is `(4,8)`, 32 weights; `b₁` has length 8. Subtotal 40.
2. Bank 2: `W₂` is `(8,8)`, 64 weights; `b₂` has length 8. Subtotal 72.
3. Output bank: `W₃` is `(8,3)`, 24 weights; `b₃` has length 3. Subtotal 27.
4. Total: `40+72+27=139`.
5. Cached arrays: `H₀=X` is `(10,4)`; `Z₁,H₁` are `(10,8)`; `Z₂,H₂` are `(10,8)`; `O` is `(10,3)`.
6. Check with the rule `(n_in+1)·n_out`: `5·8=40`, `9·8=72`, `9·3=27`. The same.
7. `B=10` appears in the cached shapes and nowhere in the count.

### Problem 2 (by hand: loss and `dO`)

Two rows, two classes. Logits `(0, log 3)` with target class 0, and `(0,0)` with target class 1. Compute `P`, each row loss, the mean loss and `dO`.

**Solution.**

1. Row 0: exponentials `exp(0)=1` and `exp(log 3)=3`; sum 4; `P₀=(1/4,3/4)`.
2. Row 0 loss: `−log(1/4)=log 4=2 log 2≈1.386294`.
3. Row 1: exponentials `(1,1)`; `P₁=(1/2,1/2)`; loss `−log(1/2)=log 2≈0.693147`.
4. Mean loss: `(2 log 2+log 2)/2=(3/2)log 2≈1.039721`.
5. `P₀−Y₀=(1/4−1, 3/4−0)=(−3/4,3/4)`. Divide by `B=2`: `dO₀=(−3/8,3/8)`.
6. `P₁−Y₁=(1/2−0, 1/2−1)=(1/2,−1/2)`. Divide by 2: `dO₁=(1/4,−1/4)`.
7. Check: each row of `dO` sums to 0.
8. Reading: row 0 was confidently wrong (probability 3/4 on the wrong class), so its entries of `dO` are larger than row 1's.

### Problem 3 (by hand: the step-size limit)

For `L(x,y)=(4x²+25y²)/2` find the largest stable step size for gradient descent. Then take three steps from `(1,1)` with `η=0.05`, and say what happens with `η=0.1`.

**Solution.**

1. Gradient: `(4x,25y)`. Curvatures: 4 and 25.
2. Limit: `η<2/25=0.08`. (The largest curvature decides.)
3. With `η=0.05`: factor for `x` is `1−0.05·4=0.8`; factor for `y` is `1−0.05·25=−0.25`.
4. `x`: `1→0.8→0.64→0.512`. `y`: `1→−0.25→0.0625→−0.015625`.
5. Loss after three steps: `(4·0.512²+25·0.015625²)/2=(1.048576+0.006103515625)/2=0.5273397578125≈0.52734`. It started at `(4+25)/2=14.5`.
6. With `η=0.1`: factor for `y` is `1−2.5=−1.5`. `|−1.5|>1`, so `y` grows: `1→−1.5→2.25→−3.375`. The run diverges although the `x` factor `1−0.4=0.6` is fine.
7. Check of step 2 by the other inequality: `η=0.1>0.08`. Consistent.

### Problem 4 (find and repair the error)

A colleague's Adam passes a one-step test against a reference and then sends the loss upward from step 2. The corrected first moment is computed as below. Find the error and repair it.

<!-- run:NN09-24 -->
```python
def adam_m_hat(gradients, b1=0.9, buggy=False):
    """Return the corrected first moment after each gradient."""
    m, out = 0.0, []
    for t, g in enumerate(gradients, start=1):
        m = b1 * m + (1 - b1) * g
        if buggy:
            correction = 1 - b1 * t          # the bug: times t
        else:
            correction = 1 - b1 ** t         # the repair: to the power t
        out.append(m / correction)
    return out


gradients = [1.0, 1.0, 1.0, 1.0]
print("buggy:   ", [round(x, 4) for x in adam_m_hat(gradients, buggy=True)])
print("repaired:", [round(x, 4) for x in adam_m_hat(gradients)])
for t in (1, 2, 3):
    print(f"t = {t}: 1 - 0.9 * t = {1 - 0.9 * t:+.2f}    1 - 0.9 ** t = {1 - 0.9 ** t:+.3f}")
```
<!-- out:NN09-24 -->
```text
buggy:    [1.0, -0.2375, -0.1594, -0.1323]
repaired: [1.0, 1.0, 1.0, 1.0]
t = 1: 1 - 0.9 * t = +0.10    1 - 0.9 ** t = +0.100
t = 2: 1 - 0.9 * t = -0.80    1 - 0.9 ** t = +0.190
t = 3: 1 - 0.9 * t = -1.70    1 - 0.9 ** t = +0.271
```

**Solution.**

1. The gradient is the constant 1, so the corrected first moment should be 1 at every step (Task F of section 6).
2. The buggy version prints `1.0` at step 1 and then `−0.2375`: negative, although every gradient was positive. The update then moves the parameters up the gradient.
3. The cause: `1 - b1 * t` multiplies by `t`; the formula needs `b1 ** t`, a power. At `t=1` the two agree (`1−0.9=0.1`), which is why a one-step test passes. At `t=2` the buggy value is `1−1.8=−0.8` and the correct value is `1−0.81=0.19`.
4. Check the buggy number by hand: `m₂=0.9·0.1+0.1·1=0.19`, and `0.19/(−0.8)=−0.2375`. That is the printed value.
5. The repair is `b1 ** t`. The repaired line prints `1.0` four times.
6. The lesson for testing: a first step cannot tell `β·t` from `βᵗ`, and it cannot tell a continued state from a restarted one. Test at least two steps.

### Problem 5 (explain aloud)

Explain to a colleague, in under a minute and without formulas on a board, why this ten-bank tanh network with weight standard deviation 0.01 failed to learn useful predictions at the tested rates and budgets, including under Adam.

**Model answer.** "Each bank multiplies the size of what passes through it by about the weight scale times the square root of its width: here one hundredth times four, so one twenty-fifth. After ten banks the activations are around ten to the minus fifteen. The last bank sends tiny, still input-dependent rows. At our rates and budget, output-bias learning dominates and reaches loss 0.80. The reverse pass has the same problem in the other direction: a weight's gradient is the value that arrives from the input side times the adjoint that arrives from the output side, and between them they pass through all ten banks, so every weight gradient is tiny; in our runs ten to the minus thirty-one. Gradient descent multiplies that by the step size and makes tiny weight updates. Adam divides by the typical gradient size, which sounds like a rescue, but the gradient is far below Adam's epsilon, so the division is controlled by epsilon instead of the gradient scale; and when we measured it, the weights drifted toward zero instead of growing. The repair is to choose the starting scale so that the per-bank factor is about one. The tested optimizer did not rescue this start in this run."

### Problem 6 (coding)

Write momentum's velocity recurrence and check three claims by running code: (1) `v_t` equals the weighted sum `Σ_kβ^(t−k)g_k`; (2) a constant gradient `g` gives `v_t=g(1−βᵗ)/(1−β)`, which tends to `g/(1−β)`; (3) a gradient that alternates between `+1` and `−1` gives a velocity whose magnitude tends to `1/(1+β)` for `0≤β<1`.

<!-- run:NN09-25 -->
```python
import numpy as np


def momentum_velocities(gradients, beta):
    """v_t = beta * v_(t-1) + g_t with v_0 = 0; return every v_t."""
    v, out = 0.0, []
    for g in gradients:
        v = beta * v + g
        out.append(v)
    return out


beta = 0.9
rng = np.random.default_rng(0)
gradients = rng.standard_normal(30).tolist()

# Claim 1: v_t equals the weighted sum of all gradients so far, with weights beta^(t-k).
v = momentum_velocities(gradients, beta)
t = len(gradients)
closed_form = sum(beta ** (t - k) * gradients[k - 1] for k in range(1, t + 1))
print("recurrence :", round(v[-1], 10))
print("closed form:", round(closed_form, 10))
print("equal to 12 decimal places:", abs(v[-1] - closed_form) < 1e-12)

# Claim 2: a constant gradient g gives v_t = g (1 - beta^t) / (1 - beta), which tends to g / (1 - beta).
v_const = momentum_velocities([1.0] * 200, beta)
for t in (1, 2, 10, 50, 200):
    print(f"t = {t:<4d} v_t = {v_const[t - 1]:.6f}   formula = {(1 - beta ** t) / (1 - beta):.6f}")
print("limit 1 / (1 - beta) =", round(1 / (1 - beta), 6))

# Claim 3: a gradient that alternates +1, -1 gives a velocity that stays small.
v_alt = momentum_velocities([(-1.0) ** k for k in range(200)], beta)
print("alternating gradient: last two velocities =", round(v_alt[-2], 6), round(v_alt[-1], 6),
      "  1 / (1 + beta) =", round(1 / (1 + beta), 6))

# Sign alone does not fix the factor: compare with plain steps at the same rate.
from fractions import Fraction as F
v = F(0)
for t, g in enumerate((F(1), F(100)), start=1):
    v = F(9, 10) * v + g
    print(f"same-sign step {t}: g = {g}, v = {v}, momentum/plain ratio = {v / g}")
```
<!-- out:NN09-25 -->
```text
recurrence : -1.132048821
closed form: -1.132048821
equal to 12 decimal places: True
t = 1    v_t = 1.000000   formula = 1.000000
t = 2    v_t = 1.900000   formula = 1.900000
t = 10   v_t = 6.513216   formula = 6.513216
t = 50   v_t = 9.948462   formula = 9.948462
t = 200  v_t = 10.000000   formula = 10.000000
limit 1 / (1 - beta) = 10.0
alternating gradient: last two velocities = 0.526316 -0.526316   1 / (1 + beta) = 0.526316
same-sign step 1: g = 1, v = 1, momentum/plain ratio = 1
same-sign step 2: g = 100, v = 1009/10, momentum/plain ratio = 1009/1000
```

**Solution, line by line.**

1. `momentum_velocities` starts with `v = 0.0` and applies `v = beta * v + g` once per gradient, keeping every value.
2. Claim 1: `closed_form` adds `beta ** (t - k) * gradients[k - 1]` for `k` from 1 to `t`. The exponent `t−k` is how many steps ago gradient `k` arrived. The two numbers agree to twelve decimal places.
3. Why: unroll the recurrence. `v₁=g₁`; `v₂=βg₁+g₂`; `v₃=β²g₁+βg₂+g₃`. Each step multiplies every earlier term by `β` and adds the new gradient.
4. Claim 2: with `g_k=1` the sum is `1+β+…+β^(t−1)=(1−βᵗ)/(1−β)`, a geometric series. The table shows 1, 1.9, 6.513216, 9.948462, 10 at its printed precision: the velocity approaches `1/(1−0.9)=10`. For a constant nonzero gradient and the same rate, the momentum/plain-step ratio tends to ten; it is not ten at every step.
5. Claim 3: from `v₀=0`, summing the alternating geometric series gives `v_t=[(−1)^(t−1)+βᵗ]/(1+β)`. Thus `v₁=1` and `v₂=−0.1` at `β=0.9`; the transient `βᵗ/(1+β)` tends to zero. In the steady state the velocity alternates between `+c` and `−c`. Put `v_t=c` after a gradient `+1`: `c=β·(−c)+1`, so `c(1+β)=1` and `c=1/(1+β)≈0.526316`. The printed velocities are `0.526316` and `−0.526316`.
6. Reading: with `β=0.9` and zero initial velocity, a constant nonzero gradient gives a momentum/plain-step ratio that tends to 10. Equal-magnitude alternating gradients give a magnitude ratio that tends to `1/1.9≈0.526316`. Sign alone gives neither factor. For `g₁=1`, `g₂=100`, the recurrence gives `v₁=1` and `v₂=0.9·1+100=100.9`, so the second ratio is `100.9/100=1.009`. The factors describe those prescribed gradient sequences; an optimizer’s path changes its later gradients. The second table of NN09-11 separately measures the benefit on one quadratic at its stated settings.

### Problem 7 (connects to machine learning)

The Transformer of this project is trained with Adam at `β₁=0.9`, `β₂=0.98`, `ε=10⁻⁹`, and the learning rate `d_model^(−0.5)·min(step^(−0.5), step·warmup^(−1.5))` with `d_model=512` and `warmup=4000`. (a) How far does each parameter move at step 1? (b) How far would it move if the bias correction were left out? (c) For which gradient sizes does `ε` change the first step?

**Solution.**

1. Learning rate at step 1: `min(1, 1·4000^(−1.5))=4000^(−1.5)`. `4000^1.5=4000·√4000≈252982`. So the second term is `3.9528·10⁻⁶`.
2. `512^(−0.5)≈0.044194`. Product: `0.044194·3.9528·10⁻⁶≈1.7469·10⁻⁷`.
3. (a) With the correction, the first step is `lr·g/(|g|+ε)`. For `|g|` much larger than `10⁻⁹` this is approximately `lr≈1.75·10⁻⁷` per coordinate, in the direction against the gradient.
4. (b) When `√(1−β₂)|g|≫ε`, the factor without correction is approximately `(1−β₁)/√(1−β₂)=0.1/√0.02≈0.7071`: the step would be `1.24·10⁻⁷`.
5. (c) The step is `lr·|g|/(|g|+ε)`. At `|g|=10⁻⁹` it is `lr/2`. At `|g|=10⁻¹²` it is `lr·10⁻¹²/(1.001·10⁻⁹)≈0.001·lr`. At `|g|=10⁻⁶` it is approximately `0.999·lr`. So `ε` matters for coordinates whose gradients are of size `10⁻⁹` or below.
6. Check by running:

<!-- run:NN09-26 -->
```python
import math


def noam_lr(step, d_model=512, warmup=4000, factor=1.0):
    """Re-typed from code/transformer.py lines 318 to 321."""
    step = max(step, 1)
    return factor * d_model ** -0.5 * min(step ** -0.5, step * warmup ** -1.5)


b1, b2, eps = 0.9, 0.98, 1e-9
for step in (1, 100, 4000, 100000):
    print(f"step {step:<7d} learning rate = {noam_lr(step):.4e}")

lr1 = noam_lr(1)
print("first step with bias correction, |g| = 1:    ", f"{lr1 * 1.0 / (1.0 + eps):.4e}")
print("first step without bias correction, |g| = 1: ", f"{lr1 * (1 - b1) / (math.sqrt(1 - b2) + eps):.4e}")
for g in (1.0, 1e-6, 1e-9, 1e-12):
    step_size = lr1 * g / (g + eps)                 # corrected first step: m_hat = g, sqrt(v_hat) = |g|
    print(f"|g| = {g:<7g} first step / learning rate = {step_size / lr1:.6f}")
```
<!-- out:NN09-26 -->
```text
step 1       learning rate = 1.7469e-07
step 100     learning rate = 1.7469e-05
step 4000    learning rate = 6.9877e-04
step 100000  learning rate = 1.3975e-04
first step with bias correction, |g| = 1:     1.7469e-07
first step without bias correction, |g| = 1:  1.2353e-07
|g| = 1       first step / learning rate = 1.000000
|g| = 1e-06   first step / learning rate = 0.999001
|g| = 1e-09   first step / learning rate = 0.500000
|g| = 1e-12   first step / learning rate = 0.000999

```

7. Reading: warmup makes the first steps tiny (`1.7·10⁻⁷` against a peak of `7.0·10⁻⁴` at step 4000), which reduces early update sizes while the curvature and Adam's averages settle; it does not guarantee stability (section 6). And a parameter whose gradient is below `ε` barely moves under Adam, as the investigation above found at a much larger `ε`.

### Problem 8 (hard: bookkeeping for a different run)

A run has 1000 training rows, batch size 64 and 30 epochs. (a) How many updates per epoch and in total? (b) Where is update 300? (c) How many updates remain? (d) At one fixed `θ`, the 15 full batches of an epoch have mean loss 0.50 each and the short batch has mean loss 2.10. What is the mean loss over all rows, and what would the unweighted mean of batch means report?

**Solution.**

1. `1000÷64`: `64·15=960`, remainder 40. So 15 full batches and one batch of 40 rows: 16 updates per epoch.
2. Total: `16·30=480` updates.
3. `300÷16`: `16·18=288`, remainder 12. So 18 complete epochs and 12 batches into epoch 19.
4. Those 12 batches are full ones: cursor at row `12·64=768` of epoch 19's permutation.
5. Remaining in epoch 19: `16−12=4` (three full batches and the short one). Later epochs: `30−19=11`, with `11·16=176` updates. Remaining: `4+176=180`.
6. Check: `480−300=180`.
7. Mean over rows: `(15·64·0.50+40·2.10)/1000=(480+84)/1000=0.564`.
8. Unweighted mean of the 16 batch means: `(15·0.50+2.10)/16=9.6/16=0.600`.
9. The unweighted version gives the 40-row batch the weight of 64 rows and reports 0.600 instead of 0.564.

## Notebook

The companion notebook is [pqNN09_trainable_deep_dense_networks.ipynb](../../../notebooks/prereq_steps/pqNN09_trainable_deep_dense_networks.ipynb) (source of truth: the `.py` file beside it). It follows this chapter's order: shapes and the forward pass, the loss and `dO`, the reverse pass with an audit, the signal and gradient by bank, slopes and saturation, the three optimizers by hand and on the network, the curvature limit, the learning-rate sweep, the bias correction, continuation, and the repair ladder. Every code cell is preceded by what it does, a line to say aloud and a prediction to write down, and followed by what to notice. Values marked `# <- edit me` are yours to change: the weight scale, the activation, the step size, the optimizer, the seed. It draws this chapter's figures live and ends with five exercises with worked answers that run. It takes well under a minute on a CPU.

## Sources

**Primary sources**

1. Diederik P. Kingma and Jimmy Ba, "Adam: A Method for Stochastic Optimization", arXiv:1412.6980 (ICLR 2015). Abstract: <https://arxiv.org/abs/1412.6980>; full text: <https://arxiv.org/pdf/1412.6980>. Accessed 2026-12-08. Algorithm 1 (the five update lines, the defaults `α=0.001`, `β₁=0.9`, `β₂=0.999`, `ε=10⁻⁸`, epsilon added to the square root); section 2.1 (the two upper bounds on the effective step, `α(1−β₁)/√(1−β₂)` and `α`); section 3 (the bias correction, equation 4: `E[v_t]=E[g_t²]·(1−β₂ᵗ)+ζ`); section 5 (lacking the correction "leads to very large stepsizes and often divergence" when `β₂` is close to 1). Used in section 6 (Say it aloud, Tasks D to G) and in Problems 4 and 7.
2. Xavier Glorot and Yoshua Bengio, "Understanding the difficulty of training deep feedforward neural networks", Proceedings of the Thirteenth International Conference on Artificial Intelligence and Statistics, PMLR 9:249-256, 2010. <https://proceedings.mlr.press/v9/glorot10a.html>. Accessed 2026-12-08. The normalized initialization with weight variance `2/(n_in+n_out)` and the study of saturation at random initialization. Used in sections 1, 3 and 4 (the Xavier scale).
3. Kaiming He, Xiangyu Zhang, Shaoqing Ren and Jian Sun, "Delving Deep into Rectifiers: Surpassing Human-Level Performance on ImageNet Classification", arXiv:1502.01852, 2015. <https://arxiv.org/pdf/1502.01852>. Accessed 2026-12-08. Section 2.2: the condition `(1/2)·n_l·Var[w_l]=1` and the resulting zero-mean Gaussian with standard deviation `√(2/n_l)`. Used in section 4 (Task D, the He scale) and in the ladder.
4. Ilya Sutskever, James Martens, George Dahl and Geoffrey Hinton, "On the importance of initialization and momentum in deep learning", Proceedings of the 30th International Conference on Machine Learning, PMLR 28(3):1139-1147, 2013. <https://proceedings.mlr.press/v28/sutskever13.html>. Accessed 2026-12-08. The abstract states that "poorly initialized networks cannot be trained with momentum" and that well-initialized networks perform markedly worse when momentum is absent or poorly tuned. Used in section 6 (momentum) and section 10 (a good optimizer does not repair a bad start).
5. Jeremy M. Cohen, Simran Kaur, Yuanzhi Li, J. Zico Kolter and Ameet Talwalkar, "Gradient Descent on Neural Networks Typically Occurs at the Edge of Stability", arXiv:2103.00065, 2021. <https://arxiv.org/abs/2103.00065>. Accessed 2026-12-08. The abstract reports that the maximum eigenvalue of the training-loss Hessian hovers just above `2/(step size)` and that the loss "behaves non-monotonically over short timescales, yet consistently decreases over long timescales". This is the published form of what snippet NN09-13 and its figure measure on a small network.
6. Ashish Vaswani and others, "Attention Is All You Need", arXiv:1706.03762, 2017. <https://arxiv.org/pdf/1706.03762>. Accessed 2026-12-08. Section 5.3: Adam with `β₁=0.9`, `β₂=0.98`, `ε=10⁻⁹` and `warmup_steps=4000`. Used in section 6 (Task G) and Problem 7.
7. PyTorch documentation, `torch.optim.SGD` (version 2.15, the version installed here). <https://docs.pytorch.org/docs/2.15/generated/torch.optim.SGD.html>. Accessed 2026-12-08. The note that PyTorch's momentum is `v=μ·v+g`, `p=p−lr·v`, and that this "subtly differs from Sutskever et al.", who put the learning rate inside the velocity. Used in section 6 (the momentum convention).
8. NumPy v2.5 manual, `numpy.random.Generator.standard_normal`. <https://numpy.org/doc/stable/reference/random/generated/numpy.random.Generator.standard_normal.html>. Accessed 2026-12-08. "Draw samples from a standard Normal distribution (mean=0, stdev=1)", and scaling by `sigma` for another standard deviation. Used wherever starting weights are drawn.
9. Python 3.13 documentation, `fractions`. <https://docs.python.org/3.13/library/fractions.html>. Accessed 2026-12-08. "The fractions module provides support for rational number arithmetic." Used in the exact hand checks.

10. NumPy v2.5 manual, [`numpy.linalg.eigh`](https://numpy.org/doc/2.5/reference/generated/numpy.linalg.eigh.html). Opened 2026-12-08: “The eigenvalues in ascending order”. This is why NN09-13 takes the last projected eigenvalue, not the one largest in absolute value.
11. NumPy v2.5 manual, [`Generator`](https://numpy.org/doc/stable/reference/random/generator.html). Opened 2026-12-08: “does not provide a version compatibility guarantee”. Used to scope the seed discussion after NN09-13.
12. NumPy v2.5 manual, [`numpy.finfo`](https://numpy.org/doc/2.5/reference/generated/numpy.finfo.html). Opened 2026-12-08: “`smallest_normal` is not actually the smallest positive representable value”. Used in section 2’s underflow explanation.

13. Python 3.13 documentation, [`hashlib`](https://docs.python.org/3.13/library/hashlib.html). Opened 2026-12-08: "Return the digest of the data passed to the update() method so far." Used in section 5 to explain a digest computed from encoded configuration/layout data.
14. PyTorch 2.15 documentation, [`CrossEntropyLoss`](https://docs.pytorch.org/docs/2.15/generated/torch.nn.CrossEntropyLoss.html). Opened 2026-12-08: "Probabilities for each class" describes distribution targets; the displayed loss sums target-weighted negative log probabilities. Used in section 2. The particular smoothing distribution and padding mask there come from this repository’s `label_smoothed_loss`, not PyTorch’s built-in smoothing convention.

**Secondary sources to expand with**

- Ian Goodfellow, Yoshua Bengio and Aaron Courville, *Deep Learning* (MIT Press, 2016), chapter 8, "Optimization for Training Deep Models". <https://www.deeplearningbook.org/>. The textbook treatment of momentum, adaptive methods and initialization. (The book's front page and chapter titles were opened; the chapter text itself is cited from its title only.)
- Andrej Karpathy and others, CS231n course notes, "Neural Networks Part 3: Learning and Evaluation". <https://cs231n.github.io/neural-networks-3/>. Gradient checks including the problem of kinks, sanity checks before training, the ratio of update size to weight size, and how to read a loss curve at different learning rates.
- Aston Zhang, Zachary Lipton, Mu Li and Alexander Smola, *Dive into Deep Learning*, the section "Adam and AdamW". <https://d2l.ai/chapter_optimization/adam.html>. A second derivation of the bias correction ("the weights sum to `1−β₂ᵗ` rather than 1") with runnable code.
- Gabriel Goh, "Why Momentum Really Works", Distill, 2017. <https://distill.pub/2017/momentum/>. Interactive plots of momentum on quadratics and the role of the condition number.

**Unverified**

- The claim, common in tutorials, that ReLU "solves" the vanishing-gradient problem is not made in this chapter. What is shown here is narrower: the ReLU slope is 1 on the active side at any scale (measured in snippet NN09-08), and the ladder compares particular configurations at particular rates. It does not isolate activation choice or prove a universal ranking.
- The explanation given in the investigation for why the tiny-start weights shrink under Adam ("the data pulled the weights toward zero") is an interpretation of the measured shrinkage, not a derived result.
