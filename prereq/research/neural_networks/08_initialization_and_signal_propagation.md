# 08 Initialization and signal propagation

<!-- steps-layer: 2026-12-08 -->

This chapter has a step-by-step layer added on 2026-12-08. The original text is unchanged. Each numbered section is followed by a "Step by step" part that slows the section down: how to say each formula aloud, which questions to ask about it, the arithmetic and each derivation by hand with one operation per step, the same thing in Python explained line by line, and a picture. The layer builds five things that the original text states compactly: the second moment of one unit's output as a sum over independent weights, with every assumption named at the step that uses it (section 3), which gives the fan-in rule (section 5); the rules of Glorot and Bengio (2010) and of He and co-authors (2015), with their equations quoted from the papers (sections 5 and 7); the factor of two for the rectifier `max(0, z)`, called ReLU (section 7); the signal watched layer by layer through a 30-layer network, forward (section 7) and backward (section 8), for scales that are too small, correct and too large; and what `torch.nn.Linear` does by default, read from the PyTorch 2.15 source and confirmed by measurement (section 5). The original chapter introduces no ReLU; the layer adds it because the main tutorial and most current networks use it. Run every snippet yourself, and write down your prediction of its output before you run it. Each snippet is complete and runs alone.

This chapter teaches the start state and local sensitivity of a network. Its mathematical teaching and the paper05 scientific first record, tutorial and desktop mechanisms have independent scoped acceptance; canonical textbook publication remains separate. No optimizer implementation, ReLU policy, task-training result or new experiment is introduced here.

## Prerequisites

Use [NN06 array reverse mode](../../research/neural_networks/06_array_reverse_mode.md) for the forward/cache/reverse pattern and [NN07 minibatches and held-out evaluation](../../research/neural_networks/07_minibatches_and_held_out_evaluation.md) for distinguishing a diagnostic from a learning/evaluation claim. Probability prerequisites are [independence](../../lessons/06_probability/052_conditional_probability_bayes_and_independence.md), [expectation](../../lessons/06_probability/054_expectation_and_conditional_expectation.md), [variance and covariance](../../lessons/06_probability/055_variance_covariance_and_correlation.md) and [continuous densities](../../lessons/06_probability/057_continuous_laws_densities_and_transformations.md). The [multivariable chain rule](../../lessons/05_calculus/046_multivariable_chain_rule_and_reverse_mode.md), [array reductions](../../lessons/07_scientific_python/062_broadcasting_reductions_and_matrix_derivatives.md) and [ownership/contracts](../../lessons/07_scientific_python/064_numpy_dtypes_ownership_and_numerical_contracts.md) connect the calculations to code. [Singular-value uncertainty](../../lessons/08_deeper_linear_algebra/069_singular_value_perturbations_and_uncertainty_aware_rank.md) supplies the numerical-rank caveat.

## Learning goals

You should be able to name the probability space behind a variance formula; distinguish an initialized draw from an ensemble; state exactly why identical neurons can remain identical; calculate rectangular forward/reverse squared gains; trace an operating-point change through nonlinear layers; orient a Jacobian and its reverse action; and read within-unit, between-unit and all-seed observations without calling them training success.

## Mental model

A parameter initialization selects a starting map. Its Jacobian selects how small changes move through that map at a particular input. An ensemble calculation summarizes stipulated randomness. A task and optimizer would add further objects and questions. Keep those objects separate.

## Speaking the language

Read the symbols as statements about objects and axes, not as abbreviations to memorize.

| Notation or term | Spoken reading and meaning |
| --- | --- |
| H₀=X, shape (B,n_in) | “H zero equals X”: B example rows, each with n_in incoming coordinates |
| W, b | “Weight bank and bias”: W mixes coordinates; b is reused across all example rows |
| μ_H, q_H, v_H | “Activation mean, second moment and centered variance”: q_H=v_H+μ_H² when the moments exist |
| v_W | “Weight variance”: an initializer-law quantity, not automatically the empirical variance of its draw |
| ensemble / realization | Possible draws under a law / the particular fixed arrays already drawn |
| fan-in / fan-out | Incoming-coordinate count / outgoing-coordinate count; neither counts examples |
| operating point z | The actual preactivation where f′(z) is evaluated |
| δh | “Delta h”: a forward perturbation, not an entrywise loss derivative |
| Jδh / Jᵀq | Forward Jacobian-vector product / column form of a reverse vector-Jacobian product |
| dW_ij=∂Ψ/∂W_ij | “Derivative of scalar Psi with respect to weight i j”: all uses of that shared coordinate contribute |
| within / between | Variation across examples inside each unit / variation of unit means |
| singular value / input nullity | Directional length stretch / number of independent input directions mapped to zero |

In particular, saying “the variance shrank” is incomplete until you name the variable and averaging population. Saying “the gradient is small” must name the scalar objective or probe, parameter or intermediate array, and the norm/reduction used. The reverse seed q in Jᵀq is a vector; q_H is the scalar activation second moment in a different calculation.

## 1. A start state is a concrete array before it is a distribution

A dense hidden layer maps a sample row h to z=hW+b and then to f(z), entry by entry. The weight W has one incoming-coordinate row and one outgoing-coordinate column. A bias b adds a fixed offset to each outgoing coordinate. A hidden neuron, or unit, is one such outgoing coordinate and its incoming column of weights. Initialization means choosing the parameter arrays before any update.

For a batch H with shape (B,n_in), W has shape (n_in,n_out), b has shape (n_out,), and Z/H_next have shape (B,n_out). B counts examples; it is not the number of incoming coordinates. Changing B changes an accumulation over examples. Changing n_in changes how many terms contribute to one unit. Confusing those two sums changes both a moment calculation and a parameter derivative.

A random initializer is a procedure for selecting the array. After it runs, the network has realized numbers; those numbers do not continually redraw during a forward pass. A probability model can describe other possible draws. A pseudorandom generator with a fixed key makes its procedure reproducible, but a collection of different keys is not by itself a proof that mathematical random variables are independent.

The scientific study uses owned float64 arrays, zero biases and distinct declared stream keys. Some cells deliberately share the same base weight array and rescale it, enabling a matched comparison. Those cells are paired observations, not fresh independent samples. The actual code makes this visible in the manual model (not included in public edition) and initialized-cell construction (not included in public edition). Read the model before the optional recording/bootstrap machinery.

**Checkpoint:** for B=64 and a 16→32 layer, say aloud what each axis counts. Predict the shape of the output and of a shared weight gradient. Answer: output 64×32; weight gradient 16×32, with the 64 example contributions accumulated.

### Step by step: one layer, its shapes, and what "initialise" does

**A correction to the text above.** The historical `prereq/staging/paper05_initialization/` source and explorer files named in this chapter are absent from this checkout. Their links remain as historical references. Use the self-contained snippets here and [the paper tutorial](../../documents/05_initialization/TUTORIAL.md) for the calculations; do not treat the missing model or explorer as a required runnable step. Restoring that package is separate from this lesson.

This part slows down the layer formula `z = hW + b`, the shapes of every array, and the difference between an initialiser (a procedure) and the arrays it produced.

**Say it aloud.**

- `z = hW + b`. Symbol by symbol: "z equals h times W, plus b." By meaning: "each output coordinate is a weighted sum of the incoming coordinates, plus that output's bias." Here `h` is a row of `n_in` numbers, `W` has `n_in` rows and `n_out` columns, and `z` is a row of `n_out` numbers.
- `H: (B, n_in)`. "H has shape B by n in": B example rows, each with n-in coordinates.
- `W: (n_in, n_out)`. "W has shape n in by n out": row i holds the weights leaving incoming coordinate i; column j holds the weights entering unit j.
- "Fan-in" is the number of incoming coordinates of a unit, `n_in`. "Fan-out" is the number of units the layer feeds, `n_out`. Neither is the batch size B.
- "Initialisation": choosing the parameter arrays before any update. Say "the weights were drawn once" and not "the weights are random": after the draw they are fixed numbers.

**How to think about it.**

1. What kind of object is `W`? After initialisation: a table of fixed numbers. Before: the result of a procedure that could have produced other tables.
2. What are the two different sums in a layer? The sum over the `n_in` incoming coordinates inside one unit (this is what a variance formula in section 3 counts), and the sum over the B examples when a gradient of a shared parameter is accumulated (section 8). They run over different axes.
3. What is fixed and what varies? During one forward pass the weights are fixed and the examples vary down the rows of `H`. Across hypothetical re-initialisations the weights vary.
4. What does a seed do? It makes the procedure repeatable: the same seed gives the same arrays. It does not make two arrays from two seeds "independent" in the mathematical sense; that is an idealisation.
5. What would break a later calculation? Reading `n_in` off the wrong axis of `W`. Different libraries store `W` in different orientations (the Common mistake below).
6. What is it not saying? Nothing yet about learning. A start state is a map; whether training from it succeeds is a separate question with its own experiment.

**By hand, every step.**

Task A: one row through one layer. Let `h = (1, 2)`, so `n_in = 2`. Let `W` have rows `(1, 0, −1)` and `(2, 1, 0)`, so `n_out = 3`, and `b = (0, 1, 0)`.

1. Output coordinate 1: column 1 of `W` is `(1, 2)`. `1·1 + 2·2 = 5`. Add `b₁ = 0`: `z₁ = 5`.
2. Output coordinate 2: column 2 is `(0, 1)`. `1·0 + 2·1 = 2`. Add `b₂ = 1`: `z₂ = 3`.
3. Output coordinate 3: column 3 is `(−1, 0)`. `1·(−1) + 2·0 = −1`. Add `b₃ = 0`: `z₃ = −1`.
4. `z = (5, 3, −1)`: three numbers, one per unit.
5. Each `zⱼ` was a sum of `n_in = 2` products. With `n_in = 256` it would be a sum of 256 products. This is the count that matters for the size of `z`.

Task B: the shapes of the section's checkpoint, `B = 64` and a 16→32 layer.

1. `H` has shape `(64, 16)`: 64 examples, 16 incoming coordinates.
2. `W` has shape `(16, 32)`; `b` has shape `(32,)`.
3. `HW`: shapes `(64, 16)` times `(16, 32)`. The inner sizes, 16 and 16, match; the result has the outer sizes: `(64, 32)`. (Matrix product, lesson 023.)
4. Adding `b` of shape `(32,)` adds the same 32 numbers to every one of the 64 rows (broadcasting, lesson 062).
5. `Z` and `H_next = f(Z)` have shape `(64, 32)`.
6. The gradient of a scalar with respect to `W` has the shape of `W`: `(16, 32)`. Each of its `16·32 = 512` entries collects contributions from all 64 examples.
7. Number of parameters: `16·32 + 32 = 544`.

**In Python, line by line.**

<!-- run:NN08-01 -->
```python
import numpy as np

h = np.array([1.0, 2.0])
W = np.array([[1.0, 0.0, -1.0],
              [2.0, 1.0, 0.0]])
b = np.array([0.0, 1.0, 0.0])
print("h shape", h.shape, " W shape", W.shape, " b shape", b.shape)
for j in range(W.shape[1]):
    total = 0.0
    for i in range(W.shape[0]):
        total = total + h[i] * W[i, j]
    print(f"unit {j + 1}: weighted sum {total:5.1f}  plus bias {b[j]:3.1f}  = {total + b[j]:5.1f}")
print("h @ W + b =", h @ W + b)

rng_a = np.random.default_rng(7)
rng_b = np.random.default_rng(7)
rng_c = np.random.default_rng(8)
W_a = rng_a.uniform(-0.25, 0.25, (16, 32))
W_b = rng_b.uniform(-0.25, 0.25, (16, 32))
W_c = rng_c.uniform(-0.25, 0.25, (16, 32))
print("same seed, same array:", np.array_equal(W_a, W_b), "  another seed, same array:", np.array_equal(W_a, W_c))

H = np.random.default_rng(0).standard_normal((64, 16))
Z = H @ W_a + np.zeros(32)
print("H", H.shape, " W", W_a.shape, " Z", Z.shape, "  parameters:", W_a.size + 32)
print("W_a[0, :3] before and after a second forward pass:", W_a[0, :3], (H @ W_a).shape, W_a[0, :3])
```

<!-- out:NN08-01 -->
```text
h shape (2,)  W shape (2, 3)  b shape (3,)
unit 1: weighted sum   5.0  plus bias 0.0  =   5.0
unit 2: weighted sum   2.0  plus bias 1.0  =   3.0
unit 3: weighted sum  -1.0  plus bias 0.0  =  -1.0
h @ W + b = [ 5.  3. -1.]
same seed, same array: True   another seed, same array: False
H (64, 16)  W (16, 32)  Z (64, 32)   parameters: 544
W_a[0, :3] before and after a second forward pass: [0.06254773 0.1986069  0.13784285] (64, 32) [0.06254773 0.1986069  0.13784285]
```

- The two nested loops are Task A: `j` runs over the units (columns of `W`), `i` over the incoming coordinates (rows). `total` is the weighted sum for one unit.
- `h @ W + b` does the same in one expression. Say: "h at W plus b."
- `np.random.default_rng(7)` creates a pseudorandom generator from the seed 7. `uniform(-0.25, 0.25, (16, 32))` draws a `16 × 32` table of numbers, each uniformly between −0.25 and 0.25.
- Two generators with the same seed give equal arrays (`True`); another seed gives another array (`False`).
- `Z` has shape `(64, 32)`. The last line prints three weights before and after a forward pass: they are the same numbers. A forward pass does not redraw anything.

**Common mistake.** Assuming every library stores `W` the way this chapter does. This chapter writes `z = hW + b` with `W` of shape `(n_in, n_out)`. PyTorch's `torch.nn.Linear` stores its weight with shape `(out_features, in_features)` and computes `y = xAᵀ + b`:

<!-- run:NN08-02 -->
```python
import torch

layer = torch.nn.Linear(16, 32)
print("torch.nn.Linear(16, 32).weight.shape:", tuple(layer.weight.shape), " bias shape:", tuple(layer.bias.shape))
x = torch.ones(64, 16)
print("output shape:", tuple(layer(x).shape))
by_hand = x @ layer.weight.T + layer.bias
print("x @ weight.T + bias equals layer(x):", torch.allclose(by_hand, layer(x)))
print("fan-in in PyTorch's layout: weight.shape[1] =", layer.weight.shape[1],
      "  fan-in in this chapter's layout: W.shape[0] =", layer.weight.T.shape[0])
```

<!-- out:NN08-02 -->
```text
torch.nn.Linear(16, 32).weight.shape: (32, 16)  bias shape: (32,)
output shape: (64, 32)
x @ weight.T + bias equals layer(x): True
fan-in in PyTorch's layout: weight.shape[1] = 16   fan-in in this chapter's layout: W.shape[0] = 16
```

The weight's shape is `(32, 16)`: outgoing first. The same layer in this chapter's notation is the transpose. How to notice: print the shape and say which axis counts incoming coordinates before computing any "fan-in". The repair: name the convention at the top of your code, and compute fan-in from the axis that counts incoming coordinates (`weight.shape[1]` in PyTorch, `W.shape[0]` here). Reading fan-in from the wrong axis gives the wrong scale for every layer whose two widths differ.

**Why a researcher cares.** Every initialisation rule in this chapter is a statement about a count of coordinates, so it is only as right as your reading of the shapes. In `code/transformer.py`, lines 294–298 redraw parameters with more than one axis: names containing `lut` use `normal_(mean=0, std=D**−0.5)`, and the others use `xavier_uniform_`; [the line-by-line walk-through, part 5](../../../tutorial/00_transformer_line_by_line_5_decoder_and_full_model.md) prints which of the model's 45 tensors are redrawn (19) and which are left alone (26), and shows the error that the rule raises for a one-axis tensor: "Fan in and fan out can not be computed for tensor with fewer than 2 dimensions".

## 2. Random-variable moments and empirical moments share arithmetic, not a claim

For a scalar random variable X with finite first and second moments, write μ=E[X], q=E[X²] and v=E[(X−μ)²]. The existence of those moments is a premise of the identities here; all local finite laws satisfy it. Expectation averages over its declared probability law. Expanding the square gives v=q−μ². The second moment q measures squared distance from zero; centered variance v measures squared distance from the mean. RMS is √q, while standard deviation is √v.

For observed numbers x_1,…,x_m, this chapter’s empirical mean/q/v use the same formulas with a finite average and divisor m. That describes the recorded values. A sample-variance divisor m−1 answers an estimation question requiring an additional sampling model. An empirical average does not automatically equal an ensemble expectation.

Use v_W for weight variance, q_H for activation second moment, v_H for centered activation variance, and r_G=E[G²] for a reverse coordinate’s second moment. A centered reverse coordinate has variance r_G; an arbitrary noncentered one does not. These names prevent “variance” from changing meaning halfway through a recurrence.

**Worked finite law:** X=1+S where S is equally likely −1 or +1. Thus X is 0 or 2: μ=1, q=2 and v=1. Centering gives S, with μ=0, q=v=1. The centered spread stays one, but the second moment halves. In a fixed linear map this changes an offset. In a newly sampled weight ensemble it can change the output’s squared size too.

### Step by step: mean, second moment, variance, and which average is meant

This part slows down the three numbers `μ`, `q`, `v`, the identity `v = q − μ²`, and the difference between a moment of a probability law and the same arithmetic done on recorded numbers.

**Say it aloud.**

- `μ = E[X]`. "Mu equals the expectation of X": the probability-weighted average value.
- `q = E[X²]`. "q equals the expectation of X squared": the **second moment**, the average squared distance from zero.
- `v = E[(X−μ)²]`. "v equals the expectation of X minus mu, squared": the **variance**, the average squared distance from the mean.
- `v = q − μ²`. "v equals q minus mu squared." By meaning: "spread around the mean equals size around zero, minus the square of the offset."
- "RMS", read letter by letter, is "root mean square": `√q`. "Standard deviation" is `√v`. They are equal only when the mean is zero.
- Do not say "the variance" for `q`. A layer's output can have a large second moment and zero variance (a constant offset).

**How to think about it.**

1. What kind of object is each? A number, for a given probability law (or a given list of data).
2. Which average? An expectation averages over a declared law. An empirical mean averages over the numbers you have. The formulas look the same; the claims differ.
3. Which divisor? This chapter divides by m, the number of recorded values: it describes those values. The divisor `m − 1` belongs to a different job, estimating a law's variance from a sample (lesson 055).
4. Why does the chapter track `q` and not only `v`? Because the output of a freshly initialised layer depends on the input's second moment (section 3), and activations such as the sigmoid and ReLU produce outputs whose mean is not zero.
5. What is it not saying? An empirical moment of one draw is not the ensemble moment. Section 3 makes the difference concrete.

**By hand, every step.**

Task A: derive `v = q − μ²`.

1. `(X − μ)² = X² − 2μX + μ²`. (Square of a difference, lesson 007.)
2. `E[(X−μ)²] = E[X²] − 2μE[X] + μ²`. (Linearity of expectation, lesson 054; `μ` is a constant.)
3. `E[X] = μ`, so the middle term is `−2μ·μ = −2μ²`.
4. `v = q − 2μ² + μ² = q − μ²`.

Task B: the section's finite law, `X = 1 + S` with `S` equal to −1 or +1 with probability 1/2 each.

1. Values of `X`: `1 − 1 = 0` and `1 + 1 = 2`, each with probability 1/2.
2. `μ = ½·0 + ½·2 = 1`.
3. `q = ½·0² + ½·2² = 0 + 2 = 2`.
4. `v = q − μ² = 2 − 1 = 1`. Check from the definition: `½(0−1)² + ½(2−1)² = ½ + ½ = 1`.
5. RMS `= √2 ≈ 1.414`; standard deviation `= √1 = 1`.
6. Centre it: `X − μ = S`, with values −1 and 1. `μ = 0`, `q = ½·1 + ½·1 = 1`, `v = 1`.
7. Centering left `v` at 1 and halved `q` from 2 to 1.

Task C: the same arithmetic on recorded numbers 1, 2, 3, 6 (m = 4).

1. Mean: `(1 + 2 + 3 + 6)/4 = 12/4 = 3`.
2. Second moment: `(1 + 4 + 9 + 36)/4 = 50/4 = 12.5`.
3. Variance with divisor m: `12.5 − 3² = 3.5`.
4. Check from deviations `−2, −1, 0, 3`: squares `4, 1, 0, 9`, sum 14, `14/4 = 3.5`.
5. With divisor `m − 1`: `14/3 ≈ 4.667`. A different number, for a different question.

**In Python, line by line.**

<!-- run:NN08-03 -->
```python
from fractions import Fraction

import numpy as np


def moments(values, probabilities):
    mu = sum(p * x for x, p in zip(values, probabilities))
    q = sum(p * x * x for x, p in zip(values, probabilities))
    return mu, q, q - mu * mu


half = Fraction(1, 2)
print("X in {0, 2}:   mu, q, v =", moments([0, 2], [half, half]))
print("S in {-1, 1}:  mu, q, v =", moments([-1, 1], [half, half]))

data = np.array([1.0, 2.0, 3.0, 6.0])
mu = data.mean()
q = (data ** 2).mean()
print("data:", data, " mean", mu, " second moment", q, " q - mu^2 =", q - mu ** 2)
print("np.var(data) =", np.var(data), "  np.var(data, ddof=1) =", round(np.var(data, ddof=1), 6))
print("RMS =", round(float(np.sqrt(q)), 6), "  standard deviation =", round(float(np.std(data)), 6))
```

<!-- out:NN08-03 -->
```text
X in {0, 2}:   mu, q, v = (Fraction(1, 1), Fraction(2, 1), Fraction(1, 1))
S in {-1, 1}:  mu, q, v = (Fraction(0, 1), Fraction(1, 1), Fraction(1, 1))
data: [1. 2. 3. 6.]  mean 3.0  second moment 12.5  q - mu^2 = 3.5
np.var(data) = 3.5   np.var(data, ddof=1) = 4.666667
RMS = 3.535534   standard deviation = 1.870829
```

- `moments` takes a list of values and their probabilities and returns `(μ, q, v)`, computing `v` as `q − μ²`. With `Fraction` probabilities the results are exact.
- The first two prints are Task B: `(1, 2, 1)` and `(0, 1, 1)`.
- `data.mean()` and `(data ** 2).mean()` are the empirical mean and second moment: Task C.
- `np.var(data)` divides by m by default and returns 3.5. `ddof=1` ("delta degrees of freedom") changes the divisor to `m − 1`.
- RMS is 3.536 and the standard deviation is 1.871: far apart, because the mean, 3, is not zero.

**Common mistake.** Reporting "the standard deviation of the activations" when the code computes an RMS, or the reverse. For activations with a nonzero mean the two differ, as in the last printed line. How to notice: ask whether the mean was subtracted, and over which axis. The repair: name the quantity as the code computes it (`sqrt(mean(x**2))` is an RMS) and keep one name per quantity through a whole calculation.

**Why a researcher cares.** He and co-authors make exactly this distinction when they derive their rule: "It is worth noticing that E[x_l²] ≠ Var[x_l] unless x_l has zero mean. For the ReLU activation, x_l = max(0, y_{l−1}) and thus it does not have zero mean. This will lead to a conclusion different from [7]" (section 2.2 of the paper; [7] is Glorot and Bengio). The factor of two in section 7 exists because of the difference between `q` and `v`. [Lesson 055](../../lessons/06_probability/055_variance_covariance_and_correlation.md) is the course's treatment of variance.

## 3. Fixing weights and sampling weights answer different questions

For fixed weights w and random input vector H with mean vector μ_H and covariance matrix Σ_H, a scalar output is Z=wᵀH+b. Its mean is wᵀμ_H+b. Its centered variance is wᵀΣ_Hw because subtracting the mean removes the constant offset. Off-diagonal covariance terms remain; replacing the quadratic form by a sum of marginal variances requires a reason.

Now choose centered random weights W_i with E[W_iW_k]=0 for i≠k, variance v_W, independently of the entire input vector. With zero bias, expanding Z² gives

```text
E[Z²] = Σ_i E[W_i²H_i²] + Σ_{i≠k} E[W_iW_kH_iH_k]
       = v_W Σ_i E[H_i²].
```

The weight/input independence separates their expectations. The centered uncorrelated weights erase the off-diagonal weight factors. Mutual independence among input coordinates is sufficient in many simple models, but it is not needed for this particular cross-term cancellation. Inputs can be correlated while independent centered weight coordinates still erase the ensemble cross expectation. A fixed realized w does not enjoy that cancellation merely because its initializer did.

If every input coordinate has centered variance v_H and mean μ, its second moment is v_H+μ². The output ensemble second moment is therefore n_in v_W(v_H+μ²), not n_in v_Wv_H. A statement that ignores μ² has assumed centering or omitted a term.

**Worked four-outcome comparison:** take H∈{0,2} and W∈{−1/2,+1/2}, independent and equally likely. The four products WH are 0, −1, 0, +1. The ensemble mean is zero and variance/second moment are 1/2. Fix W=+1/2 instead. Across data, WH∈{0,1}, with mean 1/2 and centered variance 1/4. The extra ensemble variance comes from the different conditional means of the two weight draws; it is not extra variation within the fixed network’s examples. Both answers are correct for their stated questions.

Use the finite-law mechanism to inspect sharing an input or weight sign. Its printed cross term prevents a marginal-centering assumption from silently becoming an independence assumption.

<div data-initialization-panel="moments"></div>

### Step by step: the second moment of one unit's output, with every assumption named

This is the central derivation of the chapter. It shows that for freshly drawn weights the second moment of one unit's output is `v_W` times the sum of the inputs' second moments. Every assumption is stated before the derivation and named again at the step that uses it. After the derivation, each assumption is removed in turn to see what breaks.

**Say it aloud.**

- `Z = wᵀH + b`. "Z equals w transpose H plus b": one unit's preactivation, a weighted sum of the input coordinates.
- `E[Z²] = Σᵢ E[Wᵢ²Hᵢ²] + Σ_{i≠k} E[WᵢW_kHᵢH_k]`. "The expectation of Z squared equals the sum over i of the expectation of W i squared H i squared, plus the sum over i not equal to k of the expectation of W i W k H i H k." By meaning: "the square of a sum has squared terms and cross terms."
- `E[Z²] = v_W Σᵢ E[Hᵢ²]`. "The expectation of Z squared equals v sub W times the sum over i of the expectation of H i squared." By meaning: "with fresh centred weights, the output's second moment is the weight variance times the total second moment of the inputs."
- `n_in v_W (v_H + μ²)`. "n in, times v W, times the quantity v H plus mu squared."
- "Ensemble": the collection of possible weight draws. "Realisation": the one draw you have. Say "in the ensemble" or "for this draw" with every statement about variance.

**How to think about it.**

1. What is random in this calculation? Both the weights (drawn by the initialiser) and the input (drawn from the data law). The expectation averages over both.
2. What is the question? "Before I draw the weights, how large do I expect the output of one unit to be?" It is a design question: it tells you how to choose `v_W`.
3. What is the other question? "For the weights I have drawn, how does the output vary across data?" The answer is `wᵀΣ_H w`, it depends on the particular `w`, and the input covariances matter.
4. Which assumptions are about the weights and which about the inputs? All the structural ones are about the weights (centred, uncorrelated with each other, independent of the inputs). About the inputs, only finite second moments are needed.
5. What is the smallest example? One weight and one input: the section's four-outcome case.
6. What is it not saying? It does not say that a particular drawn network has this output size, and it does not say the output coordinates are independent of each other.

**By hand, every step.**

First hold the weights fixed, as in the section's opening formula. Write `μᵢ = E[Hᵢ]` and `Σ_H,ik = Cov(Hᵢ, H_k)`.

1. Subtract the output mean: `Z − E[Z] = Σᵢ wᵢ(Hᵢ − μᵢ)`. The constant bias cancels.
2. Square the sum: `(Z − E[Z])² = Σᵢ Σ_k wᵢw_k(Hᵢ − μᵢ)(H_k − μ_k)`. This includes every pair of indices, including equal indices.
3. Take expectations. The weights are constants, so `Var(Z) = Σᵢ Σ_k wᵢw_k E[(Hᵢ − μᵢ)(H_k − μ_k)]`.
4. The expectation in each term is the covariance by definition. Thus `Var(Z) = Σᵢ Σ_k wᵢw_k Cov(Hᵢ, H_k) = wᵀΣ_Hw`.
5. At two inputs this is `w₁² Var(H₁) + 2w₁w₂ Cov(H₁,H₂) + w₂² Var(H₂)`. The off-diagonal terms are the middle term. For `H₁ = H₂ = S`, with S equally likely ±1 and `w = (1,1)`, it gives `1 + 2 + 1 = 4`. Direct check: `Z = 2S` is ±2, with variance 4. Dropping the covariance would give 2.

Now draw the weights as well. The assumptions for the ensemble calculation are:

- (A1) The weights `(W₁,…,W_n)` are independent of the inputs `(H₁,…,H_n)`.
- (A2) Each weight is centred: `E[Wᵢ] = 0`.
- (A3) Different weights are uncorrelated: `E[WᵢW_k] = 0` for `i ≠ k`. (This holds when the weights are drawn independently of each other and (A2) holds, because then `E[WᵢW_k] = E[Wᵢ]E[W_k] = 0`.)
- (A4) Each weight has the same second moment: `E[Wᵢ²] = v_W`. With (A2) this is the weight's variance.
- (A5) The inputs have finite second moments `E[Hᵢ²]`.
- The bias is zero.
- Not assumed: that the inputs are independent of each other, or centred.

What is to be shown: `E[Z²] = v_W·(E[H₁²] + ⋯ + E[H_n²])`, and `E[Z] = 0`.

First with `n = 2`, so that every term can be seen.

1. `Z = W₁H₁ + W₂H₂`. (Definition, zero bias.)
2. `Z² = W₁²H₁² + 2W₁W₂H₁H₂ + W₂²H₂²`. (Square of a sum: `(a+b)² = a² + 2ab + b²`.)
3. `E[Z²] = E[W₁²H₁²] + 2E[W₁W₂H₁H₂] + E[W₂²H₂²]`. (Linearity of expectation. No independence is needed for this step.)
4. `E[W₁²H₁²] = E[W₁²]·E[H₁²]`. (Uses A1. `W₁²` is computed from the weights and `H₁²` from the inputs; functions of independent quantities are independent; the expectation of a product of independent quantities is the product of the expectations, lesson 054.)
5. `E[W₁²] = v_W`, so `E[W₁²H₁²] = v_W E[H₁²]`. (Uses A4.) In the same way `E[W₂²H₂²] = v_W E[H₂²]`.
6. `E[W₁W₂H₁H₂] = E[W₁W₂]·E[H₁H₂]`. (Uses A1 again: `W₁W₂` is computed from the weights, `H₁H₂` from the inputs.)
7. `E[W₁W₂] = 0`. (Uses A3.) So the cross term is `0·E[H₁H₂] = 0`, whatever `E[H₁H₂]` is. This is the step where correlation between the inputs stops mattering.
8. `E[Z²] = v_W E[H₁²] + 0 + v_W E[H₂²] = v_W·(E[H₁²] + E[H₂²])`.
9. The mean: `E[Z] = E[W₁H₁] + E[W₂H₂] = E[W₁]E[H₁] + E[W₂]E[H₂] = 0·E[H₁] + 0·E[H₂] = 0`. (Linearity; A1; A2.)
10. So `Var(Z) = E[Z²] − (E[Z])² = E[Z²]`: for the ensemble, the variance and the second moment of `Z` coincide.

For general `n` the same steps apply: the square of a sum of n terms has n squared terms and `n(n−1)` cross terms; each squared term gives `v_W E[Hᵢ²]` (steps 4 and 5); each cross term is zero (steps 6 and 7). Hence

```text
E[Z²] = v_W · Σᵢ E[Hᵢ²].
```

If every input coordinate has the same second moment `q_H`, the sum is `n·q_H`:

```text
E[Z²] = n_in · v_W · q_H.
```

If every input coordinate has variance `v_H` and mean `μ`, then `q_H = v_H + μ²` (section 2), and `E[Z²] = n_in v_W (v_H + μ²)`.

The **fan-in rule** follows by asking that the output coordinate has the same second moment as an input coordinate: `n_in v_W q_H = q_H`, that is `n_in · v_W = 1`, or `v_W = 1/n_in`. A unit with 100 inputs needs weights with variance `1/100` (standard deviation 0.1); a unit with 10,000 inputs needs standard deviation 0.01. Section 5 states the published rules built on this.

Check with the section's four-outcome example (`n = 1`): `W` is −1/2 or +1/2, so `v_W = 1/4`; `H` is 0 or 2, so `E[H²] = 2`. Formula: `(1/4)·2 = 1/2`. Direct: the products are 0, −1, 0, 1, with squares 0, 1, 0, 1 and mean `2/4 = 1/2`. The same.

What breaks when an assumption is dropped. Keep `n = 2` and inputs `H₁ = H₂ = H` with `H` equal to 0 or 2 (two fully dependent input coordinates, each with `E[H²] = 2`).

- All assumptions hold (`W₁`, `W₂` independent, each ±1/2): formula `(1/4)(2 + 2) = 1`. The enumeration in the snippet gives 1, although the inputs are as dependent as two coordinates can be.
- Drop A3 by sharing one weight, `W₁ = W₂ = W`: `Z = W·2H`, `E[Z²] = E[W²]·4E[H²] = (1/4)·8 = 2`. The formula would say 1. The cross term `2E[W₁W₂]E[H₁H₂] = 2·(1/4)·2 = 1` is the difference.
- Drop A2 by using weights that are 0 or 1 (mean 1/2, second moment 1/2): `E[W₁W₂] = E[W₁]E[W₂] = 1/4 ≠ 0`. The cross term is `2·(1/4)·2 = 1`, and `E[Z²] = (1/2)(2+2) + 1 = 3`. The formula with `v_W` replaced by `E[W²] = 1/2` would say 2.
- Drop A1: an input-dependent sign with fixed magnitude `|W| = 1/2` does not break step 4, because `W² = 1/4` is constant. To break it, take one input `H` equally likely to be −2, −1, 1 or 2 and set `W = H`. Both second moments are `5/2`, but `E[W²H²] = (16 + 1 + 1 + 16)/4 = 17/2`, whereas `E[W²]E[H²] = 25/4`. The two differ. After training, weight/data independence is no longer assured, so the initialisation argument needs to be checked again.

**In Python, line by line.** The three cases above by exact enumeration.

<!-- run:NN08-04 -->
```python
from fractions import Fraction
from itertools import product

half = Fraction(1, 2)
inputs = [((0, 0), half), ((2, 2), half)]          # H1 = H2: fully dependent input coordinates


def second_moment(weight_law):
    total = Fraction(0)
    for (w1, w2), p_w in weight_law:
        for (h1, h2), p_h in inputs:
            z = w1 * h1 + w2 * h2
            total += p_w * p_h * z * z
    return total


quarter = Fraction(1, 4)
independent_centred = [((a, b), quarter) for a, b in product([-half, half], repeat=2)]
shared = [((a, a), half) for a in (-half, half)]
not_centred = [((a, b), quarter) for a, b in product([Fraction(0), Fraction(1)], repeat=2)]

print("E[H1^2] + E[H2^2] =", sum(p * (h1 * h1 + h2 * h2) for (h1, h2), p in inputs))
print("independent centred weights: E[Z^2] =", second_moment(independent_centred), "  formula v_W * 4 =", quarter * 4)
print("one shared weight (A3 dropped): E[Z^2] =", second_moment(shared), "  formula would say", quarter * 4)
print("weights 0 or 1 (A2 dropped):    E[Z^2] =", second_moment(not_centred), "  E[W^2] * 4 =", half * 4)

one_weight = [(Fraction(-1, 2), half), (half, half)]
one_input = [(0, half), (2, half)]
print("four-outcome example: E[(WH)^2] =", sum(pw * ph * (w * h) ** 2 for w, pw in one_weight for h, ph in one_input))
for w, _ in one_weight:
    values = [w * h for h, _ in one_input]
    mean = sum(values) / 2
    print(f"   fixed W = {str(w):>4}: across data, mean {str(mean):>4}, variance {sum((x - mean) ** 2 for x in values) / 2}")
```

<!-- out:NN08-04 -->
```text
E[H1^2] + E[H2^2] = 4
independent centred weights: E[Z^2] = 1   formula v_W * 4 = 1
one shared weight (A3 dropped): E[Z^2] = 2   formula would say 1
weights 0 or 1 (A2 dropped):    E[Z^2] = 3   E[W^2] * 4 = 2
four-outcome example: E[(WH)^2] = 1/2
   fixed W = -1/2: across data, mean -1/2, variance 1/4
   fixed W =  1/2: across data, mean  1/2, variance 1/4
```

- `inputs` is a list of (value pair, probability): the pair is `(0, 0)` or `(2, 2)`, so the two input coordinates are always equal.
- `second_moment` loops over every weight pair and every input pair, multiplies their probabilities (assumption A1: weights independent of inputs), and accumulates `p·z²`.
- `independent_centred` has four equally likely weight pairs with entries ±1/2. `shared` has two pairs whose entries are equal. `not_centred` has entries 0 or 1.
- The three printed second moments are 1, 2 and 3: the formula holds in the first case only.
- The last lines are the section's worked comparison. In the ensemble the second moment is 1/2. For each fixed weight the variance across data is 1/4, and the means are −1/2 and +1/2. The extra 1/4 in the ensemble is the variance of those two conditional means: `1/4 + 1/4 = 1/2`.

Now with many inputs, by sampling. 100 inputs per unit; the inputs are correlated with each other on purpose and, in the second block, not centred.

<!-- run:NN08-05 -->
```python
import numpy as np

rng = np.random.default_rng(0)
n_in, draws = 100, 200000
v_W = 0.02

for mean in (0.0, 1.0):
    shared_part = rng.standard_normal((draws, 1))
    H = mean + 0.6 * shared_part + 0.8 * rng.standard_normal((draws, n_in))
    W = rng.standard_normal((draws, n_in)) * np.sqrt(v_W)
    Z = (W * H).sum(axis=1)
    q_H = (H ** 2).mean()
    print(f"input mean {mean}: correlation between two input coordinates {np.corrcoef(H[:, 0], H[:, 1])[0, 1]:.3f}"
          f"   q_H = {q_H:.4f}")
    print(f"   measured E[Z] = {Z.mean():+.4f}   measured E[Z^2] = {(Z ** 2).mean():.4f}"
          f"   n_in * v_W * q_H = {n_in * v_W * q_H:.4f}   n_in * v_W * v_H = {n_in * v_W * 1.0:.4f}")

w_fixed = rng.standard_normal((3, n_in)) * np.sqrt(v_W)
H = 0.6 * rng.standard_normal((draws, 1)) + 0.8 * rng.standard_normal((draws, n_in))
print("three fixed weight draws, variance of Z across data:", np.round((H @ w_fixed.T).var(axis=0), 3),
      "  ensemble value:", n_in * v_W * 1.0)
```

<!-- out:NN08-05 -->
```text
input mean 0.0: correlation between two input coordinates 0.359   q_H = 1.0006
   measured E[Z] = +0.0002   measured E[Z^2] = 2.0164   n_in * v_W * q_H = 2.0011   n_in * v_W * v_H = 2.0000
input mean 1.0: correlation between two input coordinates 0.357   q_H = 1.9974
   measured E[Z] = +0.0019   measured E[Z^2] = 4.0213   n_in * v_W * q_H = 3.9948   n_in * v_W * v_H = 2.0000
three fixed weight draws, variance of Z across data: [1.701 2.548 1.47 ]   ensemble value: 2.0
```

- `H = mean + 0.6 * shared_part + 0.8 * noise`: every coordinate of a row shares the same `shared_part`, so the coordinates are correlated (0.36), and each has variance `0.36 + 0.64 = 1`.
- `W` has a fresh row of 100 weights for every draw, each with variance `v_W = 0.02`: this samples the ensemble.
- `(W * H).sum(axis=1)` is one output `Z` per draw.
- With mean 0, `q_H ≈ 1` and the measured `E[Z²]` matches `n_in·v_W·q_H = 2`. With mean 1, `q_H ≈ 2` and the measured value matches 4, twice the value that a formula with the variance `v_H` in place of `q_H` would give. That is the section's sentence "a statement that ignores μ² has assumed centering or omitted a term".
- The last line fixes three particular weight vectors and measures the variance of `Z` across data. The three values (1.70, 2.55, 1.47) differ from each other and from the ensemble value 2, because for a fixed `w` the input correlation matters (`wᵀΣ_H w`). Both statements are correct for their own question.

**Picture.**

![Two panels. Left: the second moment of one unit's output against the fan-in n from 4 to 1024 on logarithmic axes, for a fixed weight variance 0.01; round markers (measured) lie on a rising straight line labelled n times v_W times q_H. Right: the same when the weight variance is set to one over n; square markers lie on a flat line at the input second moment 1.](../../figures/NN08_fan_in_rule.png)

Left panel first: the weight variance is held at 0.01 while the number of inputs grows. The measured second moment of the output (round markers) rises in proportion to n, on the line `n·v_W·q_H`: more terms in the sum, larger sum. Right panel: the weight variance is `1/n`. The squares stay on the flat line at 1, the input's second moment. Both axes are logarithmic. Conclude: the size of a unit's output depends on the product `n_in·v_W`, and the fan-in rule holds that product at one.

**Common mistake.** Applying the ensemble formula to one drawn network and expecting equality. The last line of snippet NN08-05 is the mistake's refutation: three drawn weight vectors gave three different variances across data. How to notice: ask which average the formula takes. The repair: state "in expectation over initialisations" with the formula, and measure the drawn network when a statement about that network is wanted.

**Why a researcher cares.** This is the calculation behind both papers that every deep-learning library cites for its initialisers. He and co-authors write it as their equations (6) and (7): "Var[y_l] = n_l Var[w_l x_l]" and, "We let w_l have zero mean. Then the variance of the product of independent variables gives us: Var[y_l] = n_l Var[w_l] E[x_l²]", after stating the assumptions: "We let the initialized elements in W_l be mutually independent and share the same distribution. As in [7], we assume that the elements in x_l are also mutually independent and share the same distribution, and x_l and W_l are independent of each other." The derivation above shows that the independence among the inputs is not needed for the second moment; the independence of the weights from the inputs is. That matters when you reason about a trained network, where the second kind of independence is gone. [The paper tutorial](../../documents/05_initialization/TUTORIAL.md) of this course reads the same equations from both papers.

## 4. Why an identical pair can remain identical

Let two hidden units be h_j=f(x·w_j+b_j), with scalar output o=c_1h_1+c_2h_2. Suppose their incoming weights and biases are equal, their outgoing coefficients are equal, and their update rules and accumulated update states match. For every input, their activations and slopes match. A differentiable scalar loss L(o) gives equal preactivation sensitivities L′(o)c_j f′(z_j), hence equal incoming-weight and bias gradients. The outgoing-coefficient gradients L′(o)h_j also match. Summing over examples preserves equality.

A deterministic gradient-descent step with the same rate therefore preserves the symmetry. Momentum with identical initial velocity and the same recurrence preserves it as well. Different outgoing coefficients, update states, masks or rules can break the hypotheses. Equal incoming weights alone are insufficient. Randomly distinct columns are a common way to avoid this exact equality at the start, but distinction alone does not guarantee favorable scale or successful learning.

**Worked step, with no output bias:** use identity f, scalar x=1, w_1=w_2=1/2, b_1=b_2=1/4 and c_1=c_2=1/5. Both h_j=3/4, output o=3/10, and L=(o−1)²/2=49/200. L′=−7/10. Each incoming weight and bias derivative is −7/50; each outgoing derivative is −21/40. A hypothetical rate-1/10 update gives both w_j=.514, both b_j=.264 and both c_j=.2525. Equality survives. This is a hand derivation of a specified update, not a training implementation or additional principal run.

**Checkpoint:** which equality fails first if c_2 changes to 2/5 while incoming states still match? Output o becomes .45; incoming sensitivities become −.11 and −.22. The incoming update now separates the units. If outgoing coefficients match but initial momentum velocities differ, the update can also separate them despite equal current gradients.

### Step by step: two equal units through one update

This part redoes the section's worked step with every intermediate number, and then runs many steps to see that equality persists and that distinct starting columns end it.

**Say it aloud.**

- `h_j = f(x·w_j + b_j)`. "h sub j equals f of x dot w j plus b j": the activation of hidden unit j.
- `o = c₁h₁ + c₂h₂`. "o equals c one h one plus c two h two": the output, a weighted sum of the two hidden activations.
- `L′(o)c_j f′(z_j)`. "L prime of o, times c j, times f prime of z j": how the loss changes with unit j's preactivation.
- By meaning: "two units that start equal in every respect receive equal gradients, so one update leaves them equal; this repeats forever."
- The usual name for this is the **symmetry problem**, and random initialisation is said to "break the symmetry".

**How to think about it.**

1. What is the claim? An "if … then": if incoming weights, biases, outgoing coefficients and optimiser states of two units are all equal, then they are still equal after one step of the same deterministic update rule.
2. What kind of argument is it? A proof by following the computation: equal inputs to the same function give equal outputs, at each stage of the forward and reverse pass.
3. What is fixed and what varies? The data and the loss are arbitrary. The equality of the two units is the hypothesis.
4. What is the consequence? Two units that stay equal compute the same function: the layer behaves as if it had one unit fewer. Under these matching biases, outgoing coefficients, update states and operations, a layer of equal units behaves as one repeated unit, whatever its width.
5. What would break the symmetry? Any difference in incoming weights, biases, outgoing coefficients, or optimiser state. Random initial weights give such a difference.
6. What is it not saying? Distinct weights do not guarantee good training. They remove this one obstacle.

**By hand, every step.** The section's example: identity activation `f(z) = z` (so `f′ = 1`), input `x = 1`, `w₁ = w₂ = 1/2`, `b₁ = b₂ = 1/4`, `c₁ = c₂ = 1/5`, no output bias, loss `L = (o − 1)²/2`, learning rate `1/10`.

1. Preactivations: `z_j = x·w_j + b_j = 1·(1/2) + 1/4 = 3/4`, for `j = 1` and `j = 2`.
2. Activations: `h_j = f(z_j) = 3/4`.
3. Output: `o = (1/5)(3/4) + (1/5)(3/4) = 3/20 + 3/20 = 6/20 = 3/10`.
4. Loss: `L = (3/10 − 1)²/2 = (−7/10)²/2 = (49/100)/2 = 49/200`.
5. `L′(o) = o − 1 = −7/10`. (Derivative of `(o−1)²/2`.)
6. Outgoing coefficients: `∂L/∂c_j = L′(o)·h_j = (−7/10)(3/4) = −21/40`. (Because `∂o/∂c_j = h_j`.)
7. Hidden activations: `∂L/∂h_j = L′(o)·c_j = (−7/10)(1/5) = −7/50`.
8. Preactivations: `∂L/∂z_j = (∂L/∂h_j)·f′(z_j) = (−7/50)·1 = −7/50`.
9. Incoming weights: `∂L/∂w_j = (∂L/∂z_j)·x = (−7/50)·1 = −7/50`. Biases: `∂L/∂b_j = −7/50`.
10. Update, rate 1/10: `w_j ← 1/2 − (1/10)(−7/50) = 1/2 + 7/500 = 250/500 + 7/500 = 257/500 = 0.514`.
11. `b_j ← 1/4 + 7/500 = 125/500 + 7/500 = 132/500 = 0.264`.
12. `c_j ← 1/5 − (1/10)(−21/40) = 1/5 + 21/400 = 80/400 + 21/400 = 101/400 = 0.2525`.
13. Every step gave the same number for `j = 1` and `j = 2`, because every input to every formula was the same for both. The two units are equal after the update.

The checkpoint's variation, `c₂ = 2/5` with everything else equal:

1. `o = (1/5)(3/4) + (2/5)(3/4) = 3/20 + 6/20 = 9/20 = 0.45`.
2. `L′(o) = 0.45 − 1 = −0.55`.
3. `∂L/∂z₁ = L′(o)·c₁ = −0.55·0.2 = −0.11`. `∂L/∂z₂ = −0.55·0.4 = −0.22`.
4. The incoming gradients now differ, so the incoming weights separate at the first update.

**In Python, line by line.** The training example uses `tanh(z) = (exp(z) − exp(−z))/(exp(z) + exp(−z))`, which maps real inputs into (−1, 1). Its derivative is `1 − tanh(z)²`; if `H = tanh(Z)`, the cached slope is `1 − H*H`. Say: "one minus the activation squared, entry by entry." At zero the activation is zero and the slope is one. Section 7 examines the small slopes at large inputs.

The `train` function uses the mean half-squared loss `L = (1/(2B)) Σ_b (o_b − y_b)²`, where B is the number of example rows and `o = H @ c`. Differentiate one squared term: `∂L/∂o_b = (1/(2B))·2(o_b − y_b) = (o_b − y_b)/B`. Thus `d_o` divides the residual by `len(y)`, which is B. The later parameter gradients sum these already divided contributions; they do not divide by B again.

<!-- run:NN08-06 -->
```python
from fractions import Fraction

import numpy as np

x, target, rate = Fraction(1), Fraction(1), Fraction(1, 10)
w = [Fraction(1, 2), Fraction(1, 2)]
b = [Fraction(1, 4), Fraction(1, 4)]
c = [Fraction(1, 5), Fraction(1, 5)]
h = [x * w[j] + b[j] for j in range(2)]
o = sum(c[j] * h[j] for j in range(2))
d_o = o - target
print("h =", [str(v) for v in h], " o =", o, " loss =", d_o ** 2 / 2, " L'(o) =", d_o)
for j in range(2):
    d_c, d_z = d_o * h[j], d_o * c[j]
    print(f"unit {j + 1}: dL/dc = {d_c}  dL/dw = {d_z * x}  dL/db = {d_z}"
          f"  -> w = {float(w[j] - rate * d_z * x)}  b = {float(b[j] - rate * d_z)}  c = {float(c[j] - rate * d_c)}")


def train(W, b, c, steps=200, rate=0.1):
    X = np.array([[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0]])
    y = np.array([0.0, 1.0, 1.0, 0.0])
    W, b, c = W.copy(), b.copy(), c.copy()
    for _ in range(steps):
        H = np.tanh(X @ W + b)
        d_o = (H @ c - y) / len(y)
        d_Z = np.outer(d_o, c) * (1 - H * H)
        c -= rate * (H.T @ d_o)
        W -= rate * (X.T @ d_Z)
        b -= rate * d_Z.sum(axis=0)
    return W, b, c


W_equal = np.full((2, 4), 0.5)
W_after, b_after, c_after = train(W_equal, np.full(4, 0.25), np.full(4, 0.2))
print("equal start, after 200 steps: columns of W equal:", np.allclose(W_after, W_after[:, :1]),
      "  c equal:", np.allclose(c_after, c_after[0]), "  W column:", np.round(W_after[:, 0], 4))
W_random = np.random.default_rng(0).uniform(-0.5, 0.5, (2, 4))
W_after, b_after, c_after = train(W_random, np.full(4, 0.25), np.full(4, 0.2))
print("random start, after 200 steps: columns of W equal:", np.allclose(W_after, W_after[:, :1]))
print(np.round(W_after, 4))
```

<!-- out:NN08-06 -->
```text
h = ['3/4', '3/4']  o = 3/10  loss = 49/200  L'(o) = -7/10
unit 1: dL/dc = -21/40  dL/dw = -7/50  dL/db = -7/50  -> w = 0.514  b = 0.264  c = 0.2525
unit 2: dL/dc = -21/40  dL/dw = -7/50  dL/db = -7/50  -> w = 0.514  b = 0.264  c = 0.2525
equal start, after 200 steps: columns of W equal: True   c equal: True   W column: [0.5937 0.5937]
random start, after 200 steps: columns of W equal: False
[[ 0.5485  0.0243 -0.3848 -0.4007]
 [ 0.4608  0.3123 -0.0525  0.1225]]
```

- The first block is the by-hand step in exact fractions: both units print the same derivatives, `−21/40`, `−7/50`, `−7/50`, and the same updated values `0.514`, `0.264`, `0.2525`.
- `train` runs 200 steps of whole-dataset gradient descent on four XOR rows with a tanh hidden layer of four units and a squared loss. `d_Z = np.outer(d_o, c) * (1 - H * H)` sends the output sensitivity back through the outgoing coefficients and the tanh slope.
- `np.full((2, 4), 0.5)` is a `2 × 4` table filled with 0.5: four hidden units with equal incoming weights.
- `np.allclose(W_after, W_after[:, :1])` compares every column of `W` with the first column. After 200 steps from the equal start the columns are still equal: the four units are one unit, repeated.
- From a random start the four columns are different after training.

**Common mistake.** Initialising all weights to zero "to start neutral". With all weights and biases zero, tanh hidden activations are `tanh(0) = 0`, so the outgoing-coefficient gradients are zero as well. Persistent symmetry also requires matching update states and stochastic operations. Zero weights alone are insufficient: biases 0 and 1 give activations 0 and approximately 0.761594. How to notice: print the columns of a weight matrix after a few steps and see that they are identical. The repair: draw the weights at random (sections 5 and 7 say with which scale); biases may start at zero because the weights already differ.

**Why a researcher cares.** Random initialisation is a common way to avoid identical-unit symmetry. Distinct deterministic parameters can also avoid it: with identity activation, zero biases, `W = I` and input `(1,0)`, the two hidden outputs are 1 and 0. The identical-unit hypothesis already fails without a random draw. In this repository’s Transformer, `code/transformer.py` lines 294–298 use a normal law for embedding tables and Xavier uniform for other matrices. The symmetry argument also applies to attention heads if their incoming parameters, corresponding output-projection blocks, update states and stochastic operations all match. Identical head outputs alone do not imply equal gradients: different output-projection blocks can send different sensitivities backward. When this is forgotten (for example by copying one initialised block into every layer and every head), parts of a model start as exact copies of each other and can stay coupled.

## 5. Convert a bound to variance before selecting a fan rule

A symmetric uniform weight U on [−a,a] has density 1/(2a), mean zero, and

```text
E[U²] = (1/(2a)) ∫_{−a}^{a} u² du = a²/3.
```

The bound a, standard deviation a/√3 and variance a²/3 are three different numbers. Naming an initializer without exposing that conversion hides its scale.

The verified primary paper is [Glorot and Bengio (2010)](https://proceedings.mlr.press/v9/glorot10a.html). The accepted source note (not included in public edition) distinguishes its published calculations and original benchmark study from the local initialization-only recreation. Our two frozen families use the paper-standard bound 1/√n_in, giving v_W=1/(3n_in), and normalized-uniform bound √(6/(n_in+n_out)), giving v_W=2/(n_in+n_out). The calculation itself does not prove that a nonlinear initialized network stays within a near-linear regime.

For independent centered weights, independent of a centered input vector with equal coordinate second moment q_H, one output coordinate has second moment n_in v_W q_H. For a centered output reverse probe Q with equal coordinate second moment r, independent of the weights, one incoming linear adjoint G_i=Σ_jW_ijQ_j has second moment n_out v_Wr. In a nonlinear full reverse pass Q-like intermediates can depend on the weights and derivatives; do not promote this stipulated one-step law to an arbitrary exact recurrence.

The two per-coordinate factors are F=n_in v_W and R=n_out v_W. F=R=1 would require v_W=1/n_in and v_W=1/n_out simultaneously, possible only at equal widths. Normalized uniform is a specified compromise, not a proof that both gains are one or a universal optimization winner.

### Step by step: from a bound to a variance, the two published rules, and what PyTorch does by default

This part computes the variance of a uniform weight by hand, derives the backward factor with the same steps as the forward one, states the rules of Glorot and Bengio and of He and co-authors with the papers' own equations, and reads and measures the default of `torch.nn.Linear`.

**Say it aloud.**

- `U ~ U[−a, a]`. "U is uniform on the interval from minus a to a": every value in the interval is equally likely; `a` is the **bound**.
- `E[U²] = a²/3`. "The expectation of U squared equals a squared over three." The standard deviation is "a over root three", about `0.577a`.
- `F = n_in · v_W`. "F equals n in times v W": the forward factor for one coordinate's second moment.
- `R = n_out · v_W`. "R equals n out times v W": the backward factor for one coordinate of the sensitivity.
- `v_W = 2/(n_in + n_out)`. "v W equals two over the sum of n in and n out": Glorot and Bengio's compromise. People say "Glorot initialisation" or "Xavier initialisation" (Xavier is Glorot's first name); both mean this rule.
- `std = √(2/n_in)`. "The standard deviation is the square root of two over n in": the rule of He and co-authors. People say "He initialisation" or "Kaiming initialisation" (Kaiming is He's first name).

**How to think about it.**

1. What kind of object is a rule? A function from the layer's shape `(n_in, n_out)` to a weight variance. A distribution (uniform or normal) is a separate choice; the derivation of section 3 uses only the variance.
2. Which three numbers describe a uniform initialiser? The bound `a`, the standard deviation `a/√3`, the variance `a²/3`. Ask which of the three a formula or a function argument means.
3. What does each rule try to keep constant? The fan-in rule keeps the forward second moment (`F = 1`). The fan-out rule keeps the backward one (`R = 1`). Glorot's rule takes the variance halfway between, in the sense of averaging the two fans. He's rule is the fan-in rule with a factor of two for ReLU (section 7).
4. When do the forward and backward conditions agree? Only when `n_in = n_out`.
5. What does a rule not promise? That training works. The derivation assumes fresh weights and, for Glorot's, an activation that acts like the identity near zero.
6. What is a library's default? Whatever its source says. Read it; do not assume it is one of the named rules.

**By hand, every step.**

Task A: the variance of a uniform weight on `[−a, a]`.

1. The density is constant on an interval of length `2a` and must integrate to 1, so its height is `1/(2a)`.
2. The mean is 0: the density is symmetric about 0, so the positive and negative halves of `∫ u·(1/(2a)) du` cancel.
3. `E[U²] = ∫_{−a}^{a} u² · (1/(2a)) du`. (Definition of an expectation with a density, lesson 057.)
4. An antiderivative of `u²` is `u³/3`. (Lesson 044.)
5. Evaluate between the limits: `a³/3 − (−a)³/3 = a³/3 + a³/3 = 2a³/3`.
6. Multiply by the height: `(1/(2a)) · (2a³/3) = a²/3`.
7. The mean is 0, so the variance equals the second moment: `v_W = a²/3`. Standard deviation: `a/√3`.
8. The other direction: for a wanted variance `v`, the bound is `a = √(3v)`.

Task B: the backward factor. One step of the reverse pass through the linear part of a layer is `Gᵢ = Σⱼ Wᵢⱼ Qⱼ`: the sensitivity of input coordinate `i` collects, over the `n_out` units `j` that coordinate `i` feeds, the unit's sensitivity `Qⱼ` times the connecting weight.

1. This is a sum of `n_out` products of a weight and a sensitivity: the same form as `Z = Σᵢ WᵢHᵢ` in section 3, with `n_out` terms in place of `n_in`.
2. Assume the weights are centred, uncorrelated with each other, with variance `v_W`, and independent of the vector `Q`; and each `Qⱼ` has second moment `r`.
3. The same ten steps as in section 3 give `E[Gᵢ²] = v_W · Σⱼ E[Qⱼ²] = n_out · v_W · r`.
4. So the backward factor is `R = n_out · v_W`.
5. Caution, stated in the section: in a real reverse pass `Q` was itself computed from weights and from derivatives of the forward pass. The independence in step 2 is a modelling assumption there, not a fact. Section 8 measures how well it does.

Task C: the three rules for one layer with `n_in = 300` and `n_out = 100`.

1. Fan-in rule: `v_W = 1/300 ≈ 0.003333`. `F = 300/300 = 1`. `R = 100/300 = 1/3`.
2. Fan-out rule: `v_W = 1/100 = 0.01`. `F = 300/100 = 3`. `R = 1`.
3. Both `F = 1` and `R = 1` would need `v_W = 1/300` and `v_W = 1/100` at once: impossible.
4. Glorot: `v_W = 2/(300 + 100) = 2/400 = 0.005`. `F = 300·0.005 = 1.5`. `R = 100·0.005 = 0.5`. Neither is one; they lie on either side of one.
5. Glorot as a uniform bound: `a = √(3v_W) = √(0.015) ≈ 0.12247`. The same as `√(6/(300+100)) = √0.015`.
6. Glorot as a normal standard deviation: `√0.005 ≈ 0.07071`.
7. He (for ReLU): `v_W = 2/300 ≈ 0.006667`; standard deviation `√(2/300) ≈ 0.08165`; as a uniform bound `√(3·2/300) = √0.02 ≈ 0.14142`.
8. The older heuristic that Glorot and Bengio call the standard initialisation, bound `1/√n_in`: `a = 1/√300 ≈ 0.05774`, `v_W = a²/3 = 1/900 ≈ 0.001111`, `F = 300/900 = 1/3`.

**The rules as the papers state them.** Glorot and Bengio (2010) work in "the linear regime at the initialization", with weights "initialized independently" and input features whose "variances are the same". For the forward pass they ask for their equation (10), and for the backward pass their equation (11):

```text
(10)   n_i Var[W^i] = 1            (11)   n_{i+1} Var[W^i] = 1
```

where `n_i` is the size of layer i, so `n_i` is the fan-in and `n_{i+1}` the fan-out of the weights `W^i`. As a compromise between the two constraints, their equation (12) is

```text
(12)   Var[W^i] = 2 / (n_i + n_{i+1})
```

and the uniform distribution with this variance is their equation (16), which they name the "normalized initialization":

```text
(16)   W ~ U[ −√6 / √(n_j + n_{j+1}),  √6 / √(n_j + n_{j+1}) ]
```

Their equation (1) is the heuristic they compare against, `W_ij ~ U[−1/√n, 1/√n]` with n the size of the previous layer, and their equation (15) records what it gives: `n Var[W] = 1/3`. That is Task C, step 8.

He and co-authors (2015) redo the forward calculation for ReLU (section 7 derives it) and arrive at their equation (10):

```text
(10)   ½ n_l Var[w_l] = 1,   ∀l
```

"This leads to a zero-mean Gaussian distribution whose standard deviation (std) is √(2/n_l)", with the biases set to zero. For the backward pass they get their equation (14), `½ n̂_l Var[w_l] = 1`, with `n̂_l` the fan-out count, and they remark that "it is sufficient to use either Eqn.(14) or Eqn.(10) alone".

**In Python, line by line.** First the integral and a sample.

<!-- run:NN08-07 -->
```python
import numpy as np
import sympy as sp

a, u = sp.symbols("a u", positive=True)
density = 1 / (2 * a)
print("integral of the density:", sp.integrate(density, (u, -a, a)))
print("mean:", sp.integrate(u * density, (u, -a, a)), "  second moment:", sp.integrate(u ** 2 * density, (u, -a, a)))

rng = np.random.default_rng(0)
for bound in (0.5, 0.25):
    sample = rng.uniform(-bound, bound, 1_000_000)
    print(f"bound {bound}: largest |u| {np.abs(sample).max():.4f}  measured variance {sample.var():.6f}"
          f"  a^2/3 = {bound ** 2 / 3:.6f}  measured std {sample.std():.5f}  a/sqrt(3) = {bound / 3 ** 0.5:.5f}")
print("bound for variance 1/8:", round(float(np.sqrt(3 / 8)), 6))
```

<!-- out:NN08-07 -->
```text
integral of the density: 1
mean: 0   second moment: a**2/3
bound 0.5: largest |u| 0.5000  measured variance 0.083401  a^2/3 = 0.083333  measured std 0.28879  a/sqrt(3) = 0.28868
bound 0.25: largest |u| 0.2500  measured variance 0.020826  a^2/3 = 0.020833  measured std 0.14431  a/sqrt(3) = 0.14434
bound for variance 1/8: 0.612372
```

- `sp.symbols("a u", positive=True)` creates the symbols. `sp.integrate(expr, (u, -a, a))` integrates over `u` from `−a` to `a`: the three results are 1, 0 and `a**2/3`, Task A.
- `rng.uniform(-bound, bound, 1_000_000)` draws a million values. The largest sampled magnitude is below the bound and rounds to it at four decimal places; the measured variance is close to `a²/3`. A rounded sample maximum is not an exact distributional bound.
- The last line is the conversion in the other direction, used in the chapter's translation practice: variance 1/8 gives bound `√(3/8) ≈ 0.612372`.

Now the rules for the 300→100 layer, computed from the formulas and measured on PyTorch's initialisers.

<!-- run:NN08-08 -->
```python
import math

import torch

n_in, n_out = 300, 100
rules = {
    "bound 1/sqrt(n_in)": 1 / (3 * n_in),
    "fan-in": 1 / n_in,
    "fan-out": 1 / n_out,
    "Glorot": 2 / (n_in + n_out),
    "He": 2 / n_in,
}
for name, v in rules.items():
    print(f"{name:20s} v_W = {v:.6f}  std = {math.sqrt(v):.5f}  uniform bound = {math.sqrt(3 * v):.5f}"
          f"  F = n_in v_W = {n_in * v:.4f}  R = n_out v_W = {n_out * v:.4f}")

torch.manual_seed(0)
W = torch.empty(n_out, n_in)                       # PyTorch layout: (out, in)
for name, init, kwargs in (
    ("xavier_uniform_", torch.nn.init.xavier_uniform_, {}),
    ("xavier_normal_", torch.nn.init.xavier_normal_, {}),
    ("kaiming_normal_ relu", torch.nn.init.kaiming_normal_, {"nonlinearity": "relu"}),
    ("kaiming_uniform_ relu", torch.nn.init.kaiming_uniform_, {"nonlinearity": "relu"}),
):
    init(W, **kwargs)
    print(f"{name:22s} measured std {W.std(correction=0).item():.5f}  largest |w| {W.abs().max().item():.5f}")
print("gains: tanh", round(torch.nn.init.calculate_gain("tanh"), 4), " relu", round(torch.nn.init.calculate_gain("relu"), 4))
```

<!-- out:NN08-08 -->
```text
bound 1/sqrt(n_in)   v_W = 0.001111  std = 0.03333  uniform bound = 0.05774  F = n_in v_W = 0.3333  R = n_out v_W = 0.1111
fan-in               v_W = 0.003333  std = 0.05774  uniform bound = 0.10000  F = n_in v_W = 1.0000  R = n_out v_W = 0.3333
fan-out              v_W = 0.010000  std = 0.10000  uniform bound = 0.17321  F = n_in v_W = 3.0000  R = n_out v_W = 1.0000
Glorot               v_W = 0.005000  std = 0.07071  uniform bound = 0.12247  F = n_in v_W = 1.5000  R = n_out v_W = 0.5000
He                   v_W = 0.006667  std = 0.08165  uniform bound = 0.14142  F = n_in v_W = 2.0000  R = n_out v_W = 0.6667
xavier_uniform_        measured std 0.07052  largest |w| 0.12247
xavier_normal_         measured std 0.07039  largest |w| 0.32263
kaiming_normal_ relu   measured std 0.08209  largest |w| 0.36072
kaiming_uniform_ relu  measured std 0.08195  largest |w| 0.14142
gains: tanh 1.6667  relu 1.4142

```

- The dictionary `rules` maps a name to a variance; the loop prints the standard deviation `√v`, the uniform bound `√(3v)` and both factors. The rows reproduce Task C.
- All PyTorch `std` and `var` measurements here use `correction=0`: divide by the number of recorded entries, as in section 2. The default is `correction=1`. For [0, 2], the squared deviations sum to 2; the two variances are `2/2 = 1` and `2/1 = 2`.
- `torch.empty(n_out, n_in)` creates an uninitialised tensor in PyTorch's layout. Each `init(W, **kwargs)` fills it in place (the trailing underscore in a PyTorch name means "in place").
- `xavier_uniform_` gives standard deviation about 0.0707 and largest magnitude about 0.1225: Task C, steps 5 and 6. `kaiming_normal_` with `nonlinearity="relu"` gives about 0.0816: step 7. `kaiming_uniform_` gives the same standard deviation with largest magnitude about 0.1414.
- `calculate_gain` returns the factor that PyTorch multiplies the standard deviation by: `√2` for ReLU and `5/3` for tanh. The PyTorch documentation lists these values; `xavier_uniform_` and `kaiming_normal_` are documented as `a = gain × √(6/(fan_in + fan_out))` and `std = gain/√fan_mode`.

**What `torch.nn.Linear` does when you do nothing.** The PyTorch 2.15 documentation of `Linear` says the weight is initialised from `U(−√k, √k)` with `k = 1/in_features`, and the bias from the same interval. The source (`torch/nn/modules/linear.py`, method `reset_parameters`) says how, in a comment and one call:

```text
# Setting a=sqrt(5) in kaiming_uniform is the same as initializing with
# uniform(-1/sqrt(in_features), 1/sqrt(in_features)). For details, see
# https://github.com/pytorch/pytorch/issues/57109
init.kaiming_uniform_(self.weight, a=math.sqrt(5))
```

**A definition before the gain calculation.** A leaky ReLU is `f(z) = z` for `z > 0` and `f(z) = az` for `z ≤ 0`. The parameter a is the slope on the negative-input side; both branches give zero at zero. Here a names a slope, not the uniform bound used earlier. For example, at `a = 1/4`, input −2 gives −1/2 and input 2 gives 2. ReLU is the case `a = 0`. This matches the [PyTorch LeakyReLU definition](https://docs.pytorch.org/docs/2.15/generated/torch.nn.LeakyReLU.html).

By hand: `kaiming_uniform_` uses `bound = gain × √(3/fan_in)`, and the gain for its default nonlinearity, leaky ReLU with slope parameter `a`, is `√(2/(1 + a²))`. With `a = √5`: `gain = √(2/6) = √(1/3)`. So `bound = √(1/3) · √(3/fan_in) = 1/√fan_in`. The variance is `bound²/3 = 1/(3·fan_in)`, so `F = n_in · v_W = 1/3`. The default is therefore the older heuristic of Glorot and Bengio's equation (1), not Glorot's rule and not He's rule, although the function that produces it is named after He.

<!-- run:NN08-09 -->
```python
import inspect
import math

import torch

source = inspect.getsource(torch.nn.Linear.reset_parameters)
print([line.strip() for line in source.splitlines() if "kaiming_uniform_" in line and "#" not in line])
print("gain for leaky_relu with a = sqrt(5):", round(torch.nn.init.calculate_gain("leaky_relu", math.sqrt(5)), 6),
      "  sqrt(1/3) =", round(math.sqrt(1 / 3), 6))

torch.manual_seed(0)
for n_in, n_out in ((300, 100), (100, 300), (1024, 1024)):
    layer = torch.nn.Linear(n_in, n_out)
    w, b = layer.weight.detach(), layer.bias.detach()
    print(f"Linear({n_in}, {n_out}): largest |w| {w.abs().max().item():.5f}  1/sqrt(n_in) = {1 / math.sqrt(n_in):.5f}"
          f"  n_in * var(w) = {n_in * w.var(correction=0).item():.4f}  largest |b| {b.abs().max().item():.5f}")
```

<!-- out:NN08-09 -->
```text
['init.kaiming_uniform_(self.weight, a=math.sqrt(5))']
gain for leaky_relu with a = sqrt(5): 0.57735   sqrt(1/3) = 0.57735
Linear(300, 100): largest |w| 0.05773  1/sqrt(n_in) = 0.05774  n_in * var(w) = 0.3315  largest |b| 0.05755
Linear(100, 300): largest |w| 0.10000  1/sqrt(n_in) = 0.10000  n_in * var(w) = 0.3310  largest |b| 0.09967
Linear(1024, 1024): largest |w| 0.03125  1/sqrt(n_in) = 0.03125  n_in * var(w) = 0.3334  largest |b| 0.03116

```

- `inspect.getsource` returns the source text of a function from the installed library. The list comprehension keeps the line that calls `kaiming_uniform_`: the call with `a=math.sqrt(5)` is in the installed code.
- `calculate_gain("leaky_relu", math.sqrt(5))` returns 0.57735, which is `√(1/3)`.
- For each of three shapes the largest weight magnitude is slightly under `1/√n_in`, and `n_in × var(w)` is close to 1/3, whatever `n_out` is: the default looks only at the fan-in. The largest bias magnitude is also slightly under `1/√n_in`.

The weight contribution has forward factor 1/3. Default biases add another term: their bound is `1/√n_in`, so their variance is `1/(3n_in)`. Under the independent centred weight/bias model, `q_Z = q_H/3 + 1/(3n_in)`. At constant width n, symmetric preactivations followed by ReLU give `q_next = q_H/6 + 1/(6n)`. Its fixed point solves `5q/6 = 1/(6n)`, hence `q = 1/(5n)`. At width 256 the ensemble RMS fixed point is `1/√1280 ≈ 0.02795`. Section 7 measures the biased and bias-free cases separately.

**Picture.**

![A flat-topped density of height one half between minus a and a, drawn as a solid line, with a dashed bell-shaped normal density of the same variance. Solid vertical lines mark the bounds minus a and a; dotted vertical lines mark minus a over root three and a over root three, at about 0.577 a.](../../figures/NN08_uniform_bound.png)

The solid flat-topped curve is the uniform density on `[−a, a]`; the horizontal axis is the weight value in units of `a`, the vertical axis the density. The solid vertical lines are the bounds. The dotted lines are one standard deviation, `a/√3 ≈ 0.577a`, well inside the bounds. The dashed curve is the normal density with the same variance: it is higher in the middle and has tails beyond the bounds. Conclude: two initialisers with the same variance give the same second-moment calculation, and "0.1" as a bound is a different initialiser from "0.1" as a standard deviation (the variances differ by a factor of three).

**Common mistake.** Passing a bound where a standard deviation is meant. "Initialise with scale `1/√n`" is ambiguous: as a normal standard deviation it gives `F = 1`; as a uniform bound it gives `F = 1/3`. Thirty layers later the two differ by a factor `(1/3)^15 ≈ 7·10⁻⁸` in RMS. How to notice: measure `n_in × var(W)` on the drawn array, as snippet NN08-09 does. The repair: convert every rule to a variance first (the section's title), then to whichever parameter the function takes.

**Why a researcher cares.** The line `nn.init.xavier_uniform_(p)` at line 298 of `code/transformer.py` is Glorot and Bengio's equation (16). The comment at lines 290–292 also names the embedding exception: those tables use a normal law with standard deviation `D**−0.5`. The `if "lut" in name` branch implements that exception. Without the Xavier redraw, an untied `nn.Linear` weight keeps the default weight contribution of 1/3, plus its bias contribution. When a paper says "we use the default initialisation", this is what it means for linear layers, and when a re-implementation in another library gets different results, the first thing to compare is `n_in × var(W)` layer by layer. [The paper tutorial](../../documents/05_initialization/TUTORIAL.md), sections 5 to 7, reads the same equations in the papers' own notation.

## 6. Count coordinates before speaking about a length

Under that same model, sum the coordinate second moments. The ratio E‖Z‖²/E‖H‖² is n_out v_W; the reverse ratio E‖G‖²/E‖Q‖² is n_in v_W. These swap the factors that appeared in the per-coordinate equations because the number of output coordinates changes. They are ratios of expected squared lengths, not expected unsquared stretches and not an expectation of a random ratio.

**Worked 8→2 map:** normalized uniform gives v_W=2/10=1/5 and a=√(3/5). Forward coordinate factor is 8/5 and reverse coordinate factor is 2/5. Forward expected squared-length ratio is 2/5 and reverse ratio is 8/5. A forward coordinate can grow while the total expected squared length shrinks, because only two output coordinates replace eight incoming ones. At equal widths the distinction is still conceptually important even though the numeric factors coincide.

For one realized batch, a coordinate second moment is the average of all its squared entries. Multiplying it by coordinate width gives the average per-example squared length. Its output/input ratio can therefore be converted by the width ratio. That is empirical display arithmetic. It is neither a theorem that the recorded gain equals an ensemble factor nor an unsquared-length interpretation.

**Checkpoint:** a 4→16 layer has a realized coordinate second-moment ratio .3. Its total average squared-length ratio is 16/4 × .3=1.2. If the input second moment is zero, the ratio is undefined; do not replace its denominator with an arbitrary floor.

<div data-initialization-panel="fans"></div>

### Step by step: the factor for one coordinate and the factor for the whole vector

This part separates two questions that have different answers when a layer changes width: how large is one coordinate, and how long is the whole vector.

**Say it aloud.**

- `‖Z‖²`. "The squared length of Z": the sum of the squares of its coordinates.
- `E‖Z‖² / E‖H‖² = n_out · v_W`. "The expected squared length of Z over the expected squared length of H equals n out times v W."
- By meaning: "a vector with more coordinates of the same size is longer."
- Say "ratio of expected squared lengths". It is not the expected ratio, and it is not a ratio of lengths (no square root has been taken).

**How to think about it.**

1. What kind of object is each quantity? `q` is a second moment per coordinate. `E‖H‖²` is a second moment summed over coordinates: `n·q` when all coordinates share the same `q`.
2. How are they related? `E‖Z‖² = n_out · q_Z` and `E‖H‖² = n_in · q_H`.
3. Why do the fans swap? `q_Z/q_H = n_in v_W`. Multiply by `n_out/n_in` to pass from per-coordinate to total: `(n_out/n_in)·n_in v_W = n_out v_W`.
4. Which one should be near one? It depends on the claim. "Each unit's activation stays in the same range" is about a coordinate. "The vector keeps its length" is about the total.
5. What is it not saying? That a particular vector is stretched by this ratio. One drawn matrix stretches different directions differently (section 9).

**By hand, every step.** The section's 8→2 map with Glorot's variance.

1. `v_W = 2/(8 + 2) = 2/10 = 1/5`. Uniform bound: `√(3·1/5) = √(3/5) ≈ 0.7746`.
2. Forward, per coordinate: `F = n_in v_W = 8·(1/5) = 8/5`. With input second moment 1 per coordinate, each of the two outputs has second moment 8/5.
3. Forward, total: input `E‖H‖² = 8·1 = 8`. Output `E‖Z‖² = 2·(8/5) = 16/5`. Ratio: `(16/5)/8 = 16/40 = 2/5`. Equal to `n_out v_W = 2/5`.
4. Each output coordinate is larger than an input coordinate (8/5 > 1), yet the output vector is shorter (ratio 2/5 < 1): two coordinates replace eight.
5. Backward, per coordinate: `R = n_out v_W = 2/5`. With sensitivity second moment 1 per output coordinate, each of the eight input sensitivities has second moment 2/5.
6. Backward, total: `E‖Q‖² = 2`, `E‖G‖² = 8·(2/5) = 16/5`, ratio `(16/5)/2 = 8/5 = n_in v_W`.
7. Checkpoint of the section: a 4→16 layer with a measured coordinate ratio 0.3 has a total ratio `(16/4)·0.3 = 4·0.3 = 1.2`.

**In Python, line by line.**

<!-- run:NN08-10 -->
```python
import numpy as np

rng = np.random.default_rng(0)
n_in, n_out, draws = 8, 2, 400000
v_W = 2 / (n_in + n_out)
a = np.sqrt(3 * v_W)
W = rng.uniform(-a, a, (draws, n_in, n_out))
H = rng.choice([-1.0, 1.0], (draws, n_in))
Z = np.einsum("di,dio->do", H, W)
Q = rng.choice([-1.0, 1.0], (draws, n_out))
G = np.einsum("do,dio->di", Q, W)
print(f"v_W = {v_W}   bound = {a:.4f}")
print(f"forward:  coordinate second moment {np.mean(Z ** 2):.4f} (n_in v_W = {n_in * v_W})"
      f"   squared-length ratio {np.mean((Z ** 2).sum(1)) / np.mean((H ** 2).sum(1)):.4f} (n_out v_W = {n_out * v_W})")
print(f"backward: coordinate second moment {np.mean(G ** 2):.4f} (n_out v_W = {n_out * v_W})"
      f"   squared-length ratio {np.mean((G ** 2).sum(1)) / np.mean((Q ** 2).sum(1)):.4f} (n_in v_W = {n_in * v_W})")
one = W[0]
print("one drawn matrix, squared-length ratio for three sign inputs:",
      np.round([((h @ one) ** 2).sum() / 8 for h in H[:3]], 3))
```

<!-- out:NN08-10 -->
```text
v_W = 0.2   bound = 0.7746
forward:  coordinate second moment 1.6007 (n_in v_W = 1.6)   squared-length ratio 0.4002 (n_out v_W = 0.4)
backward: coordinate second moment 0.4002 (n_out v_W = 0.4)   squared-length ratio 1.6007 (n_in v_W = 1.6)
one drawn matrix, squared-length ratio for three sign inputs: [0.244 0.752 0.821]
```

- `W` holds 400,000 independent `8 × 2` weight matrices; `H` holds one input of independent signs ±1 per matrix (each coordinate has second moment exactly 1).
- `np.einsum("di,dio->do", H, W)` computes `h @ W` for every draw `d`: sum over the incoming index `i`, keep the draw and the outgoing index `o`. The second `einsum` is the reverse action `q @ Wᵀ`.
- Measured: forward coordinate second moment near 1.6 and squared-length ratio near 0.4; backward 0.4 and 1.6. The fans swap, as in the by-hand steps.
- The last line fixes one drawn matrix and three inputs. The three ratios differ from each other and from 0.4: the factor is an average over draws, not a property of each draw.

**Common mistake.** Quoting "the gain is 1.6" without saying per coordinate or in total, forward or backward. For the 8→2 map the four numbers are 8/5, 2/5, 2/5 and 8/5. How to notice: a width appears in the calculation and nobody has said whether sums or averages over coordinates were taken. The repair: say "per-coordinate second moment" or "expected squared length", and the direction, every time.

**Why a researcher cares.** Layers that change width are everywhere in a Transformer: the feed-forward block goes from `d_model` to `4·d_model` and back (512 → 2048 → 512 in the base model), and the output layer goes from `d_model` to the vocabulary size. Glorot's rule on the 512→2048 matrix has `v_W = 2/2560`, so `F = 512·2/2560 = 0.4` and `R = 1.6`; on the 2048→512 matrix `F = 1.6` and `R = 0.4`. The products over the pair are `0.64` in both directions before any activation. A reader of "Xavier keeps the variance" who has not counted coordinates will expect 1.

## 7. Nonlinear operating points change the recurrence

For a nonlinear activation H_next=f(Z), knowing E[Z²] alone does not determine E[f(Z)²], its mean or its centered variance. A local approximation f(z)≈f(0)+f′(0)z has both an offset and a slope, and applies only where that approximation is adequate. It cannot be moved through an expectation as an exact identity.

Tanh has value zero and slope one at zero, with derivative 1−tanh²(z). Raw logistic sigmoid σ has value 1/2 and slope 1/4 at zero, with derivative σ(z)(1−σ(z)). Centered sigmoid σ(z)−1/2 removes the offset but leaves that derivative law and its maximum 1/4 unchanged. Softsign z/(1+|z|) has derivative 1/(1+|z|)², including derivative one at zero; its second derivative has different one-sided limits there. This chapter introduces no ReLU/kink implementation policy.

**Step-by-step definition for the example below.** The logistic sigmoid is `σ(z) = 1/(1 + exp(−z))`, as in the [PyTorch Sigmoid definition](https://docs.pytorch.org/docs/2.15/generated/torch.nn.Sigmoid.html). Read it as “one divided by the quantity one plus the exponential of minus z.” It maps a real input to a value between zero and one. At zero, `exp(0) = 1`, so `σ(0) = 1/(1 + 1) = 1/2`. The layer below works out the second slope one operation at a time.

**Worked two-layer operating point:** with scalar weight one and zero bias in each layer, raw sigmoid at input zero first produces 1/2. Its second slope is σ(1/2)(1−σ(1/2))≈.2350037122, so the input derivative is about .0587509281. Centered sigmoid first produces zero; its second preactivation is zero and both slopes are 1/4, giving 1/16=.0625. Centering changed the second operating point, not the maximum slope. Neither value is evidence of task learning.

**Worked deeper point:** twelve scalar centered-sigmoid hidden layers, all weights one and zero biases, keep zero input at zero. Their input derivative is (1/4)^12=1/16,777,216≈5.9604644775×10⁻⁸. No individual slope is below 10⁻³. Moderate repeated slopes can create a tiny total sensitivity without every local slope crossing an absolute saturation threshold. This is an exact scalar example; the actual matrix study has distinct weights, inputs and directions.

Low activation variance alone also does not diagnose saturation. A constant input to identity yields zero data variance and slope one. Saturation, cancellation, downstream contraction and an uninformative probe are different possibilities that require different measurements.

<div data-initialization-panel="activation"></div>

### Step by step: the factor of two for ReLU, and the signal watched through 30 layers

The original section treats tanh, the sigmoid and softsign, and introduces no ReLU. This added part keeps that text as it is and adds the rectifier, because the main tutorial's networks use it. It derives the factor of two by hand, then sends a signal through 30 layers and prints its size after each, for a scale that is too small, one that is correct, and one that is too large, with tanh and with ReLU.

**Say it aloud.**

- `ReLU(z) = max(0, z)`. "ReLU of z is the larger of zero and z": negative inputs become zero, positive inputs pass unchanged. "ReLU" is said "RELL-you" or "ray-loo"; it abbreviates "rectified linear unit".
- `E[ReLU(Z)²] = ½ E[Z²]`. "The expectation of ReLU of Z, squared, equals one half of the expectation of Z squared." It holds when the law of Z is symmetric about zero.
- `q_{l+1} = ½ · n · v_W · q_l`. "q at layer l plus one equals one half, times n, times v W, times q at layer l": the recurrence for ReLU layers.
- `q_L = (½ n v_W)^L · q_0`. "q at layer L equals the per-layer factor to the power L, times q at the input." A per-layer factor compounds as a power.
- "Saturation": a unit whose input is so large in magnitude that the activation is flat there and its slope is near zero.

**How to think about it.**

1. What does an activation do to the recurrence? Section 3 gives the second moment of `Z`. The next layer's input is `f(Z)`. The recurrence needs `E[f(Z)²]` in terms of `E[Z²]`, and that depends on `f` and on the whole law of `Z`, not only on its second moment.
2. For which `f` is the answer exact and short? For the identity (factor 1) and for ReLU with a symmetric `Z` (factor 1/2). For tanh there is no closed form; near zero `tanh(z) ≈ z` so the factor is near 1, and for large `|z|` the output is near ±1 whatever the input size.
3. What compounds? A per-layer factor `β` gives `β^L` after L layers. `0.5^30 ≈ 9·10⁻¹⁰`; `2^30 ≈ 10⁹`. A factor that looks harmless for one layer is not harmless for thirty.
4. What should I plot? The RMS after each layer on a logarithmic vertical axis. A constant per-layer factor is a straight line there, and its slope is the logarithm of the factor.
5. What can a forward plot not show? Whether the reverse pass is healthy. The large-scale tanh draw in section 8 has a bounded forward signal and a growing backward signal. Other operating points can contract: `h = tanh(10x)` at `x = 1` has derivative `10(1 − tanh²(10)) ≈ 8.2446 × 10⁻⁸`, despite its large weight.
6. What is it not saying? "Preserves the second moment at initialisation" is not "trains well".

**By hand, every step.**

Task A: `E[ReLU(Z)²] = ½E[Z²]` when Z is symmetric about zero.

Assumption (S): `Z` and `−Z` have the same law. In a network this holds for a preactivation `Z = Σ WᵢHᵢ` when the weights are drawn from a law symmetric about zero, independently of the inputs, and the bias is zero: flipping the sign of every weight flips the sign of Z and leaves the law of the weights unchanged. He and co-authors state it as: "If we let w_{l−1} have a symmetric distribution around zero and b_{l−1} = 0, then y_{l−1} has zero mean and has a symmetric distribution around zero."

1. `ReLU(Z)² = Z²` when `Z > 0`, and `= 0` when `Z ≤ 0`. Write `1{Z>0}` for the number that is 1 when `Z > 0` and 0 otherwise. Then `ReLU(Z)² = Z²·1{Z>0}`.
2. Split `Z²` by the sign of Z: `Z² = Z²·1{Z>0} + Z²·1{Z<0} + Z²·1{Z=0}`. The last term is `0²·1 = 0` or `Z²·0 = 0`: always 0.
3. Take expectations: `E[Z²] = E[Z²·1{Z>0}] + E[Z²·1{Z<0}]`. (Linearity.)
4. Use (S). Replace `Z` by `−Z` in the second term: `E[(−Z)²·1{−Z<0}] = E[Z²·1{Z>0}]`. Because `−Z` has the same law as `Z`, the two expectations `E[Z²·1{Z<0}]` and `E[(−Z)²·1{−Z<0}]` are equal. So the second term equals the first.
5. `E[Z²] = 2·E[Z²·1{Z>0}] = 2·E[ReLU(Z)²]`.
6. `E[ReLU(Z)²] = ½E[Z²]`. This is He and co-authors' "E[x_l²] = ½ Var[y_{l−1}]".

Task B: check on the finite symmetric law with values −2, −1, 1, 2, each with probability 1/4.

1. `E[Z²] = (4 + 1 + 1 + 4)/4 = 10/4 = 2.5`.
2. ReLU values: 0, 0, 1, 2. Second moment: `(0 + 0 + 1 + 4)/4 = 5/4 = 1.25`. Half of 2.5.
3. Mean of the ReLU values: `(0 + 0 + 1 + 2)/4 = 3/4`. Not zero.
4. Variance: `1.25 − (3/4)² = 1.25 − 0.5625 = 0.6875`. The variance is not half of anything simple; the second moment is. This is why the recurrence is written for `q`.

Task C: the recurrence and He's rule.

1. Section 3: `q_Z = n · v_W · q_H`, where `q_H` is the second moment of a coordinate entering the layer. The derivation did not need the inputs to be centred, so it applies to ReLU outputs.
2. Task A: after the ReLU, `q_next = ½ q_Z`.
3. Together: `q_next = ½ · n · v_W · q_H`. In He's notation, equation (8): `Var[y_l] = ½ n_l Var[w_l] Var[y_{l−1}]`.
4. For the factor to be one: `½ n v_W = 1`, so `v_W = 2/n` and the standard deviation is `√(2/n)`. This is He's equation (10).
5. With Glorot's variance at equal widths, `v_W = 1/n`, the factor is `½`: the second moment halves per layer and the RMS is multiplied by `1/√2 ≈ 0.707` per layer. After 30 layers: `(1/√2)^30 = 2^{−15} = 1/32768 ≈ 3.05·10⁻⁵`. He and co-authors report that their 30-layer model with the "Xavier" initialisation "completely stalls".
6. With `v_W = 4/n` the factor is 2 per layer: RMS times `√2` per layer, `2^{15} = 32768` after 30 layers.
7. With the PyTorch `Linear` default weights and zero biases, `n v_W = 1/3` (section 5): factor `1/6` per layer, RMS times `1/√6 ≈ 0.408` per layer. After 10 layers `0.408^10 ≈ 1.3·10⁻⁴`.

Task D: tanh, by the size of the signal.

1. For small `z`, `tanh(z) ≈ z`: the layer acts like the identity and the factor per layer is `n v_W`. With `n v_W = 1/4` the RMS halves per layer: `(1/2)^30 ≈ 9.3·10⁻¹⁰`.
2. For every `z ≠ 0`, `|tanh(z)| < |z|`. Under the fresh-weight assumptions, `n v_W = 1` preserves the second moment before tanh; tanh lowers it if the preactivation has a nonzero value with positive probability. This inequality does not give a decay rate. In the Gaussian width-256 experiment below, the RMS decreases slowly overall. The fan factor alone does not determine that rate.
3. In the width-256 experiment below, with unit-scale inputs and `n v_W = 4`, tanh limits the forward RMS to a value below 1. The factor 4 alone does not establish saturation: the input scale and distribution also matter. The forward pass looks stable. The slopes `1 − tanh²(z)` are then small for many units and the weights are large; section 8 shows what that does backward.

A counterexample to a universal slow-decay claim uses width one, zero biases, and fresh independent weights with probabilities `P(W = 0) = 1/2` and `P(W = √2) = P(W = −√2) = 1/4`. Their mean is zero and variance is `(1/4)·2 + (1/4)·2 = 1`, so `n v_W = 1`. Start with `H₀` equally likely ±1, independent of the weights. A zero weight makes this and all later activations zero. The probability of surviving L layers is therefore `2^(−L)`. Conditional on survival, the magnitude obeys `a₀ = 1`, `a_l = tanh(√2 a_{l−1})`. Tanh is increasing and bounded by 1, and `tanh(√2/2) ≈ 0.608859 > 1/2`, so induction keeps `1/2 < a_l ≤ 1`. Hence `2^(−L)/4 ≤ E[H_L²] ≤ 2^(−L)`: geometric decay despite the unit fan factor.

Task E: the original section's two-layer sigmoid calculation. The displayed sigmoid values at 1/2 are rounded to ten decimal places; calculations keep unrounded values until the final display.

1. Differentiate `σ(z) = (1 + exp(−z))^(−1)`: the chain rule gives `σ′(z) = exp(−z)/(1 + exp(−z))²`. Also `1 − σ(z) = exp(−z)/(1 + exp(−z))`, so `σ′(z) = σ(z)(1 − σ(z))`.
2. At the second preactivation, `z = 1/2`: `exp(−1/2) ≈ 0.6065306597`.
3. Add one and take the reciprocal: `σ(1/2) = 1/(1 + exp(−1/2)) ≈ 0.6224593312`.
4. Subtract from one: `1 − σ(1/2) ≈ 0.3775406688`.
5. Multiply the unrounded values: `σ′(1/2) = σ(1/2)(1 − σ(1/2)) ≈ 0.2350037122`.
6. The first layer has slope `σ′(0) = (1/2)(1/2) = 1/4`. With both scalar weights one, the chain rule gives input derivative `σ′(1/2)/4 ≈ 0.0587509281`.
7. For centered sigmoid, zero input remains zero at every layer. Thus two layers give `(1/4)² = 0.0625`; twelve give `(1/4)^12 = 1/16,777,216 ≈ 5.96·10⁻⁸`.

**In Python, line by line.**

<!-- run:NN08-11 -->
```python
import math
from fractions import Fraction

import numpy as np

values = [Fraction(v) for v in (-2, -1, 1, 2)]
relu = [max(Fraction(0), v) for v in values]
q_z = sum(v * v for v in values) / 4
q_relu = sum(v * v for v in relu) / 4
mean_relu = sum(relu) / 4
print("E[Z^2] =", q_z, "  E[ReLU(Z)^2] =", q_relu, "  mean of ReLU(Z) =", mean_relu, "  variance =", q_relu - mean_relu ** 2)

rng = np.random.default_rng(0)
for name, z in (("normal, std 3", 3 * rng.standard_normal(1_000_000)),
                ("uniform on [-1, 1]", rng.uniform(-1, 1, 1_000_000)),
                ("normal, mean 1 (not symmetric about 0)", 1 + rng.standard_normal(1_000_000))):
    ratio = (np.maximum(z, 0) ** 2).mean() / (z ** 2).mean()
    print(f"{name:40s} E[ReLU(Z)^2] / E[Z^2] = {ratio:.4f}")


def sigmoid(z):
    return 1 / (1 + math.exp(-z))


print(f"exp(-1/2): {math.exp(-0.5):.10f}  sigmoid(1/2): {sigmoid(0.5):.10f}  1-sigmoid(1/2): {1 - sigmoid(0.5):.10f}")
slope = sigmoid(0.5) * (1 - sigmoid(0.5))
print("sigmoid slope at 1/2:", round(slope, 10), "  times 1/4:", round(slope / 4, 10), "  (1/4)^12 =", 0.25 ** 12)
```

<!-- out:NN08-11 -->
```text
E[Z^2] = 5/2   E[ReLU(Z)^2] = 5/4   mean of ReLU(Z) = 3/4   variance = 11/16
normal, std 3                            E[ReLU(Z)^2] / E[Z^2] = 0.5007
uniform on [-1, 1]                       E[ReLU(Z)^2] / E[Z^2] = 0.4999
normal, mean 1 (not symmetric about 0)   E[ReLU(Z)^2] / E[Z^2] = 0.9620
exp(-1/2): 0.6065306597  sigmoid(1/2): 0.6224593312  1-sigmoid(1/2): 0.3775406688
sigmoid slope at 1/2: 0.2350037122   times 1/4: 0.0587509281   (1/4)^12 = 5.960464477539063e-08

```

- The first block is Task B in exact fractions: `5/2`, `5/4`, mean `3/4`, variance `11/16 = 0.6875`.
- `np.maximum(z, 0)` is ReLU applied to every entry. For the two symmetric samples the ratios round to 0.501 and 0.500 at three decimal places. Both are close to one half. For a law that is not symmetric about zero the ratio is not 0.5: assumption (S) is doing real work.
- `sigmoid` evaluates the definition. The next print shows the exponential, reciprocal and complement from Task E. The last line multiplies the two sigmoid values and then the first layer’s slope, reproducing the section’s derivatives.

Now the 30-layer measurement. Width 256, 256 input rows of standard normal numbers, normal weights with variance `n·v_W/256`, no biases.

<!-- run:NN08-12 -->
```python
import math

import numpy as np


def forward_rms(act, n_times_v, depth=30, width=256, batch=256, seed=0):
    rng = np.random.default_rng(seed)
    H = rng.standard_normal((batch, width))
    rms = [math.sqrt((H ** 2).mean())]
    for _ in range(depth):
        W = rng.standard_normal((width, width)) * math.sqrt(n_times_v / width)
        Z = H @ W
        H = np.tanh(Z) if act == "tanh" else np.maximum(Z, 0)
        rms.append(math.sqrt((H ** 2).mean()))
    return rms


print("activation  n*v_W   layer 1    layer 5    layer 10   layer 20   layer 30   predicted factor per layer")
for act, cases in (("tanh", (0.25, 1.0, 4.0)), ("relu", (1.0, 2.0, 4.0))):
    for n_times_v in cases:
        rms = forward_rms(act, n_times_v)
        factor = math.sqrt(n_times_v) if act == "tanh" else math.sqrt(n_times_v / 2)
        note = f"{factor:.3f}" + (" (small signals only)" if act == "tanh" else "")
        print(f"{act:10s}  {n_times_v:5.2f}  " + "  ".join(f"{rms[l]:9.3g}" for l in (1, 5, 10, 20, 30)) + f"   {note}")
print("2^-15 =", f"{2 ** -15:.3g}", "  2^15 =", 2 ** 15, "  0.5^30 =", f"{0.5 ** 30:.3g}")
```

<!-- out:NN08-12 -->
```text
activation  n*v_W   layer 1    layer 5    layer 10   layer 20   layer 30   predicted factor per layer
tanh         0.25      0.417     0.0244   0.000778   7.29e-07   7.45e-10   0.500 (small signals only)
tanh         1.00      0.628      0.319      0.229      0.153       0.13   1.000 (small signals only)
tanh         4.00      0.797      0.727      0.728      0.726      0.727   2.000 (small signals only)
relu         1.00      0.708      0.191       0.04    0.00127   4.47e-05   0.707
relu         2.00          1       1.08       1.28       1.31       1.47   1.000
relu         4.00       1.42       6.12         41   1.34e+03    4.8e+04   1.414
2^-15 = 3.05e-05   2^15 = 32768   0.5^30 = 9.31e-10
```

- `forward_rms` draws the input `H`, then for each layer draws `W`, computes `Z = H @ W`, applies the activation, and records the RMS of the activations, `sqrt(mean(H**2))`, over all rows and units.
- `math.sqrt(n_times_v / width)` is the standard deviation of the weights: variance `n·v_W/n`.
- Read the ReLU rows first. With `n·v_W = 1` (Glorot's variance) the RMS falls to about `4.5·10⁻⁵` at layer 30; the prediction `2⁻¹⁵` is `3.05·10⁻⁵`. With `n·v_W = 2` (He) it stays near 1, drifting to about 1.5. With `n·v_W = 4` it reaches about `4.8·10⁴`; the prediction `2¹⁵` is 32,768. The measured values are within a factor of 1.5 of the predictions after thirty compounding layers; the differences are the fluctuation of one draw at width 256, and the drift under He's rule is the same fluctuation.
- The tanh rows. With `n·v_W = 1/4` the RMS at layer 30 is about `7.5·10⁻¹⁰`, near `0.5^30 ≈ 9.3·10⁻¹⁰`. With `n·v_W = 1` it shrinks slowly to 0.13: Task D, step 2. With `n·v_W = 4` it sits at 0.73 from layer 5 on: saturation, Task D, step 3.

What the PyTorch default does in the same experiment, with and without the default biases, and after replacing the weights by He's rule:

<!-- run:NN08-13 -->
```python
import math

import torch

torch.manual_seed(0)
x = torch.randn(256, 256)


def trace(layers):
    h, out = x, []
    with torch.no_grad():
        for layer in layers:
            h = torch.relu(layer(h))
            out.append((h.pow(2).mean().sqrt().item(), h.std(dim=0, correction=0).pow(2).mean().sqrt().item()))
    return out


def show(name, values):
    print(f"{name:34s} RMS at layers 1, 2, 5, 10, 30: " + "  ".join(f"{values[l - 1][0]:.3g}" for l in (1, 2, 5, 10, 30))
          + f"   spread across examples at layer 30: {values[29][1]:.2g}")


show("default Linear, no bias", trace([torch.nn.Linear(256, 256, bias=False) for _ in range(30)]))
show("default Linear, default bias", trace([torch.nn.Linear(256, 256) for _ in range(30)]))
he = [torch.nn.Linear(256, 256) for _ in range(30)]
for layer in he:
    torch.nn.init.kaiming_normal_(layer.weight, nonlinearity="relu")
    torch.nn.init.zeros_(layer.bias)
show("kaiming_normal_ weights, zero bias", trace(he))
print("predicted factor per layer for the default without bias: sqrt(1/6) =", round(math.sqrt(1 / 6), 4))
```

<!-- out:NN08-13 -->
```text
default Linear, no bias            RMS at layers 1, 2, 5, 10, 30: 0.409  0.171  0.0108  8.85e-05  1.29e-12   spread across examples at layer 30: 3.3e-13
default Linear, default bias       RMS at layers 1, 2, 5, 10, 30: 0.411  0.171  0.0304  0.0255  0.0251   spread across examples at layer 30: 1.3e-09
kaiming_normal_ weights, zero bias RMS at layers 1, 2, 5, 10, 30: 0.995  0.977  0.889  0.964  0.649   spread across examples at layer 30: 0.15
predicted factor per layer for the default without bias: sqrt(1/6) = 0.4082

```

- `trace` sends the same 256 rows through 30 `Linear` layers with ReLU and records two numbers per layer: the RMS of the activations, and the spread across examples (the standard deviation of each unit over the 256 rows, combined over units).
- Without biases the default shrinks the signal by about 0.41 per layer, as predicted from `n·v_W = 1/3` and the ReLU half.
- With the default biases the RMS stops falling at a few hundredths, but look at the last column: the spread across examples is tiny but nonzero. The biases dominate the remaining activation size; these measurements show strong contraction of input differences, not exact equality of the rows. A plot of RMS alone would have looked "stable". Section 10 separates these two kinds of spread.
- With `kaiming_normal_` weights and zero biases the RMS stays of order one, and the spread across examples at layer 30 is 0.15: smaller than the RMS, and far from zero. The rows are still told apart.

These 30-layer draws strongly contract input differences. They do not prove input independence or training failure. In particular, a bias-free ReLU stack obeys `F(2x) = 2F(x)`; a nonzero output rules out global input independence. Residual connections and normalisation, discussed in section 12, change the scale calculation.

**Picture.**

![Two panels sharing a logarithmic vertical axis, RMS of the activations against layer 0 to 30. Left, tanh: the curve for n v_W equal to one quarter falls on a straight line to below ten to the minus nine; the curve for one falls slowly to about 0.13; the curve for four stays flat near 0.7. Right, ReLU: the curve for one falls on a straight line to about four times ten to the minus five; the curve for two stays near one; the curve for four rises on a straight line to about five times ten to the four.](../../figures/NN08_forward_30_layers.png)

Each panel shows the RMS of the activations (vertical, logarithmic) after each layer (horizontal), for three weight scales. The thin horizontal line marks 1. A straight sloping line on this axis is a constant factor per layer. In the ReLU panel the three scales give a falling line, a level curve and a rising line: `n·v_W = 2` is the only one that keeps the signal. In the tanh panel the too-small scale falls on a straight line, Glorot's scale declines slowly, and the too-large scale is flat because tanh saturates. Conclude: the correct scale depends on the activation (1 for tanh near zero, 2 for ReLU), and for tanh a flat forward curve is not proof of health.

**Common mistake.** Using Glorot's rule with ReLU "because it keeps the variance". The derivation behind Glorot's rule assumes an activation that acts as the identity near zero; ReLU discards half the second moment. The ReLU row with `n·v_W = 1` above is the result: a factor of about `3·10⁻⁵` over 30 layers. How to notice: print the RMS after each layer at initialisation. The repair: `v_W = 2/n_in` for ReLU layers (in PyTorch, `kaiming_normal_(w, nonlinearity="relu")`), or a design that controls scale in another way.

**Why a researcher cares.** [Chapter 18, section 18.8](../../../tutorial/18_optimization_deep_dive.md) of the main tutorial runs this experiment on 30 ReLU layers and reports the same pattern, with Xavier shrinking by about `1/√2` per layer. It then explains why the Transformer in `code/transformer.py` uses Xavier with a ReLU feed-forward block and still trains: the residual connections and layer normalisation do most of the scale control. He and co-authors motivate their rule with exactly the 30-layer case, and compare Xavier with their rule. At equal widths the weight-standard-deviation ratio is `√(1/n)/√(2/n) = 1/√2`, independent of depth. Under the ReLU second-moment model, the propagated RMS ratio after L layers is `2^(−L/2)`: at L = 30 it is `1/32768 ≈ 3.05176 × 10⁻⁵`. [The paper tutorial](../../documents/05_initialization/TUTORIAL.md), section 9, repeats the 30-layer measurement beside the paper's text.

## 8. Compose actual local derivatives in order

For one sample, use column perturbations δh to describe a forward change. A layer with row-convention weights W has local Jacobian J=diag(f′(z))Wᵀ, shape (n_out,n_in). It maps δh to δh_next. For two layers the map is J₂J₁δh, in that order. A Jacobian-vector product (JVP) is the forward column action Jδh. A vector-Jacobian product (VJP) conventionally uses the row action qᵀJ; its transpose is the column reverse action Jᵀq used here. A column reverse sensitivity q therefore travels as J₁ᵀJ₂ᵀq=(J₂J₁)ᵀq.

An adjoint is an entrywise derivative of a scalar probe or loss. In batched row notation dH means ∂Ψ/∂H and dZ means ∂Ψ/∂Z; neither is the forward perturbation δh. Local reverse equations are dZ=dH_next*f′(Z), dW=HᵀdZ, db=Σ_examplesdZ and dH=dZWᵀ. The star is elementwise multiplication. Shared parameter derivatives sum all examples because the same parameter is reused. The full generic-depth cache/reverse assembly is in [the paper tutorial](../../documents/05_initialization/TUTORIAL.md), rather than duplicated here.

**Worked orientation:** J₁=[[1,1],[0,1]], J₂=[[2,0],[0,1]], hence J₂J₁=[[2,2],[0,1]]. For v=(1,−1), the JVP is (0,−1). For output seed q=(1,2), the VJP is (2,4). Both qᵀJv and (Jᵀq)ᵀv equal −2. Reversing map order instead gives [[2,1],[0,1]], changing the JVP to (1,−1). Dimensions alone cannot reject the wrong order when both maps are square; a calculated witness can.

Read model.py (not included in public edition) next. Predict the bank axes before looking at `forward`, `reverse`, `jacobians`, `jvp` and `vjp`. A correct reverse implementation answers an exact differentiation question. Its numerical signal size is a separate observation, and learning would add an objective and update process not supplied by this study.

### Step by step: the order of the maps, and the gradient watched backward through 30 layers

This part recomputes the section's orientation example entry by entry, then sends a sensitivity backward through the same 30-layer networks as in section 7 and prints its size at each layer.

**Say it aloud.**

- `J = diag(f′(z)) Wᵀ`. "J equals the diagonal matrix of f prime of z, times W transpose": the local Jacobian of one layer, the table of how each output coordinate changes with each input coordinate.
- `J₂J₁ δh`. "J two J one delta h": apply `J₁` first, then `J₂`. Matrix products are read from the right.
- `(J₂J₁)ᵀ q = J₁ᵀ J₂ᵀ q`. "The transpose of J two J one, applied to q, equals J one transpose, J two transpose, q": the reverse pass applies the transposes in the opposite order.
- `dZ = dH_next * f′(Z)`. "d Z equals d H next times f prime of Z, elementwise." `dH = dZ Wᵀ`. "d H equals d Z times W transpose."
- "JVP": "jay vee pee", a Jacobian-vector product, forward. "VJP": "vee jay pee", a vector-Jacobian product, backward.
- "Vanishing gradient": the sensitivity shrinks toward zero on its way back to the early layers. "Exploding gradient": it grows without bound.

**How to think about it.**

1. What kind of object travels backward? An array `dH` with the same shape as the activations `H`: entry by entry, how much the final scalar changes when that activation changes.
2. What happens to it at one layer? Two things, in this order going backward: multiply elementwise by the activation's slope at the recorded preactivation, then multiply by `Wᵀ`.
3. What sets its size? Section 5: the multiplication by `Wᵀ` gives a factor `n_out v_W` per coordinate. The slope adds its own factor: 1 for the identity; for ReLU the slope is 1 for the units that were positive and 0 for the others, about half of them.
4. Which recorded quantities does the backward pass reuse? The weights and the preactivations of the forward pass. A reverse pass is always "at" a particular forward pass.
5. How do I know the reverse code is right? Compare one derivative with a finite difference (a difference quotient, lesson 039): change one input entry a little and see how the scalar changes.
6. What is it not saying? The size of `dH` is not the size of a parameter gradient: `dW = Hᵀ dZ` also contains the activations coming into the layer.

**By hand, every step.**

Task A: the section's orientation example. `J₁` has rows `(1, 1)` and `(0, 1)`; `J₂` has rows `(2, 0)` and `(0, 1)`.

1. `J₂J₁`, row 1: `(2·1 + 0·0, 2·1 + 0·1) = (2, 2)`. Row 2: `(0·1 + 1·0, 0·1 + 1·1) = (0, 1)`.
2. JVP with `v = (1, −1)`: row 1 gives `2·1 + 2·(−1) = 0`; row 2 gives `0·1 + 1·(−1) = −1`. Result `(0, −1)`.
3. The same in two stages: `J₁v = (1·1 + 1·(−1), 0·1 + 1·(−1)) = (0, −1)`; then `J₂(0, −1) = (2·0 + 0, 0 + 1·(−1)) = (0, −1)`. The same.
4. VJP with `q = (1, 2)`: `(J₂J₁)ᵀq`. Column 1 of `J₂J₁` is `(2, 0)`: `2·1 + 0·2 = 2`. Column 2 is `(2, 1)`: `2·1 + 1·2 = 4`. Result `(2, 4)`.
5. In two stages, transposes in reverse order: `J₂ᵀq = (2·1, 1·2) = (2, 2)`; then `J₁ᵀ(2, 2)`: column 1 of `J₁` is `(1, 0)`, giving 2; column 2 is `(1, 1)`, giving 4. Result `(2, 4)`. The same.
6. The check that ties the two together: `q·(Jv) = 1·0 + 2·(−1) = −2` and `(Jᵀq)·v = 2·1 + 4·(−1) = −2`. Equal.
7. The wrong order: `J₁J₂`, row 1: `(1·2 + 1·0, 1·0 + 1·1) = (2, 1)`; row 2: `(0, 1)`. Its JVP with `v`: `(2 − 1, −1) = (1, −1)`, not `(0, −1)`. Both products are 2 by 2, so shapes cannot catch the error; the witness can.

Task B: the backward factor for a ReLU layer.

1. One backward step: `dZ = dH_next * f′(Z)`, then `dH = dZ Wᵀ`.
2. ReLU has derivative 1 for `Z > 0` and 0 for `Z < 0`. At zero the derivative does not exist; this code selects a reverse gate of 0. For a symmetric law, the gate is 1 with probability `(1 − P(Z = 0))/2`. This is 1/2 only when there is no probability mass at zero. For probabilities 1/4, 1/2, 1/4 on −1, 0, 1, its mean square is 1/4. The forward second-moment half still holds because zero contributes no square. The remaining backward model assumes no mass at zero.
3. Model assumption: the slope `f′(Z)` of a unit is independent of the sensitivity `dH_next` arriving at it. He and co-authors write this assumption out: "We assume that f′(y_l) and ∆x_{l+1} are independent of each other." Then `E[dZ²] = E[dH_next²]·E[f′(Z)²] = ½ r`.
4. Section 5, Task B: multiplying by `Wᵀ` gives `E[dH²] = n_out · v_W · E[dZ²]`.
5. Together: `E[dH²] = ½ · n_out · v_W · r`. Setting the factor to one gives `½ n_out v_W = 1`: He and co-authors' equation (14).
6. At equal widths the forward factor `½ n_in v_W` and the backward factor `½ n_out v_W` are the same number. So the three ReLU scales of section 7 should fall, hold and rise backward by the same per-layer factors as forward.
7. Honest caveat: steps 3 and 4 assume independences that do not hold exactly, because the backward pass reuses the same weights as the forward pass. The measurement below shows how close the model comes.

**In Python, line by line.**

<!-- run:NN08-14 -->
```python
import numpy as np

J1 = np.array([[1, 1], [0, 1]])
J2 = np.array([[2, 0], [0, 1]])
v, q = np.array([1, -1]), np.array([1, 2])
J = J2 @ J1
print("J2 @ J1 =", J.tolist(), "  JVP:", (J @ v).tolist(), "  in two stages:", (J2 @ (J1 @ v)).tolist())
print("VJP:", (J.T @ q).tolist(), "  in two stages:", (J1.T @ (J2.T @ q)).tolist())
print("q.(Jv) =", int(q @ (J @ v)), "  (J^T q).v =", int((J.T @ q) @ v))
wrong = J1 @ J2
print("wrong order J1 @ J2 =", wrong.tolist(), "  its JVP:", (wrong @ v).tolist())

rng = np.random.default_rng(0)
W1, W2 = rng.standard_normal((4, 5)), rng.standard_normal((5, 3))
h0, probe = rng.standard_normal(4), rng.standard_normal(3)


def psi(h):
    return float(np.tanh(np.tanh(h @ W1) @ W2) @ probe)


z1 = h0 @ W1
z2 = np.tanh(z1) @ W2
dz2 = probe * (1 - np.tanh(z2) ** 2)
dh1 = dz2 @ W2.T
dz1 = dh1 * (1 - np.tanh(z1) ** 2)
dh0 = dz1 @ W1.T
step = 1e-6
numeric = [(psi(h0 + step * np.eye(4)[i]) - psi(h0 - step * np.eye(4)[i])) / (2 * step) for i in range(4)]
print("reverse pass:      ", np.round(dh0, 6))
print("finite differences:", np.round(numeric, 6))
```

<!-- out:NN08-14 -->
```text
J2 @ J1 = [[2, 2], [0, 1]]   JVP: [0, -1]   in two stages: [0, -1]
VJP: [2, 4]   in two stages: [2, 4]
q.(Jv) = -2   (J^T q).v = -2
wrong order J1 @ J2 = [[2, 1], [0, 1]]   its JVP: [1, -1]
reverse pass:       [-0.91349  -1.474671  3.487448  1.00811 ]
finite differences: [-0.91349  -1.474671  3.487448  1.00811 ]
```

- The first block is Task A: the product, the JVP `[0, -1]` two ways, the VJP `[2, 4]` two ways, the common number −2, and the wrong order with its different JVP `[1, -1]`.
- The second block is a two-layer tanh network with shapes 4→5→3 and the scalar `Ψ = output · probe`. The first two lines compute the forward preactivations `z1` and `z2`. The next four are the reverse pass: `dz2`, `dh1`, `dz1`, `dh0`. They reuse the recorded preactivations to multiply by the slope `1 − tanh²`, then by the transposed weights, last layer first.
- `numeric` changes one input entry by `±10⁻⁶` and divides the change in `Ψ` by `2·10⁻⁶`: a central difference. The two printed rows agree to six decimals, so the reverse pass computes the derivative it claims to.

Now the 30-layer networks of section 7, forward and then backward.

<!-- run:NN08-15 -->
```python
import math

import numpy as np


def backward_rms(act, n_times_v, depth=30, width=256, batch=256, seed=0):
    rng = np.random.default_rng(seed)
    H = rng.standard_normal((batch, width))
    inputs, weights, pre = [], [], []
    for _ in range(depth):
        W = rng.standard_normal((width, width)) * math.sqrt(n_times_v / width)
        Z = H @ W
        inputs.append(H)
        weights.append(W)
        pre.append(Z)
        H = np.tanh(Z) if act == "tanh" else np.maximum(Z, 0)
    dH = rng.standard_normal((batch, width))
    rms, grad_w = {depth: math.sqrt((dH ** 2).mean())}, {}
    for layer in reversed(range(depth)):
        slope = 1 - np.tanh(pre[layer]) ** 2 if act == "tanh" else (pre[layer] > 0).astype(float)
        dZ = dH * slope
        grad_w[layer + 1] = math.sqrt(((inputs[layer].T @ dZ) ** 2).mean())
        dH = dZ @ weights[layer].T
        rms[layer] = math.sqrt((dH ** 2).mean())
    return rms, grad_w


print("activation  n*v_W   RMS of dH at layer 30, 25, 20, 10, 0                     RMS of dW: layer 30 / layer 1")
for act, cases in (("tanh", (0.25, 1.0, 4.0)), ("relu", (1.0, 2.0, 4.0))):
    for n_times_v in cases:
        rms, grad_w = backward_rms(act, n_times_v)
        print(f"{act:10s}  {n_times_v:5.2f}   " + "  ".join(f"{rms[l]:9.3g}" for l in (30, 25, 20, 10, 0))
              + f"     {grad_w[30]:9.3g} / {grad_w[1]:9.3g}")
```

<!-- out:NN08-15 -->
```text
activation  n*v_W   RMS of dH at layer 30, 25, 20, 10, 0                     RMS of dW: layer 30 / layer 1
tanh         0.25           1     0.0321      0.001   9.69e-07    7.5e-10      2.52e-08 /  2.43e-08
tanh         1.00           1      0.933      0.836      0.588      0.157          2.18 /      2.52
tanh         4.00           1       2.17       4.66       21.7       83.3          6.77 /       660
relu         1.00           1       0.19     0.0327    0.00109   3.74e-05      0.000767 /  0.000594
relu         2.00           1       1.07       1.05       1.12       1.22          17.8 /      13.8
relu         4.00           1       6.07       33.5   1.14e+03   4.01e+04      4.12e+05 /  3.19e+05
```

- The forward loop is the one from section 7, and it now stores each layer's input, weights and preactivations. The reverse loop starts from a standard-normal sensitivity at layer 30 and applies, for each layer from the last to the first, `dZ = dH * slope` and `dH = dZ @ Wᵀ`.
- `inputs[layer].T @ dZ` is the gradient of the layer's weights, `dW = Hᵀ dZ`; its RMS is stored for each layer.
- ReLU rows: with `n·v_W = 1` the sensitivity falls from 1 at layer 30 to about `3.7·10⁻⁵` at layer 0; with 2 it stays near 1; with 4 it grows to about `4·10⁴`. The same factors as forward, as Task B, step 6 predicted.
- Tanh rows: with `n·v_W = 1/4` it falls to about `7.5·10⁻¹⁰`. With 1 it declines slowly to 0.16. With 4 it grows to about 83, although the forward signal was flat at 0.73: the forward plot hid this.
- The last column compares the weight gradient of the last layer with that of the first. Predict it before you read it. For the ReLU rows and the small-scale tanh row the two ends are about equal, which may surprise: `dW = Hᵀ dZ` multiplies the activation entering a layer by the sensitivity leaving it, and where the forward signal has shrunk by a factor the backward signal has not yet shrunk by the same factor, so the product is about the same at every layer. For this fixed random probe, gradient RMS ranges from about `10⁻⁸` to `10⁵`, while the ReLU scale `n·v_W = 2` gives about 15. These are probe sensitivities, not training-step diagnoses. Scaling the probe by a multiplies every gradient by a. An update would have `RMS(ΔW) = |η| RMS(dW)`; overshooting also depends on the objective and its curvature.
- The tanh row with `n·v_W = 4` is different: the weight gradient at layer 1 is about a hundred times that at layer 30, because the forward signal is held flat by saturation while the backward signal grows. The printed ratio `660/6.77 ≈ 97.5` establishes unequal probe-gradient magnitudes. It does not establish that no single learning rate could suit both ends.

**Picture.**

![Two panels sharing a logarithmic vertical axis, RMS of the sensitivity dL/dH against layer 0 to 30; the sensitivity starts at 1 at layer 30 on the right and is followed leftward. Left, tanh: the one-quarter curve falls to below ten to the minus nine at layer 0, the curve for one declines to about 0.16, the curve for four rises to about 83. Right, ReLU: the curve for one falls to about four times ten to the minus five, the curve for two stays near one, the curve for four rises to about four times ten to the four.](../../figures/NN08_backward_30_layers.png)

Read this figure from right to left: the sensitivity is 1 at layer 30 and travels toward layer 0. The vertical axis is logarithmic. In the ReLU panel the three curves are the mirror image of the forward figure: vanishing, level, exploding. In the tanh panel the too-large scale, which was flat in the forward figure, rises as it goes back. Conclude: a scale has to be judged in both directions, and for ReLU at equal widths one rule serves both.

**Common mistake.** Reversing the order of the maps, or forgetting the slope factor, in a hand-written reverse pass. With square layers every shape still fits, so the code runs and returns numbers. How to notice: the finite-difference comparison in snippet NN08-14 fails. The repair: write the reverse pass as the forward pass read backward (last layer first; within a layer, slope first and then `Wᵀ`), and check one derivative numerically before trusting any plot of gradient sizes.

**Why a researcher cares.** Glorot and Bengio's paper is titled "Understanding the difficulty of training deep feedforward neural networks", and its evidence is exactly these two plots: activation statistics by layer and back-propagated gradient statistics by layer, compared between initialisations. The same diagnostic is the first thing to run when a deep model does not train: print the RMS of activations and of gradients per layer at step 0. If they span many orders of magnitude from one end to the other, the optimiser is not yet the problem.

## 9. Singular values reveal directions, not an average-volume shortcut

A singular value is a length stretch along a corresponding orthogonal input direction. For J=diag(3,1/3), the mean singular value is 5/3, RMS singular value is √41/3 and area factor |det J| is one. Mean singular value, mean squared stretch and area differ. Multiplying local mean singular values does not compose the actual maps.

If a second map swaps those stretch axes, diag(1/3,3) times J is identity. If it aligns them, J times J is diag(9,1/9). The same two local singular-value lists therefore yield composed means one or 41/9; the product of their local means, 25/9, predicts neither. The directional mechanism displays this distinction with the smaller hand preset diag(2,1/2).

For a mean-zero isotropic vector U with E[UUᵀ]=I, E‖JU‖²=trace(JᵀJ)=Σs_i². Independent equally likely signs provide an exact finite example. Their expected squared input length is n_in. Dividing a sign vector by √n_in makes its length one; the average squared gain is then Σs_i²/n_in. By contrast, the output-coordinate second moment for the unscaled unit-variance input is Σs_i²/n_out. State the direction normalization and denominator.

A rectangular 2×3 map [[3,0,0],[0,1/3,0]] has two positive conventional singular values, yet maps input (0,0,1) to zero. The min(m,n)-value list omits the additional input-null direction. Every full study Jacobian is 8×16 and has input nullity at least eight; eight positive listed values do not establish injectivity. The numerical threshold based on shape, float64 epsilon and s_max is a heuristic rank policy, not an exact-rank or uncertainty certificate.

<div data-initialization-panel="jacobian"></div>

### Step by step: three summaries of one matrix, and a product of thirty

This part computes the section's three summaries of `diag(3, 1/3)` by hand, shows that they do not compose, and looks at the singular values of a product of 30 random matrices.

**Say it aloud.**

- "Singular value": the factor by which a matrix stretches one of its special perpendicular input directions (lesson 028 defines them).
- `|det J|`. "The absolute value of the determinant of J": the factor by which areas (or volumes) change.
- `E‖JU‖² = Σ sᵢ²`. "The expected squared length of J U equals the sum of the squared singular values", for a fixed J and random input U satisfying `E[UUᵀ] = I`, for example zero-mean, uncorrelated coordinates with unit variance. Uncorrelated coordinates with nonzero means need not satisfy this condition.
- By meaning: "an average squared gain of one can hide directions that are stretched a lot and directions that are almost erased."

**How to think about it.**

1. What kind of object is a singular value list? One number per direction. A second-moment factor such as `n v_W` is one number for the whole layer: an average of squared singular values.
2. Which average? Mean of `sᵢ`, root mean square of `sᵢ`, and the product of the `sᵢ` (the volume factor) are three different numbers.
3. Do the summaries compose? No. The product of two matrices depends on how the directions of one line up with those of the other.
4. What happens with depth? In the independent Gaussian sample below, the 30-factor product has a few large singular values and many small ones. Its per-layer average squared gain is one in expectation over matrices. That expectation alone does not determine the singular-value pattern.
5. What does a list of positive singular values not show? For a wide-to-narrow map, the input directions sent to zero.

**By hand, every step.** `J = diag(3, 1/3)`: singular values 3 and 1/3.

1. Mean singular value: `(3 + 1/3)/2 = (10/3)/2 = 5/3 ≈ 1.667`.
2. Mean of squares: `(9 + 1/9)/2 = (82/9)/2 = 41/9`. RMS: `√(41/9) = √41/3 ≈ 2.134`.
3. Area factor: `|det J| = 3 · (1/3) = 1`.
4. Three summaries, three values: 1.667, 2.134, 1.
5. Compose with `K = diag(1/3, 3)` (the stretch axes swapped): `KJ = diag(1/3·3, 3·1/3) = diag(1, 1)`, the identity. Mean singular value 1.
6. Compose with `J` itself (axes aligned): `JJ = diag(9, 1/9)`. Mean singular value `(9 + 1/9)/2 = 41/9 ≈ 4.556`.
7. Product of the two local means: `(5/3)² = 25/9 ≈ 2.778`. It predicts neither 1 nor 4.556.
8. The **trace** of a square matrix is the sum of its diagonal entries. Thus `trace(JᵀJ) = Σ_i Σ_k J_ki²`. Write the singular-value decomposition as `J = U_svd S Vᵀ`, where `U_svd` is the matrix of left singular vectors. It is distinct from the random input vector U used in this section. Then `JᵀJ = V(SᵀS)Vᵀ`. Its trace is `Σ_i Σ_r s_r² V_ir² = Σ_r s_r²`, because each column of V has squared length one. For a random input with `E[UUᵀ] = I`, expanding `‖JU‖²` removes the cross second moments and gives this same sum. Without that condition, take deterministic `U = (1, 1)` and `J = [1, 1]`: the squared output is 4, but `trace(JᵀJ) = 2`.
9. The rectangular map with rows `(3, 0, 0)` and `(0, 1/3, 0)` applied to `(0, 0, 1)`: `(3·0 + 0 + 0, 0 + 0 + 0) = (0, 0)`. Its two listed singular values, 3 and 1/3, are positive, and a nonzero input is still erased.

**In Python, line by line.**

<!-- run:NN08-16 -->
```python
import numpy as np

J = np.diag([3.0, 1 / 3])
K = np.diag([1 / 3, 3.0])
for name, M in (("J", J), ("K @ J (axes swapped)", K @ J), ("J @ J (axes aligned)", J @ J)):
    s = np.linalg.svd(M, compute_uv=False)
    print(f"{name:22s} singular values {np.round(s, 4)}  mean {s.mean():.4f}  RMS {np.sqrt((s ** 2).mean()):.4f}"
          f"  |det| {abs(np.linalg.det(M)):.4f}")
print("product of the local means:", round((5 / 3) ** 2, 4))
R = np.array([[3.0, 0, 0], [0, 1 / 3, 0]])
print("rectangular map: singular values", np.round(np.linalg.svd(R, compute_uv=False), 4), "  R @ (0, 0, 1) =", R @ np.array([0, 0, 1.0]))

rng = np.random.default_rng(0)
n = 64
product = np.eye(n)
for depth in range(1, 31):
    product = (rng.standard_normal((n, n)) / np.sqrt(n)) @ product
    if depth in (1, 5, 30):
        s = np.linalg.svd(product, compute_uv=False)
        print(f"product of {depth:2d}: largest {s.max():.3g}  median {np.median(s):.3g}  smallest {s.min():.3g}"
              f"  mean squared singular value {(s ** 2).mean():.3f}")
```

<!-- out:NN08-16 -->
```text
J                      singular values [3.     0.3333]  mean 1.6667  RMS 2.1344  |det| 1.0000
K @ J (axes swapped)   singular values [1. 1.]  mean 1.0000  RMS 1.0000  |det| 1.0000
J @ J (axes aligned)   singular values [9.     0.1111]  mean 4.5556  RMS 6.3644  |det| 1.0000
product of the local means: 2.7778
rectangular map: singular values [3.     0.3333]   R @ (0, 0, 1) = [0. 0.]
product of  1: largest 2.01  median 0.798  smallest 0.00977  mean squared singular value 0.995
product of  5: largest 3.02  median 0.185  smallest 6.28e-08  mean squared singular value 0.968
product of 30: largest 2.93  median 2.49e-05  smallest 7.61e-18  mean squared singular value 0.333
```

- `np.linalg.svd(M, compute_uv=False)` returns the singular values, largest first. The first three rows are steps 1 to 6.
- The rectangular map prints two positive singular values and the output `[0. 0.]` for the input `(0, 0, 1)`.
- The loop multiplies 64×64 matrices with entries of variance `1/64` (so `n v_W = 1`), one more at each pass. For one matrix the mean squared singular value is close to 1, as section 3 predicts. After 30 the largest singular value is still of order one, the median is of order `10⁻⁵` and the smallest is at the limit of float64. This draw has mean squared singular value 0.333. The ensemble expectation is 1, but this experiment does not measure the frequency of large-gain draws. To derive the expectation, write `P_l = W_l P_{l−1}` and `P₀ = I`. Given the previous product, the new Gaussian matrix is independent and `E[W_lᵀW_l] = I`. Therefore `E[trace(P_lᵀP_l) | P_{l−1}] = trace(P_{l−1}ᵀP_{l−1})`. Averaging again and repeating gives expected trace n and expected mean squared singular value `n/n = 1`. This identity gives no tail-frequency measurement.

To see why the weight law matters, choose a random permutation of coordinates and independently flip each sign. Its matrix W has exactly one entry ±1 in each row and column, so `WᵀW = I`. Uniform permutations and independent fair signs give centered entries, each of variance `1/n`, with distinct entries uncorrelated. If `PᵀP = I`, then `(WP)ᵀ(WP) = PᵀWᵀWP = PᵀP = I`. Starting from identity, every product therefore has every singular value equal to 1. These random matrices satisfy the moment conditions but preserve every direction’s length.

**Picture.**

![Three curves of singular values, largest first, on a logarithmic vertical axis, for products of 1, 5 and 30 random 64 by 64 matrices. The curve for one matrix is nearly flat between about 2 and 0.01; the curve for five falls to about ten to the minus seven; the curve for thirty falls steadily from about 3 to about ten to the minus seventeen.](../../figures/NN08_singular_values_depth.png)

The horizontal axis is the index of the singular value, largest first; the vertical axis is its value, logarithmic. One matrix (solid) has singular values within about two orders of magnitude. The product of 30 (dotted) spans seventeen. Conclude: "the average squared gain is one" and "the map preserves signals" are different statements; this product of Gaussian matrices is strongly direction-dependent even with unit expected squared gain per layer.

**Common mistake.** Summarising a layer by one "gain" and multiplying such gains through depth as if directions did not matter. Steps 5 to 7 are the counterexample. How to notice: the claim does not say which input direction. The repair: compose the actual maps and then summarise, or state that the number is an average over random inputs.

**Why a researcher cares.** The measurements of sections 7 and 8 used random inputs and random probes, so they reported average behaviour. Real data and real loss gradients are not random directions. The ill-conditioning shown here is one reason that plain deep stacks are hard to optimise even when their average scale is right, and one motivation for the residual connections and normalisation layers of the Transformer. [Lesson 028](../../lessons/03_linear_algebra/028_symmetric_matrices_and_svd.md) defines singular values and [lesson 069](../../lessons/08_deeper_linear_algebra/069_singular_value_perturbations_and_uncertainty_aware_rank.md) treats numerical rank.

## 10. Measure variation within examples and offsets between units

For an activation array with m examples and n units, let μ_j be unit j’s mean across examples and v_j its population-divisor variance. Let μ be the overall mean. Expanding each H_ij−μ as (H_ij−μ_j)+(μ_j−μ) makes the cross term vanish after averaging examples. Thus pooled variance equals mean_jv_j plus variance_jμ_j. This is finite arithmetic; it needs no random-unit or independent-example assumption.

**Worked array:** unit 1 takes (−2,0,2), unit 2 takes (3,3,3). Their means are zero and three; variances are 8/3 and zero. Mean within-unit variance is 4/3. Variance of unit means is 9/4. Pooled mean is 3/2, second moment 35/6 and variance 43/12=4/3+9/4. Visible pooled spread includes offsets of the units; it is not all example variation.

The accepted normalized-uniform, centered-data, raw-sigmoid depth-12 seed-0 record has pooled final-H variance about .0146446833, mean within-unit variance about 6.7241860135×10⁻¹⁶, and variance of unit means about .0146446833. The report (not included in public edition) identifies the record and exact values, and prints all groups/seeds. This named illustration does not replace the full display. Its spread is overwhelmingly between unit means; calling it preserved variation across examples would misread the data.

Derivative RMS measures local slopes. Activation-adjoint RMS also includes downstream maps and the probe. Preactivation-adjoint RMS includes the local slope. Shared parameter gradients include upstream activations and sums over examples. A single pooled statistic cannot replace those objects or isolate a cause.

The recorded explorer (not included in public edition) preserves all five seed curves in both matched views. Its intervention is separately labeled; absent grid choices do not run new cells. Log display applies only to positive values and retains exact-zero counts and original numbers. The scalar calculations in the earlier four panels are educational examples; this explorer instead selects the accepted first record.

<div data-initialization-recorded-slot="true"></div>

### Step by step: splitting a pooled variance into its two parts

This part redoes the section's worked array with every number and then measures the two parts in a 12-layer sigmoid network.

**Say it aloud.**

- `pooled variance = mean_j v_j + variance_j μ_j`. "The pooled variance equals the mean over units of each unit's variance, plus the variance over units of the unit means."
- By meaning: "total spread equals spread across examples inside a unit, plus spread of the unit averages."
- "Within-unit" and "between-unit" are the usual short names for the two parts.

**How to think about it.**

1. What kind of object is being summarised? A table with one row per example and one column per unit.
2. Which axis carries information about the input? The example axis. If a unit gives the same value for every example, it tells the next layer nothing about which example it is.
3. What can a pooled statistic hide? Units that are constant across examples and differ from each other. The pooled variance is then positive although no unit responds to the input.
4. What should I report? Both parts, or at least the within-unit part, when the claim is "the signal about the input is preserved".

**By hand, every step.** Unit 1 takes `(−2, 0, 2)` over three examples; unit 2 takes `(3, 3, 3)`.

1. Unit means: `μ₁ = (−2 + 0 + 2)/3 = 0`; `μ₂ = 9/3 = 3`.
2. Unit variances (divisor 3): `v₁ = (4 + 0 + 4)/3 = 8/3`; `v₂ = 0`.
3. Mean within-unit variance: `(8/3 + 0)/2 = 4/3`.
4. Variance of the unit means: their mean is `3/2`; `((0 − 3/2)² + (3 − 3/2)²)/2 = (9/4 + 9/4)/2 = 9/4`.
5. Pooled, all six numbers: mean `(0 + 9)/6 = 3/2`. Second moment `(4 + 0 + 4 + 9 + 9 + 9)/6 = 35/6`. Variance `35/6 − 9/4 = 70/12 − 27/12 = 43/12`.
6. Check: `4/3 + 9/4 = 16/12 + 27/12 = 43/12`. The two parts add to the pooled variance.
7. Share of the pooled variance that is between units: `(9/4)/(43/12) = 27/43 ≈ 63%`.

**In Python, line by line.**

<!-- run:NN08-17 -->
```python
from fractions import Fraction

import numpy as np


def split(H):
    unit_means = H.mean(axis=0)
    return H.var(), H.var(axis=0).mean(), unit_means.var()


exact = [[Fraction(-2), Fraction(0), Fraction(2)], [Fraction(3)] * 3]
means = [sum(col) / 3 for col in exact]
within = sum(sum((x - m) ** 2 for x in col) / 3 for col, m in zip(exact, means)) / 2
between = sum((m - sum(means) / 2) ** 2 for m in means) / 2
print("by hand: within", within, " between", between, " sum", within + between)

rng = np.random.default_rng(0)
n, rows = 16, 64
X = rng.standard_normal((rows // 2, n))
H = np.vstack([X, -X])
a = np.sqrt(6 / (n + n))
print("layer   pooled variance   within units   between units")
for layer in range(1, 13):
    H = 1 / (1 + np.exp(-(H @ rng.uniform(-a, a, (n, n)))))
    if layer in (1, 2, 4, 12):
        pooled, within, between = split(H)
        print(f"{layer:5d}   {pooled:15.3e}   {within:12.3e}   {between:13.3e}")
```

<!-- out:NN08-17 -->
```text
by hand: within 4/3  between 9/4  sum 43/12
layer   pooled variance   within units   between units
    1         4.165e-02      4.165e-02       1.753e-32
    2         1.076e-02      1.922e-03       8.842e-03
    4         4.669e-03      6.402e-06       4.663e-03
   12         1.629e-02      5.566e-16       1.629e-02
```

- `split` returns the pooled variance `H.var()`, the mean of the per-unit variances `H.var(axis=0).mean()` (axis 0 is the example axis), and the variance of the unit means.
- The exact block is the by-hand array: `4/3`, `9/4`, `43/12`.
- The second block builds 64 centred input rows in opposite pairs, and passes them through 12 layers of 16 units with Glorot-uniform weights and the raw sigmoid `σ(z) = 1/(1+e^{−z})`.
- At layer 1 all the pooled variance is within units. By layer 4 nearly all of it is between units, and at layer 12 the within-unit part is of order `10⁻¹⁶` while the pooled variance is about 0.016. The examples have very small remaining differences; the pooled spread is dominated by differences between unit means. Nonzero within-unit variance does not establish identical outputs.

This is the pattern of the section's cited record (pooled about 0.0146, within about `6.7·10⁻¹⁶`). The numbers here are from this small re-creation with its own seed, not from the study's code, so they are close in kind and not equal.

**Common mistake.** Reading a healthy pooled variance at a deep layer as "the signal is preserved". How to notice: compute the variance along the example axis for each unit. The repair: report the within-unit part. Snippet NN08-13 in section 7 found the same failure in a stack of default PyTorch layers.

**Why a researcher cares.** The raw sigmoid has outputs between 0 and 1 with mean near 1/2, so each layer receives inputs with a large common offset; the next layer's preactivations are dominated by that offset times the sum of a unit's weights, which is the same for every example. Glorot and Bengio's paper reports this problem with sigmoid networks, and it is one reason activations centred at zero, and later normalisation layers, replaced it. When you read a plot labelled "activation variance by layer", ask along which axes the variance was taken.

## 11. A controlled probe is not every possible training loss

The study uses Ψ=ΣOQ with a fixed antithetic output probe Q, so dO=Q. Its output-bias derivative sums Q and is zero by construction. For centered opposite-paired inputs, zero biases and odd hidden activations, paired hidden adjoints are algebraically opposite and their summed bias derivatives also cancel. Floating reductions can leave residue. Raw sigmoid is not odd, and shifted inputs are not opposite pairs. Weight contributions can add even when bias contributions cancel.

**Worked probe limitation:** let two scalar inputs be −2,+2, output o=wx+b and probe values −1,+1. Ψ=−(−2w+b)+(2w+b)=4w, so ∂Ψ/∂w=4 and ∂Ψ/∂b=0. A supervised half-squared loss with both targets equal to one, at w=b=0, instead has weight derivative zero and bias derivative −2. These are different scalar functions. The probe’s blind bias direction does not prove that a bias is unimportant for a task. This hand loss calculation is not an additional dataset or training experiment.

All 330 cells retain one forward/reverse observation without updates. Five seeds, deliberately paired families, dependent antithetic rows and a fixed small architecture yield finite mechanism evidence. They do not supply held-out generalization, confidence bounds, a universal initializer ranking or a completed generic training framework. Never select a favorable seed and report it as the study.

### Step by step: the same model under a probe and under a loss

This part computes the section's two derivatives pairs by hand and symbolically. An **antithetic probe** pairs each row q with its negative −q. The negative probe row occupies the same paired position as the negative input row: if `X[i+m] = −X[i]`, use `Q[i+m] = −Q[i]`. Under odd activations and zero biases, paired slopes match, paired adjoints are opposite, and their bias-gradient sums cancel.

**Say it aloud.**

- `Ψ = Σ O·Q`. "Psi equals the sum of O times Q": a scalar made by weighting each output by a fixed number. Its derivative with respect to the output is `Q`.
- "Probe": a fixed array used in place of a loss gradient to start a reverse pass.
- By meaning: "a probe asks how sensitive the output is in one chosen direction; a loss asks how to reduce one chosen error."

**How to think about it.**

1. What kind of object is `Ψ`? A scalar function of the parameters, like a loss, with no targets in it.
2. What is fixed? The probe `Q` and the inputs. What varies? The parameters, when a derivative is taken.
3. What can a probe not see? Any parameter direction along which `Ψ` happens to be constant. For a probe whose entries sum to zero, the output bias is such a direction.
4. What does that mean for conclusions? A zero derivative under one probe is a fact about that probe.

**By hand, every step.** Inputs `x = −2` and `x = 2`, model `o = wx + b`.

1. Probe values `−1` and `+1`: `Ψ = (−1)(−2w + b) + (1)(2w + b)`.
2. Expand: `2w − b + 2w + b = 4w`.
3. `∂Ψ/∂w = 4`. `∂Ψ/∂b = 0`: `b` cancelled in step 2.
4. Half-squared loss with both targets 1: `L = ½(−2w + b − 1)² + ½(2w + b − 1)²`.
5. `∂L/∂w = (−2w + b − 1)(−2) + (2w + b − 1)(2)`. At `w = b = 0`: `(−1)(−2) + (−1)(2) = 2 − 2 = 0`.
6. `∂L/∂b = (−2w + b − 1) + (2w + b − 1)`. At `w = b = 0`: `−1 − 1 = −2`.
7. The probe has derivative 4 with respect to w and is independent of b everywhere. The loss has zero first-order sensitivity to w at this point, but does depend on w: expanding gives `L = (b − 1)² + 4w²`, so `L(0, 0) = 1` and `L(1, 0) = 5`. Its bias derivative here is −2. A zero derivative at one point is not independence.

**In Python, line by line.**

<!-- run:NN08-18 -->
```python
import sympy as sp

w, b = sp.symbols("w b")
xs, probe, targets = [-2, 2], [-1, 1], [1, 1]
outputs = [w * x + b for x in xs]
psi = sp.expand(sum(q * o for q, o in zip(probe, outputs)))
loss = sum((o - t) ** 2 for o, t in zip(outputs, targets)) / 2
at_zero = {w: 0, b: 0}
print("Psi =", psi, "  dPsi/dw =", sp.diff(psi, w), "  dPsi/db =", sp.diff(psi, b))
print("at w = b = 0:  dL/dw =", sp.diff(loss, w).subs(at_zero), "  dL/db =", sp.diff(loss, b).subs(at_zero))
print("sum of the probe:", sum(probe))
```

<!-- out:NN08-18 -->
```text
Psi = 4*w   dPsi/dw = 4   dPsi/db = 0
at w = b = 0:  dL/dw = 0   dL/db = -2
sum of the probe: 0
```

- `outputs` holds the two symbolic outputs. `sp.expand` multiplies out and collects: `Ψ = 4*w`.
- `sp.diff(expr, w)` differentiates; `.subs(at_zero)` substitutes `w = 0, b = 0`.
- The probe sums to zero, which is why the bias cancels: `∂Ψ/∂b` is the sum of the probe.

**Why a researcher cares.** The measurements in sections 7 and 8 of this layer started the reverse pass from random numbers, which is also a probe and not a loss. They show how a layer stack transmits sensitivities; they are not gradients of any training objective. Keep the sentence "measured with a random probe at initialisation" attached to such numbers when you report them.

## 12. Connect the next experiment without retroactively explaining the last one

Paper04 (not included in public edition) retained one successful symmetry run and four missing all positive cases under the same frozen budget. Those observations motivate investigating signals; this new study does not isolate initialization as their cause. A later training experiment would need its own objective, data partition, optimizer/update state, budget, negative controls and all-outcome protocol. No such experiment is silently added by displaying a derivative curve.

The [Transformer reconstruction](../../documents/03_transformer/notebooks/README.md) teaches residual and normalization derivatives. A residual x+F(x) has Jacobian I+J_F; even mean removal has Jacobian I−11ᵀ/n and couples coordinates. Plain iid fan factors cannot replace those actual derivatives. No original-scale Transformer or benchmark training conclusion follows here.

Continue to the [14 new transfer exercises](initialization/EXERCISES.md) before reading [their complete solutions](initialization/SOLUTIONS.md). The [paper tutorial](../../documents/05_initialization/TUTORIAL.md), [24 reconstruction problems](../../documents/05_initialization/EXERCISES.md) and [solutions](../../documents/05_initialization/SOLUTIONS.md) provide the full derivations/manual assembly. Read the accepted frozen protocol (not included in public edition), actual model (not included in public edition), diagnostic definitions (not included in public edition) and all-outcome report (not included in public edition) as a connected route. The scientific package stays at its historical path, preserving the original source and result identities.

### Step by step: a residual connection, mean removal, and the Transformer's own initialisation

This part computes the two Jacobians the section names, measures what a residual connection does to the 30-layer experiment, and measures the initialisation that `code/transformer.py` applies.

**Say it aloud.**

- `x + F(x)`. "x plus F of x": a **residual** connection; the layer's input is added to its output.
- `I + J_F`. "I plus J sub F": the Jacobian of `x + F(x)`; the identity plus the Jacobian of `F`.
- In `I − 11ᵀ/n`, `1` denotes the n-entry column vector of ones, and `1ᵀ` is its row transpose. Their outer product `11ᵀ` is the n×n all-ones matrix, not the scalar eleven. Read the formula as “I minus the outer product of the ones vector with itself, divided by n”: the Jacobian of subtracting the coordinate mean. Indeed `(11ᵀ/n)x` puts `(x₁ + ⋯ + x_n)/n` in every coordinate.
- `N(0, D^{−0.5})` in the comment of `code/transformer.py`. "Normal with mean zero and standard deviation D to the power minus one half."

**How to think about it.**

1. What changes in the recurrence with a residual connection? The plain layer multiplies the second moment by a factor. For the linear branch `F(x) = xW` with centred weights independent of x, the cross term vanishes and the factor is `1 + (branch factor)`. For a general branch retain `2E[x_i F_i(x)]` until its cancellation is proved. For example, x = 1, W equally likely ±1, and `F(x) = ReLU(xW)` give `E[F²] = E[xF] = 1/2`. The residual second moment is `1 + 2·(1/2) + 1/2 = 5/2`, not `3/2`.
2. What follows for that linear branch? A branch factor far below one, which erased the signal in a plain stack, leaves the signal almost unchanged in a residual stack. A branch factor of one doubles the second moment at every layer.
3. What does mean removal do to a Jacobian? It couples coordinates: changing one coordinate changes the mean and therefore every output.
4. What is not being claimed? That the plain-network formulas of this chapter describe a Transformer. The section says so; the numbers below are for plain and residual stacks of random linear maps.

**By hand, every step.**

Task A: the Jacobian of mean removal for `n = 3`. The map is `yᵢ = xᵢ − (x₁ + x₂ + x₃)/3`.

1. `∂yᵢ/∂xᵢ = 1 − 1/3 = 2/3`. `∂yᵢ/∂x_k = −1/3` for `k ≠ i`.
2. The Jacobian has `2/3` on the diagonal and `−1/3` elsewhere: `I − 11ᵀ/3`.
3. Apply it to `(1, 1, 1)`: each entry is `2/3 − 1/3 − 1/3 = 0`. A change that raises every coordinate equally is erased.
4. Apply it to `(1, −1, 0)`: `(2/3 + 1/3, −1/3 − 2/3, −1/3 + 1/3) = (1, −1, 0)`. A change with zero mean passes unchanged.

Task B: a residual stack. Per coordinate, with centred weights independent of `x`: `E[(x + xW)ᵢ²] = E[xᵢ²] + 2E[xᵢ(xW)ᵢ] + E[(xW)ᵢ²]`.

1. The middle term is zero: `(xW)ᵢ` is a sum of products of a centred weight and an input, and the weights are independent of `x` (the argument of section 3, step 9).
2. The last term is `n v_W q` (section 3).
3. So `q_next = (1 + n v_W)·q`.
4. With `n v_W = 1/4`: factor 1.25 per layer; over 30 layers `1.25^30 ≈ 808` in second moment, `√808 ≈ 28` in RMS. The plain stack gave `0.5^30 ≈ 10⁻⁹` in RMS.
5. With `n v_W = 0.01`: `1.01^30 ≈ 1.35` in second moment, 1.16 in RMS.

Task C: the Transformer's embedding scale. `code/transformer.py` draws the embedding table with standard deviation `D^{−0.5}`, and the model multiplies embeddings by `√D`.

1. Variance of a table entry: `(D^{−0.5})² = 1/D`.
2. After multiplying by `√D`: variance `D · (1/D) = 1`. This is the comment's "after the sqrt(D) scaling they have unit variance".
3. For `D = 512`: standard deviation `1/√512 ≈ 0.04419`.

**In Python, line by line.**

<!-- run:NN08-19 -->
```python
import math

import numpy as np
import torch

J = np.eye(3) - np.ones((3, 3)) / 3
print("mean-removal Jacobian row 1:", np.round(J[0], 4), "  J @ (1,1,1) =", np.round(J @ np.ones(3), 12),
      "  J @ (1,-1,0) =", np.round(J @ np.array([1.0, -1.0, 0.0]), 12))

rng = np.random.default_rng(0)
width = 256
for n_times_v in (0.25, 0.01):
    plain = residual = rng.standard_normal((256, width))
    for _ in range(30):
        W = rng.standard_normal((width, width)) * math.sqrt(n_times_v / width)
        plain = plain @ W
        residual = residual + residual @ W
    print(f"n*v_W = {n_times_v}: RMS after 30 linear layers, plain {math.sqrt((plain ** 2).mean()):.3g}"
          f"  residual {math.sqrt((residual ** 2).mean()):.3g}  predicted residual {(1 + n_times_v) ** 15:.3g}")

torch.manual_seed(0)
D = 512
table = torch.empty(1000, D)
torch.nn.init.normal_(table, mean=0.0, std=D ** -0.5)
print(f"embedding table: std {table.std(correction=0).item():.5f}  D^-0.5 = {D ** -0.5:.5f}  std after * sqrt(D): {(table * math.sqrt(D)).std(correction=0).item():.4f}")
for n_in, n_out in ((512, 2048), (2048, 512), (512, 512)):
    weight = torch.empty(n_out, n_in)
    torch.nn.init.xavier_uniform_(weight)
    v = weight.var(correction=0).item()
    print(f"xavier_uniform_ {n_in}->{n_out}: largest |w| {weight.abs().max().item():.5f}  sqrt(6/(n_in+n_out)) = {math.sqrt(6 / (n_in + n_out)):.5f}"
          f"  F = n_in*var = {n_in * v:.3f}  R = n_out*var = {n_out * v:.3f}")
```

<!-- out:NN08-19 -->
```text
mean-removal Jacobian row 1: [ 0.6667 -0.3333 -0.3333]   J @ (1,1,1) = [0. 0. 0.]   J @ (1,-1,0) = [ 1. -1.  0.]
n*v_W = 0.25: RMS after 30 linear layers, plain 9.47e-10  residual 28.2  predicted residual 28.4
n*v_W = 0.01: RMS after 30 linear layers, plain 1.04e-30  residual 1.17  predicted residual 1.16
embedding table: std 0.04423  D^-0.5 = 0.04419  std after * sqrt(D): 1.0008
xavier_uniform_ 512->2048: largest |w| 0.04841  sqrt(6/(n_in+n_out)) = 0.04841  F = n_in*var = 0.400  R = n_out*var = 1.599
xavier_uniform_ 2048->512: largest |w| 0.04841  sqrt(6/(n_in+n_out)) = 0.04841  F = n_in*var = 1.604  R = n_out*var = 0.401
xavier_uniform_ 512->512: largest |w| 0.07655  sqrt(6/(n_in+n_out)) = 0.07655  F = n_in*var = 0.998  R = n_out*var = 0.998

```

- The first line is Task A: the row `(2/3, −1/3, −1/3)`, the erased constant direction and the unchanged zero-mean direction.
- The loop runs the same weights through a plain stack (`plain @ W`) and a residual stack (`residual + residual @ W`). The residual results match `(1 + n v_W)^15`, Task B.
- `torch.nn.init.normal_(table, mean=0.0, std=D ** -0.5)` is the call at line 296 of `code/transformer.py`; the measured standard deviation is near `1/√512`, and after scaling by `√D` it is near 1.
- `xavier_uniform_` is the call at line 298. For the feed-forward shapes of the base model the forward and backward factors are 0.4 and 1.6, or the reverse; for a square 512→512 matrix both are 1. Section 6 computed the same numbers by hand.

**Common mistake.** Explaining a training failure by an initialisation plot made afterwards on a different setup. The section's title warns against it. How to notice: the explanation has no experiment in which the initialisation alone was changed. The repair: change one thing, keep the data split, optimiser, budget and seeds fixed, run every seed, and report every outcome.

**Why a researcher cares.** [The line-by-line walk-through, part 5](../../../tutorial/00_transformer_line_by_line_5_decoder_and_full_model.md) reads `_init_weights` in `code/transformer.py` (lines 289 to 298) line by line: `xavier_uniform_` for non-embedding matrices, a normal law with standard deviation `D^{−0.5}` for the embedding tables, one-axis parameters left at their defaults. With this chapter you can say what each choice does to the factors `F` and `R`, and why the plain-stack analysis is only part of the story for a model with residual connections and layer normalisation.

## Translation practice

Translate a verbal premise into a formula, then into the named arrays whose values an implementation must preserve. These are hand calculations, not extra study cells.

**From an ensemble sentence to four gains.** “A 12→4 linear bank has independent centered normalized-uniform weights, independent of a centered input with unit coordinate second moments.” Its weight variance is 2/(12+4)=1/8 and uniform bound is √(3/8). One output coordinate has second moment 12/8=3/2. For an independent centered output probe with unit coordinate second moments, one input adjoint has second moment 4/8=1/2. There are twelve input and four output coordinates, so the forward expected squared-length ratio is 1/2, and the reverse ratio is 3/2. These numbers summarize that probability model. They are not four guaranteed gains of a particular sampled bank.

**From reused parameters to a reduction axis.** Let H have shape (3,2) and W shape (2,4). Z and dZ have shape (3,4), so HᵀdZ has shape (2,4) and dZWᵀ has shape (3,2). If the three dZ rows are (1,−2,3,0), (−1,4,0,2) and (2,−1,−3,−2), the shared bias derivative is (2,1,0,0): sum the example axis, retaining the four outgoing coordinates. The reduction does not invent a mean. Any normalization required by the scalar objective must already be reflected in dZ; averaging again changes that objective's derivative.

**From a table to an interpretation.** For two unit columns (0,2) and (2,2), their means are one and two and their variances are one and zero. Pooled mean is 3/2; second moment is three; centered variance is 3/4. Mean within-unit variance is 1/2 and variance of unit means is 1/4, adding to 3/4. A display of pooled variance alone cannot tell you that the second unit is constant across examples. This is finite arithmetic with divisor two per unit and divisor four when pooled, not a random-unit inference.

## Exercises

Work the [14 transfer exercises](initialization/EXERCISES.md) before opening their answers. They ask you to change the centering/independence premises, derive an alternative gain criterion, break a neuron-symmetry hypothesis, orient a noncommuting reverse map and interpret an actual named record. Write each hypothesis and intermediate shape as part of your answer; a correct final scalar with the wrong probability space is incomplete.

The [paper's separate 24 reconstruction problems](../../documents/05_initialization/EXERCISES.md) extend the route into the full forward/cache/reverse assembly. Those problems are complementary to these fourteen transfers, not additional experiments or a second copy of the same assessment.

## Worked solutions

Use the [complete fourteen solutions](initialization/SOLUTIONS.md) to check every intermediate calculation after your attempt. For the ordered-map problem, verify the independent expected JVP before using the transpose identity: a wrong map can be internally self-consistent. For the retained-record problem, distinguish within-unit example variation, unit offsets and input-null directions before discussing signal size.

The [paper solutions](../../documents/05_initialization/SOLUTIONS.md) provide its twenty-four full answers, including the nonsquare manual reverse example. A successful comparison with either solution set verifies that exercise's calculation; it does not create a new training result or universal initializer recommendation.

## Checkpoint

Without notes, define μ/q/v and their probability space; derive both one-step factors; convert a uniform bound; prove the identical-pair hypotheses; compute a noncommuting JVP/VJP witness; explain why a rectangular positive singular list is not injectivity; and decompose pooled spread. Then identify, by name and axes, every array in one manual forward/reverse pass. Finally predict three failure witnesses: sharing centered weights leaves a cross term, a reversed map order changes the JVP, and a pooled variance can hide nearly constant examples. Read the code only after making those predictions.

The accepted mathematical teaching does not by itself register this chapter: actual canonical desktop source/navigation/control acceptance remains a separate publication gate.

## Thinking like a researcher

### Questions to ask every time

Ask these whenever a paper, a library or a colleague mentions an initialisation.

1. What is random in this statement: the weights, the data, or both? Is it about the ensemble of possible draws or about the one drawn network?
2. Is the number a bound, a standard deviation or a variance? Convert it to a variance before comparing.
3. Which axis of the weight array counts incoming coordinates? What is `n_in × var(W)` when measured on the array?
4. Which activation follows the layer, and what does it do to the second moment (identity: 1; ReLU: 1/2; tanh: near 1 only for small signals)?
5. What is the per-layer factor, and what is that factor to the power of the depth?
6. Is the claim about one coordinate or about the whole vector, forward or backward?
7. Was the mean subtracted, and along which axis? Is the reported spread across examples or between units?
8. Has the backward direction been measured, or only the forward one?
9. Was the reverse pass started from a loss or from a probe? Was the reverse code checked against a finite difference?
10. How many seeds, and are all of them shown?
11. Does the architecture have residual connections or normalisation? If so, which part of the plain-stack analysis still applies?
12. Is the conclusion about signal sizes at step 0, or about training? What experiment would connect the two?

### Where this lives in real systems

Each pointer below was opened and checked on 2026-12-08.

- **The Transformer of this course.** `code/transformer.py`, method `_init_weights` (lines 289 to 298): `nn.init.normal_(p, mean=0.0, std=self.cfg.d_model ** -0.5)` for embedding tables whose names contain `lut`, and `nn.init.xavier_uniform_(p)` for other parameters with more than one axis. [The line-by-line walk-through, part 5](../../../tutorial/00_transformer_line_by_line_5_decoder_and_full_model.md) reads these lines one at a time and counts the tensors affected.
- **The 30-layer experiment in the main tutorial.** [Chapter 18, section 18.8](../../../tutorial/18_optimization_deep_dive.md) prints activation standard deviations through 30 ReLU layers for four initialisations and explains why residual connections and layer normalisation make the Transformer less sensitive.
- **The papers.** [The paper tutorial](../../documents/05_initialization/TUTORIAL.md) reads Glorot and Bengio (2010) and He and co-authors (2015) equation by equation; its sections 5 to 9 cover the same derivations in the papers' notation.
- **The probability behind it.** [Lesson 055](../../lessons/06_probability/055_variance_covariance_and_correlation.md) derives the variance of a sum and of an average of independent terms, the one fact that section 3 rests on. [Lesson 058](../../lessons/06_probability/058_concentration_and_laws_of_large_numbers.md) explains why an average over many units is close to its expectation, which is why the measured RMS of a 256-wide layer follows the ensemble formula.
- **Reporting.** [Chapter 42](../../../tutorial/42_evaluation.md), section 42.9, and [the statistics unit 4B.6](../../../tutorial/00_math_foundations_4b_statistics_for_experiments.md) on the standard error apply to initialisation studies as to any other: several seeds, all reported, with their spread.
- **PyTorch.** `torch.nn.Linear.reset_parameters` in the installed PyTorch 2.15 (section 5 printed the line), and the documented formulas of `torch.nn.init`.

### A small investigation

Section 7 predicted the per-layer factor for ReLU and checked it at three scales with one seed. Two questions remain. Is the predicted slope right at other scales and for every seed? And how much does one draw differ from another, as a function of width?

- **Prediction, written before running.** (1) For ReLU layers with `n·v_W = c`, the logarithm of the RMS falls or rises by `½·ln(c/2)` per layer: −0.347 for `c = 1`, −0.144 for `c = 1.5`, 0 for `c = 2`, +0.203 for `c = 3`. (2) At `c = 2`, the logarithm of the RMS at layer 30 varies from seed to seed, and its standard deviation across seeds halves when the width is multiplied by four, because each layer's second moment is an average over `width` units and the spread of an average falls as one over the square root of the count (lesson 058).
- **Method.** 30 ReLU layers, normal weights with variance `c/width`, no biases, 64 standard-normal input rows. For (1): width 256, seeds 0 to 4, a straight line fitted to log RMS against layer for each seed. For (2): widths 32, 128 and 512, seeds 0 to 23, the standard deviation across seeds of log RMS at layer 30.
- **Criterion, decided before running.** (1) passes if, for every `c`, every one of the five fitted slopes is within 0.03 of the prediction. (2) passes if each of the two ratios of standard deviations (32 to 128, 128 to 512) lies between 1.4 and 2.8; the range is a deliberately broad accuracy criterion, not a confidence interval. As a rough comparison, independent normally distributed seed outcomes give relative standard error of an estimated standard deviation approximately `1/√(2(m−1))`. This uses `Var(s²) = 2σ⁴/(m−1)` and the local square-root slope `1/(2σ)`. For m = 24 it is about 0.147, or 15 percent. The divisor-m standard deviation differs by a fixed scale, so the relative approximation is the same. Normality of these log-RMS outcomes has not been established; this is not a measured uncertainty for the experiment.

<!-- run:NN08-20 -->
```python
import math

import numpy as np


def log_rms(c, width, seed, depth=30, batch=64):
    rng = np.random.default_rng(seed)
    H = rng.standard_normal((batch, width))
    out = []
    for _ in range(depth):
        H = np.maximum(H @ (rng.standard_normal((width, width)) * math.sqrt(c / width)), 0)
        out.append(0.5 * math.log((H ** 2).mean()))
    return out


layers = np.arange(1, 31)
for c in (1.0, 1.5, 2.0, 3.0):
    slopes = [np.polyfit(layers, log_rms(c, 256, seed), 1)[0] for seed in range(5)]
    predicted = 0.5 * math.log(c / 2)
    print(f"c = {c}: predicted slope {predicted:+.4f}  five seeds {np.round(slopes, 4)}"
          f"  largest distance {max(abs(s - predicted) for s in slopes):.4f}")
spreads = []
for width in (32, 128, 512):
    finals = [log_rms(2.0, width, seed)[-1] for seed in range(24)]
    spreads.append(float(np.std(finals)))
    print(f"width {width:3d}: standard deviation across 24 seeds of log RMS at layer 30 = {spreads[-1]:.3f}")
print("ratios:", round(spreads[0] / spreads[1], 2), round(spreads[1] / spreads[2], 2))
```

<!-- out:NN08-20 -->
```text
c = 1.0: predicted slope -0.3466  five seeds [-0.365  -0.3434 -0.3336 -0.3529 -0.3456]  largest distance 0.0184
c = 1.5: predicted slope -0.1438  five seeds [-0.1622 -0.1407 -0.1309 -0.1502 -0.1429]  largest distance 0.0184
c = 2.0: predicted slope +0.0000  five seeds [-0.0184  0.0031  0.013  -0.0063  0.001 ]  largest distance 0.0184
c = 3.0: predicted slope +0.2027  five seeds [0.1843 0.2059 0.2157 0.1964 0.2037]  largest distance 0.0184
width  32: standard deviation across 24 seeds of log RMS at layer 30 = 0.890
width 128: standard deviation across 24 seeds of log RMS at layer 30 = 0.503
width 512: standard deviation across 24 seeds of log RMS at layer 30 = 0.200
ratios: 1.77 2.51
```

The four scale comparisons reuse the same draws for each seed. ReLU obeys `ReLU(a z) = a ReLU(z)` for a > 0, so `H_l(c) = (c/2)^(l/2) H_l(2)` for these matched, bias-free networks. Their fitted slopes therefore differ by exactly `½ ln(c/2)` in exact arithmetic. The identical printed slope errors are not four independent confirmations.

How the snippet works. `log_rms` returns, for each layer, half the logarithm of the mean square of the activations, which is the logarithm of the RMS. `np.polyfit(layers, values, 1)[0]` is the slope of the least-squares straight line. The second loop collects the layer-30 value for 24 seeds and takes the standard deviation across seeds.

- **Result.** Both predictions pass. Every fitted slope is within 0.02 of its prediction, inside the 0.03 allowed. The spread across seeds is 0.89 at width 32, 0.50 at width 128 and 0.20 at width 512; the ratios 1.77 and 2.51 lie inside the range 1.4 to 2.8.
- **What would have changed my mind.** A slope error above 0.03 would fail this finite-width accuracy criterion, not refute the exact ensemble half for symmetric preactivations. A finite draw and a logarithm can shift the fitted slope: `E[log Q]` need not equal `log E[Q]`. Ratios near 1 would fail the proposed width-scaling criterion for these draws; more seeds and widths would be needed to test its explanation.
- **What this shows and does not show.** It shows that the fitted slopes meet the stated criterion at four matched scales and five seeds. Narrow deep ReLU networks also differ substantially across these draws. At width 32, let m be the mean of the 24 log-RMS values and s their standard deviation, about 0.89. The geometric mean RMS is `exp(m)`. Moving from m to `m + s` in log RMS multiplies RMS by `exp(s) ≈ exp(0.89) ≈ 2.44`; moving to `m − s` divides by the same factor. This is a one-standard-deviation displacement relative to the geometric mean, not a defined typical ratio between two draws or a coverage probability. It does not show anything about training, about other activations, or about networks with biases, residual connections or normalisation. The two ratios are on either side of 2 and 24 seeds cannot say more than "consistent with halving".

### Say it in one minute

Practise this aloud until you can say it without reading.

"Initialisation chooses the weight arrays once, often at random so that units differ; units with matching incoming and outgoing parameters, biases, update states and operations would receive equal gradients and stay equal. For fresh weights that are centred, uncorrelated with each other and independent of the inputs, the second moment of one unit's output is the weight variance times the sum of the inputs' second moments: n-in times v-W times q. The cross terms vanish because of the weights, not because of the inputs. Keeping that factor at one gives the fan-in rule, variance one over n-in. Backward, the same sum runs over the units a coordinate feeds, so the factor is n-out times v-W. Glorot and Bengio use two divided by the sum of n-in and n-out; the uniform bound is the square root of six divided by the square root of that same sum, because a uniform on minus a to a has variance a squared over three. ReLU zeroes the negative half of a symmetric preactivation, which halves the second moment, so He and co-authors use variance two over n-in. A per-layer factor compounds as a power of the depth: over thirty layers, a factor of one half per layer in second moment gives an RMS factor of approximately three times ten to the minus five. PyTorch's default for a linear layer is a uniform bound of one over root n-in, which gives a weight contribution of one third before activation; default biases add a second-moment term. Every one of these is a statement about expected sizes at initialisation, checked forward and backward by measurement; none is a statement about training."

## More practice, fully worked

Try each problem on paper before reading its solution.

**Problem 1 (by hand: three rules for one layer).** A layer has 784 inputs and 128 outputs. Give the weight variance, the standard deviation and the uniform bound for (a) Glorot's rule and (b) He's rule, and (c) the forward factor `n_in·v_W` of the PyTorch `Linear` default.

*Solution.*

1. (a) `v_W = 2/(784 + 128) = 2/912 ≈ 0.002193`. Standard deviation `√(2/912) ≈ 0.04683`. Bound `√(6/912) ≈ 0.08111` (both rounded to five decimal places).
2. (b) `v_W = 2/784 ≈ 0.002551`. Standard deviation `√(2/784) = √2/28 ≈ 0.05051`. Bound `√(6/784) = √6/28 ≈ 0.08748`.
3. (c) The default bound is `1/√784 = 1/28 ≈ 0.03571`; `v_W = (1/784)/3 = 1/2352`; `n_in·v_W = 784/2352 = 1/3`.
4. Check of (a): forward factor `784·2/912 ≈ 1.719`, backward factor `128·2/912 ≈ 0.281`. They are far from one because the two widths are far apart; their average, weighted as `(F + R)/2`, is exactly 1.

**Problem 2 (by hand: compounding).** A plain network has 10 ReLU layers of equal width, with weights at the PyTorch `Linear` default and no biases. The input RMS is 1. (a) What is the predicted RMS after 10 layers? (b) By what factor must each weight be multiplied to make the per-layer factor one?

*Solution.*

1. Per layer the second moment is multiplied by `½·n·v_W = ½·(1/3) = 1/6`.
2. After 10 layers: `(1/6)^10` in second moment, so `(1/6)^5 = 1/7776 ≈ 1.29·10⁻⁴` in RMS. (Snippet NN08-13 measured `8.85·10⁻⁵` at layer 10.)
3. (b) The variance must be multiplied by 6 to turn `1/6` into 1. A variance scales with the square of the weights, so each weight is multiplied by `√6 ≈ 2.449`.
4. Check: the default bound `1/√n` times `√6` is `√(6/n)`, which is He's rule as a uniform bound (`√(3·2/n)`).

**Problem 3 (find and repair the error).** This code is meant to initialise a ReLU layer "with standard deviation one over root n" and is then used in a 20-layer network whose activations vanish.

```text
W = rng.uniform(-1 / np.sqrt(n_in), 1 / np.sqrt(n_in), (n_in, n_out))
```

Find two separate errors, say how to notice each, and repair the line.

*Solution.*

1. First error: `1/√n_in` is used as a uniform bound, not as a standard deviation. The variance is `(1/n_in)/3`, so `n_in·v_W = 1/3`, not 1.
2. Second error: even with variance `1/n_in`, a ReLU layer halves the second moment. The rule for ReLU is variance `2/n_in`.
3. With both errors the per-layer factor is `1/6`; over 20 layers the RMS is multiplied by `(1/6)^10 ≈ 1.7·10⁻⁸`.
4. How to notice: measure `n_in * W.var()` (it prints 0.33, not 2), and print the RMS after each layer.
5. Repair: the bound for variance `2/n_in` is `√(3·2/n_in) = √(6/n_in)`.

<!-- run:NN08-21 -->
```python
import numpy as np


def rms_after(make_weights, depth=20, width=256):
    rng = np.random.default_rng(0)
    H = rng.standard_normal((128, width))
    for _ in range(depth):
        H = np.maximum(H @ make_weights(rng, width), 0)
    return float(np.sqrt((H ** 2).mean()))


def wrong(rng, n):
    return rng.uniform(-1 / np.sqrt(n), 1 / np.sqrt(n), (n, n))


def repaired(rng, n):
    return rng.uniform(-np.sqrt(6 / n), np.sqrt(6 / n), (n, n))


rng = np.random.default_rng(1)
print("n * var(W): wrong", round(256 * wrong(rng, 256).var(), 3), "  repaired", round(256 * repaired(rng, 256).var(), 3))
print(f"RMS after 20 ReLU layers: wrong {rms_after(wrong):.3g} (predicted {(1 / 6) ** 10:.3g})   repaired {rms_after(repaired):.3g}")
```

<!-- out:NN08-21 -->
```text
n * var(W): wrong 0.334   repaired 1.992
RMS after 20 ReLU layers: wrong 2.77e-08 (predicted 1.65e-08)   repaired 1.68
```

The wrong line gives `n·var(W)` near 1/3 and an RMS of `2.8·10⁻⁸`, within a factor of two of the predicted `1.7·10⁻⁸` after twenty compounding layers; the repaired line gives `n·var(W)` near 2 and an RMS of order one.

**Problem 4 (explain aloud).** A colleague says: "The variance formula assumes the inputs to a layer are independent of each other, and activations in a real network are correlated, so the formula does not apply." Answer in four or five spoken sentences.

*Model answer.* "The formula for the second moment of one unit, n times the weight variance times the input second moment, does not need the inputs to be independent of each other. When you square the sum, each cross term is the expectation of a product of two different weights times a product of two inputs; because the weights are independent of the inputs, it factors, and the weight part is zero because different weights are centred and uncorrelated. So the cross terms vanish whatever the correlation between inputs is. Sufficient assumptions are that the weight vector is independent of the input vector and its coordinates are centred, pairwise uncorrelated and have the stated second moments. Mutual independence among weights is stronger than needed. For example, weights equally likely to be (1,0), (−1,0), (0,1), (0,−1) are dependent but centred and uncorrelated. Each has variance 1/2; with H₁ = H₂ = 1 the output second moment is 1, exactly `(1/2)(1 + 1)`. The weight/input independence is not assured after training. For one fixed drawn network across data the ensemble argument does not apply, where input correlations do matter. So the formula applies to the expected size at initialisation, which is what it is used for." (Snippet NN08-05 measured it with inputs of correlation 0.36.)

**Problem 5 (coding).** Write `init_weights(n_in, n_out, rule, rng)` returning an array of shape `(n_in, n_out)` for `rule` in `"glorot_uniform"`, `"he_normal"` and `"torch_default"`. Test it by measuring the variance and the largest magnitude for a 300→100 layer, and check the leaky-ReLU gain: for negative slope `α` the second-moment factor is `(1 + α²)/2`.

*Solution.*

<!-- run:NN08-22 -->
```python
import math

import numpy as np


def init_weights(n_in, n_out, rule, rng):
    if rule == "glorot_uniform":
        bound = math.sqrt(6 / (n_in + n_out))
        return rng.uniform(-bound, bound, (n_in, n_out))
    if rule == "he_normal":
        return rng.standard_normal((n_in, n_out)) * math.sqrt(2 / n_in)
    if rule == "torch_default":
        bound = 1 / math.sqrt(n_in)
        return rng.uniform(-bound, bound, (n_in, n_out))
    raise ValueError(f"unknown rule: {rule}")


rng = np.random.default_rng(0)
expected = {"glorot_uniform": 2 / 400, "he_normal": 2 / 300, "torch_default": 1 / 900}
for rule, variance in expected.items():
    W = init_weights(300, 100, rule, rng)
    print(f"{rule:15s} shape {W.shape}  measured variance {W.var():.6f}  expected {variance:.6f}  largest |w| {np.abs(W).max():.4f}")
try:
    init_weights(300, 100, "zeros", rng)
except ValueError as error:
    print("ValueError:", error)

z = rng.standard_normal(1_000_000)
for alpha in (0.0, 0.01, 0.25, 1.0, math.sqrt(5)):
    leaky = np.where(z > 0, z, alpha * z)
    print(f"alpha = {alpha:.4f}: measured factor {(leaky ** 2).mean() / (z ** 2).mean():.4f}  (1 + alpha^2)/2 = {(1 + alpha ** 2) / 2:.4f}"
          f"  gain sqrt(2/(1 + alpha^2)) = {math.sqrt(2 / (1 + alpha ** 2)):.4f}")
```

<!-- out:NN08-22 -->
```text
glorot_uniform  shape (300, 100)  measured variance 0.004964  expected 0.005000  largest |w| 0.1225
he_normal       shape (300, 100)  measured variance 0.006713  expected 0.006667  largest |w| 0.3864
torch_default   shape (300, 100)  measured variance 0.001106  expected 0.001111  largest |w| 0.0577
ValueError: unknown rule: zeros
alpha = 0.0000: measured factor 0.5009  (1 + alpha^2)/2 = 0.5000  gain sqrt(2/(1 + alpha^2)) = 1.4142
alpha = 0.0100: measured factor 0.5010  (1 + alpha^2)/2 = 0.5000  gain sqrt(2/(1 + alpha^2)) = 1.4141
alpha = 0.2500: measured factor 0.5321  (1 + alpha^2)/2 = 0.5312  gain sqrt(2/(1 + alpha^2)) = 1.3720
alpha = 1.0000: measured factor 1.0000  (1 + alpha^2)/2 = 1.0000  gain sqrt(2/(1 + alpha^2)) = 1.0000
alpha = 2.2361: measured factor 2.9964  (1 + alpha^2)/2 = 3.0000  gain sqrt(2/(1 + alpha^2)) = 0.5774
```

`uniform` takes lower and upper bounds. `standard_normal((n_in, n_out))` takes the array shape and returns unit-variance samples; multiplying them by `√(2/n_in)` gives variance `2/n_in`. The measured variances match the expected ones, and an unknown rule raises an error instead of silently returning something. The second block applies a leaky ReLU, `z` for positive `z` and `αz` otherwise, to a symmetric sample: the positive half contributes `½E[Z²]` and the negative half `α²·½E[Z²]`, so the factor is `(1 + α²)/2`, and the gain that cancels it is `√(2/(1 + α²))`. That is the PyTorch documentation's leaky-ReLU gain and He and co-authors' equation (15). At `α = √5` the gain is `√(1/3) ≈ 0.5774` (four decimal places): the number inside `torch.nn.Linear`'s default.

**Problem 6 (connects to machine learning: the base Transformer's numbers).** In the base Transformer `d_model = 512` and the feed-forward block is 512 → 2048 → 512, initialised with Glorot's uniform rule. (a) Give the uniform bound for the first matrix. (b) Give the forward factor `F` for each of the two matrices and their product. (c) The embedding table is drawn with standard deviation `512^{−0.5}` and multiplied by `√512` in the model. What is the variance of a scaled embedding coordinate?

*Solution.*

1. (a) `√(6/(512 + 2048)) = √(6/2560) = √0.00234375 ≈ 0.04841`.
2. (b) `v_W = 2/2560 = 1/1280` for both matrices (the sum of the fans is the same). First matrix: `F = 512/1280 = 0.4`. Second: `F = 2048/1280 = 1.6`. Product: `0.64`.
3. With a ReLU between them the second-moment factor of the block's branch is about `0.4 · ½ · 1.6 = 0.32` under this chapter's model.
4. (c) `(512^{−0.5})² · 512 = (1/512)·512 = 1`.
5. Snippet NN08-19 measured the bound 0.04841, the factors 0.400 and 1.604, and the scaled standard deviation 1.0008. The residual addition changes the scale calculation; the branch factor alone cannot establish harmlessness or training success (section 12).

**Problem 7 (hard: derive, then decide).** A layer has `n_in = 400`, `n_out = 100` and a tanh activation, used in a deep stack near its linear regime. (a) Derive the forward and backward per-coordinate factors under Glorot's rule. (b) A colleague proposes the fan-out rule `v_W = 1/n_out` "to protect the gradients". Compute the forward factor and say what happens to the activations of a tanh layer. (c) What does the answer to (b) show about reading a forward plot?

*Solution.*

1. (a) `v_W = 2/500 = 0.004`. Forward: `F = 400·0.004 = 1.6`. Backward: `R = 100·0.004 = 0.4`.
2. (b) `v_W = 1/100 = 0.01`. `R = 100·0.01 = 1`. `F = 400·0.01 = 4`.
3. The linear calculation gives `q_Z = 4q_H`, so the ensemble preactivation RMS is twice the input RMS. Saturation depends on the input scale and distribution. If `q_H = 10⁻¹²`, the preactivation RMS is `2 × 10⁻⁶`, still near zero. The RMS near 0.73 in section 7 belongs to its unit-scale, width-256 experiment, not this rectangular layer.
4. A 400→100 layer cannot be repeated directly: the next layer must accept 100 coordinates. Specify every width before multiplying layer factors. If tanh saturates, its small slopes reduce the backward factor under the independence approximation of section 8; `R = 1` alone does not protect gradients.
5. (c) A flat forward RMS can hide small local slopes or large backward sensitivities. Measure both directions. The given factor does not by itself predict either saturation or a flat curve.

## Notebook

The companion notebook is [pqNN08_initialization_and_signal_propagation.ipynb](../../../notebooks/prereq_steps/pqNN08_initialization_and_signal_propagation.ipynb) (source of truth: `pqNN08_initialization_and_signal_propagation.py` in the same folder, in Jupytext percent format). It follows this chapter's order: one layer and its shapes, the three moments, the second moment of one unit by enumeration and by sampling, two equal units through training, the uniform bound and the three rules, coordinates against lengths, the ReLU half, the 30-layer forward and backward experiments, singular values of a product, and the within-unit and between-unit split. Values marked `# <- edit me` include the widths of the layer, the weight variance, the input mean, the list of scales `n·v_W`, the depth, the width and the activation. It draws this chapter's figures live from `code/prereq_steps/figures/fNN08.py`, adds a forward-and-backward plot for scales of your choosing, and ends with five "Try it" exercises whose worked answers run. The notebook uses NumPy, SymPy and Matplotlib only, so the PyTorch measurements of sections 1, 5, 7 and 12 are in this chapter's snippets and not in the notebook.

## Sources

Every URL below was opened on 2026-12-08 and the cited statement was found on the page.

**Primary sources**

- Xavier Glorot and Yoshua Bengio, "Understanding the difficulty of training deep feedforward neural networks", Proceedings of the Thirteenth International Conference on Artificial Intelligence and Statistics, PMLR 9:249–256, 2010. Landing page <https://proceedings.mlr.press/v9/glorot10a.html>; paper <https://proceedings.mlr.press/v9/glorot10a/glorot10a.pdf>. Equation (1) (the heuristic `U[−1/√n, 1/√n]`), equations (10), (11) and (12) (forward condition, backward condition, compromise), equation (15) (`n Var[W] = 1/3` for the heuristic) and equation (16) (the "normalized initialization"). Used in sections 5, 7 and 8.
- Kaiming He, Xiangyu Zhang, Shaoqing Ren and Jian Sun, "Delving Deep into Rectifiers: Surpassing Human-Level Performance on ImageNet Classification", arXiv:1502.01852, version 1, 6 February 2015. <https://arxiv.org/abs/1502.01852>. Section 2.2: the assumptions, equations (6) to (10) (forward), (11) to (14) (backward), (15) (leaky and parametric ReLU), the remark that either condition alone suffices, and the 30-layer model on which "Xavier" stalls. Used in sections 2, 3, 5, 7 and 8 and in Problem 5.
- PyTorch 2.15 documentation, `torch.nn.init`. <https://docs.pytorch.org/docs/2.15/nn.init.html>. The gains (1 for linear, 5/3 for tanh, √2 for ReLU, `√(2/(1 + negative_slope²))` for leaky ReLU) and the formulas of `xavier_uniform_`, `xavier_normal_`, `kaiming_uniform_` and `kaiming_normal_`. Used in section 5 and Problem 5.
- PyTorch 2.15 documentation, `torch.nn.Linear`. <https://docs.pytorch.org/docs/2.15/generated/torch.nn.Linear.html>. The weight has shape `(out_features, in_features)` and is initialised from `U(−√k, √k)` with `k = 1/in_features`; the bias likewise. Used in sections 1 and 5. The source line quoted in section 5 was read from the installed PyTorch 2.15.0 (`torch/nn/modules/linear.py`, `reset_parameters`) and is printed by snippet NN08-09.

- PyTorch 2.15, [`torch.var`](https://docs.pytorch.org/docs/2.15/generated/torch.var.html) and [`torch.std`](https://docs.pytorch.org/docs/2.15/generated/torch.std.html), opened 2026-12-08. Both document "Defaults to Bessel’s correction, `correction=1`"; sections 5, 7 and 12 explicitly choose correction 0 to keep section 2's divisor-m convention.
- NumPy 2.5, [`Generator.standard_normal`](https://numpy.org/doc/2.5/reference/random/generated/numpy.random.Generator.standard_normal.html), opened 2026-12-08: "Draw samples from a standard Normal distribution (mean=0, stdev=1)." The `size` argument specifies "Output shape." Used in Problem 5.

- PyTorch 2.15, [Sigmoid](https://docs.pytorch.org/docs/2.15/generated/torch.nn.Sigmoid.html) and [LeakyReLU](https://docs.pytorch.org/docs/2.15/generated/torch.nn.LeakyReLU.html), checked for the 2026-12-08 second review. Their displayed definitions are `σ(x) = 1/(1 + exp(−x))` and `max(0,x) + negative_slope * min(0,x)`. Used in the added definitions in sections 5 and 7.

**Secondary sources to expand with**

- PyTorch issue 57109, "nn.Linear weight initalization - uniform or kaiming_uniform?" (the title is spelled this way). <https://github.com/pytorch/pytorch/issues/57109>. The discussion that the source comment in `reset_parameters` points to: why the code calls `kaiming_uniform_` with `a = √5`, and that the result equals the documented bound.
- Stanford CS231n course notes, "Neural Networks Part 2: Setting up the Data and the Loss", section on weight initialisation. <https://cs231n.github.io/neural-networks-2/>. A short second explanation of the all-zero pitfall, of the scaling `randn(n) / sqrt(n)` and of the recommendation `randn(n) * sqrt(2.0/n)` for ReLU units.

**Unverified**

- The statement in section 10 that Glorot and Bengio's paper reports the saturation of sigmoid networks is made from the paper's text as read on 2026-12-08, but no sentence was copied for it; treat the attribution as a pointer to the paper's sections on sigmoid experiments and check there before citing it.
- The pronunciations given for "ReLU" are common usage and were not checked against a source.
- The statement in section 4 that independent initialisation of attention heads follows from the symmetry argument is this chapter's own inference; no source was consulted for it.
