# Initialization and signal propagation, from probability to derivatives

<!-- steps-layer: 2026-12-08 -->

This tutorial has a step-by-step layer added on 2026-12-08. The original text is unchanged. After each numbered section there is a "Step by step" part that slows the section down: how to say each formula aloud, which questions to ask about it, the arithmetic and each derivation by hand with one operation per step, the same calculation in Python explained line by line, and a picture. Because this tutorial teaches you to read two papers and rebuild them, the layer also shows, for each idea, the papers' own words or equation (Glorot and Bengio 2010, "Understanding the difficulty of training deep feedforward neural networks", AISTATS; He, Zhang, Ren and Sun 2015, "Delving Deep into Rectifiers", arXiv:1502.01852), with the section or equation number, and then says it aloud, names every symbol, computes it by hand on tiny numbers and runs it. Both papers were opened on 2026-12-08 (see Sources). Run every snippet yourself and predict its output first.

This paper tutorial teaches initialization and signal propagation from probability to derivatives. The implementation has independent runnable acceptance; the single first initialization-only study and its exact replays are retained. Initialized-network observations and report claims have independent acceptance; canonical textbook publication remains separate. There is no training result. The source note (not included in public edition) identifies the primary paper and its reproduction boundary; the accepted frozen protocol (not included in public edition) retains its historical filename and defines the measurements. Work the [exercises](EXERCISES.md) before reading their [solutions](SOLUTIONS.md).

## Prerequisites

Use [052 independence](../../lessons/06_probability/052_conditional_probability_bayes_and_independence.md), [054 expectations](../../lessons/06_probability/054_expectation_and_conditional_expectation.md), [055 variance/covariance](../../lessons/06_probability/055_variance_covariance_and_correlation.md) and [057 uniform densities](../../lessons/06_probability/057_continuous_laws_densities_and_transformations.md). Derivatives and their shapes come from [045](../../lessons/05_calculus/045_multivariable_derivatives_and_jacobians.md), [046](../../lessons/05_calculus/046_multivariable_chain_rule_and_reverse_mode.md), [062](../../lessons/07_scientific_python/062_broadcasting_reductions_and_matrix_derivatives.md) and [NN06](../../research/neural_networks/06_array_reverse_mode.md). [028](../../lessons/03_linear_algebra/028_symmetric_matrices_and_svd.md), [029](../../lessons/03_linear_algebra/029_pca_conditioning_and_numerical_rank.md) and [047](../../lessons/05_calculus/047_hessians_extrema_and_the_spectral_theorem.md) supply singular values and directional scaling. [063](../../lessons/07_scientific_python/063_floating_point_rounding_and_error.md), [064](../../lessons/07_scientific_python/064_numpy_dtypes_ownership_and_numerical_contracts.md) and [067](../../lessons/08_deeper_linear_algebra/067_numerical_orthogonality_householder_qr_and_least_squares.md) teach why a computed diagnostic needs a contract.

## Learning goals

You should finish able to derive a moment equation with its probability space, distinguish variance from a second moment, explain both fan factors, reconstruct an entire dense reverse pass, and interpret a spectrum without claiming invertibility from an incomplete singular-value list. You should also predict which initialization/probe assumptions a measured network may violate.

## 1. A correct derivative can carry little signal

A deep network composes maps. Each local derivative changes a sensitivity before passing it to an earlier map. Repeated contraction can make a sensitivity small; repeated expansion can make it large. A derivative may be mathematically correct while its scale gives an optimizer a difficult problem. That does not mean every small gradient is an initialization failure. The objective, chosen output seed, data, activation, parameters and local state all matter.

The paper 04 report (not included in public edition) retains four seeds that missed every symmetric input and one that learned all 64 inputs. Correct audited gradients and identical budgets coexisted with different outcomes. Their output diagnostics invite questions but do not isolate the cause of failure. Here we begin with initialized compositions and controlled derivative probes, not an explanation retroactively imposed on those trajectories.

### Step by step: a product of local gains

This part slows down the first paragraph: a deep network multiplies local scale factors, and a product of many factors that are each a little below or a little above one ends very far from one.

**The source's own words.** He et al. (2015), section 2.2, paragraph "Discussions": "If the forward/backward signal is inappropriately scaled by a factor β in each layer, then the final propagated signal will be rescaled by a factor of β^L after L layers". Glorot and Bengio (2010), section 4.2.1, say the same about variances: "the multiplicative effect through layers".

**Say it aloud.** Read `s_L = β^L · s_0` in two ways.

- Symbol by symbol: "s sub L equals beta to the power L times s sub zero."
- By meaning: "if every layer multiplies the size of the signal by the same number beta, then after L layers the size has been multiplied by beta, L times over."
- Each symbol: `s_0` is the size of the signal entering the first layer (for example its standard deviation); `β` (the Greek letter "beta") is the factor one layer applies to that size; `L` is the number of layers; `s_L` is the size after the last layer.
- Do not say "beta times L". The layers in this model multiply. If each layer instead added β to the size, the recurrence would give `s_1 = s_0 + β`, `s_2 = s_0 + 2β`, and `s_L = s_0 + Lβ`. The term `Lβ` would be the total increase, not the final size.

**How to think about it.**

1. What kind of object is `β^L`? One positive number: the total gain of the stack.
2. What is fixed and what varies? β is fixed by the layer (its weights and activation); L varies with the depth you choose.
3. What would break it? Layers with different factors. Then the total is the product `β_1·β_2·…·β_L`, and the rule `β^L` is the special case where all are equal.
4. What is the smallest example? Two layers with `β=1/2`: `(1/2)·(1/2)=1/4`.
5. What is it NOT saying? It does not say that a small total gain makes training fail. The original section says the same: the objective, data, activation and probe also matter. It says only that the size of a signal after many layers is controlled by a product, and products drift far from one.

**By hand, every step.** Compute `(1/2)^10` and `(3/2)^10`, the totals for ten layers that halve and ten layers that multiply by one and a half.

1. `(1/2)^1 = 1/2`.
2. `(1/2)^2 = 1/4` (multiply the previous result by 1/2: multiply the denominators 2·2).
3. `(1/2)^4 = (1/4)^2 = 1/16` (a power of a power: `x^4 = (x^2)^2`).
4. `(1/2)^8 = (1/16)^2 = 1/256`.
5. `(1/2)^10 = (1/2)^8·(1/2)^2 = (1/256)·(1/4) = 1/1024` (add exponents: 8+2=10).
6. `(3/2)^2 = 9/4`.
7. `(3/2)^4 = (9/4)^2 = 81/16`.
8. `(3/2)^8 = (81/16)^2 = 6561/256`.
9. `(3/2)^10 = (6561/256)·(9/4) = 59049/1024`.
10. Divide: `59049/1024 ≈ 57.665`.
11. Check by a different route, with base-10 logarithms: `log₁₀(1.5) ≈ 0.17609`, so `log₁₀((1.5)^10) = 10·log₁₀(1.5) ≈ 10·0.17609 = 1.7609` (keeping five decimal places in the logarithm) and `10^1.7609 ≈ 57.7`. The same.

So ten layers that each lose half shrink a signal about a thousand times; ten layers that each gain half grow it about fifty-eight times. Neither factor looks extreme for one layer.

**In Python, line by line.** Plain Python first: a running product, printed at depths 10, 20 and 30, with exact fractions for β=1/2, then floats for several gains.

<!-- run:DOC05-01 -->
```python
from fractions import Fraction

beta = Fraction(1, 2)
total = Fraction(1)
for layer in range(1, 31):
    total = total * beta
    if layer in (10, 20, 30):
        print("beta = 1/2, after", layer, "layers: total gain =", total)

for beta in (0.5, 0.9, 1.0, 1.1, 1.5):
    total = 1.0
    row = []
    for layer in range(1, 31):
        total = total * beta
        if layer in (10, 20, 30):
            row.append(f"{total:.3e}")
    print(f"beta = {beta:3.1f}: after 10, 20, 30 layers:", "  ".join(row))
print("check: 1.5 ** 10 =", 1.5 ** 10, "  59049 / 1024 =", 59049 / 1024)
```

<!-- out:DOC05-01 -->
```text
beta = 1/2, after 10 layers: total gain = 1/1024
beta = 1/2, after 20 layers: total gain = 1/1048576
beta = 1/2, after 30 layers: total gain = 1/1073741824
beta = 0.5: after 10, 20, 30 layers: 9.766e-04  9.537e-07  9.313e-10
beta = 0.9: after 10, 20, 30 layers: 3.487e-01  1.216e-01  4.239e-02
beta = 1.0: after 10, 20, 30 layers: 1.000e+00  1.000e+00  1.000e+00
beta = 1.1: after 10, 20, 30 layers: 2.594e+00  6.727e+00  1.745e+01
beta = 1.5: after 10, 20, 30 layers: 5.767e+01  3.325e+03  1.918e+05
check: 1.5 ** 10 = 57.6650390625   59049 / 1024 = 57.6650390625
```

- Line 1 imports `Fraction`, Python's exact rational number type: `Fraction(1, 2)` is exactly one half, with no rounding.
- Lines 3 and 4: `beta` holds 1/2 and `total` starts at 1, the number that changes nothing when you multiply by it. Say: "total is assigned one."
- Lines 5 and 6: the loop runs `layer` through 1, 2, …, 30; each pass multiplies the running total by beta. Say: "total is assigned total times beta." After pass `layer`, `total` holds `beta**layer`.
- Lines 7 and 8 print at depths 10, 20, 30. The first line of output is `1/1024`, the result of step 5 above.
- Lines 10 to 17 repeat the running product with floats for five gains and keep three snapshots in the list `row`. The format `:.3e` prints three digits after the point in scientific notation: `9.766e-04` means `9.766 × 10⁻⁴`.
- Line 18 checks step 10 of the hand calculation.

Read the output: `β=0.9`, which loses only ten percent per layer, ends at about 0.042 after 30 layers; `β=1.1` ends at about 17.4; only `β=1.0` stays at 1.

**Picture.**

![Total gain beta to the power L against depth L from 0 to 30, on a logarithmic vertical axis, for beta = 0.5, 0.9, 1.0, 1.1 and 1.5; each curve is a straight line through the point (0, 1), with a different line style and an end label, and the horizontal line at gain 1 is beta = 1.](../../figures/DOC05_gain_powers.png)

Look first at the horizontal line at height 1: that is β=1, the only gain that keeps the size. The horizontal axis is depth, the number of layers; the vertical axis is the total gain on a logarithmic scale. Adjacent labelled horizontal grid lines in this figure differ by a factor of 100: for example, `10⁻⁷/10⁻⁹ = 10² = 100`. On this scale every curve `β^L` is a straight line, because `log₁₀(β^L) = L·log₁₀ β` grows in proportion to L. The slope of log₁₀ gain against depth is `log₁₀ β`: negative below one, positive above one. Conclude: on a log axis, a constant per-layer gain shows up as a straight line, so when you later see a measured curve that is close to straight on a log axis, you can read the per-layer factor from its slope.

**Common mistake.** Treating a factor near one as harmless. "0.9 is nearly 1, so thirty layers lose about thirty times ten percent, which is everything, or maybe nothing." Both halves of that sentence add where the layers multiply.

<!-- run:DOC05-02 -->
```python
beta, depth = 0.9, 30
wrong_additive_loss = depth * (1 - beta)
print("additive reasoning: total loss =", round(wrong_additive_loss, 6), "-> remaining", round(1 - wrong_additive_loss, 6))
print("multiplicative truth: remaining =", round(beta ** depth, 6))
```

<!-- out:DOC05-02 -->
```text
additive reasoning: total loss = 3.0 -> remaining -2.0
multiplicative truth: remaining = 0.042391
```

The additive reasoning says three times the whole signal is lost, which leaves a negative size, a sign that it is wrong. The product leaves about 4.2 percent. How to notice: a size can never become negative, and a loss that compounds is a product. The repair: write the total as a product of per-layer factors and compute `β^L`, or add logarithms: `L·log β`.

**A term to recall.** ReLU is the rectified linear unit, `ReLU(y) = max(0, y)`: it sets negative inputs to zero and keeps nonnegative inputs. For example, `ReLU(−1)=0` and `ReLU(1)=1`. The prerequisite NN06 also defines it.

**Why a researcher cares.** He et al. (section 2.2, "Discussions") give exactly this argument for why a very deep network "diverges" when β>1 and "stalls" when β<1, and their Figure 3 reports a 30-layer ReLU model whose training "completely stalls" with Glorot's initialization. The main tutorial measures the same effect: [Chapter 18, section 18.8](../../../tutorial/18_optimization_deep_dive.md) prints activation standard deviations through 30 layers for Xavier and Kaiming initialization, and [NN foundations 1, section 3.1](../../../tutorial/00_nn_foundations_1_from_neuron_to_deep_mlp.md) plots 20 layers. In research the error is to read a small gradient in an early layer as "this layer is not useful" when it is the product of thirty factors each a little below one.

## Mental model

Each layer changes coordinates and local sensitivity. A variance formula summarizes a distribution under stipulated randomness. A Jacobian describes one local map at one point. Neither object alone is a training result. Keep those levels visible throughout.

## Speaking the language

A formula becomes useful when you can read its quantifiers, axes and units aloud. The notation table in section 3 distinguishes the propagation moments; this table connects them to the model and reverse pass.

| Expression or term | Spoken reading and object |
| --- | --- |
| E[X] / finite average | Expectation over a named probability law / arithmetic over a retained table |
| q_H=E[H²] | Activation second moment: squared distance from zero, not centered variance unless the mean is zero |
| n_in, n_out, B | Incoming coordinates, outgoing coordinates and examples: three distinct counts |
| Z_l=H_(l−1)W_l+b_l | “Z at layer l”: each sample row's affine preactivation before activation |
| H_l=f(Z_l) | “H at layer l”: entrywise activated preactivation |
| ∂Ψ/∂W_l,ij | Derivative of scalar Psi with respect to incoming i, outgoing j in layer l; sum every sample's contribution |
| dZ_l=dH_l*f′(Z_l) | Reverse sensitivity times local slope, coordinate by coordinate; star is elementwise multiplication |
| Jδh | Jacobian-vector product: column perturbation propagated forward |
| qᵀJ, or its transpose Jᵀq | Vector-Jacobian product: a reverse row sensitivity, or the equivalent column convention |
| RMS / standard deviation | Square root of a second moment / square root of centered variance |
| input nullspace | Perturbation directions mapped to zero, including extra directions omitted by a rectangular singular-value list |

The seed q in the Jacobian row product is a vector sensitivity; the moment q in section 3 is a scalar and has a separately stated role. All moment identities require the indicated first and second moments to exist; the local finite laws have that property. Empirical finite arrays use finite sums with the chapter's declared divisor. Neither an initializer name nor a plot supplies a missing probability premise.

## 2. Which quantities are random?

A random variable is a numerical function on a probability space. For a finite space Ω with weights p(ω), `E[X]=Σ_ω p(ω)X(ω)`. Once an outcome is chosen, X has one realized value. A realized array is a fixed table; averaging its entries is arithmetic. Giving each entry equal probability defines an empirical distribution, but does not prove the table was sampled iid from a population.

An **initialization ensemble** is a model of many possible newly drawn parameter arrays. It differs from the **data distribution through one fixed network**. One may also jointly randomize weights, data and a reverse probe. An equation that averages over that joint ensemble cannot be relabeled as an exact identity for every fixed network or finite batch.

For a sign S equally likely to be −1 or +1, E[S]=0 and E[S²]=1. After drawing S=1, its realized value is one; the model expectation has not changed to one. For a data record (−1,−1,1,1), the empirical mean is zero. For a record (1,1,1,1), the empirical mean is one even if those values were possible under the same sign model. The record and the model answer different questions.

The proposed PCG64 streams are deterministic programs keyed by integers. Distinct keys make a reproducible separation of roles; they do not prove mathematical independence. The proof model will stipulate independent signs and explicitly enumerate a finite product space. The later study would retain its actual pseudorandom arrays and their pairings, without pretending they are that entire probability space.

### Step by step: which quantities are random

**Terms used above.** “iid” means independent and identically distributed: the joint law factors and each draw has the same law, as in prerequisite lesson 055. PCG64 is the pseudorandom bit generator used by NumPy’s `default_rng`; `Generator` transforms its bits into draws such as normal or uniform values. NumPy’s v2.5 documentation says “Construct a new Generator with the default BitGenerator (PCG64).” See Sources.

This part slows down the definition of an expectation on a finite space, the difference between a model and a record, and why a seed is not a proof of independence. Every variance in the two papers is an expectation, so this is the ground floor.

**The source's own words.** Glorot and Bengio, section 4.2.1: "The variances will be expressed with respect to the input, outpout and weight initialization randomness" (the typo "outpout" is in the paper). That sentence names the probability space: the randomness is in the input, the output-side gradient and the drawn weights, all at once. He et al., section 2.2, name theirs: "We let the initialized elements in W_l be mutually independent and share the same distribution."

**Say it aloud.** Read `E[X] = Σ_ω p(ω) X(ω)` in two ways.

- Symbol by symbol: "E of X equals the sum over omega of p of omega times X of omega."
- By meaning: "the expectation of X is the weighted average of the values X can take, each value weighted by the probability of the outcome that produces it."
- Each symbol: `Ω` (capital omega) is the set of all outcomes; `ω` (small omega) is one outcome; `p(ω)` is its probability, a number from 0 to 1, and all of them add to 1; `X(ω)` is the number that the random variable X assigns to that outcome; `E` is read "the expectation of" or "the expected value of".
- Do not say "the expected value is the value we expect to see". For a sign S, `E[S]=0`, and S is never 0.

**How to think about it.**

1. What kind of object is X? A function: it takes an outcome and returns a number. "Random variable" is the name of that function, not of a number.
2. What kind of object is `E[X]`? One fixed number, computed from the whole function and the probabilities. It does not change when you draw.
3. What kind of object is a realized array? A table of fixed numbers. Its average is arithmetic, not an expectation, unless you state a probability law for which it is one.
4. What is the smallest example? One fair sign: two outcomes, each with probability 1/2.
5. What is it NOT saying? A seed does not create independence. Two arrays from differently seeded generators are reproducible, and the model may treat them as independent; the program does not prove it.

**By hand, every step.** Let S be −1 or +1 with probability 1/2 each.

1. The outcomes: `Ω = {ω₁, ω₂}`, with `S(ω₁)=−1` and `S(ω₂)=+1`, `p(ω₁)=p(ω₂)=1/2`.
2. `E[S] = (1/2)·(−1) + (1/2)·(+1)` (definition of the expectation).
3. `= −1/2 + 1/2 = 0`.
4. `S²` takes the value `(−1)²=1` at ω₁ and `1²=1` at ω₂.
5. `E[S²] = (1/2)·1 + (1/2)·1 = 1` (definition, applied to the random variable S²).
6. Now a record, four observed values `(−1,−1,1,1)`: its average is `(−1−1+1+1)/4 = 0/4 = 0`.
7. The record `(1,1,1,1)`: its average is `4/4 = 1`.
8. Check: both records are possible under the sign model (each entry is ±1), yet their averages differ, and neither average changes `E[S]=0`, which was fixed in step 3.

**In Python, line by line.** Exact expectations by listing the outcomes, then the two records, then the seed point.

<!-- run:DOC05-03 -->
```python
from fractions import Fraction

outcomes = [(-1, Fraction(1, 2)), (+1, Fraction(1, 2))]   # (value of S, probability)
E_S = sum(p * s for s, p in outcomes)
E_S2 = sum(p * s * s for s, p in outcomes)
print("E[S] =", E_S, "  E[S^2] =", E_S2, "  probabilities add to", sum(p for _, p in outcomes))

for record in ([-1, -1, 1, 1], [1, 1, 1, 1]):
    print("record", record, "average =", Fraction(sum(record), len(record)))

import numpy as np
w = np.random.default_rng(seed=7).standard_normal(5)
q = np.random.default_rng(seed=8).standard_normal(5)
print("weights:", np.round(w, 3))
print("probe:  ", np.round(q, 3))
print("same program again gives the same weights:", np.array_equal(w, np.random.default_rng(7).standard_normal(5)))
```

<!-- out:DOC05-03 -->
```text
E[S] = 0   E[S^2] = 1   probabilities add to 1
record [-1, -1, 1, 1] average = 0
record [1, 1, 1, 1] average = 1
weights: [ 0.001  0.299 -0.274 -0.891 -0.455]
probe:   [-1.738 -1.337 -1.361 -0.352 -2.313]
same program again gives the same weights: True
```

- Line 3: the probability space as a list of (value, probability) pairs. Say: "outcomes is the list: minus one with probability one half, plus one with probability one half."
- Line 4: the definition `Σ p(ω) S(ω)` written as a sum over the list. `E_S` holds `Fraction(0, 1)`, printed as `0`.
- Line 5: the same with `s * s`, which is the random variable S². `E_S2` holds 1.
- Line 6 also checks that the probabilities add to 1, the condition every probability space must meet.
- Lines 8 and 9: the averages of two records, as exact fractions: 0 and 1.
- Lines 11 to 13: NumPy is imported and two generators are built with keys 7 and 8. `default_rng(seed)` builds NumPy's generator from an integer key; `standard_normal(5)` draws five numbers.
- Line 16: running the same key again gives the same five numbers. That is reproducibility. Nothing in the program shows that `w` and `q` are independent in the mathematical sense; that is a modelling statement you add.

**Common mistake.** Reusing one key for two roles that the model treats as independent. With the same seed the "probe" is a copy of the "weights", and their correlation is exactly one.

<!-- run:DOC05-04 -->
```python
import numpy as np

w = np.random.default_rng(seed=0).standard_normal(1000)
q = np.random.default_rng(seed=0).standard_normal(1000)   # same key, by mistake
print("correlation of weights and probe:", round(float(np.corrcoef(w, q)[0, 1]), 6))
q2 = np.random.default_rng(seed=1).standard_normal(1000)
print("with a different key:            ", round(float(np.corrcoef(w, q2)[0, 1]), 6))
```

<!-- out:DOC05-04 -->
```text
correlation of weights and probe: 1.0
with a different key:             -0.012774
```

How to notice: print a correlation, or compare the first few values, of any two arrays the derivation assumes are independent. The repair: give each role (data, each weight bank, probe) its own key, and write down that independence is assumed, not proved.

## 3. Mean, second moment, variance and RMS

Define μ=E[X], the second moment q=E[X²], and centered variance v=E[(X−μ)²]. Expand the square:

```text
v = E[X²−2μX+μ²] = q−2μE[X]+μ² = q−μ².
Thus q = v+μ².
```

The standard deviation is √v. The root mean square, RMS, is √q. Both have X's units; v and q have squared units. They coincide when μ=0, and need not otherwise.

**Worked record:** x=(0,0,2,2). Its empirical μ=1; q=(0+0+4+4)/4=2; v=2−1=1; standard deviation is one and RMS is √2. Subtracting one gives (−1,−1,1,1), preserving v while changing q from two to one. Centering changes an offset, not the centered spread. The sample-variance divisor m−1 would give 4/3 for the original record, answering a different estimation question. This chapter's empirical moment diagnostics divide by m.

For a constant random variable X=c, v=0 but q=c². A constant activation can therefore have nonzero second moment and zero data variance. Neither observation alone tells you its derivative.

| Symbol in propagation equations | Quantity |
| --- | --- |
| μ | Activation mean |
| q | Activation second moment E[H²] |
| s² | Centered activation variance q−μ² |
| v | Weight variance, explicitly introduced when weights become random |
| r | Centered reverse-probe coordinate variance, equal to its second moment when its mean is zero |

A variance must name its random variable; the same numerical value does not make activation, weight and probe quantities interchangeable.

### Step by step: mean, second moment, variance and RMS

This part slows down the identity `v = q − μ²`, the worked record `(0,0,2,2)`, and the choice of divisor. The difference between a second moment and a variance is the exact point on which He et al. part ways with Glorot and Bengio, so it deserves care.

**The source's own words.** He et al., section 2.2, right after their equation (7): "It is worth noticing that E[x_l²] ≠ Var[x_l] unless x_l has zero mean." Their equation (7) needs the second moment of the layer input, not its variance, and a ReLU output has positive mean whenever its input is positive with nonzero probability (and the mean exists). An input that is always zero gives zero mean instead.

**Say it aloud.** Read `v = E[(X−μ)²] = E[X²] − μ²` in two ways.

- Symbol by symbol: "v equals the expectation of the square of the quantity X minus mu, which equals the expectation of X-squared minus mu squared."
- By meaning: "the spread of X around its own mean equals its average squared distance from zero, minus the squared mean."
- Each symbol: `μ` ("mu") is `E[X]`, the mean; `q = E[X²]` is the **second moment**, the average squared distance from zero; `v` is the centered variance, the average squared distance from the mean; `√v` is the standard deviation; `√q` is the RMS ("root mean square").
- Do not read `E[X²]` as "E of X, squared". That is `(E[X])² = μ²`, a different number. Say "E of X-squared" with the square inside.

**How to think about it.**

1. What kind of objects are μ, q, v? Three numbers computed from one random variable (or one record).
2. Units: if X is in volts, μ and the RMS are in volts; q and v are in volts squared.
3. When are q and v equal? Exactly when `μ² = 0`, that is, when the mean is zero.
4. What does shifting do? Adding a constant c to every value changes μ to μ+c and changes q, but leaves v unchanged.
5. What is it NOT saying? It does not say which one a paper means when it writes "variance". Glorot's equation (5) writes `Var[x]` in a linear regime with centered inputs, where the two agree; He's equation (7) writes `E[x²]` because they do not agree after a ReLU.

**By hand, every step.** First the identity, then the record `x=(0,0,2,2)`.

The identity, with the rule beside each step:

1. `v = E[(X−μ)²]` (definition of the centered variance).
2. `(X−μ)² = X² − 2μX + μ²` (expand the square: `(a−b)² = a² − 2ab + b²`).
3. `v = E[X² − 2μX + μ²]` (substitute step 2 into step 1).
4. `= E[X²] − 2μE[X] + μ²` (linearity of expectation; μ is a constant, so `E[2μX] = 2μE[X]` and `E[μ²] = μ²`).
5. `= q − 2μ·μ + μ²` (definitions `q=E[X²]`, `μ=E[X]`).
6. `= q − 2μ² + μ² = q − μ²` (collect like terms).

The record, treating each of the four entries as equally likely (divisor m=4):

1. `μ = (0+0+2+2)/4 = 4/4 = 1`.
2. Squares: `0, 0, 4, 4`.
3. `q = (0+0+4+4)/4 = 8/4 = 2`.
4. `v = q − μ² = 2 − 1 = 1` (the identity).
5. Check by the definition: deviations from μ are `−1, −1, 1, 1`; squares `1, 1, 1, 1`; average `4/4 = 1`. The same.
6. Standard deviation `√1 = 1`; RMS `√2 ≈ 1.414`.
7. Subtract one from every entry: `(−1,−1,1,1)`. Now `μ=0`, `q=(1+1+1+1)/4=1`, `v=1−0=1`. The variance stayed 1; the second moment fell from 2 to 1.
8. The sample variance with divisor `m−1=3`: sum of squared deviations `4`, divided by 3, gives `4/3`.

**In Python, line by line.** Exact fractions first, then NumPy and the standard library, whose default divisors differ.

<!-- run:DOC05-05 -->
```python
from fractions import Fraction
import math
import statistics

import numpy as np

x = [0, 0, 2, 2]
m = len(x)
mu = Fraction(sum(x), m)
q = Fraction(sum(v * v for v in x), m)
var = Fraction(sum((v - mu) ** 2 for v in x), m)
print("mu =", mu, " q =", q, " v =", var, " q - mu^2 =", q - mu ** 2)
print("std =", math.sqrt(var), " RMS =", round(math.sqrt(q), 6))

shifted = [v - 1 for v in x]
print("shifted:", shifted, " q =", Fraction(sum(v * v for v in shifted), m),
      " v =", Fraction(sum((v - Fraction(sum(shifted), m)) ** 2 for v in shifted), m))

a = np.array(x, dtype=float)
print("np.var(a) =", np.var(a), "  np.var(a, ddof=1) =", round(float(np.var(a, ddof=1)), 6))
print("statistics.pvariance =", statistics.pvariance(x), "  statistics.variance =", statistics.variance(x))
print("np.mean(a**2) =", np.mean(a ** 2), "  <- the second moment, not the variance")
```

<!-- out:DOC05-05 -->
```text
mu = 1  q = 2  v = 1  q - mu^2 = 1
std = 1.0  RMS = 1.414214
shifted: [-1, -1, 1, 1]  q = 1  v = 1
np.var(a) = 1.0   np.var(a, ddof=1) = 1.333333
statistics.pvariance = 1   statistics.variance = 1.1234567890053333
np.mean(a**2) = 2.0   <- the second moment, not the variance
```

- Lines 7 and 8: the record and its length `m=4`.
- Line 9: `mu` is the exact mean, `Fraction(4, 4)`, which prints as `1`.
- Line 10: `q` is the average of the squares, 2.
- Line 11: `var` is the average squared deviation from `mu`, 1, computed from the definition; line 12 prints it beside `q − mu²` from the identity.
- Line 13: the standard deviation and the RMS, as floats.
- Lines 15 to 17: the shifted record: `q` changes to 1, `v` stays 1.
- Line 20: NumPy's `np.var` divides by m by default (`ddof=0`, "delta degrees of freedom"); `ddof=1` divides by `m−1` and gives 4/3 ≈ 1.333333.
- Line 21: the standard library's `statistics.pvariance` divides by m; `statistics.variance` divides by `m−1`. Two functions with similar names, two answers.
- Line 22: `np.mean(a**2)` is q, the quantity He et al.'s equation (7) needs.

**Common mistake.** Computing a "variance" diagnostic with one library and comparing it with a number from another, without stating the divisor. On a small record the two disagree by the factor `m/(m−1)`; the run above shows 1 against 4/3 for the same four numbers. How to notice: write the divisor next to every variance you report. The repair: this tutorial's diagnostics divide by m, as section 3 says; pass `ddof=0` explicitly so a reader sees the choice.

## 4. A fixed layer sees covariance

Let H=(H₁,…,H_n) have means μ_i and covariance Σ_ik=E[(H_i−μ_i)(H_k−μ_k)]. Fix weights w and bias b. For `Z=Σ_i w_iH_i+b`, the mean is wᵀμ+b. Subtract it, square, expand the finite sum and take expectation:

```text
Var(Z) = Σ_i Σ_k w_i w_k Cov(H_i,H_k) = wᵀΣw.
```

This formula has no independence hypothesis. To delete cross terms you need their covariance to be zero. Having many coordinates does not supply that condition.

**Correlated counterexample:** H=(S,S), w=(1,1), b=0. Each coordinate has variance one, but Cov(H₁,H₂)=1. Thus Var(Z)=1+1+2=4, because Z=2 S. Pretending the coordinates are independent gives two. For H=(S,−S), the covariance is −1 and Z=0, so Var(Z)=0. The same marginal variances allow both complete reinforcement and complete cancellation.

Python prediction: a matrix product sums contributions and their cross effects; it does not declare those contributions independent. Before replacing a matrix expression by a scalar variance recurrence, identify which expectation is being taken.

### Step by step: a fixed layer sees covariance

This part slows down `Var(Z) = wᵀΣw` and its two counterexamples. It is the formula you get when the weights are fixed numbers and only the input is random, which is the situation of a network after it has been drawn.

**Say it aloud.** Read `Var(Z) = Σ_i Σ_k w_i w_k Cov(H_i,H_k) = wᵀΣw` in two ways.

- Symbol by symbol: "the variance of Z equals the double sum over i and k of w i times w k times the covariance of H i and H k, which equals w transpose Sigma w."
- By meaning: "the spread of a weighted sum depends on the spread of each input and on how every pair of inputs moves together."
- Each symbol: `w_i` is the fixed weight on input i; `Cov(H_i,H_k) = E[(H_i−μ_i)(H_k−μ_k)]` is the covariance of inputs i and k, positive when they tend to be above their means together; `Σ` (capital sigma, here a matrix, not a sum) is the table of all covariances, with `Σ_ii = Var(H_i)` on its diagonal; `wᵀΣw` is the number you get by multiplying the row `wᵀ`, the matrix Σ and the column w.
- Do not read the first `Σ` (the summation sign) and the second `Σ` (the covariance matrix) as the same thing. The paper-style notation reuses the letter; say "sum over" for the first and "the covariance matrix Sigma" for the second.

**How to think about it.**

1. What is random here? Only H. The weights w and the bias b are fixed numbers.
2. How many terms? For n inputs, `n²` terms: n diagonal terms `w_i² Var(H_i)` and `n² − n` cross terms.
3. What would make the cross terms vanish? Zero covariance between every pair of different inputs. Nothing in this formula assumes that.
4. What is the smallest example? Two inputs that are copies of one sign.
5. What is it NOT saying? It is not the initialization-ensemble formula of section 5, where the weights are random. Here they are fixed.

**By hand, every step.** `H=(S,S)` with S a fair sign, `w=(1,1)`, `b=0`.

1. `Var(H₁) = Var(S) = E[S²] − (E[S])² = 1 − 0 = 1`. Likewise `Var(H₂) = 1`.
2. `Cov(H₁,H₂) = E[S·S] − E[S]E[S] = E[S²] − 0 = 1`.
3. So `Σ = [[1,1],[1,1]]`.
4. The four terms: `w₁w₁Σ₁₁ = 1`, `w₁w₂Σ₁₂ = 1`, `w₂w₁Σ₂₁ = 1`, `w₂w₂Σ₂₂ = 1`.
5. Sum: `Var(Z) = 4`.
6. Check by a different route: `Z = S + S = 2S`, so `Var(Z) = 2²·Var(S) = 4`. The same.
7. Now `H=(S,−S)`: `Cov(H₁,H₂) = E[S·(−S)] = −1`, so the two cross terms are `−1` each and `Var(Z) = 1 − 1 − 1 + 1 = 0`. Check: `Z = S − S = 0` in both outcomes.

**In Python, line by line.**

<!-- run:DOC05-06 -->
```python
import numpy as np

w = np.array([1.0, 1.0])
for name, sign2 in (("H = (S, S) ", +1), ("H = (S, -S)", -1)):
    outcomes = [np.array([s, sign2 * s]) for s in (-1.0, 1.0)]       # two equally likely outcomes
    H = np.stack(outcomes)                                             # shape (2 outcomes, 2 coordinates)
    Sigma = (H - H.mean(axis=0)).T @ (H - H.mean(axis=0)) / len(H)     # covariance, divisor = number of outcomes
    Z = H @ w
    print(name, " Sigma =", Sigma.tolist(), " w^T Sigma w =", w @ Sigma @ w, " Var(Z) directly =", Z.var())
print("pretending independence (diagonal only):", w @ np.diag([1.0, 1.0]) @ w)
```

<!-- out:DOC05-06 -->
```text
H = (S, S)   Sigma = [[1.0, 1.0], [1.0, 1.0]]  w^T Sigma w = 4.0  Var(Z) directly = 4.0
H = (S, -S)  Sigma = [[1.0, -1.0], [-1.0, 1.0]]  w^T Sigma w = 0.0  Var(Z) directly = 0.0
pretending independence (diagonal only): 2.0
```

- Line 5 lists the two outcomes of S; for each, the input vector is `(s, s)` or `(s, −s)`.
- Line 6 stacks them into a table with one row per outcome. Because the two outcomes have equal probability, averaging over rows is the expectation.
- Line 7 computes Σ: subtract each column's mean, then `Aᵀ A / 2`. Entry `[i, k]` is the average of the products of deviations, the covariance.
- Line 8: `Z = H @ w` computes `w₁H₁ + w₂H₂` for each outcome.
- Line 9 prints `wᵀΣw` beside the variance of Z computed directly. They agree: 4 and 0.
- Line 10 shows the wrong answer, 2, that comes from keeping only the diagonal.

**Common mistake.** "There are many inputs, so their covariances average out." The number of inputs does not create zero covariance. In a fixed trained network, units in one layer are often strongly correlated, and the diagonal-only formula then gives the wrong spread, as line 10 shows. The repair: compute `wᵀΣw` from the measured covariance, or state the assumption that removes the cross terms and say where it comes from (in section 5 it comes from random, independent, zero-mean weights).

## 5. A newly initialized ensemble sees second moments

Now let weights W_i be mutually independent, mean zero, independent of the whole H vector, with E[W_i²]=v. Let b=0. The ensemble mean of Z is zero. Expand:

```text
E[Z²] = Σ_i E[W_i²H_i²] + Σ_(i≠k) E[W_iW_kH_iH_k].
```

The first terms factor into v E[H_i²]. For i≠k, independent zero-mean weights give E[W_iW_k]=0, so each cross term vanishes. Therefore

`E[Z²]=v Σ_i E[H_i²]=v Σ_i(Var(H_i)+μ_i²)`.

The H coordinates need not be independent for this particular ensemble identity: the independent centered weights remove the cross terms. This does not contradict the fixed-W covariance calculation. Once W is fixed, those same cross terms can remain in data variation.

With equal zero activation means and second moments q, this becomes n v q. With equal nonzero mean μ and centered variance s², it becomes n v(s²+μ²). Here q always denotes an activation second moment; s² denotes its centered variance, and v in this weight-ensemble calculation denotes a weight variance. Stating only “equal input variances” leaves out a necessary mean condition for the simpler formula. Nonzero mean weights or dependence between W and H require further terms rather than a silent factorization.

**Exact finite example:** independent H₁,H₂∈{−1,1} and W₁,W₂∈{−1/2,1/2}. There are 16 equally weighted joint outcomes. Z=W₁H₁+W₂H₂ is −1 in four outcomes, zero in eight and +1 in four. Its mean is zero and variance `(4+4)/16=1/2`, also `2·(1/4)·1`.

Shift each input by one, so H_i∈{0,2}. The 16-outcome Z counts become one each at −2/+2, four each at −1/+1 and six at zero. The variance is `(4+4+4+4)/16=1`. Input centered variances stayed one; input second moments became two. Ignoring μ² would miss half the output ensemble variance.

Conditioning on fixed w clarifies the change. Shifted input means give conditional output mean w₁+w₂; its variation over independent weights is 1/2. The average conditional data variance is also 1/2. Their sum is the ensemble variance one. This is the finite law of total variance, not a numerical noise correction.

### Step by step: the variance of one unit, read from both papers

**By hand: the conditional calculation above.** The law of total variance is `Var(Z) = Var_W(E[Z | W]) + E_W[Var(Z | W)]`: vary the conditional mean across weight draws, then add the average spread remaining at fixed weights.

1. For `W₁,W₂∈{−1/2,1/2}`, the four pairs are `(−1/2,−1/2)`, `(−1/2,1/2)`, `(1/2,−1/2)`, `(1/2,1/2)`, each with probability 1/4.
2. Shifted inputs have mean 1, so the four conditional means `w₁+w₂` are `−1,0,0,1`.
3. Their mean is 0 and their variance is `(1+0+0+1)/4 = 1/2`.
4. At any fixed pair, independent inputs of variance 1 give `Var(Z | W=w) = w₁²+w₂² = 1/4+1/4 = 1/2`. Its average is also 1/2.
5. Add: `Var(Z)=1/2+1/2=1`. To see why addition is valid, write `Z−E[Z] = (Z−E[Z|W]) + (E[Z|W]−E[Z])`. The cross term has conditional expectation zero because `E[Z−E[Z|W] | W]=0`; the two squared terms give the two variances.

<!-- run:DOC05-28 -->
```python
from fractions import Fraction as F
from itertools import product

means, variances, all_z = [], [], []
for w1, w2 in product((F(-1, 2), F(1, 2)), repeat=2):
    zs = [w1*h1 + w2*h2 for h1, h2 in product((0, 2), repeat=2)]
    mean = sum(zs) / len(zs)
    var = sum((z - mean)**2 for z in zs) / len(zs)
    means.append(mean)
    variances.append(var)
    all_z.extend(zs)
    print("weights", str(w1), str(w2), "conditional mean", mean, "variance", var)
mean = sum(means) / len(means)
between = sum((m - mean)**2 for m in means) / len(means)
within = sum(variances) / len(variances)
pooled = sum((z - mean)**2 for z in all_z) / len(all_z)
print("between", between, "+ within", within, "=", between + within, "direct variance", pooled)
```

<!-- out:DOC05-28 -->
```text
weights -1/2 -1/2 conditional mean -1 variance 1/2
weights -1/2 1/2 conditional mean 0 variance 1/2
weights 1/2 -1/2 conditional mean 0 variance 1/2
weights 1/2 1/2 conditional mean 1 variance 1/2
between 1/2 + within 1/2 = 1 direct variance 1
```

`product` lists weight pairs, then input pairs. Each inner list contains the four outputs at fixed weights. The two lists retain their conditional means and variances. The last three calculations average across weights and independently check all sixteen outputs.

This is the central calculation of both papers. We derive the variance of one unit's pre-activation (the weighted sum before the activation function) as a sum of products, first for three inputs with every term written out, then for n inputs, and we state each assumption on the line where it is used. Then we match the result to Glorot and Bengio's equation (5) and to He et al.'s equations (6) and (7).

**The source's own words.** Glorot and Bengio, section 4.2.1, state their assumptions in one sentence: "Consider the hypothesis that we are in a linear regime at the initialization, that the weights are initialized independently and that the inputs features variances are the same (= Var[x])." Their equation (5) is

```text
Var[z^i] = Var[x] · Π_{i'=0}^{i−1} n_{i'} Var[W^{i'}]          (Glorot and Bengio, eq. 5)
```

He et al., section 2.2, "Forward Propagation Case", state theirs as: the elements of `W_l` are "mutually independent and share the same distribution", the elements of `x_l` are too, and "x_l and W_l are independent of each other". Their equations are

```text
Var[y_l] = n_l Var[w_l x_l]                                      (He et al., eq. 6)
Var[y_l] = n_l Var[w_l] E[x_l²]                                  (He et al., eq. 7)
```

**Say it aloud.** First the one-unit result we are about to derive, `E[Z²] = v·Σ_i E[H_i²]`.

- Symbol by symbol: "E of Z squared equals v times the sum over i of E of H i squared."
- By meaning: "with independent zero-mean random weights, the average squared size of a unit's weighted sum is the weight variance times the total average squared size of its inputs."
- Glorot's equation (5): "the variance of z at layer i equals the variance of the input x times the product, over layers i-prime from zero to i minus one, of n i-prime times the variance of W i-prime." By meaning: "each layer below multiplies the activation variance by its width times its weight variance."
- He's equation (7): "the variance of y l equals n l times the variance of w l times E of x l squared." By meaning: "the same one-layer factor, but multiplied by the second moment of the layer's input, not its variance."
- Symbols, Glorot: `z^i` is the activation vector of layer i (the paper uses rows: `s^i = z^i W^i + b^i` and `z^{i+1} = f(s^i)`); `s^i` is the pre-activation, the "argument vector of the activation function"; `n_i` is the size (width) of layer i; `W^i` is the weight matrix from layer i to layer i+1, and `Var[W^i]` is "the shared scalar variance of all weights at layer i"; `x` is the network input; `Π` (capital pi) means "product of". Symbols, He: `y_l` is the response (pre-activation) of layer l; `x_l` is that layer's input, `x_l = f(y_{l−1})`; `n_l` is "the number of connections of a response", the fan-in; `w_l`, `x_l`, `y_l` in equations (6) and (7) denote one generic element of each.
- Do not say "the variance of the weights times the variance of the inputs" for He's equation (7). That is Glorot's linear-regime special case. He's point is that the input factor is `E[x²]`.

**How to think about it.**

1. What is random? Everything: the drawn weights and the input. This is the initialization ensemble of section 2, not one fixed network.
2. What is the object? One unit's pre-activation `Z = Σ_{i=1}^n W_i H_i` (bias 0). It is a sum of n products.
3. Which properties of the weights will be used? (A1) each `W_i` has mean 0; (A2) the `W_i` are mutually independent; (A3) the weights are independent of the inputs; (A4) each `W_i` has the same second moment `v = E[W_i²]`, which by (A1) is also its variance.
4. What is NOT assumed? That the inputs `H_i` are independent of each other, or that they have zero mean. The derivation below works without either, which is the original section's point.
5. What would break it? Weights that are not centered (A1 fails), two weights forced to be equal (A2 fails; exercise 7 of the [exercises](EXERCISES.md)), or inputs that depend on these weights (A3 fails; in a trained network, or in the backward pass, this is not guaranteed).
6. What is the smallest example? Three inputs, each a fair sign, and three weights, each ±1/2.

**By hand, every step: three inputs.** Let `Z = W₁H₁ + W₂H₂ + W₃H₃`.

Step A, the mean.

1. `E[Z] = E[W₁H₁] + E[W₂H₂] + E[W₃H₃]` (linearity of expectation).
2. `E[W_iH_i] = E[W_i]·E[H_i]` for each i (**A3**: `W_i` is independent of `H_i`, and the expectation of a product of independent variables is the product of their expectations).
3. `E[W_i] = 0` (**A1**), so each term is `0·E[H_i] = 0`.
4. `E[Z] = 0`. So for Z, the variance and the second moment are equal: `Var(Z) = E[Z²] − 0² = E[Z²]` (the identity of section 3).

Step B, the square. Multiply out `Z·Z`, a sum of three terms times a sum of three terms:

5. `Z² = Σ_{i=1}^3 Σ_{k=1}^3 W_iH_iW_kH_k` (distributive law: every term of the first sum multiplies every term of the second). That is 3·3 = 9 terms.
6. Write them out. The three **diagonal** terms (i = k): `W₁²H₁²`, `W₂²H₂²`, `W₃²H₃²`. The six **cross** terms (i ≠ k): `W₁W₂H₁H₂`, `W₁W₃H₁H₃`, `W₂W₁H₂H₁`, `W₂W₃H₂H₃`, `W₃W₁H₃H₁`, `W₃W₂H₃H₂`.
7. `E[Z²]` is the sum of the expectations of the nine terms (linearity).

Step C, the diagonal terms.

8. `E[W_i²H_i²] = E[W_i²]·E[H_i²]` (**A3**: functions of independent variables are independent, so `W_i²` and `H_i²` are independent).
9. `= v·E[H_i²]` (**A4**).
10. Diagonal total: `v·(E[H₁²] + E[H₂²] + E[H₃²])`.

Step D, one cross term, `E[W₁W₂H₁H₂]`.

11. `E[W₁W₂H₁H₂] = E[W₁W₂]·E[H₁H₂]` (**A3**: the pair of weights is independent of the pair of inputs).
12. `E[W₁W₂] = E[W₁]·E[W₂]` (**A2**: `W₁` and `W₂` are independent).
13. `= 0·0 = 0` (**A1**).
14. So the cross term is `0·E[H₁H₂] = 0`, whatever `E[H₁H₂]` is. The same three steps kill all six cross terms. Notice that we never needed `E[H₁H₂] = 0`: correlated inputs are allowed.

Step E, assemble.

15. `E[Z²] = v·(E[H₁²] + E[H₂²] + E[H₃²]) + 0` (steps 10 and 14).
16. With equal input second moments `E[H_i²] = q` (**A5**, a property of the inputs): `E[Z²] = 3vq`.

Step F, numbers. Take `W_i ∈ {−1/2, +1/2}` and `H_i ∈ {−1, +1}`, all six independent fair choices.

17. `v = E[W_i²] = (1/2)(1/4) + (1/2)(1/4) = 1/4`.
18. `q = E[H_i²] = 1`.
19. `E[Z²] = 3·(1/4)·1 = 3/4`.
20. Check by a different route, counting. Each product `W_iH_i` is `±1/2` with probability 1/2 each, and the three products are independent. Z is `3/2` when all three are `+1/2` (1 way in 8), `1/2` when two are (3 ways), `−1/2` (3 ways), `−3/2` (1 way). `E[Z²] = (1/8)(9/4) + (3/8)(1/4) + (3/8)(1/4) + (1/8)(9/4) = 9/32 + 3/32 + 3/32 + 9/32 = 24/32 = 3/4`. The same.

**By hand: n inputs.** Replace 3 by n in steps 5 to 16.

1. `Z² = Σ_{i=1}^n Σ_{k=1}^n W_iH_iW_kH_k`: `n²` terms, n diagonal and `n² − n` cross (distributive law).
2. Each diagonal term has expectation `v·E[H_i²]` (A3, A4).
3. Each cross term has expectation `E[W_i]E[W_k]E[H_iH_k] = 0` (A3, A2, A1).
4. `E[Z²] = v·Σ_{i=1}^n E[H_i²]`.
5. With equal second moments q (A5): `E[Z²] = n·v·q`. This is the original section's "n v q".
6. If the inputs also have zero mean, `q = Var(H_i)`, and `Var(Z) = n·Var(W)·Var(H)`. That is Glorot's one-layer factor `n_i Var[W^i]`. If the inputs do not have zero mean, `q = Var(H_i) + μ²`: that is He's equation (7), `n_l Var[w_l] E[x_l²]`.

**By hand: from one layer to Glorot's equation (5).** First use the exact linear model `f(s)=s`, zero biases, centered inputs of equal coordinate variance, and fresh independent centered weights at every layer. Then state what changes for a nonlinear activation.

1. Layer 0 is the input: `Var[z^0] = Var[x]`, with centered inputs.
2. One layer: `Var[s^0] = n_0·Var[W^0]·Var[z^0]` (step 6 above, with zero-mean inputs).
3. Identity activation: `z^1 = s^0`, so `Var[z^1] = n_0 Var[W^0]·Var[x]` exactly.
4. Each new activation is a weighted sum with zero ensemble mean (step A). The next weight bank is independent of it. Thus `Var[z^2] = n_1 Var[W^1]·Var[z^1] = n_1 Var[W^1]·n_0 Var[W^0]·Var[x]`.
5. Repeating gives `Var[z^i] = Var[x]·Π_{i'=0}^{i−1} n_{i'} Var[W^{i'}]`. This is equation (5), exact for this linear model.
6. Check with the a = 1/3 example of section 8: three linear layers with `n Var[W] = 1/3` each give `Var[z^3] = (1/3)^3·Var[x] = Var[x]/27`.

For a nonlinear activation with `f(0)=0` and `f′(0)=1`, the local approximation is `f(s) ≈ s`. Replacing it by the identity gives only `Var[z^i] ≈ Var[x]·Π_{i'=0}^{i−1} n_{i'} Var[W^{i'}]`; it requires the preactivations to stay where that approximation describes their moments. Zero-mean preactivations alone do not make nonlinear outputs centered. Symmetric preactivation laws and an odd f do preserve zero means exactly, since values at s and −s cancel in expectation. Even then, their variances need not be preserved: section 9 treats that change.

**In Python, line by line.** First the 64 equally likely outcomes of the three-input example, exactly. Then the two 16-outcome examples of the original section. Then a sampled check of `n·v·q` for a wide layer.

<!-- run:DOC05-07 -->
```python
import itertools
from collections import Counter
from fractions import Fraction

weights = [Fraction(-1, 2), Fraction(1, 2)]
signs = [-1, 1]
counts = Counter()
for w in itertools.product(weights, repeat=3):
    for h in itertools.product(signs, repeat=3):
        z = w[0] * h[0] + w[1] * h[1] + w[2] * h[2]
        counts[z] += 1
total = sum(counts.values())
print("outcomes:", total)
print("value of Z : count ->", {str(z): c for z, c in sorted(counts.items())})
mean = sum(Fraction(c, total) * z for z, c in counts.items())
second = sum(Fraction(c, total) * z * z for z, c in counts.items())
print("E[Z] =", mean, "  E[Z^2] =", second, "  n v q =", 3 * Fraction(1, 4) * 1)

for name, inputs in (("centered H in {-1, 1}", [-1, 1]), ("shifted  H in {0, 2} ", [0, 2])):
    zs = [w1 * h1 + w2 * h2 for w1, w2 in itertools.product(weights, repeat=2)
          for h1, h2 in itertools.product(inputs, repeat=2)]
    m = Fraction(sum(zs), len(zs))
    var = Fraction(sum((z - m) ** 2 for z in zs), len(zs))
    q_in = Fraction(sum(h * h for h in inputs), 2)
    print(name, " outcomes", len(zs), " Var(Z) =", var, "  n v E[H^2] =", 2 * Fraction(1, 4) * q_in)
```

<!-- out:DOC05-07 -->
```text
outcomes: 64
value of Z : count -> {'-3/2': 8, '-1/2': 24, '1/2': 24, '3/2': 8}
E[Z] = 0   E[Z^2] = 3/4   n v q = 3/4
centered H in {-1, 1}  outcomes 16  Var(Z) = 1/2   n v E[H^2] = 1/2
shifted  H in {0, 2}   outcomes 16  Var(Z) = 1   n v E[H^2] = 1
```

- Lines 5 and 6: the two values each weight can take (±1/2, exact fractions) and each input can take (±1).
- Lines 8 and 9: `itertools.product(weights, repeat=3)` lists all 2·2·2 = 8 weight triples; the inner loop lists all 8 input triples. Together 64 outcomes, each equally likely because all six choices are independent and fair.
- Line 10: the pre-activation for this outcome, `w₁h₁ + w₂h₂ + w₃h₃`. Say: "z is assigned the sum of w i times h i."
- Line 11: `counts[z] += 1` adds one to the tally of that value. `Counter` starts every tally at 0.
- Line 14 prints the tallies: 8, 24, 24, 8 for −3/2, −1/2, 1/2, 3/2, the counts of step 20 multiplied by 8.
- Lines 15 and 16: the expectations as probability-weighted sums, `count/total` being the probability of each value.
- Line 17: `E[Z²] = 3/4`, equal to `n v q` with n=3, v=1/4, q=1.
- Lines 19 to 25: the original section's two-input examples. For centered inputs, `Var(Z) = 1/2 = 2·(1/4)·1`. For inputs in {0, 2}, `E[H²] = (0+4)/2 = 2`, and `Var(Z) = 1 = 2·(1/4)·2`. The formula with the second moment is right; a formula with the input variance (which is 1 in both cases) would give 1/2 for both and be wrong for the shifted inputs.

Now a wide layer, sampled. This checks `E[Z²] = n v q` when the exact list of outcomes is too long to write down.

<!-- run:DOC05-08 -->
```python
import numpy as np

rng = np.random.default_rng(0)
n, units, examples = 256, 512, 2000
v = 1.0 / n                                   # weight variance
a = np.sqrt(3 * v)                            # uniform bound with that variance (section 6)
W = rng.uniform(-a, a, size=(n, units))       # column j holds the n weights of unit j
for name, H in (("centered inputs, q = 1", rng.standard_normal((examples, n))),
                ("inputs + 1,      q = 2", rng.standard_normal((examples, n)) + 1.0)):
    Z = H @ W                                 # shape (examples, units): one pre-activation per example and unit
    q = np.mean(H ** 2)
    print(f"{name}: measured E[Z^2] = {np.mean(Z ** 2):.3f}   n v q = {n * v * q:.3f}"
          f"   n v Var(H) = {n * v * np.var(H):.3f}")
```

<!-- out:DOC05-08 -->
```text
centered inputs, q = 1: measured E[Z^2] = 1.002   n v q = 1.002   n v Var(H) = 1.002
inputs + 1,      q = 2: measured E[Z^2] = 1.953   n v q = 1.999   n v Var(H) = 0.999
```

- Line 4: input width `n=256`, 512 units, 2000 examples.
- Lines 5 and 6: the weight variance `v = 1/n` and the uniform bound `a = √(3v)` that gives it (derived in section 6).
- Line 7: one weight matrix of shape `(n, units)`; column j is unit j's weight vector.
- Lines 8 and 9: two input tables: standard normal entries (mean 0, second moment 1) and a fresh standard normal draw shifted by 1 (population mean 1, second moment 2). The second table is not a shifted copy of the first; the two sample variances need not agree.
- Line 10: `H @ W` computes all pre-activations at once: entry `[e, j]` is `Σ_i H[e,i] W[i,j]`, the sum of n products of the derivation.
- Lines 11 to 13: the measured average of `Z²` over all examples and units, beside `n v q` and beside the variance-based formula. For the shifted inputs the second moment formula (about 2) matches; the variance formula (about 1) does not.

The measured values are close to the formulas but not exactly equal, because 2000 examples and one drawn matrix are a finite sample, not the whole ensemble.

**Picture.**

![Two bar charts of the 16 equally likely values of Z = W1 H1 + W2 H2. Left, centered inputs in {-1, 1}: bars of height 4, 8, 4 at -1, 0, 1, variance 1/2. Right, inputs in {0, 2}: bars of height 1, 4, 6, 4, 1 at -2, -1, 0, 1, 2, variance 1. Each panel is annotated with n v times the input second moment.](../../figures/DOC05_variance_sum.png)

Look first at the two horizontal axes: both show the values Z can take, and the bar heights count how many of the 16 equally likely outcomes give each value. The left panel has centered inputs; the right panel has inputs shifted up by one, with the same weights. The right distribution is wider: its variance is 1, twice the left one's 1/2. The inputs' centered spread is the same in both panels (variance 1); only their second moment changed, from 1 to 2. Conclude: through a layer of random zero-mean weights, the output spread follows the input's second moment, which includes the squared mean.

**Common mistake.** Using the input variance where the derivation needs the second moment, for inputs that do not have zero mean. This is the mistake He et al. correct for ReLU. The run of DOC05-08 shows the wrong formula giving about 1.0 where the measurement gives about 2.0. How to notice: before you write `Var(H)`, ask whether H has mean zero. A sigmoid has positive mean; a ReLU has positive mean if its input is positive with nonzero probability. A ReLU that is always zero is the exception. The repair: use `E[H²] = Var(H) + μ²`.

**Why a researcher cares.** Every initialization rule in common use is this one-unit calculation turned into a choice of `v`. In this repository, [Chapter 18, section 18.8](../../../tutorial/18_optimization_deep_dive.md) and [NN foundations 1, section 3.1](../../../tutorial/00_nn_foundations_1_from_neuron_to_deep_mlp.md) start from it. In research, the assumptions (A1) to (A3) are where analyses quietly fail: weights become correlated with activations as soon as training starts, so the formula describes the first step, not the hundredth. The [Transformer line-by-line chapter, section 5.9](../../../tutorial/00_transformer_line_by_line_5_decoder_and_full_model.md) states the same limit for `code/transformer.py`.

## 6. The uniform bound is not its standard deviation

For a uniform density on [−a,a], a>0, the density is 1/(2 a). Odd symmetry gives E[W]=0. Direct integration gives

```text
E[W²] = (1/(2a)) ∫ from −a to a of w² dw
      = (1/(2a))·(2a³/3) = a²/3.
```

Thus Var(W)=a²/3 and standard deviation is a/√3. To request variance v>0, choose bound √(3 v). A sampled finite matrix's empirical variance need not equal the model variance exactly; record both.

**Worked width 16:** bound a=1/4 gives variance 1/48 and standard deviation 1/(4√3). Bound a=√3/4 gives variance 1/16 and standard deviation 1/4. Confusing a with a standard deviation introduces a factor of three into variance, which multiplies through several layers. Naming an initializer does not excuse skipping this calculation.

The proposed source families are specified in the source note (not included in public edition); their moments follow from this one-dimensional integral. General continuous product probability constructions are not proved here. Exact finite-sign fixtures verify the algebra without that gap; finite uniform samples are later computational observations.

### Step by step: from a variance to the limits of a uniform distribution

This part slows down the integral `E[W²] = a²/3`, the step from a wanted variance to a bound, and the two uniform rules in Glorot and Bengio's paper: the "commonly used heuristic" of their equation (1) and their "normalized initialization", equation (16).

**The source's own words.** Glorot and Bengio, section 2.3: "We initialized the biases to be 0 and the weights W_ij at each layer with the following commonly used heuristic:"

```text
W_ij ~ U[ −1/√n , 1/√n ]                                         (Glorot and Bengio, eq. 1)
```

"where U[−a, a] is the uniform distribution in the interval (−a, a) and n is the size of the previous layer". Section 4.2.1 then says: "The standard initialization that we have used (eq.1) gives rise to variance with the following property: n Var[W] = 1/3" (their equation 15), and proposes

```text
W ~ U[ −√6/√(n_j + n_{j+1}) , √6/√(n_j + n_{j+1}) ]               (Glorot and Bengio, eq. 16)
```

**Say it aloud.** Read `E[W²] = (1/(2a)) ∫_{−a}^{a} w² dw = a²/3` in two ways.

- Symbol by symbol: "E of W squared equals one over two a, times the integral from minus a to a of w squared d w, which equals a squared over three."
- By meaning: "for a weight spread evenly between minus a and a, the average squared weight is one third of the squared bound."
- Equation (1): "W i j is drawn from the uniform distribution on minus one over root n to one over root n." Equation (16): "W is drawn uniformly between minus and plus root six over the square root of the sum of n sub j and n sub j-plus-one."
- Symbols: `U[−a, a]` is the uniform distribution on the interval from −a to a, every value equally likely; `a > 0` is the **bound** (also called the limit); `1/(2a)` is its **density**, the constant height that makes the total area 1; `n` in equation (1) is a layer size; `n_j`, `n_{j+1}` in equation (16) are the sizes of the two layers the weight connects.
- Do not call a the standard deviation. The standard deviation is `a/√3 ≈ 0.577a`.

**How to think about it.**

1. What kind of object is `U[−a, a]`? A probability law for one number. a fixes it completely.
2. What is the input and what is the output of the conversion? Input: a wanted variance v. Output: a bound `a = √(3v)`.
3. What is fixed and what varies? The factor 3 is fixed by the shape (uniform). A different shape has a different factor: a normal law with variance v has standard deviation `√v` and no bound at all.
4. What is the smallest example? `a = 1`: variance 1/3, standard deviation `1/√3 ≈ 0.577`.
5. What is it NOT saying? The variance a²/3 describes the law, not one drawn matrix. A drawn 16×16 matrix has an empirical variance near, not equal to, a²/3.

**By hand, every step.** First the integral, then the bound, then Glorot's two equations at width 16.

The mean:

1. The density is `p(w) = 1/(2a)` for `−a ≤ w ≤ a` and 0 elsewhere (the area of a rectangle of width 2a and height `1/(2a)` is 1).
2. `E[W] = ∫_{−a}^{a} w·(1/(2a)) dw = (1/(2a))·[w²/2]_{−a}^{a}` (antiderivative of w is w²/2).
3. `= (1/(2a))·(a²/2 − a²/2) = 0`. So `Var(W) = E[W²]`.

The second moment:

4. `E[W²] = ∫_{−a}^{a} w²·(1/(2a)) dw` (definition of expectation for a density).
5. `= (1/(2a))·∫_{−a}^{a} w² dw` (a constant comes out of an integral).
6. An antiderivative of w² is w³/3 (power rule: the derivative of w³/3 is w²).
7. `∫_{−a}^{a} w² dw = a³/3 − (−a)³/3` (fundamental theorem of calculus: upper value minus lower value).
8. `(−a)³ = −a³` (an odd power keeps the sign), so step 7 is `a³/3 + a³/3 = 2a³/3`.
9. `E[W²] = (1/(2a))·(2a³/3) = 2a³/(6a)` (multiply fractions).
10. `= a²/3` (cancel the common factor 2a; a ≠ 0).

Solve for the bound:

11. Want `Var(W) = v`, so `a²/3 = v`.
12. `a² = 3v` (multiply both sides by 3).
13. `a = √(3v)` (take the positive square root; a > 0).
14. Glorot's compromise variance (equation 12, section 7 below) is `v = 2/(n_j + n_{j+1})`. Then `a = √(3·2/(n_j + n_{j+1})) = √6/√(n_j + n_{j+1})`. That is equation (16).

Equation (1) and equation (15), at `n = 16`:

15. Bound `a = 1/√16 = 1/4`.
16. `Var(W) = a²/3 = (1/16)/3 = 1/48` (step 10).
17. `n·Var(W) = 16/48 = 1/3`. That is equation (15). It holds for every n: `n·(1/√n)²/3 = n·(1/n)/3 = 1/3`.
18. Equation (16) at `16 → 16`: `a = √6/√32 = √(6/32) = √(3/16) = √3/4 ≈ 0.433`, `Var(W) = (3/16)/3 = 1/16`, `n·Var(W) = 16/16 = 1`.
19. Check by a different route: the original section's worked width 16 gives the same two bounds, 1/4 and √3/4, and the same two variances, 1/48 and 1/16.

So the heuristic of equation (1) multiplies a centered signal's variance by 1/3 per layer in the linear regime, and equation (16) at equal widths multiplies it by 1.

**In Python, line by line.** SymPy does the integral with symbols; then plain arithmetic gives the bounds; then NumPy samples.

<!-- run:DOC05-09 -->
```python
import math

import numpy as np
import sympy as sp

a = sp.symbols("a", positive=True)
w = sp.symbols("w", real=True)
second_moment = sp.integrate(w ** 2 / (2 * a), (w, -a, a))
print("E[W^2] for U[-a, a] =", second_moment)
v = sp.symbols("v", positive=True)
print("bound for variance v:", sp.solve(sp.Eq(second_moment, v), a))

n = 16
a1 = 1 / math.sqrt(n)                         # Glorot eq. (1)
a16 = math.sqrt(6 / (n + n))                  # Glorot eq. (16), n_j = n_{j+1} = 16
for name, bound in (("eq. (1) ", a1), ("eq. (16)", a16)):
    var = bound ** 2 / 3
    print(f"{name}: bound = {bound:.4f}  Var = {var:.6f}  n Var = {n * var:.4f}")

rng = np.random.default_rng(0)
sample = rng.uniform(-a16, a16, size=(n, n))
print("one drawn 16x16 matrix: empirical Var =", round(float(sample.var()), 6), " model Var =", round(a16 ** 2 / 3, 6))
big = rng.uniform(-a16, a16, size=1_000_000)
print("a million draws:        empirical Var =", round(float(big.var()), 6), " largest |w| =", round(float(np.abs(big).max()), 6))
```

<!-- out:DOC05-09 -->
```text
E[W^2] for U[-a, a] = a**2/3
bound for variance v: [sqrt(3)*sqrt(v)]
eq. (1) : bound = 0.2500  Var = 0.020833  n Var = 0.3333
eq. (16): bound = 0.4330  Var = 0.062500  n Var = 1.0000
one drawn 16x16 matrix: empirical Var = 0.067111  model Var = 0.0625
a million draws:        empirical Var = 0.062551  largest |w| = 0.433013

```

- Lines 6 and 7: `a` is positive so the solved bound uses the positive root; `w` is real because the integration interval includes negative values. Declaring `w` positive would simplify `abs(w)` to `w` and incorrectly give zero for its integral over `[−a,a]`, whose actual value is `a²`.
- Line 8: `sp.integrate(expr, (w, -a, a))` computes the definite integral of `w²/(2a)` from −a to a: steps 4 to 10. Say: "second moment is assigned the integral of w squared over two a, w from minus a to a."
- Line 11: `sp.solve(sp.Eq(second_moment, v), a)` solves `a²/3 = v` for a: steps 11 to 13. SymPy prints `√3·√v`, which is `√(3v)`.
- Lines 13 to 15: the two bounds of Glorot's paper at width 16, as floats.
- Lines 16 to 18: for each bound, the variance `bound²/3` and the per-layer factor `n·Var`: 1/3 for equation (1), 1 for equation (16).
- Lines 20 to 22: one drawn 16×16 matrix has 256 entries; its empirical variance is near 1/16 = 0.0625, not equal to it.
- Lines 23 and 24: with a million draws the empirical variance is much closer, and the displayed largest draw agrees with the bound after rounding to six decimal places; the sampler uses the stated interval.

**Picture.**

![Two panels, each showing the flat density of a uniform law as a shaded rectangle of height 1/(2a). Left, Glorot's equation (16) at 16 to 16 with bound a = sqrt(3)/4 ≈ 0.433; right, equation (1) at n = 16 with bound 1/4. In each, solid vertical lines mark plus and minus the bound and dashed lines mark plus and minus one standard deviation a over root 3, labelled 0.25 on the left and 0.144 on the right.](../../figures/DOC05_uniform_bound.png)

Look first at the two solid vertical lines in each panel: the bound ±a, where the density stops. The dashed lines inside, at ±a/√3, are one standard deviation: they sit at about 58 percent of the bound, not at the bound. The horizontal axis is the weight value; the vertical axis is the density, and the area of each rectangle is 1, so the narrower law on the right is taller. A coincidence worth noticing: the standard deviation of the left law, 0.25, equals the bound of the right law, 1/4; so equation (1)'s weights never reach the typical size of equation (16)'s. Conclude: a uniform law's bound overstates its typical size by the factor √3, and the variance is a²/3.

**Common mistake.** Passing a standard deviation where the code expects a bound. You want standard deviation 1/4 (variance 1/16) and write `uniform(-0.25, 0.25)`.

<!-- run:DOC05-10 -->
```python
import numpy as np

rng = np.random.default_rng(0)
wanted_std = 0.25
wrong = rng.uniform(-wanted_std, wanted_std, size=1_000_000)
right = rng.uniform(-np.sqrt(3) * wanted_std, np.sqrt(3) * wanted_std, size=1_000_000)
print("wanted variance        :", wanted_std ** 2)
print("bound = std (wrong)    :", round(float(wrong.var()), 5), " ratio", round(float(wrong.var()) / wanted_std ** 2, 3))
print("bound = sqrt(3) std    :", round(float(right.var()), 5))
print("after 10 linear layers the wrong scale leaves (1/3)^10 =", f"{(1 / 3) ** 10:.2e}", "of the variance")
```

<!-- out:DOC05-10 -->
```text
wanted variance        : 0.0625
bound = std (wrong)    : 0.02085  ratio 0.334
bound = sqrt(3) std    : 0.06248
after 10 linear layers the wrong scale leaves (1/3)^10 = 1.69e-05 of the variance
```

The wrong bound gives one third of the wanted variance, the same factor 1/3 as equation (15), and ten such layers leave about 1.7 × 10⁻⁵ of the variance. How to notice: compute `bound²/3` and compare it with the variance you meant; or sample and print the variance, as here. The repair: `bound = √3 · std`, which is what PyTorch's `xavier_uniform_` does in its code (`a = math.sqrt(3.0) * std`; section 7 reads it).

## 7. Fan-in and fan-out are different axes

Use rows for examples: H has shape (B,n_in), W has shape (n_in,n_out), and Z=H W+b has shape (B,n_out). **Fan-in** counts incoming terms for one output coordinate; **fan-out** counts outgoing coordinates from one input coordinate. Read them from shapes, not a memorized transpose convention.

For equal zero-mean input second moments q and independent centered weights of variance v, one output coordinate has model second moment n_in v q. An independent centered output adjoint G of coordinate variance r passes backward as G Wᵀ. One input-adjoint coordinate contains n_out terms, so its model variance is n_out v r. This reverse identity requires G independent of the current W under the stipulated model. In a nonlinear learned network that dependence is not generally absent.

Keeping both coordinate factors one requires `n_in v=1` and `n_out v=1`. If n_in≠n_out, no positive scalar v satisfies both. The compromise `v=2/(n_in+n_out)` gives forward factor `2n_in/(n_in+n_out)` and reverse factor `2n_out/(n_in+n_out)`.

**Worked 16→32:** v=1/24. Forward factor is 2/3, reverse factor 4/3. For q=r=1, expected input squared norm is 16 and output squared norm is 32·2/3=64/3: the expected total forward squared norm expands by a factor of 4/3 while output coordinate variance contracts. For reverse, output-probe squared norm is 32 and input-adjoint squared norm is 16·4/3=64/3: the expected total reverse squared norm contracts by a factor of 2/3 while input coordinate variance expands. Changing dimension changes the relationship between per-coordinate second-moment gains and expected total squared-norm gains.

At 32→8, v=1/20; forward coordinate factor is 8/5 and reverse factor 2/5. A plot restricted to equal-width interior layers would hide both boundary effects.

### Step by step: the forward condition, the backward condition and Glorot's compromise

This part slows down the two conditions `n_in·v = 1` and `n_out·v = 1`, matches them to Glorot and Bengio's equations (10), (11) and (12), shows He et al.'s versions, and then reads the two PyTorch functions that implement them, `torch.nn.init.xavier_uniform_` and `torch.nn.init.kaiming_uniform_`, computing their bounds by hand for one layer shape and confirming by sampling.

**The source's own words.** Glorot and Bengio, section 4.2.1: "From a forward-propagation point of view, to keep information flowing we would like that ∀(i, i′), Var[z^i] = Var[z^{i′}]" (their equation 8), and "From a back-propagation point of view we would similarly like to have" equal variances of `∂Cost/∂s^i` (equation 9). "These two conditions transform to:"

```text
∀i, n_i Var[W^i] = 1                                             (Glorot and Bengio, eq. 10)
∀i, n_{i+1} Var[W^i] = 1                                         (Glorot and Bengio, eq. 11)
```

"As a compromise between these two constraints, we might want to have"

```text
∀i, Var[W^i] = 2 / (n_i + n_{i+1})                               (Glorot and Bengio, eq. 12)
```

"Note how both constraints are satisfied when all layers have the same width." He et al., section 2.2, write the ReLU forms `½ n_l Var[w_l] = 1` (their equation 10) and `½ n̂_l Var[w_l] = 1` (equation 14, with `n̂_l` the fan-out), and add: "it is sufficient to use either Eqn.(14) or Eqn.(10) alone."

**Say it aloud.**

- Equation (10), symbol by symbol: "for all i, n i times the variance of W i equals one." By meaning: "each layer's fan-in times its weight variance is one, so the forward activation variance neither grows nor shrinks."
- Equation (11): "for all i, n sub i-plus-one times the variance of W superscript i equals one." By meaning: "each layer's fan-out times its weight variance is one, so the backward gradient variance neither grows nor shrinks."
- Equation (12): "the variance of W superscript i equals two over the sum of n sub i and n sub i-plus-one." By meaning: "the weight variance is one over the average of fan-in and fan-out." (Check: `2/(n_i + n_{i+1}) = 1/((n_i + n_{i+1})/2)`.)
- Symbols: `n_i` is the width of layer i, which is the **fan-in** of `W^i` (how many terms enter one output unit); `n_{i+1}` is the width of layer i+1, the **fan-out** of `W^i` (how many output units one input unit feeds); `∀i` is read "for all i"; `∂Cost/∂s^i` is the gradient of the cost with respect to the pre-activation of layer i, the back-propagated gradient.
- Do not read "fan-in" as "the first dimension of the weight array". Which axis is the fan-in depends on whether the code writes `x @ W` (NumPy and this tutorial: shape `(n_in, n_out)`) or `W @ x` (PyTorch's `nn.Linear` stores shape `(out_features, in_features)`).

**How to think about it.**

1. What kind of object is each condition? An equation in one unknown, v, for one layer.
2. Where does each come from? Forward: one output unit sums `n_in` products (section 5). Backward: one input-adjoint coordinate sums `n_out` products, by the same derivation applied to `dH = G Wᵀ`.
3. When do they agree? Only when `n_in = n_out`. Otherwise no single v meets both, so one must choose: forward only (He's equation 10), backward only (He's equation 14), or a compromise (Glorot's equation 12).
4. What is the smallest example? A 2→3 layer (exercise 8 of the exercises file); below we use the original 16→32.
5. What is it NOT saying? That the backward variance stays equal through a nonlinear network. The backward derivation needs the gradient G to be independent of W, which the original section warns is not generally true once the network is nonlinear.

**By hand, every step: the backward condition.** One layer `Z = H W` with W of shape `(n_in, n_out)`. In the reverse pass, the adjoint of H is `dH = G Wᵀ`, where G is the adjoint of Z (section 10 derives this).

1. Coordinate i of one row: `dH_i = Σ_{j=1}^{n_out} G_j W_ij` (definition of the matrix product with `Wᵀ`: column i of `Wᵀ` is row i of W, so `(Wᵀ)_{ji} = W_{ij}`).
2. That is a sum of `n_out` products, each a weight times a gradient coordinate.
3. Assume: weights centered (A1), mutually independent (A2), independent of G (A3′, the backward version of A3), with variance v; gradient coordinates with second moment r.
4. Then section 5's derivation, with `n_out` in place of n, gives `E[dH_i²] = n_out·v·r`.
5. Keeping `E[dH_i²] = r` requires `n_out·v = 1`. That is equation (11).

**By hand: the compromise for 16 → 32.**

1. Forward condition: `v = 1/n_in = 1/16`.
2. Backward condition: `v = 1/n_out = 1/32`. Different from step 1, so no v meets both.
3. Compromise (equation 12): `v = 2/(16+32) = 2/48 = 1/24`.
4. Forward factor: `n_in·v = 16/24 = 2/3`.
5. Backward factor: `n_out·v = 32/24 = 4/3`.
6. Check: the compromise sits between the two conditions, `1/32 < 1/24 < 1/16`. The two factors are not reciprocals: `(2/3)·(4/3) = 8/9`, not 1. (A variance of `1/√(n_in·n_out)`, one over the geometric mean of the widths, would make the product exactly 1; Glorot's rule uses the arithmetic mean.)
7. Uniform bound (section 6): `a = √(3/24) = √(1/8) ≈ 0.3536`, which is `√6/√48`, equation (16).

**By hand: the two PyTorch functions for one layer.** Take `torch.nn.Linear(256, 128)`: 256 inputs, 128 outputs. The PyTorch 2.15 documentation of `torch.nn.init` (opened 2026-12-08) says:

- `xavier_uniform_(tensor, gain=1.0, generator=None)` samples from `U(−a, a)` with `a = gain × √(6/(fan_in + fan_out))`, "Also known as Glorot initialization."
- `kaiming_uniform_(tensor, a=0, mode='fan_in', nonlinearity='leaky_relu', generator=None)` samples from `U(−bound, bound)` with `bound = gain × √(3/fan_mode)`; "Choosing 'fan_in' preserves the magnitude of the variance of the weights in the forward pass."
- `calculate_gain` gives gain √2 for ReLU and `√(2/(1 + negative_slope²))` for leaky ReLU.

And the installed source of `_calculate_fan_in_and_fan_out` (torch 2.15.0 in `.venv`) reads `num_input_fmaps = tensor.size(1)` and `num_output_fmaps = tensor.size(0)`: for a 2-D weight, fan-in is the second dimension.

1. `nn.Linear(256, 128)` stores its weight with shape `(128, 256)` (out, in).
2. fan_in = size(1) = 256; fan_out = size(0) = 128.
3. Xavier: `a = 1·√(6/(256+128)) = √(6/384) = √(1/64) = 1/8 = 0.125`.
4. Xavier variance: `a²/3 = (1/64)/3 = 1/192 ≈ 0.005208`. Check: equation (12) gives `2/384 = 1/192`. The same.
5. Kaiming, defaults: `nonlinearity='leaky_relu'` with `a=0`, so `gain = √(2/(1+0²)) = √2`.
6. `bound = √2·√(3/256) = √(6/256) = √6/16 ≈ 0.15309`.
7. Kaiming variance: `bound²/3 = (6/256)/3 = 2/256 = 1/128 = 0.0078125`. Check: He's equation (10) gives `Var = 2/n_l = 2/256`. The same.
8. A side fact found while reading the installed source: `nn.Linear` does not use either rule by default. Its `reset_parameters` calls `kaiming_uniform_(self.weight, a=math.sqrt(5))`, with the comment that this "is the same as initializing with uniform(-1/sqrt(in_features), 1/sqrt(in_features))". By hand: `gain = √(2/(1+5)) = √(1/3)`, `bound = √(1/3)·√(3/256) = √(1/256) = 1/16`. That is Glorot's equation (1), the "commonly used heuristic", with `n·Var = 1/3`.

**In Python, line by line.** First the factors with exact fractions and a sampled check of both directions. Then PyTorch.

<!-- run:DOC05-11 -->
```python
from fractions import Fraction

import numpy as np

n_in, n_out = 16, 32
rules = {"forward only 1/n_in ": Fraction(1, n_in),
         "backward only 1/n_out": Fraction(1, n_out),
         "Glorot 2/(n_in+n_out)": Fraction(2, n_in + n_out)}
for name, v in rules.items():
    print(f"{name}: v = {str(v):5s} forward factor n_in v = {str(n_in * v):4s} backward factor n_out v = {n_out * v}")

rng = np.random.default_rng(0)
v = 1 / 24
a = np.sqrt(3 * v)
fwd, bwd = [], []
for draw in range(400):                                  # many independently drawn weight matrices
    W = rng.uniform(-a, a, size=(n_in, n_out))
    H = rng.standard_normal((64, n_in))                  # input rows, second moment 1
    G = rng.standard_normal((64, n_out))                 # output-gradient rows, second moment 1
    fwd.append(np.mean((H @ W) ** 2))
    bwd.append(np.mean((G @ W.T) ** 2))
print("sampled forward factor :", round(float(np.mean(fwd)), 3), " (2/3 =", round(2 / 3, 3), ")")
print("sampled backward factor:", round(float(np.mean(bwd)), 3), " (4/3 =", round(4 / 3, 3), ")")
```

<!-- out:DOC05-11 -->
```text
forward only 1/n_in : v = 1/16  forward factor n_in v = 1    backward factor n_out v = 2
backward only 1/n_out: v = 1/32  forward factor n_in v = 1/2  backward factor n_out v = 1
Glorot 2/(n_in+n_out): v = 1/24  forward factor n_in v = 2/3  backward factor n_out v = 4/3
sampled forward factor : 0.664  (2/3 = 0.667 )
sampled backward factor: 1.333  (4/3 = 1.333 )
```

- Lines 6 to 8: the three candidate variances as exact fractions.
- Lines 9 and 10: for each, the forward factor `n_in·v` and the backward factor `n_out·v`. Only one factor is 1 for the first two rules; neither is 1 for the compromise, but both are within a factor 1.5 of it.
- Lines 13 and 14: the compromise variance 1/24 and its uniform bound.
- Lines 16 to 21: 400 independent draws of W, each with fresh inputs H and fresh output gradients G (independent of W, as the derivation assumes). `H @ W` is the forward pass; `G @ W.T` is the backward pass of section 10. Each draw records the mean square of each.
- Lines 22 and 23: the averages over draws are close to 2/3 and 4/3.

Now PyTorch, on the layer shape of the hand calculation. The snippet imports `torch` from this repository's environment (torch 2.15.0, CPU).

<!-- run:DOC05-12 -->
```python
import math

import torch

torch.manual_seed(0)
layer = torch.nn.Linear(256, 128)
W = layer.weight
fan_in, fan_out = W.shape[1], W.shape[0]
print("nn.Linear(256, 128).weight.shape =", tuple(W.shape), "-> fan_in", fan_in, " fan_out", fan_out)

xavier_bound = math.sqrt(6 / (fan_in + fan_out))
kaiming_bound = math.sqrt(2) * math.sqrt(3 / fan_in)
print(f"by hand: xavier bound = {xavier_bound:.5f}  var = {xavier_bound ** 2 / 3:.6f}")
print(f"by hand: kaiming bound = {kaiming_bound:.5f}  var = {kaiming_bound ** 2 / 3:.6f}")

w = torch.empty(128, 256)
torch.nn.init.xavier_uniform_(w)
print(f"sampled xavier : max|w| = {w.abs().max().item():.5f}  var = {w.var().item():.6f}")
torch.nn.init.kaiming_uniform_(w)
print(f"sampled kaiming: max|w| = {w.abs().max().item():.5f}  var = {w.var().item():.6f}")
print(f"nn.Linear default: max|w| = {W.abs().max().item():.5f}  1/sqrt(fan_in) = {1 / math.sqrt(fan_in):.5f}")
```

<!-- out:DOC05-12 -->
```text
nn.Linear(256, 128).weight.shape = (128, 256) -> fan_in 256  fan_out 128
by hand: xavier bound = 0.12500  var = 0.005208
by hand: kaiming bound = 0.15309  var = 0.007813
sampled xavier : max|w| = 0.12500  var = 0.005163
sampled kaiming: max|w| = 0.15309  var = 0.007832
nn.Linear default: max|w| = 0.06250  1/sqrt(fan_in) = 0.06250
```

- Line 5 fixes PyTorch's random seed so the draws repeat.
- Lines 6 to 8: a layer with 256 inputs and 128 outputs; its weight shape is `(128, 256)`, so fan-in is `shape[1]` and fan-out is `shape[0]`, as in PyTorch's own `_calculate_fan_in_and_fan_out`.
- Lines 11 to 14: steps 3 to 7 of the hand calculation: bounds 0.125 and 0.15309, variances 1/192 and 1/128.
- Lines 16 to 20: fill one tensor with each rule in place (the trailing underscore in a PyTorch function name means "modifies its argument") and print the largest absolute entry and the empirical variance. The displayed maximum matches the bound to five decimal places; these rounded lines do not show a strict gap. The variance is near the formula because 32,768 draws are a finite sample. Here `w.var()` uses PyTorch’s default divisor `m−1`, unlike the divisor `m` used by the NumPy diagnostics above.
- Line 21: the default `nn.Linear` weight never exceeds `1/√256 = 0.0625`, Glorot's equation (1).

**Picture.**

![Forward factor n_in times v (left) and backward factor n_out times v (right) against the output width n_out from 8 to 128, for a layer with n_in = 32, under three rules: v = 1/n_in, v = 1/n_out and Glorot's v = 2/(n_in + n_out). Logarithmic axes; all curves cross 1 at n_out = 32.](../../figures/DOC05_fan_factors.png)

Look first at the vertical line where `n_out = n_in = 32`: every rule gives factor 1 in both panels there, which is Glorot's remark that both constraints hold at equal widths. Then follow each line style away from it. Left panel, forward factor: the rule `1/n_in` stays at 1; the rule `1/n_out` is too large for narrow outputs and too small for wide ones; the compromise lies between. Right panel, backward factor: the roles swap. Both axes are logarithmic, so a factor of 2 above or below 1 looks the same distance. Conclude: at a change of width, a single scalar variance cannot keep both directions at 1, and the compromise splits the error.

**Common mistake.** Giving PyTorch a weight in NumPy's orientation. If your code computes `x @ w` with `w` of shape `(n_in, n_out) = (256, 128)`, PyTorch's fan-in rule reads `size(1) = 128` as the fan-in, and `kaiming_uniform_` uses the wrong width. The PyTorch documentation says to "pass in a transposed weight matrix" in that case.

<!-- run:DOC05-13 -->
```python
import math

import torch

torch.manual_seed(0)
w = torch.empty(256, 128)                     # x @ w orientation: (n_in, n_out)
torch.nn.init.kaiming_uniform_(w)             # mistake: PyTorch reads fan_in = w.size(1) = 128
print(f"wrong: var = {w.var().item():.6f}   2/128 = {2 / 128:.6f}")
torch.nn.init.kaiming_uniform_(w.T)           # repair: PyTorch now reads fan_in = 256
print(f"right: var = {w.var().item():.6f}   2/256 = {2 / 256:.6f}")
```

<!-- out:DOC05-13 -->
```text
wrong: var = 0.015567   2/128 = 0.015625
right: var = 0.007752   2/256 = 0.007812
```

The wrong call gives about twice the intended variance (1/64 instead of 1/128), and no error is raised. How to notice: compute the bound by hand from the true fan-in and compare it with `w.abs().max()`. The repair is the documented one, `kaiming_uniform_(w.T)`; `w.T` is a view, so the fill lands in `w`. Glorot's `xavier_uniform_` is symmetric in fan-in and fan-out, so it cannot show this mistake, which is one more reason to check.

A reading note on Glorot and Bengio's equation (1): the paper says n is "the size of the previous layer (the number of columns of W)". With their row convention `s^i = z^i W^i`, the columns of `W^i` count the next layer, not the previous one; with the column convention `y = W x`, the columns count the previous layer. The words fit the column convention. When a paper's words and its shapes disagree, compute from the shapes and say which reading you used.

**Why a researcher cares.** `code/transformer.py` line 298 calls `nn.init.xavier_uniform_(p)` for every parameter with more than one dimension except the embedding tables (lines 293 to 298). So every attention projection and both feed-forward matrices of this repository's Transformer use equation (12) through equation (16). For the feed-forward matrix `w_1 = nn.Linear(d_model, d_ff)` (line 118) at the defaults `d_model = 512`, `d_ff = 2048`, the variance is `2/(512+2048) = 1/1280`, so its forward factor is `512/1280 = 0.4` and its backward factor is `2048/1280 = 1.6`. Section 15's layer below computes this and what the ReLU after it does. The [Transformer line-by-line chapter, section 5.9](../../../tutorial/00_transformer_line_by_line_5_decoder_and_full_model.md) derives the same rule for that code.

## 8. Linear depth products and two kinds of gradients

Consider L equal-width linear maps, independent centered weights of variance v, centered input coordinate variance q₀, and an independent centered terminal probe of variance r₀. Put a=n v. Let H_l be the activation after l maps and G_l its adjoint. The finite-law ensemble calculation gives

```text
E[H_l²] = q₀ a^l,
E[G_l²] = r₀ a^(L−l).
```

For map l, from H_l to H_(l+1), a single-example derivative of W_l,ij is H_l,i G_(l+1),j. H_l uses upstream weights and G_(l+1) downstream weights, so they are independent in this particular linear probe model. Their means are zero. Its second moment is `q₀ r₀ a^(L−1)`, independent of l. Uniform layerwise weight-derivative scale can coexist with much smaller early activation adjoints. A batched shared parameter sum has additional example cross terms; do not infer its variance by multiplying this single-example result by B without checking dependence.

**Worked four-map contraction:** a=1/3, q₀=r₀=1. H₄ and G₀ each have coordinate second moment 1/81. The single-example weight derivative has second moment 1/27 at every map. Equal across layers does not mean large, informative or sufficient for successful training. Finite realized weights/batches need not equal these expectations.

### Step by step: depth products, read from Glorot and Bengio's equations (13) to (15)

This part slows down the two depth formulas `E[H_l²] = q₀a^l` and `E[G_l²] = r₀a^(L−l)`, the surprising fact that the weight-gradient second moment does not depend on the layer, and the worked case `a = 1/3`, which is exactly the value Glorot and Bengio's equation (15) gives for their "standard initialization". Then it measures all three through a 30-layer linear network.

**The source's own words.** Glorot and Bengio, section 4.2.1, for equal widths and equal weight variances, using their depth symbol d:

```text
∀i, Var[∂Cost/∂s^i] = [n Var[W]]^(d−i) Var[x]                                   (eq. 13, as printed)
∀i, Var[∂Cost/∂w^i] = [n Var[W]]^d Var[x] Var[∂Cost/∂s^d]                         (eq. 14)
```

"We can see that the variance of the gradient on the weights is the same for all layers, but the variance of the back-propagated gradient might still vanish or explode as we consider deeper networks." And in section 4.2.2, about their measurements: "even when the back-propagated gradients become smaller (standard initialization), the variance of the weights gradients is roughly constant across layers, as shown on Figure 8. However, this is explained by our theoretical analysis above (eq. 14)."

A reading note: equation (13) as printed ends in `Var[x]`; the general equation (6) just above it gives `Var[∂Cost/∂s^i] = Var[∂Cost/∂s^d]·Π n_{i′+1}Var[W^{i′}]`, which at equal widths has the factor `Var[∂Cost/∂s^d]` where (13) shows `Var[x]`. The depth dependence `[n Var[W]]^(d−i)`, which is the point of the equation, is the same in both. We use the terminal-probe factor. The paper’s indexing also needs care: its equation (6) prints a product from i through d, which would have one extra factor even at `i=d`. Direct differentiation of `s^i = z^i W^i+b^i` and `z^{i+1}=f(s^i)` gives downstream weights `W^{i+1},…,W^d`, hence `d−i` factors in the linear regime. With `L=d+1` maps, a weight derivative omits its own map and has `L−1=d` factors. For one map, `L=1,d=0`, it has no propagation factors; for four maps it has three. We use these explicitly counted factors below, rather than treating every printed index in the paper as consistent.

**Say it aloud.**

- `E[H_l²] = q₀a^l`: "E of H l squared equals q zero times a to the l." By meaning: "the activation second moment after l maps is the input's, multiplied by the per-map factor a, l times."
- `E[G_l²] = r₀a^(L−l)`: "E of G l squared equals r zero times a to the L minus l." By meaning: "the gradient reaching layer l has passed back through the L minus l maps above it, each multiplying its second moment by a."
- The weight gradient of map l: `E[(H_{l,i}G_{l+1,j})²] = q₀r₀a^(L−1)`: "the second moment of the single-example weight gradient equals q zero r zero a to the L minus one, for every l."
- Symbols: `a = n·v` is the per-map factor (Glorot writes `n Var[W]`); `q₀` is the input coordinate second moment (Glorot's `Var[x]`); `r₀` is the second moment of the gradient arriving at the top (Glorot's `Var[∂Cost/∂s^d]`); L is our number of maps; with weights `W^0,…,W^d` ending at preactivation `s^d`, there are `L = d+1` maps, so the exponent d in equation (14) corresponds to `L−1`; `H_l` is the activation after l maps; `G_l` is its adjoint (back-propagated gradient).
- Do not say "the gradients are equal across layers" without saying which gradient. The model’s single-example weight-gradient second moments are equal; the back-propagated second moments are not. Neither claim says the realized gradient arrays or their norms are identical.

**How to think about it.**

1. What are the three objects? Activations `H_l` (forward), adjoints `G_l` (backward), and weight gradients, which are products of one of each.
2. Where does each come from? `H_l` has passed through l maps from the bottom; `G_{l+1}` has passed through `L−l−1` maps from the top. The weight gradient of map l pairs them, so it has passed through `l + (L−l−1) = L−1` maps in total, whatever l is.
3. Why may we multiply their second moments? In this linear model, `H_l` depends only on the weights below map l and `G_{l+1}` only on the weights above it, so they are independent, and the expectation of a product of independent variables is the product of expectations.
4. What is the smallest example? Four maps with `a = 1/3`, the original section's worked case.
5. What is it NOT saying? That equal weight-gradient sizes are good. With `a = 1/3` and `L = 30`, their entrywise second moments are all equally tiny (about `10⁻¹⁴`); a norm requires a square root and a stated aggregation.

**By hand, every step: four maps, a = 1/3, q₀ = r₀ = 1.**

1. Where does `a = 1/3` come from? From Glorot's equation (1): `n·Var(W) = n·(1/√n)²/3 = 1/3` (section 6, step 17). So this worked case is the paper's "standard initialization".
2. `E[H_1²] = 1·(1/3)^1 = 1/3`.
3. `E[H_2²] = (1/3)^2 = 1/9`.
4. `E[H_3²] = 1/27`.
5. `E[H_4²] = 1/81`. The original section's value.
6. Backward from the top, `E[G_4²] = r₀ = 1`.
7. `E[G_3²] = (1/3)^(4−3) = 1/3`; `E[G_2²] = 1/9`; `E[G_1²] = 1/27`; `E[G_0²] = 1/81`. The original section's value.
8. Weight gradient of map 1 (from `H_0` to `H_1`): `E[H_0²]·E[G_1²] = 1·(1/27) = 1/27`.
9. Map 2: `E[H_1²]·E[G_2²] = (1/3)·(1/9) = 1/27`.
10. Map 3: `(1/9)·(1/3) = 1/27`.
11. Map 4: `(1/27)·1 = 1/27`.
12. Check by the formula: `q₀r₀a^(L−1) = (1/3)^3 = 1/27`. The same for every map.

**By hand: the general statement.**

1. Map l takes `H_l` to `H_{l+1}`; its single-example weight gradient is `dW_{l,ij} = H_{l,i}·G_{l+1,j}` (section 10: `dW = Hᵀ dZ`, one example).
2. `E[dW_{l,ij}²] = E[H_{l,i}²·G_{l+1,j}²]`.
3. `= E[H_{l,i}²]·E[G_{l+1,j}²]` (independence, point 3 above).
4. `= q₀a^l · r₀a^(L−l−1)` (the two depth formulas).
5. `= q₀r₀a^(l + L − l − 1) = q₀r₀a^(L−1)` (add exponents; l cancels).

**In Python, line by line.** A 30-map linear network of width 128, once with Glorot's equation (1) (`a = 1/3`) and once with equation (16) (`a = 1`).

<!-- run:DOC05-14 -->
```python
import numpy as np

n, B, L = 128, 256, 30
for name, v in (("eq. (1):  n Var = 1/3", 1 / (3 * n)), ("eq. (16): n Var = 1  ", 1 / n)):
    rng = np.random.default_rng(0)
    a = np.sqrt(3 * v)
    Ws = [rng.uniform(-a, a, (n, n)) for _ in range(L)]
    H = [rng.standard_normal((B, n))]                       # H[0] = input, second moment 1
    for W in Ws:
        H.append(H[-1] @ W)                                 # forward: H[l+1] = H[l] W_l
    G = [None] * (L + 1)
    G[L] = rng.standard_normal((B, n))                      # probe at the top, second moment 1
    for l in range(L - 1, -1, -1):
        G[l] = G[l + 1] @ Ws[l].T                           # backward: G[l] = G[l+1] W_l^T
    print(name, "  prediction for every weight gradient:", f"{(n * v) ** (L - 1):.2e}")
    for l in (0, 10, 20, 29):
        act = np.mean(H[l] ** 2)
        adj = np.mean(G[l + 1] ** 2)
        wgrad = np.mean(np.mean(H[l] ** 2, axis=1) * np.mean(G[l + 1] ** 2, axis=1))
        print(f"   map {l + 1:2d}: E[H^2] in = {act:.2e}   E[G^2] out = {adj:.2e}   E[dW^2] = {wgrad:.2e}")
```

<!-- out:DOC05-14 -->
```text
eq. (1):  n Var = 1/3   prediction for every weight gradient: 1.46e-14
   map  1: E[H^2] in = 1.01e+00   E[G^2] out = 1.99e-14   E[dW^2] = 2.03e-14
   map 11: E[H^2] in = 1.72e-05   E[G^2] out = 1.04e-09   E[dW^2] = 1.81e-14
   map 21: E[H^2] in = 2.94e-10   E[G^2] out = 5.52e-05   E[dW^2] = 1.62e-14
   map 30: E[H^2] in = 1.90e-14   E[G^2] out = 9.96e-01   E[dW^2] = 1.91e-14
eq. (16): n Var = 1     prediction for every weight gradient: 1.00e+00
   map  1: E[H^2] in = 1.01e+00   E[G^2] out = 1.37e+00   E[dW^2] = 1.39e+00
   map 11: E[H^2] in = 1.02e+00   E[G^2] out = 1.21e+00   E[dW^2] = 1.24e+00
   map 21: E[H^2] in = 1.02e+00   E[G^2] out = 1.09e+00   E[dW^2] = 1.11e+00
   map 30: E[H^2] in = 1.30e+00   E[G^2] out = 9.96e-01   E[dW^2] = 1.31e+00
```

- Line 3: width 128, 256 examples, 30 maps.
- Line 4: the two variances, `1/(3n)` for equation (1) and `1/n` for equation (16).
- Lines 6 and 7: 30 weight matrices from the uniform law with that variance.
- Lines 8 to 10: the forward pass; `H[l]` is the activation after l maps. Say: "append H last at W."
- Lines 11 to 14: the backward pass from a random probe `G[L]` at the top; `G[l]` is the adjoint of `H[l]`.
- Line 15: the prediction `a^(L−1)` with `q₀ = r₀ = 1`.
- Lines 17 and 18: the second moments of the input to map l+1 and of the adjoint at its output.
- Line 19: the single-example weight gradient second moment: for each example e, `mean_i H[e,i]² · mean_j G[e,j]²` is the average of `(H[e,i]G[e,j])²` over all entries (i, j) of the outer product; then average over examples.

Read the output for equation (1): the activation second moment falls from about 1 to about `2 × 10⁻¹⁴` from map 1 to map 30, the adjoint rises from about `2 × 10⁻¹⁴` to about 1, and the weight-gradient second moment stays near `2 × 10⁻¹⁴` at every map, near the prediction `(1/3)^29 ≈ 1.5 × 10⁻¹⁴`. For equation (16) all three stay of order 1. The measured values differ from the predictions by tens of percent: one drawn network is a single sample, and a product of 29 random factors fluctuates.

**Picture.**

![Two panels for a 30-map linear network of width 128, logarithmic vertical axis. Left, Glorot's equation (1) with n Var = 1/3: activation second moment falls along a straight line from 1 to about 1e-14, the back-propagated gradient rises along a straight line from about 1e-14 to 1, and the weight-gradient second moment is a flat line near 1e-14. Right, equation (16): all three stay near 1.](../../figures/DOC05_linear_depth.png)

Look first at the flat line in the left panel: the weight-gradient second moment, the same at every map, at about `10⁻¹⁴`. Then the two sloping curves, which cross each other: activations falling to the right, back-propagated gradients falling to the left. The horizontal axis is the map index; the vertical axis is a second moment on a log scale, so the predicted activation trend has slope `log₁₀(1/3) ≈ −0.4771` per map and the predicted adjoint trend has slope `−log₁₀(1/3) ≈ +0.4771`. These are slopes of the base-ten logarithm of the second moment against map index. The sampled curves fluctuate around those trends. The right panel, with `n Var = 1`, keeps all three near 1. Conclude: this is Glorot and Bengio's Figure 8 observation in one picture: similar weight-gradient second moments across layers can hide adjoint second moments that shrink by fourteen orders of magnitude toward the input.

**Common mistake.** Checking only the weight gradients, seeing that they are similar across layers, and concluding that "gradients are healthy". The run above shows single-example weight-gradient second moments of order `10⁻¹⁴` across layers, not norms of that size. How to notice: print the back-propagated gradient (`G_l`) and the activations, not only `dW`; and print the absolute size, not only the ratio between layers. The repair: report all three objects per layer, as the original section 14 asks.

**Why a researcher cares.** Gradient-norm-per-layer plots are a standard diagnostic. [Chapter 18, section 18.5](../../../tutorial/18_optimization_deep_dive.md) measures the gradient of each layer's second feed-forward matrix in a Transformer at initialization, which is a weight gradient. Glorot and Bengio's equation (14) is the reason such a plot can look flat while signals inside the network are vanishing; reading it correctly requires the activations and adjoints beside it.

## 9. Nonlinear activations change means and derivatives

For elementwise f, H_next=f(Z). A nonlinear function cannot be moved outside an expectation: E[f(Z)²] is generally not f(E[Z])² or Var(Z). To propagate moments exactly, one would need a suitable law for Z and an expectation calculation. Approximating f(z)≈f(0)+f′(0)z is local reasoning, not a guarantee that initialized Z stays near zero at every depth.

Identity has f′=1. Tanh has f′=1−tanh²(z), with tanh(0)=0 and f′(0)=1. Logistic σ has σ(0)=1/2 and derivative σ(1−σ), with σ′(0)=1/4. Raw sigmoid is not centered and is not unit slope near zero. Its small-signal squared derivative is 1/16; merely choosing a variance motivated by a unit-slope model does not remove that factor or its mean offset.

Softsign is f(z)=z/(1+|z|). For z>0, the quotient rule gives 1/(1+z)²; for z<0, it gives 1/(1−z)². At zero, `[f(h)−f(0)]/h=1/(1+|h|)` tends to one. Thus f′(z)=1/(1+|z|)² everywhere. Its derivative is continuous, but the second derivative approaches −2 from the right and +2 from the left. A centered difference of f at zero equals 1/(1+h) for h>0, with error h/(1+h). Applying an O(h²) smoothness argument there would be wrong.

**Calculated activation examples:** σ(log 3)=3/4 and σ′(log 3)=3/16. Tanh(log 3)=4/5 and its derivative is 9/25. Softsign(3)=3/4 and its derivative is 1/16. The same output value 3/4 in two functions does not imply the same derivative or saturation threshold. Choose a threshold with an explicit reference scale rather than infer saturation from output alone.

Centering sigmoid gives c(z)=σ(z)−1/2. It is odd, c(0)=0, but c′=σ′ and c′(0)=1/4. Multiplying it by four would additionally change its gain and range; that is a different intervention. Through two scalar identity-weight, zero-bias layers with x=0, raw sigmoid produces preactivations 0 then 1/2; centered sigmoid produces 0 then 0. The first changes the next layer's operating point while preserving the same derivative formula. This hand intervention does not establish faster learning.

### Step by step: He's factor of two, and a 30-layer measurement

This part slows down three things. First, the activation derivatives the original section computes. Second, He et al.'s derivation of the factor 2 in `Var(w) = 2/n` from the second moment of a rectified symmetric variable, with the integral done by hand. Third, a measurement of everything so far: the standard deviation of activations and of back-propagated gradients, layer by layer through 30 layers, for four weight scales (too small, Glorot, He, too large) and two activations (tanh and ReLU).

**The source's own words.** Glorot and Bengio, section 4.2.1, restrict their derivation to a "symmetric activation function f with unit derivative at 0 (i.e. f′(0) = 1)" and "a linear regime at the initialization" (their equation 4: `f′(s_k^i) ≈ 1`). He et al., section 2.2, say: "Its derivation is based on the assumption that the activations are linear. This assumption is invalid for ReLU and PReLU." Then, in "Forward Propagation Case": "If we let w_{l−1} have a symmetric distribution around zero and b_{l−1} = 0, then y_{l−1} has zero mean and has a symmetric distribution around zero. This leads to E[x_l²] = ½ Var[y_{l−1}] when f is ReLU." That gives

```text
Var[y_l] = ½ n_l Var[w_l] Var[y_{l−1}]                           (He et al., eq. 8)
½ n_l Var[w_l] = 1, ∀l                                           (He et al., eq. 10)
```

"This leads to a zero-mean Gaussian distribution whose standard deviation (std) is √(2/n_l)." In "Backward Propagation Case": "For the ReLU case, f′(y_l) is zero or one, and their probabilities are equal."

**Say it aloud.**

- `E[max(0, Y)²] = ½ E[Y²]`: "E of the square of max of zero and Y equals one half of E of Y-squared." By meaning: "rectifying a variable that is symmetric around zero keeps exactly half of its average squared size, because it keeps one of two mirror-image halves and sets the other to zero."
- Equation (8): "the variance of y sub l equals one half times n sub l times the variance of w sub l times the variance of y sub l-minus-one." By meaning: "one ReLU layer multiplies the pre-activation variance by half of its fan-in times its weight variance."
- Equation (10): "one half n l times the variance of w l equals one, for all l." By meaning: "choose the weight variance so that each layer's factor is exactly one: `Var(w) = 2/n`."
- Symbols: `y_l` is the pre-activation (He calls it the response) of layer l; `x_l = max(0, y_{l−1})` is the ReLU output that feeds layer l; `n_l` is the fan-in. "Symmetric around zero" means Y and −Y have the same probability law. For a density this is `p(−y) = p(y)`; for a finite law, opposite values have equal probabilities. A symmetric law may put some probability at zero.
- Do not say "ReLU halves the variance". It halves the **second moment** of a symmetric input. For a symmetric input that is not always zero, the output has positive mean, so its **variance** is strictly smaller than half the input second moment. An input that is always zero gives zero for both moments.

**How to think about it.**

1. What kind of object is `E[x_l²]`? A number: the second moment of the layer input, the factor section 5 showed a layer multiplies by `n·v`.
2. Which assumption makes the factor exactly ½? Symmetry of `y_{l−1}` around zero. He gets it from symmetric weights and zero bias.
3. What is fixed and what varies? The ½ is fixed by the ReLU shape; the input law can be anything symmetric (normal, uniform, ±1 signs) and the ½ still holds.
4. What would break it? A nonzero bias (the input is no longer symmetric), or a leaky ReLU with negative slope a (then the factor is `(1 + a²)/2`, He's equation 15).
5. What does tanh do instead? It has `f′(0) = 1` and is odd, so near zero it is Glorot's linear regime; but `|tanh z| < |z|` for every `z ≠ 0`, so each layer shrinks a little even when `n·v = 1`.
6. What is it NOT saying? That He initialization makes a network train. He et al. report that their 30-layer model converged but had higher error than their 14-layer model.

**By hand, every step: the activation values of the original section.**

1. Logistic sigmoid `σ(z) = 1/(1 + e^(−z))`. At `z = log 3`: `e^(−log 3) = 1/3`, so `σ = 1/(1 + 1/3) = 1/(4/3) = 3/4`.
2. Its derivative `σ′ = σ(1 − σ) = (3/4)(1/4) = 3/16`.
3. `tanh z = (e^z − e^(−z))/(e^z + e^(−z))`. At `z = log 3`: `(3 − 1/3)/(3 + 1/3) = (8/3)/(10/3) = 8/10 = 4/5`.
4. Its derivative `1 − tanh² = 1 − 16/25 = 9/25`.
5. Check: the original section gives 3/4, 3/16, 4/5, 9/25. The same.

**By hand: the factor ½ on four numbers.** Let Y be one of `−2, −1, 1, 2`, each with probability 1/4. This law is symmetric around zero.

1. `E[Y] = (−2 − 1 + 1 + 2)/4 = 0`.
2. `E[Y²] = (4 + 1 + 1 + 4)/4 = 10/4 = 5/2`.
3. `X = max(0, Y)` takes the values `0, 0, 1, 2`.
4. `E[X²] = (0 + 0 + 1 + 4)/4 = 5/4`.
5. `5/4 = ½·(5/2)`. The factor ½.
6. `E[X] = (0 + 0 + 1 + 2)/4 = 3/4`, not zero.
7. `Var(X) = E[X²] − (E[X])² = 5/4 − 9/16 = 20/16 − 9/16 = 11/16`, which is less than ½·(5/2). So "ReLU halves the variance" is false; "ReLU halves the second moment of a symmetric input" is true.

**By hand: the integral, for any symmetric density.** What is to be shown: `E[max(0,Y)²] = ½E[Y²]`. What may be assumed: Y has a density p with `p(−y) = p(y)` for all y, and `E[Y²]` is finite.

1. `E[max(0,Y)²] = ∫_{−∞}^{∞} max(0,y)² p(y) dy` (definition of expectation of a function of Y).
2. For `y < 0`, `max(0,y) = 0`; for `y ≥ 0`, `max(0,y) = y` (definition of max).
3. So `E[max(0,Y)²] = ∫_{−∞}^{0} 0·p(y) dy + ∫_{0}^{∞} y² p(y) dy = ∫_{0}^{∞} y² p(y) dy` (split the integral at 0).
4. Now split `E[Y²]` the same way: `E[Y²] = ∫_{−∞}^{0} y² p(y) dy + ∫_{0}^{∞} y² p(y) dy`.
5. In the first piece substitute `u = −y`, so `y = −u`, `dy = −du`; y from −∞ to 0 becomes u from ∞ to 0: `∫_{∞}^{0} (−u)² p(−u)(−du) = ∫_{0}^{∞} u² p(−u) du` (swapping the limits removes the minus sign).
6. `(−u)² = u²` and `p(−u) = p(u)` (**symmetry**, the hypothesis, used here and only here). So the first piece is `∫_{0}^{∞} u² p(u) du`, equal to the second piece.
7. `E[Y²] = 2∫_{0}^{∞} y² p(y) dy` (steps 4 to 6).
8. `E[max(0,Y)²] = ½E[Y²]` (steps 3 and 7).
9. Symmetry also gives `E[Y] = 0`, so `E[Y²] = Var(Y)`, and step 8 is He's `E[x_l²] = ½Var[y_{l−1}]`.

Check with a concrete density, the uniform law on `[−c, c]` (section 6): `E[Y²] = c²/3`. The positive half: `∫_0^c y²·(1/(2c)) dy = (1/(2c))·(c³/3) = c²/6`. And `c²/6 = ½·(c²/3)`. The same.

Without the hypothesis the conclusion fails: if Y is 1 with probability 1 (not symmetric), `E[max(0,Y)²] = 1 = E[Y²]`, a factor 1, not ½.

**By hand: from the factor ½ to `Var(w) = 2/n`.**

1. He's equation (7) (section 5 above): `Var[y_l] = n_l·Var[w_l]·E[x_l²]`.
2. Substitute `E[x_l²] = ½Var[y_{l−1}]`: `Var[y_l] = ½ n_l Var[w_l] Var[y_{l−1}]`. That is equation (8).
3. Over L layers the factors multiply (section 1): `Var[y_L] = Var[y_1]·Π_{l=2}^{L} ½ n_l Var[w_l]` (He's equation 9).
4. Each factor equal to one: `½ n_l Var[w_l] = 1` (equation 10).
5. Solve: `Var[w_l] = 2/n_l` (multiply both sides by `2/n_l`).
6. Standard deviation: `√(2/n_l)`. For a uniform law, bound `√(3·2/n_l) = √(6/n_l)`, which is `kaiming_uniform_`'s bound (section 7).
7. Compare with Glorot at equal widths, `Var = 1/n`: each ReLU layer's factor is `½·n·(1/n) = ½`. For the coming `L=30` layer experiment, compare preactivations `y₁` and `y₃₀`: the product from `l=2` to `30` contains 29 factors. After those 29 factors the variance is `(½)^29 ≈ 1.9 × 10⁻⁹` of the start, and the standard deviation `(1/√2)^29 ≈ 4.3 × 10⁻⁵`. He et al. say it this way: "When there are L layers, the std will be 1/√2^L of our derived std."
8. Backward (He's equation 12): `Δy_l = f′(y_l)Δx_{l+1}`. For symmetric `y_l` with `P(y_l=0)=0`, the slope is 0 or 1 with probability ½ each. Assuming it is independent of `Δx_{l+1}`, factor the expectation to get `E[(Δy_l)²] = E[f′(y_l)²] E[(Δx_{l+1})²] = ½E[(Δx_{l+1})²]`. With fan-out `n̂_l` the condition is `½ n̂_l Var[w_l] = 1` (equation 14). The absence of probability at zero is a backward condition; the forward second-moment identity does not need it.

**At zero, name the convention.** ReLU has no ordinary derivative at zero: `max(0,h)/h` is 1 for positive h and 0 for negative h. The code chooses a backward slope of 0 there. Write this gate as `g(Y)=1{Y>0}`: "one when Y is positive, zero otherwise." For a symmetric law, `P(Y>0)=(1−P(Y=0))/2`. With an independent incoming adjoint G, `E[(g(Y)G)²]=P(Y>0)E[G²]`. For probabilities `1/4,1/2,1/4` at `−1,0,1` and an independent fair-sign G, the factor is 1/4, not 1/2.

**From second moments to plotted standard deviations.** For symmetric Y, `E[ReLU(Y)]=E[|Y|]/2` because the positive and negative halves contribute equally to `E[|Y|]`. Section 3 then gives `Var(ReLU(Y))=E[Y²]/2−(E[|Y|])²/4`. The preactivation variance alone does not determine this. A fair ±1 law gives ReLU variance `1/2−1/4=1/4`; the law with probabilities `1/4,1/2,1/4` at `−1,0,1` gives `1/4−1/16=3/16`. Their preactivation standard-deviation ratio is `1/√2`, but their post-ReLU ratio is `√((3/16)/(1/4))=√3/2`.

If successive preactivation laws keep the same shape up to a positive scale c, then `ReLU(cY)=c ReLU(Y)`. Their post-ReLU standard deviations also scale by c. This extra shape assumption connects the preactivation prediction to the post-ReLU measurements below; a finite network may depart from it.

**In Python, line by line: a mass at zero.** Each list entry is equally likely; repeating zero gives it twice the probability of either sign. G is an independent fair sign.

<!-- run:DOC05-31 -->
```python
from fractions import Fraction
from itertools import product

for values in ((-1, 1), (-1, 0, 0, 1)):
    p = Fraction(1, len(values))
    EY2 = sum(p * y*y for y in values)
    ER = sum(p * max(0, y) for y in values)
    ER2 = sum(p * max(0, y)**2 for y in values)
    backward = sum(p * Fraction(1, 2) * ((y > 0) * g)**2
                   for y, g in product(values, (-1, 1)))
    print("Y:", values, " E[Y^2] =", EY2, " E[R^2] =", ER2,
          " Var(R) =", ER2 - ER**2, " E[(gate G)^2] =", backward)
```

<!-- out:DOC05-31 -->
```text
Y: (-1, 1)  E[Y^2] = 1  E[R^2] = 1/2  Var(R) = 1/4  E[(gate G)^2] = 1/2
Y: (-1, 0, 0, 1)  E[Y^2] = 1/2  E[R^2] = 1/4  Var(R) = 3/16  E[(gate G)^2] = 1/4
```

- Lines 1 and 2 import exact fractions and the Cartesian-product enumerator.
- Lines 4 and 5 select a law and its per-entry probability.
- Lines 6 to 8 compute the input second moment, ReLU mean and ReLU second moment. R denotes ReLU(Y).
- Lines 9 and 10 enumerate independent pairs (Y,G), multiply their probabilities, and average the squared gated adjoint. Say: "sum probability times gate-times-G squared."
- Lines 11 and 12 print the moments and subtract the squared mean to get Var(R). The forward factor remains 1/2; the backward factor changes from 1/2 to 1/4. The centered ReLU variances are the 1/4 and 3/16 derived above.

**In Python, line by line: the factor ½.** Exact fractions for the four-point law; SymPy for the normal and uniform densities.

<!-- run:DOC05-15 -->
```python
from fractions import Fraction

import sympy as sp

values = [-2, -1, 1, 2]
p = Fraction(1, 4)
EY2 = sum(p * y * y for y in values)
EX2 = sum(p * max(0, y) ** 2 for y in values)
EX = sum(p * max(0, y) for y in values)
print("E[Y^2] =", EY2, " E[relu(Y)^2] =", EX2, " ratio =", EX2 / EY2, " Var(relu(Y)) =", EX2 - EX ** 2)

y = sp.symbols("y", real=True)
c = sp.symbols("c", positive=True)
normal = sp.exp(-y ** 2 / 2) / sp.sqrt(2 * sp.pi)
uniform = 1 / (2 * c)
for name, dens, lo, hi in (("standard normal", normal, -sp.oo, sp.oo), ("uniform [-c, c]", uniform, -c, c)):
    full = sp.integrate(y ** 2 * dens, (y, lo, hi))
    half = sp.integrate(y ** 2 * dens, (y, 0, hi))
    print(f"{name}: E[Y^2] = {full},  E[relu(Y)^2] = {half},  ratio = {sp.simplify(half / full)}")
mean_relu = sp.integrate(y * normal, (y, 0, sp.oo))
print("standard normal: Var(relu(Y)) =", sp.simplify(sp.Rational(1, 2) - mean_relu ** 2), "=", round(float(sp.Rational(1, 2) - mean_relu ** 2), 4))
```

<!-- out:DOC05-15 -->
```text
E[Y^2] = 5/2  E[relu(Y)^2] = 5/4  ratio = 1/2  Var(relu(Y)) = 11/16
standard normal: E[Y^2] = 1,  E[relu(Y)^2] = 1/2,  ratio = 1/2
uniform [-c, c]: E[Y^2] = c**2/3,  E[relu(Y)^2] = c**2/6,  ratio = 1/2
standard normal: Var(relu(Y)) = (-1 + pi)/(2*pi) = 0.3408
```

- Lines 5 to 9: the four-point law; `EY2`, `EX2` and `EX` are `E[Y²]`, `E[max(0,Y)²]` and `E[max(0,Y)]` as exact fractions.
- Line 10 prints 5/2, 5/4, the ratio 1/2, and the variance 11/16 of the hand calculation.
- Lines 12 to 15: SymPy symbols and the two densities: the standard normal `e^(−y²/2)/√(2π)` and the uniform `1/(2c)`.
- Lines 16 to 19: for each density, the integral of `y² p(y)` over the whole line (step 4) and over the positive half (step 3); the ratio is 1/2 for both.
- Lines 20 and 21: for a standard normal input, `Var(max(0,Y)) = 1/2 − 1/(2π) ≈ 0.3408`, not 1/2.

**In Python, line by line: the 30-layer measurement.** Width 256, 512 examples of standard normal input, 30 layers, zero biases, uniform weights. Four variances: "too small" is standard deviation 0.01, a fixed value He et al. cite from earlier work; "Glorot" is `2/(n+n) = 1/256`; "He" is `2/n = 1/128`; "too large" is standard deviation 0.2. For each, we record the standard deviation of the activations `H_l` after each layer, then back-propagate a random probe from the top and record the standard deviation of the gradient with respect to each layer's pre-activation, Glorot and Bengio's `∂Cost/∂s^i`.

<!-- run:DOC05-16 -->
```python
import numpy as np

n, B, L = 256, 512, 30
scales = {"too small": 0.01 ** 2, "Glorot": 2 / (n + n), "He": 2 / n, "too large": 0.2 ** 2}
acts = {"tanh": (np.tanh, lambda z: 1 - np.tanh(z) ** 2),
        "relu": (lambda z: np.maximum(z, 0), lambda z: (z > 0).astype(float))}
show = (0, 9, 19, 29)                                     # layers 1, 10, 20, 30
for act_name, (f, fprime) in acts.items():
    print(f"{act_name}: std of activations at layers 1, 10, 20, 30 | std of dPsi/dZ at layers 1, 10, 20, 30")
    for scale_name, v in scales.items():
        rng = np.random.default_rng(0)
        a = np.sqrt(3 * v)
        Ws = [rng.uniform(-a, a, (n, n)) for _ in range(L)]
        H = rng.standard_normal((B, n))
        Zs, fwd = [], []
        for W in Ws:
            Z = H @ W
            H = f(Z)
            Zs.append(Z)
            fwd.append(H.std())
        dH = rng.standard_normal((B, n))                  # probe: Psi = sum(H_30 * Q), so dPsi/dH_30 = Q
        bwd = [0.0] * L
        for l in range(L - 1, -1, -1):
            dZ = dH * fprime(Zs[l])
            bwd[l] = dZ.std()
            dH = dZ @ Ws[l].T
        print(f"  {scale_name:9s} " + " ".join(f"{fwd[i]:8.1e}" for i in show)
              + "  | " + " ".join(f"{bwd[i]:8.1e}" for i in show))
```

<!-- out:DOC05-16 -->
```text
tanh: std of activations at layers 1, 10, 20, 30 | std of dPsi/dZ at layers 1, 10, 20, 30
  too small  1.6e-01  1.1e-08  1.2e-16  1.3e-24  |  7.7e-24  1.2e-16  1.1e-08  1.0e+00
  Glorot     6.3e-01  2.3e-01  1.6e-01  1.3e-01  |  1.5e-01  5.4e-01  8.0e-01  9.8e-01
  He         7.2e-01  5.6e-01  5.5e-01  5.6e-01  |  2.1e+00  2.0e+00  1.2e+00  7.4e-01
  too large  8.7e-01  8.5e-01  8.5e-01  8.5e-01  |  7.2e+03  3.8e+02  1.3e+01  4.4e-01
relu: std of activations at layers 1, 10, 20, 30 | std of dPsi/dZ at layers 1, 10, 20, 30
  too small  9.4e-02  3.1e-10  1.1e-19  3.6e-29  |  3.0e-28  9.7e-20  2.6e-10  7.1e-01
  Glorot     5.8e-01  2.9e-02  9.5e-04  2.7e-05  |  3.7e-05  8.0e-04  2.3e-02  7.1e-01
  He         8.3e-01  9.2e-01  9.7e-01  8.8e-01  |  8.5e-01  8.2e-01  7.4e-01  7.1e-01
  too large  1.9e+00  3.2e+03  1.2e+07  3.8e+10  |  1.6e+10  1.0e+07  2.6e+03  7.1e-01
```

- Line 4: the four weight variances. Say: "Glorot is two over n plus n; He is two over n."
- Lines 5 and 6: `tanh′ = 1 − tanh²`; ReLU has slope 1 for `z > 0` and 0 for `z < 0`. The code chooses 0 at `z = 0`, where the ordinary derivative does not exist. `(z > 0).astype(float)` turns True/False into 1.0/0.0.
- Line 11: every configuration starts from the same seed, so all eight see the same random numbers, scaled differently.
- Lines 12 and 13: 30 weight matrices with variance v (bound `√(3v)`, section 6).
- Lines 16 to 20: the forward pass. `Zs` keeps every pre-activation, needed for `f′` in the backward pass; `fwd` keeps the standard deviation of every activation.
- Line 21: the probe Q. With `Ψ = Σ H_30·Q`, the gradient of Ψ with respect to `H_30` is Q itself (section 10).
- Lines 23 to 26: the backward pass of section 10: `dZ = dH * f′(Z)` (elementwise), record its standard deviation, then `dH = dZ Wᵀ` for the layer below.
- Lines 27 and 28: one row per scale: four forward numbers, then four backward numbers.

Read the output row by row.

- ReLU, too small: activations fall from about `9 × 10⁻²` to about `4 × 10⁻²⁹`; gradients fall the same way toward the input. The model's preactivation standard-deviation factor is `√(½·256·0.0001) ≈ 0.113` (three decimal places). It also predicts the post-ReLU factor approximately if the preactivation laws retain their shape up to scaling.
- ReLU, Glorot: activations fall from about 0.58 to about `2.7 × 10⁻⁵`. Under that same shape approximation, step 7 gives `0.58 × 4.3 × 10⁻⁵ ≈ 2.5 × 10⁻⁵` for the post-ReLU standard deviation. Gradients at layer 1 are about `4 × 10⁻⁵`. This illustrates He et al.'s scale argument.
- ReLU, He: both rows stay between about 0.7 and 1.0 at every layer shown.
- ReLU, too large: activations grow to about `4 × 10¹⁰`, gradients at layer 1 to about `2 × 10¹⁰`.
- tanh, too small: the same collapse as ReLU (tanh is nearly linear for tiny inputs, factor `√(256·0.0001) = 0.16` per layer).
- tanh, Glorot: activations shrink slowly, from about 0.63 to about 0.13, and gradients toward the input from about 1 to about 0.15. This is the slow shrinkage of point 5, `|tanh z| < |z|`; nothing explodes or collapses.
- tanh, He: activations settle near 0.56; gradients grow toward the input to about 2.
- tanh, too large: activations saturate near 0.85 (tanh cannot exceed 1), and gradients grow toward the input to about `7 × 10³`.

The tanh rows show that "keep the variance at one" is the right target only near the linear regime; the ReLU rows show the factor 2 at work.

**Picture.**

![A two-by-two grid with logarithmic vertical axes and layer 1 to 30 on the horizontal axes. Top row: standard deviation of activations for tanh (left) and ReLU (right). Bottom row: standard deviation of back-propagated gradients for tanh (left) and ReLU (right). Each panel has four lines with different markers and line styles: too small (std 0.01), Glorot, He, too large (std 0.2). For ReLU, He stays flat, Glorot falls along a straight line, too small falls steeply, too large rises steeply.](../../figures/DOC05_depth_30_layers.png)

**Moving picture.** [A signal through thirty layers](../../viz/pages/DOC05_signal_through_depth.html) Measure RMS through 30 layers of the lesson’s linear and ReLU setups on a log axis. Compare each seeded network with the moment prediction: the critical value of fan-in times weight variance is 1 for linear layers and 2 for ReLU. Open the file in a browser (double-click it; it needs no server and no internet). It has 8 steps with a line to say aloud at each, gain and depth sliders and an activation choice, 2 questions to answer before you look, and a Python program that prints the same numbers. Compute the predicted RMS ratio for four linear layers with gain 1/3 by hand first.

Look first at the top-right panel, ReLU activations: the He line stays roughly level, the Glorot line falls about a factor `1/√2` per layer, and the too-small and too-large lines fall and rise steeply. Straight lines on a log axis are constant per-layer factors (section 1). The forward comparison uses the shape approximation above. Then look at the bottom-right panel, ReLU gradients: read it from right (layer 30, where the probe enters) to left (layer 1). The model predicts a backward second-moment factor ½·n·v under its symmetry, no-mass-at-zero and independence assumptions. The measured curves follow that pattern approximately. The left column, tanh, is different: the activations of the too-large line flatten out near 0.85 because tanh saturates, while its gradients grow toward the input. In this run, He keeps ReLU scales roughly steady across 30 layers and Glorot does not. For tanh, Glorot gives a slow drift that the linear-regime derivation does not capture.

![The density of a standard normal variable Y in the background, and the curve y squared times p(y) in front, with the area under the curve for y greater than zero shaded and labelled one half of the second moment of Y, and the unshaded mirror-image area for y less than zero labelled as set to zero by ReLU.](../../figures/DOC05_relu_second_moment.png)

Look first at the solid curve `y²p(y)`: the area under it is `E[Y²] = 1`. It is a mirror image about the vertical line y = 0. ReLU keeps the right half (shaded) and replaces the left half by zero. So the area that remains, `E[max(0,Y)²]`, is exactly half. Conclude: the factor ½ in He's equation (8) is the area of one of two mirror-image halves, and it needs the mirror symmetry.

**Common mistake.** Computing the ReLU correction from the output's variance instead of its second moment. For a standard normal input, `Var(max(0,Y)) ≈ 0.3408`, and a rule built on it would set `Var(w) = 1/(0.3408·n)`, not `2/n`.

<!-- run:DOC05-17 -->
```python
import numpy as np

rng = np.random.default_rng(0)
y = rng.standard_normal(1_000_000)
x = np.maximum(y, 0)
print("E[y^2]        =", round(float(np.mean(y ** 2)), 4))
print("E[relu(y)^2]  =", round(float(np.mean(x ** 2)), 4), " <- what He's eq. (7) needs")
print("Var(relu(y))  =", round(float(np.var(x)), 4), " <- the wrong factor")
n, L = 256, 30
for name, factor in (("second moment 0.5", 0.5), ("variance 0.3408", 0.3408)):
    v = 1 / (factor * n)
    print(f"Var(w) from the {name}: v = {v:.6f}, true per-layer factor 0.5 n v = {0.5 * n * v:.3f},"
          f" after {L} layers: {(0.5 * n * v) ** L:.2e}")
```

<!-- out:DOC05-17 -->
```text
E[y^2]        = 1.0013
E[relu(y)^2]  = 0.5013  <- what He's eq. (7) needs
Var(relu(y))  = 0.3416  <- the wrong factor
Var(w) from the second moment 0.5: v = 0.007812, true per-layer factor 0.5 n v = 1.000, after 30 layers: 1.00e+00
Var(w) from the variance 0.3408: v = 0.011462, true per-layer factor 0.5 n v = 1.467, after 30 layers: 9.87e+04
```

The wrong rule gives a per-layer factor of about 1.47, and 30 layers multiply the variance by about `10⁵`. How to notice: ask which moment the derivation multiplies by. Section 5's step 6 says it is `E[x²]`. The repair: use `E[max(0,Y)²] = ½Var(Y)` for a symmetric centered Y.

**Why a researcher cares.** He et al.'s Figure 3 reports that a 30-layer ReLU network with Glorot's initialization "completely stalls" and that "its gradients are all diminishing", while theirs converges: the bottom-right panel above, measured at initialization. [Chapter 18, section 18.8](../../../tutorial/18_optimization_deep_dive.md) prints the same comparison for this repository's code (Xavier with ReLU falling to `3.4 × 10⁻⁵` over 30 layers, Kaiming holding near 0.55 to 0.83), and [Chapter 3, section 3.9](../../../tutorial/03_neural_networks_from_zero.md) gives the one-paragraph version. The feed-forward block of `code/transformer.py` uses a ReLU after a Xavier-initialized matrix (section 15's layer below); residual connections and layer normalization, not the initializer, keep that network's scale under control.

## 10. Reconstruct a complete nonsquare reverse pass

Here an **adjoint** dH abbreviates the array of entrywise derivatives ∂Ψ/∂H, and dZ abbreviates ∂Ψ/∂Z. Read ∂Ψ/∂W_l,ij as “the sensitivity of the scalar probe to entry i,j of layer l’s shared weight matrix.” The layer index l selects a map; n selects a sample row; i selects an incoming coordinate; j selects an outgoing coordinate. A shared entry is used by every sample, which is why its derivative sums over n. These reverse sensitivities differ from a forward perturbation δh, a chosen change to an input used in the Jacobian section.

With an identity hidden activation, take

```text
X  = [[1,2],[-1,1]]           (2 examples, 2 inputs)
W1 = [[1,0,1],[0,2,-1]]      (2 inputs, 3 hidden coordinates)
b1 = [0,1,0]
W2 = [[2],[-1],[1]]          (3 hidden coordinates, 1 output)
b2 = [0], Q=[[1],[-1]]
```

Forward: H=XW₁+b₁ has rows (1,5,−1), (−1,3,−2). O=HW₂+b₂ is (−4,−7). Define a **linear probe** Ψ=Σ O_n Q_n; here Ψ=−4+7=3. It is a scalar function to differentiate, not a nonnegative loss to minimize. Its output seed dO=Q is supplied independently of O.

Output reverse: dW₂=HᵀQ=(2,2,1)ᵀ and db₂=sum(Q)=0. Hidden adjoints are QW₂ᵀ, rows (2,−1,1), (−2,1,−1). Identity's derivative changes none of these entries. Input-map gradients are

```text
dW1 = Xᵀ dH = [[4,−2,2],[2,−1,1]],
db1 = sum rows of dH = [0,0,0],
dX  = dH W1ᵀ = [[3,−3],[−3,3]].
```

Each parameter gradient sums contributions from both examples. Keeping only the last row would give the wrong dW₁, despite possibly returning an array of the right shape. Dividing by two differentiates the mean probe, a different scalar objective. Zero bias gradients here result from Q's cancellation, not an omitted bias derivative.

For a nonlinear hidden layer, define dZ=dH*f′(Z), entrywise, before using dW=XᵀdZ and db=sum(dZ). Activation adjoints, preactivation adjoints and parameter gradients have different axes and meanings. The corresponding shape translation is a numerical plan; this draft introduces no new source-code API.

### Assemble an arbitrary hidden depth

Use hidden indices l=0,…,D−1 and reserve “out” for the linear output bank. The learner’s visible algorithm is:

```text
H_0 = X
for l = 0,...,D-1:
    Z_l = H_l W_l + b_l
    H_(l+1) = f(Z_l)
    cache Z_l, H_l, H_(l+1), fprime(Z_l)
O = H_D W_out + b_out
Psi = sum over samples n and output coordinates j of O_nj Q_nj

dO = Q
dW_out = H_D.T @ dO
db_out = sum sample rows of dO
dH_D = dO @ W_out.T
for l = D-1,...,0:
    dZ_l = dH_(l+1) * fprime(Z_l)
    dW_l = H_l.T @ dZ_l
    db_l = sum sample rows of dZ_l
    dH_l = dZ_l @ W_l.T
dX = dH_0
```

The scalar objective is a sum, so no division by B appears. Cache the actual forward values rather than recomputing them with changed parameters. In the staged readable model (not included in public edition), `forward` numbers stored hidden pairs from one (`Z1`, `H1`), while `reverse` visits those stored pairs in descending order; its bank index is one more than the mathematical zero-based index here. The model passed independent runnable review; its initialized-network first record and exact replays have independent scientific acceptance. It contains no optimizer or task-training loop. Read the equations first, then map each loop line to its array shape.

### Step by step: the nonsquare reverse pass

**Indexing note.** The “Speaking the language” table uses maps numbered from 1: `Z_l=H_(l−1)W_l+b_l`, `H_l=f(Z_l)`, so `dZ_l` pairs with `dH_l`. The arbitrary-depth algorithm above numbers maps from 0: `Z_l=H_lW_l+b_l`, `H_(l+1)=f(Z_l)`, so `dZ_l` pairs with `dH_(l+1)`. Map 0 there is map 1 in the table. This changes labels, not dependencies.

This part slows down the worked 2→3→1 example: the forward pass, the three reverse formulas `dW = Hᵀ dO`, `db = sum of rows`, `dH = dO Wᵀ`, and why every parameter gradient sums over examples. These are the formulas behind Glorot and Bengio's equations (2) and (3), which every backward-variance argument above used.

**The source's own words.** Glorot and Bengio, section 4.2.1, write the reverse pass for one unit:

```text
∂Cost/∂s_k^i = f′(s_k^i) W_{k,•}^{i+1} ∂Cost/∂s^{i+1}               (eq. 2)
∂Cost/∂w_{l,k}^i = z_l^i ∂Cost/∂s_k^i                                 (eq. 3)
```

**Read the bullet subscript.** `W_{k,•}^{i+1}` means row k of `W^{i+1}`, across all its columns. The bullet is a placeholder for every outgoing index j, not multiplication. Its product with the next preactivation gradient is `Σ_j W_{kj}^{i+1}(∂Cost/∂s_j^{i+1})`. In row-array code, entry k of `dO @ W.T` is `Σ_j dO_j W_{kj}`: the same sum. Multiplying by the local slope gives equation (2).

Equation (3) says a weight's gradient is the activation that enters it times the gradient of the pre-activation it feeds; equation (2) says a pre-activation's gradient is the local slope times the weighted sum of the gradients above. The original section's matrix forms are these two equations for all units and all examples at once.

**Say it aloud.**

- `dW₂ = Hᵀ Q`: "d W two equals H transpose Q." By meaning: "the gradient of the second weight matrix is, for each pair (hidden unit, output), the sum over examples of that unit's activation times that example's output sensitivity."
- `dH = Q W₂ᵀ`: "d H equals Q times W two transpose." By meaning: "each hidden activation's sensitivity is the output sensitivity sent back through the weight that connects them."
- `db = sum of the rows of dZ`: "d b is the column sums of d Z." By meaning: "a bias is added to every example, so its gradient adds every example's contribution."
- Symbols: X, H, O are tables with one row per example; `W₁` has shape (2 inputs, 3 hidden), `W₂` has shape (3 hidden, 1 output); Q is the output seed, `dO = ∂Ψ/∂O`; Ψ is the scalar probe `Σ_n O_n Q_n`.
- Do not say "dW is the gradient for this example". With a summed objective and shared weights, dW is a sum over all examples.

**How to think about it.**

1. What is the scalar being differentiated? Ψ, a number. Every array `dA` has the same shape as A.
2. What are the shapes? X (2,2), W₁ (2,3), H (2,3), W₂ (3,1), O (2,1), Q (2,1). Then `Hᵀ Q` has shape (3,2)·(2,1) = (3,1), the shape of W₂. The shape check alone rules out `H Q` and `Q Hᵀ`.
3. Why a sum over examples? `W₂` is used by both examples; the chain rule adds the contribution of each use.
4. What is the smallest check? A finite difference on one weight: change it by a small h, recompute Ψ, divide the change by h.
5. What is it NOT saying? That Ψ is a loss to minimize. It is a linear probe chosen to measure sensitivities.

**By hand, every step.** The forward pass and two gradient entries; Python does the rest.

1. Row 1 of `X W₁`: `(1,2)·W₁ = (1·1 + 2·0, 1·0 + 2·2, 1·1 + 2·(−1)) = (1, 4, −1)`.
2. Add `b₁ = (0,1,0)`: `H₁ = (1, 5, −1)`.
3. Row 2: `(−1,1)·W₁ = (−1 + 0, 0 + 2, −1 − 1) = (−1, 2, −2)`; add b₁: `H₂ = (−1, 3, −2)`.
4. `O₁ = H₁·W₂ = 1·2 + 5·(−1) + (−1)·1 = 2 − 5 − 1 = −4`.
5. `O₂ = (−1)·2 + 3·(−1) + (−2)·1 = −2 − 3 − 2 = −7`.
6. `Ψ = O₁Q₁ + O₂Q₂ = (−4)(1) + (−7)(−1) = −4 + 7 = 3`.
7. `dW₂` entry for hidden unit 1: `H₁₁Q₁ + H₂₁Q₂ = 1·1 + (−1)(−1) = 2` (sum over the two examples).
8. `dW₁` entry (input 1, hidden 1): first `dH = Q W₂ᵀ`, row 1 `= 1·(2, −1, 1) = (2, −1, 1)`, row 2 `= −1·(2, −1, 1) = (−2, 1, −1)`. Then `X₁₁dH₁₁ + X₂₁dH₂₁ = 1·2 + (−1)(−2) = 4`.
9. Check step 7 by a different route, a finite difference. Raise `W₂[0,0]` from 2 to `2 + h`. Then `O₁` rises by `H₁₁h = h` and `O₂` by `H₂₁h = −h`, so Ψ changes by `h·Q₁ + (−h)·Q₂ = h + h = 2h`. Divided by h: 2. The same.

**In Python, line by line.**

<!-- run:DOC05-18 -->
```python
import numpy as np

X = np.array([[1.0, 2.0], [-1.0, 1.0]])
W1 = np.array([[1.0, 0.0, 1.0], [0.0, 2.0, -1.0]])
b1 = np.array([0.0, 1.0, 0.0])
W2 = np.array([[2.0], [-1.0], [1.0]])
b2 = np.array([0.0])
Q = np.array([[1.0], [-1.0]])

def psi(W1, b1, W2, b2):
    H = X @ W1 + b1
    O = H @ W2 + b2
    return float((O * Q).sum()), H, O

value, H, O = psi(W1, b1, W2, b2)
print("H =", H.tolist(), " O =", O.ravel().tolist(), " Psi =", value)
dO = Q
dW2 = H.T @ dO
db2 = dO.sum(axis=0)
dH = dO @ W2.T                      # identity activation: dZ = dH
dW1 = X.T @ dH
db1 = dH.sum(axis=0)
dX = dH @ W1.T
print("dW2 =", dW2.ravel().tolist(), " db2 =", db2.tolist())
print("dW1 =", dW1.tolist(), " db1 =", db1.tolist())
print("dX  =", dX.tolist())

h = 1e-6
W1_plus = W1.copy()
W1_plus[0, 0] += h
print("finite difference for dW1[0,0]:", round((psi(W1_plus, b1, W2, b2)[0] - value) / h, 6))
```

<!-- out:DOC05-18 -->
```text
H = [[1.0, 5.0, -1.0], [-1.0, 3.0, -2.0]]  O = [-4.0, -7.0]  Psi = 3.0
dW2 = [2.0, 2.0, 1.0]  db2 = [0.0]
dW1 = [[4.0, -2.0, 2.0], [2.0, -1.0, 1.0]]  db1 = [0.0, 0.0, 0.0]
dX  = [[3.0, -3.0], [-3.0, 3.0]]
finite difference for dW1[0,0]: 4.0
```

- Lines 3 to 8: the arrays of the original section, as floats.
- Lines 10 to 13: the function `psi` runs the forward pass and returns Ψ with H and O. Say: "H is assigned X at W one plus b one."
- Line 15: one forward pass; line 16 prints H, O and Ψ = 3, the hand values.
- Line 17: the seed `dO = Q`, because `∂Ψ/∂O_n = Q_n`.
- Lines 18 and 19: `dW₂ = Hᵀ dO` with shape (3,1) and `db₂` = column sum, 0 here because `1 + (−1) = 0`.
- Line 20: `dH = dO W₂ᵀ`; with the identity activation, the pre-activation gradient equals dH.
- Lines 21 to 23: the same three formulas one layer down, and `dX`.
- Lines 28 to 31: a finite difference on `W₁[0,0]` with `h = 10⁻⁶`. It prints 4.0, the hand value of step 8.

**Common mistake.** Keeping one example's contribution, or dividing by the number of examples, when the objective is a sum.

<!-- run:DOC05-19 -->
```python
import numpy as np

X = np.array([[1.0, 2.0], [-1.0, 1.0]])
dH = np.array([[2.0, -1.0, 1.0], [-2.0, 1.0, -1.0]])
print("correct  X.T @ dH          :", (X.T @ dH).tolist())
print("last row only, X[1:].T @ dH[1:]:", (X[1:].T @ dH[1:]).tolist())
print("divided by B = 2           :", (X.T @ dH / 2).tolist())
```

<!-- out:DOC05-19 -->
```text
correct  X.T @ dH          : [[4.0, -2.0, 2.0], [2.0, -1.0, 1.0]]
last row only, X[1:].T @ dH[1:]: [[2.0, -1.0, 1.0], [-2.0, 1.0, -1.0]]
divided by B = 2           : [[2.0, -1.0, 1.0], [1.0, -0.5, 0.5]]
```

Both wrong arrays have the right shape (2,3), so a shape check does not catch them. How to notice: a finite difference on one entry (DOC05-18, last line) gives 4, and only the first array has 4 in that place. The repair: sum over every example for a summed objective; divide once, at the seed, only if the objective is a mean.

## 11. Antithetic rows produce designed cancellations

The proposed centered data contains rows R and −R; the probe contains S and −S in matching positions. Such pairing is called **antithetic**. It makes empirical coordinate means exactly zero before computation, but the paired rows are dependent. There are not 64 iid examples merely because the arrays have 64 rows.

With zero biases and odd f, paired forward Z/H stay opposite; f′ is even, so paired derivatives agree. Opposite terminal probes then produce opposite reverse dH/dZ at every hidden layer. Their bias-gradient contributions cancel algebraically. Their weight-gradient contributions add: (−H)(−dZ)=H dZ. Floating symmetry/reduction can leave residuals; algebraic zero is not a promise of a bitwise zero in every implementation.

Output db=sum(Q)=0 in every cell, even for shifted data or raw sigmoid. Shifted nonlinear inputs are not opposite pairs; raw sigmoid is not odd. The mean-zero linear probe cannot diagnose every sensitivity of a classification loss, especially bias directions selected by its output errors. It is chosen to investigate a declared propagation mechanism. A later task/loss study must have its own protocol.

### Step by step: antithetic pairs

This part slows down the cancellation argument: why paired rows `R` and `−R` with an odd activation make every bias gradient zero and every weight-gradient contribution double. Neither paper uses antithetic data; this is a property of the local probe, and knowing it prevents a misreading of a zero bias gradient.

**Say it aloud.**

- "f is odd" means `f(−z) = −f(z)` for every z: "f of minus z equals minus f of z". tanh and the identity are odd; ReLU and the logistic sigmoid are not.
- "f′ is even" means `f′(−z) = f′(z)`: "f prime of minus z equals f prime of z". To derive it, differentiate `f(−z) = −f(z)` with respect to z. The chain rule gives `f′(−z)·(−1) = −f′(z)`. Multiply both sides by −1 to get `f′(−z)=f′(z)`. Thus the derivative of an odd differentiable function on a symmetric domain is even.
- By meaning: "a row and its negative travel through the network as mirror images; their slopes agree; their backward sensitivities are mirror images; so anything that adds the sensitivities cancels and anything that multiplies a mirror image by a mirror image doubles."

**How to think about it.**

1. Which quantities add sensitivities only? Bias gradients: `db = Σ_n dZ_n`.
2. Which multiply an activation by a sensitivity? Weight gradients: `dW = Σ_n H_nᵀ dZ_n`, and `(−H)(−dZ) = H dZ`.
3. What breaks the argument? A nonzero bias (then `Z(−R) ≠ −Z(R)`), a non-odd activation (ReLU, sigmoid), or shifted data.
4. What is it NOT saying? That biases do not matter. A zero bias gradient here is designed by the pairing.

**By hand, every step.** One tanh unit, weight w, zero bias, rows `x` and `−x`, probe seeds `s` and `−s`.

1. `z₊ = wx`, `z₋ = w(−x) = −wx = −z₊` (zero bias).
2. `h₊ = tanh(z₊)`, `h₋ = tanh(−z₊) = −h₊` (tanh is odd).
3. `dz₊ = s·tanh′(z₊)`, `dz₋ = (−s)·tanh′(−z₊) = −s·tanh′(z₊) = −dz₊` (tanh′ is even).
4. Bias gradient: `dz₊ + dz₋ = 0`.
5. Weight gradient: `x·dz₊ + (−x)·dz₋ = x·dz₊ + x·dz₊ = 2x·dz₊`.
6. Check with numbers, `w = 1`, `x = log 3`, `s = 1`: `tanh′(log 3) = 9/25` (section 9), so `dz₊ = 9/25`, `dz₋ = −9/25`, the bias gradient is 0 and the weight gradient is `2·log 3·9/25 ≈ 0.791`.

**In Python, line by line.**

<!-- run:DOC05-20 -->
```python
import numpy as np

rng = np.random.default_rng(0)
R = rng.standard_normal((3, 4))
S = rng.standard_normal((3, 2))
X = np.vstack([R, -R])                         # rows R and -R
Q = np.vstack([S, -S])                         # matching probes S and -S
W1, W2 = rng.standard_normal((4, 5)) / 2, rng.standard_normal((5, 2)) / 2

def grads(X, Q, f, fprime):
    Z = X @ W1                                 # zero bias
    dZ = (Q @ W2.T) * fprime(Z)
    return dZ.sum(axis=0), X.T @ dZ

for name, f, fp in (("tanh", np.tanh, lambda z: 1 - np.tanh(z) ** 2),
                    ("relu", lambda z: np.maximum(z, 0), lambda z: (z > 0) * 1.0)):
    db, dW = grads(X, Q, f, fp)
    db_half, dW_half = grads(R, S, f, fp)
    print(f"{name}: max |db1| = {np.abs(db).max():.2e}   dW1 == 2 * (dW1 from R only)?",
          np.allclose(dW, 2 * dW_half))
```

<!-- out:DOC05-20 -->
```text
tanh: max |db1| = 3.89e-16   dW1 == 2 * (dW1 from R only)? True
relu: max |db1| = 2.83e+00   dW1 == 2 * (dW1 from R only)? False
```

- Lines 4 to 7: three random rows R and three probe rows S, then the paired tables with six rows each.
- Line 8: weights of a 4→5→2 network.
- Lines 10 to 13: the hidden-layer pre-activation gradient `dZ = (Q W₂ᵀ) * f′(Z)` and the two gradients of the first layer: the bias gradient (column sums of dZ) and `dW₁ = Xᵀ dZ`.
- Lines 15 to 20: for tanh the bias gradient is zero up to rounding and the weight gradient is exactly twice the gradient from R alone; for ReLU, which is not odd, the bias gradient is not zero and the doubling fails.

## 12. Jacobians compose in an ordered product

For one example, write column perturbations. A hidden map has Jacobian `J=diag(f′(Z)) Wᵀ`, shape (n_out,n_in). The derivative acts as δh_next=J δh. With two maps, δh₂=J₂J₁δh₀. Reverse propagation is J₁ᵀJ₂ᵀ times the output seed. The transpose reverses product order. Matrix dimensions are a quick way to reject an invalid ordering.

A **Jacobian-vector product**, JVP, propagates a chosen input direction. A **vector-Jacobian product**, VJP, or column adjoint Jᵀq, propagates a chosen output sensitivity. The scalar identity `qᵀ(Jv)=(Jᵀq)ᵀv` is a useful independent orientation check. It follows from transpose algebra, without requiring J to be square.

For the worked 2→3→1 linear network, J=W₂ᵀW₁ᵀ=(3,−3). It kills direction (1,1). For v=(1,0) and q=2, Jv=3 and Jᵀq=(6,−6); both dot-product routes give six. A zero response in one direction does not imply J is zero.

### Step by step: Jacobians in order

This part slows down `J = diag(f′(Z)) Wᵀ`, the order of a product of Jacobians, and the pairing check `qᵀ(Jv) = (Jᵀq)ᵀv`. Glorot and Bengio monitor exactly this object in section 4.2.2: "We monitor the singular values of the Jacobian matrix associated with layer i: J^i = ∂z^{i+1}/∂z^i" (their equation 17).

**Say it aloud.**

- `J = diag(f′(Z)) Wᵀ`: "J equals the diagonal matrix of f prime of Z times W transpose." By meaning: "a small change in the input of one layer is first mixed by the weights, then each output coordinate is scaled by its own local slope."
- `δh₂ = J₂J₁δh₀`: "delta h two equals J two J one delta h zero." By meaning: "a perturbation passes through layer one first, so `J₁` acts first and is written on the right."
- `qᵀ(Jv) = (Jᵀq)ᵀv`: "q transpose times J v equals J transpose q, transposed, times v." By meaning: "pushing a direction forward and dotting with a sensitivity gives the same number as pulling the sensitivity back and dotting with the direction."
- Symbols: `diag(f′(Z))` is the square matrix with the slopes `f′(Z_j)` on its diagonal and zeros elsewhere; `δh` (delta h) is a small input change, a column vector; J has shape (n_out, n_in).
- Do not read `J₂J₁` as "first J₂". Matrix products act right to left on a column vector.

**How to think about it.**

1. What kind of object is J? A matrix: a linear map from input changes to output changes, at one input point.
2. How to check an order? Shapes. For 2→3→1, `J₁` is (3,2) and `J₂` is (1,3); `J₂J₁` is (1,2), and `J₁J₂` is not defined.
3. What does a zero response mean? Only that this direction lies in the nullspace, not that J is zero.

**By hand, every step.** The 2→3→1 linear network of section 10 (identity activation, so `diag(f′) = I`).

1. `J₁ = W₁ᵀ`, shape (3,2): rows `(1,0)`, `(0,2)`, `(1,−1)`.
2. `J₂ = W₂ᵀ = (2, −1, 1)`, shape (1,3).
3. `J = J₂J₁`: first entry `2·1 + (−1)·0 + 1·1 = 3`; second `2·0 + (−1)·2 + 1·(−1) = −3`. So `J = (3, −3)`.
4. Direction `(1,1)`: `J(1,1)ᵀ = 3 − 3 = 0`. That direction is killed.
5. `v = (1,0)`: `Jv = 3`. With `q = 2`: `qᵀ(Jv) = 6`.
6. `Jᵀq = (3·2, −3·2) = (6, −6)`; `(Jᵀq)ᵀv = 6·1 + (−6)·0 = 6`. The same, as the pairing identity says.

**In Python, line by line.**

<!-- run:DOC05-21 -->
```python
import numpy as np

W1 = np.array([[1.0, 0.0, 1.0], [0.0, 2.0, -1.0]])
W2 = np.array([[2.0], [-1.0], [1.0]])
J1, J2 = W1.T, W2.T
print("J1 shape", J1.shape, " J2 shape", J2.shape)
J = J2 @ J1
print("J = J2 @ J1 =", J.tolist())
try:
    J1 @ J2
except ValueError as e:
    print("J1 @ J2 ->", type(e).__name__ + ":", e)
v, q = np.array([1.0, 0.0]), np.array([2.0])
print("q.(J v) =", q @ (J @ v), "  (J^T q).v =", (J.T @ q) @ v, "  J (1,1) =", J @ np.array([1.0, 1.0]))
```

<!-- out:DOC05-21 -->
```text
J1 shape (3, 2)  J2 shape (1, 3)
J = J2 @ J1 = [[3.0, -3.0]]
J1 @ J2 -> ValueError: matmul: Input operand 1 has a mismatch in its core dimension 0, with gufunc signature (n?,k),(k,m?)->(n?,m?) (size 1 is different from 2)
q.(J v) = 6.0   (J^T q).v = 6.0   J (1,1) = [0.]
```

- Line 5: with the identity activation, each layer's Jacobian is its weight matrix transposed.
- Line 7: the composed Jacobian, `J₂` on the left. It prints `[[3.0, -3.0]]`.
- Lines 9 to 12: the wrong order raises `ValueError`; the message names the mismatched sizes.
- Line 14: both sides of the pairing give 6.0, and the direction (1,1) gives 0.0.

## 13. Singular values, norm gains, volume and nullspace

Singular values describe stretches along orthogonal input directions. The conventional list has min(m,n) entries for an m×n map. If n>m, that list omits at least n−m additional input-null directions. An 8×16 Jacobian has rank at most eight and nullity at least eight. Eight positive listed singular values do not make it invertible on all 16 inputs. Any min/max ratio must state the restricted list it uses.

For J=diag(2,1/2), singular values are 2 and 1/2. Their arithmetic mean is 5/4. Area changes by |det J|=1, the product of the values, not their mean. The squared Frobenius norm is 4+1/4=17/4. Its per-output-coordinate squared sensitivity under unit-covariance perturbations is 17/8. Its worst-case norm gain is two and its weakest gain is 1/2. These summaries answer different questions.

To prove the isotropic identity without a Gaussian law, let U have independent finite signs ±1. Then E[U_iU_j]=0 for i≠j and one for i=j. Expanding the finite sums gives

```text
E‖JU‖² = Σ_a Σ_i Σ_j J_ai J_aj E[U_iU_j]
        = Σ_a Σ_i J_ai² = ‖J‖F² = Σ_k s_k².
```

U has expected squared length n. For U/√n, a unit sign direction, average squared norm gain is Σs²/n_in. Dividing the unnormalized output norm by n_out instead gives average output-coordinate second moment. Their denominators differ for rectangular J. These are averages over stipulated isotropic directions, not automatically moments of a nonlinear network's actual data.

**Composition example:** J₁=diag(2,1/2). If J₂=diag(1/2,2), the product is identity. If J₂=J₁, the product is diag(4,1/4). Both choices have identical local singular-value lists, means and determinants. Their compositions differ greatly because the directions align differently. Multiplying local average singular values gives 25/16 in either case and predicts neither composed mean correctly. Whole-spectrum and whole-matrix products are different objects.

Numerical SVD is a reference calculation, not a new independently implemented algorithm here. A threshold τ=max(m,n)·epsilon·s_max gives a **policy-defined numerical rank**, counting s>τ. It is not proof of exact algebraic rank, nor recovery of information already lost by rounded input formation or multiplication. Keep shape-derived nullity bounds beside it.

### Step by step: singular values, and a sentence of Glorot and Bengio read closely

**A correction to the text above.** “Dividing the unnormalized output norm by n_out” must say “dividing the unnormalized expected squared output norm `E‖JU‖²` by n_out.” Indeed, `E‖JU‖²/n_out = (1/n_out)Σ_a E[(JU)_a²] = ‖J‖_F²/n_out`. A norm has unsquared units and cannot equal a second moment.

**Define isotropic.** Here the centered probe U is isotropic with unit covariance: `E[U]=0` and `E[UUᵀ]=I`. Say "the expected outer product of U with itself is the identity." Its diagonal entries are `E[U_i²]=1`; its off-diagonal entries are `E[U_iU_j]=0`. For any fixed direction v, expanding gives `E[(vᵀU)²]=vᵀIv=‖v‖²`: all unit directions have the same second moment. The independent fair signs have exactly this property. Their normalized vectors `U/√n_in` sit at the cube's corners on the unit sphere; they are not uniformly distributed over that sphere. Isotropy is a moment condition, not a choice of uniform spherical sampling.

This part slows down the diagonal example, the identity `E‖JU‖² = ‖J‖_F² = Σ s_k²`, and the nullspace of a wide Jacobian. It then reads one sentence of the paper against these facts.

**The source's own words.** Glorot and Bengio, section 4.2.2: "When consecutive layers have the same dimension, the average singular value corresponds to the average ratio of infinitesimal volumes mapped from z^i to z^{i+1}, as well as to the ratio of average activation variance going from z^i to z^{i+1}. With our normalized initialization, this ratio is around 0.8 whereas with the standard initialization, it drops down to 0.5."

**Say it aloud.**

- `E‖JU‖² = Σ_a Σ_i J_ai² = ‖J‖_F² = Σ_k s_k²`: "the expected squared norm of J U equals the sum of the squares of all entries of J, which is the squared Frobenius norm of J, which equals the sum of the squared singular values."
- By meaning: "for a random input direction with independent ±1 coordinates, the average squared output length is the total squared size of the matrix."
- Symbols: `s_k` are the **singular values** of J, the stretch factors along its principal directions (lesson 028); `‖J‖_F` (the Frobenius norm) is the square root of the sum of squared entries; U is a vector of independent fair signs; `|det J|` is the factor by which J multiplies areas (for a square J).
- Do not say "the average singular value is the volume ratio". The volume ratio of a square map is the product `Π s_k = |det J|`.

**How to think about it.**

1. Which summary answers which question? Largest `s_k`: worst-case stretch. Smallest: weakest stretch (for a square map). Product: volume ratio for a square map. For the unit sign directions `U/√n_in`, average squared norm gain is `Σ_k s_k²/n_in`. Only when the returned list has `n_in` entries is this its mean square. Mean of `s_k`: none of these exactly.
2. What does a wide matrix hide? An 8×16 J has only 8 listed singular values, and at least 8 input directions that it sends to zero.
3. What is NOT said by the paper's sentence? Its volume claim conflicts with the product rule: the diagonal example below has mean singular value 5/4 and volume ratio 1. For a fixed square linear map with input covariance `σ²I`, `σ²>0`, the ratio of average output-coordinate variance to average input-coordinate variance is `Σ_k s_k²/n_in`. For a general input covariance Σ, the output covariance is `JΣJᵀ` (section 4), so the ratio also depends on Σ. A nonlinear map's local Jacobian does not determine its finite-data activation variance. Name the map, probability law and denominator before using a spectral summary.

**Two checks of the restrictions.** For the wide map `J=[1,0]`, the returned singular-value list is `[1]`, whose mean square is 1. Yet each unit sign direction `(±1,±1)/√2` has squared output length 1/2, equal to `Σs_k²/n_in=1/2`. For the square map `J=diag(2,1/2)` with input `(S,0)`, S a fair sign, average input-coordinate variance is `(1+0)/2=1/2`. Output `(2S,0)` has average coordinate variance `(4+0)/2=2`. Their ratio is 4, whereas the isotropic ratio is `(4+1/4)/2=17/8`.

**By hand: why the two sums of squares agree.** Use the real thin SVD from lesson 028: `J = U_J S V_Jᵀ = Σ_k s_k u_k v_kᵀ`. Its left vectors u and right vectors v are orthonormal: their inner products are 1 for matching indices and 0 otherwise.

1. Entry `(a,i)` is `J_ai = Σ_k s_k u_{ak} v_{ik}`.
2. Square and sum: `Σ_a Σ_i J_ai² = Σ_k Σ_t s_k s_t (Σ_a u_{ak}u_{at})(Σ_i v_{ik}v_{it})` (distribute the square and regroup finite sums).
3. For `k≠t` each inner product is 0. For `k=t` each is 1 (orthonormality).
4. Only `Σ_k s_k²` remains. Thus `‖J‖_F² = Σ_k s_k²`, including for rectangular J. This supplies the last equality in the isotropic identity above.

**By hand, every step.** `J = diag(2, 1/2)`.

1. J stretches the first axis by 2 and the second by 1/2, so its singular values are 2 and 1/2.
2. Mean singular value: `(2 + 1/2)/2 = (5/2)/2 = 5/4`.
3. Volume (area) ratio: `|det J| = 2·(1/2) = 1`. Not 5/4.
4. `‖J‖_F² = 2² + (1/2)² = 4 + 1/4 = 17/4`.
5. The four sign vectors U: `(1,1)`, `(1,−1)`, `(−1,1)`, `(−1,−1)`. For each, `JU = (±2, ±1/2)` and `‖JU‖² = 4 + 1/4 = 17/4`.
6. Average over the four: `17/4`. Equal to step 4, as the identity says.
7. Mean of squared singular values: `(4 + 1/4)/2 = 17/8`. That is the average squared gain per input coordinate.

**In Python, line by line.**

<!-- run:DOC05-22 -->
```python
import itertools
from fractions import Fraction

import numpy as np

J = np.diag([2.0, 0.5])
s = np.linalg.svd(J, compute_uv=False)
print("singular values:", s.tolist(), " mean:", s.mean(), " product:", s.prod(), " |det|:", abs(np.linalg.det(J)))
Jf = [[Fraction(2), Fraction(0)], [Fraction(0), Fraction(1, 2)]]
norms = []
for U in itertools.product([-1, 1], repeat=2):
    JU = [sum(Jf[a][i] * U[i] for i in range(2)) for a in range(2)]
    norms.append(sum(c * c for c in JU))
print("||JU||^2 for the four sign vectors:", [str(x) for x in norms], " average:", sum(norms) / 4)

rng = np.random.default_rng(0)
wide = rng.standard_normal((8, 16))
U_, s8, Vt = np.linalg.svd(wide)
print("8x16: number of singular values", len(s8), " all positive:", bool((s8 > 0).all()))
null_dir = Vt[8]                                   # a right singular direction beyond the listed eight
print("norm of that direction:", round(float(np.linalg.norm(null_dir)), 6),
      " norm of wide @ it:", f"{np.linalg.norm(wide @ null_dir):.1e}")
```

<!-- out:DOC05-22 -->
```text
singular values: [2.0, 0.5]  mean: 1.25  product: 1.0  |det|: 1.0
||JU||^2 for the four sign vectors: ['17/4', '17/4', '17/4', '17/4']  average: 17/4
8x16: number of singular values 8  all positive: True
norm of that direction: 1.0  norm of wide @ it: 9.5e-16
```

- Line 7: `np.linalg.svd(J, compute_uv=False)` returns only the singular values, largest first.
- Line 8: mean 1.25, product 1.0, and the determinant's absolute value 1.0.
- Lines 9 to 14: the four sign vectors, exactly: each gives 17/4, and so does the average.
- Lines 16 to 18: a random 8×16 matrix; the full SVD returns 8 singular values and a 16×16 matrix `Vt` of right singular directions.
- Lines 20 to 22: row 8 of `Vt` (the ninth direction) is a unit vector that the matrix maps to a vector of norm about `10⁻¹⁵`, rounding-level zero. Eight positive singular values did not make the map one-to-one.

## 14. Measure the object you name

For B examples and n units, let μ_j be each unit's data mean, v_j its empirical data variance (divisor B), and μ the pooled mean. Expand H_nj−μ=(H_nj−μ_j)+(μ_j−μ); the cross term vanishes when summed over examples. Hence

`pooled_variance = mean_j(v_j) + variance_j(μ_j)`.

**Worked two-unit table:** unit 1 takes (−1,1), unit 2 takes (1,3). Means are zero and two, both within-unit variances are one. Pooled values (−1,1,1,3) have mean one, second moment three and variance two. One comes from within-unit data spread and one from differing unit offsets. A pooled histogram cannot distinguish them alone.

A derivative RMS can reveal local sensitivity; an adjoint RMS also includes downstream maps and the probe; a parameter-gradient norm also includes upstream activations and example accumulation. A small variance can accompany a large constant offset. A small gradient can accompany a good optimum, saturation, an irrelevant probe direction, cancellation or a contracting Jacobian. These are hypotheses requiring additional tests, not synonyms.

Retain zero counts and explicit undefined ratios. If a denominator is zero, adding an unreported tiny constant changes the defined quantity. A log plot cannot display zero at a finite logarithm; show a separate zero marker instead of pretending that a display floor is the actual value. Preserve all seeds and fixed bin counts before summarizing them. A plot and a saved pass flag are not substitutes for reproducible numerical operands and independent checks.

### Step by step: pooled, within-unit and between-unit variance

This part slows down the decomposition `pooled variance = mean of within-unit variances + variance of unit means`, which decides what a histogram of activations, like Glorot and Bengio's Figure 6 ("Activation values normalized histograms"), can and cannot show.

**Say it aloud.**

- `pooled_variance = mean_j(v_j) + variance_j(μ_j)`: "the pooled variance equals the mean over units j of v j, plus the variance over units j of mu j."
- By meaning: "the spread of all activations thrown into one pile comes from two sources: how much each unit varies across examples, and how much the units' average levels differ from each other."
- Symbols: j indexes units, n indexes examples; `μ_j` is unit j's mean over the B examples; `v_j` is its variance over examples (divisor B); μ is the mean of all `B·n` values.

**How to think about it.**

1. Which part carries information about the input? The within-unit part: a unit whose value never changes across examples tells the next layer nothing about which example it saw.
2. What can a pooled histogram hide? A network whose units are all constant across examples but sit at different levels has a wide pooled histogram and zero within-unit variance. The report (not included in public edition) shows a sigmoid cell with within-unit variance about `6.7 × 10⁻¹⁶` and pooled variance about 0.0146.
3. What is the smallest example? Two units, two examples.

**By hand, every step.** Unit 1 takes `(−1, 1)`, unit 2 takes `(1, 3)`.

1. `μ₁ = (−1 + 1)/2 = 0`; `μ₂ = (1 + 3)/2 = 2`.
2. `v₁ = ((−1−0)² + (1−0)²)/2 = 2/2 = 1`; `v₂ = ((1−2)² + (3−2)²)/2 = 1`.
3. Mean within-unit variance: `(1 + 1)/2 = 1`.
4. Variance of the unit means: their mean is `(0 + 2)/2 = 1`; `((0−1)² + (2−1)²)/2 = 1`.
5. Sum: `1 + 1 = 2`.
6. Check by pooling directly: values `(−1, 1, 1, 3)`, mean `4/4 = 1`, squared deviations `4, 0, 0, 4`, average `8/4 = 2`. The same.

**In Python, line by line.**

<!-- run:DOC05-23 -->
```python
import numpy as np

H = np.array([[-1.0, 1.0],                      # rows = examples, columns = units
              [1.0, 3.0]])
within = H.var(axis=0)                          # each unit's variance over examples (divisor B)
means = H.mean(axis=0)
print("unit means", means.tolist(), " within-unit variances", within.tolist())
print("mean within + variance of means =", within.mean() + means.var(), "  pooled =", H.var())

const = np.array([[0.5, 2.0], [0.5, 2.0], [0.5, 2.0]])   # every unit constant across examples
print("constant units: within =", const.var(axis=0).mean(), "  pooled =", round(float(const.var()), 4))
with np.errstate(divide="ignore"):
    print("log10 of a zero variance:", np.log10(const.var(axis=0).mean()))
```

<!-- out:DOC05-23 -->
```text
unit means [0.0, 2.0]  within-unit variances [1.0, 1.0]
mean within + variance of means = 2.0   pooled = 2.0
constant units: within = 0.0   pooled = 0.5625
log10 of a zero variance: -inf
```

- Lines 3 and 4: the table with one row per example and one column per unit.
- Line 5: `var(axis=0)` takes the variance down each column: one number per unit.
- Line 8: the decomposition, 2.0, equals the pooled variance `H.var()` of all four values.
- Lines 10 and 11: three examples through two units that never change: within-unit variance 0.0, pooled variance 0.5625. A pooled histogram would show two spikes and look "spread".
- Lines 12 and 13: the logarithm of zero is `-inf`, which no log axis can draw; `np.errstate(divide="ignore")` silences NumPy's warning so the snippet shows only the value. The original section's rule follows: mark zeros separately; do not replace them with a small display floor.

**Common mistake.** Reading a wide pooled activation histogram as "the units carry information". The second print shows a pooled variance of 0.5625 with no variation across examples at all. How to notice: compute the within-unit variance (`var(axis=0)` over examples, then average over units) beside the pooled one. The repair: report both, as the report (not included in public edition) does.

## 15. Plain networks, residuals and normalization

The plain-chain calculation multiplies J_l. A residual map y=x+F(x) instead has J_y=I+J_F when the shapes match. That identity does not guarantee preservation: F(x)=−x gives J_y=0. It does show why replacing a residual block by a plain product would omit a derivative path.

Normalization changes the derivative again. Even simple mean removal on n coordinates, C(x)=x−mean(x)·1, has Jacobian `I−11ᵀ/n`: it annihilates the all-ones direction and couples coordinates. Layer normalization also divides by a data-dependent scale and uses epsilon/affine parameters; its full derivative must be derived under its own definition. A scalar iid fan factor does not replace those dependencies.

The [Transformer tutorial](../../documents/03_transformer/TUTORIAL.md) and [notebooks](../../documents/03_transformer/notebooks/README.md) teach those paths. Their depth, masks and objectives differ from this proposed plain-network experiment. No explanation of their successful or weak demonstrations follows simply by importing this initializer rule.

### Step by step: residuals, normalization, and the initialization in this repository's Transformer

This part slows down the residual Jacobian `I + J_F`, the mean-removal Jacobian `I − 11ᵀ/n`, and then reads `code/transformer.py` to find which rule initializes its weights and what that rule predicts for its feed-forward block.

**Say it aloud.**

- `J_y = I + J_F`: "J y equals the identity plus J F." By meaning: "a small change to the input of a residual block reaches the output twice: once directly, unchanged, and once through the block F."
- `C(x) = x − mean(x)·1`, Jacobian `I − 11ᵀ/n`: "C of x equals x minus the mean of x times the all-ones vector; its Jacobian is the identity minus one one-transpose over n." By meaning: "removing the mean subtracts from every coordinate the same share, one n-th, of every coordinate's change."
- Symbols: I is the identity matrix; `1` is the column of n ones; `11ᵀ` is the n×n matrix of all ones; `J_F` is the Jacobian of the block F.
- Do not say "a residual connection preserves the signal". `F(x) = −x` gives `J_y = 0`.

**How to think about it.**

1. Why does the residual path matter for this tutorial? The depth products of sections 1 and 8 multiply Jacobians. With residual blocks, each factor is `I + J_F`. It is close to I when the operator norm of `J_F` is small: this norm is its largest stretch of a unit direction. Small values of F do not imply small derivatives, and even factors close to I can compound into contraction or expansion.
2. What does mean removal kill? The all-ones direction: `C(x + t·1) = C(x)` for every t.
3. Which rule does `code/transformer.py` use? Open the file and read `_init_weights`.

**By hand: two limits of the residual argument.** Take `F(x)=ε sin(x/ε²)`, with `ε=0.01`. Its magnitude is at most ε. The chain rule gives `F′(x)=(1/ε)cos(x/ε²)`, so `F′(0)=100` and the residual derivative at zero is 101. A small branch value did not give a small derivative. Now take `F(x)=−0.01x`: each residual derivative is 0.99, but 1000 such blocks give `0.99^1000 ≈ 4.317 × 10⁻⁵`. With `F(x)=0.01x`, the product is `1.01^1000 ≈ 20,959` (rounded to the nearest integer). Both products follow the rule of section 1.

**By hand, every step: the mean-removal Jacobian, n = 3.**

1. `C(x)_i = x_i − (x₁ + x₂ + x₃)/3`.
2. `∂C_i/∂x_i = 1 − 1/3 = 2/3` (the direct term, minus its share of the mean).
3. `∂C_i/∂x_k = −1/3` for `k ≠ i` (only through the mean).
4. So `J = [[2/3, −1/3, −1/3], [−1/3, 2/3, −1/3], [−1/3, −1/3, 2/3]] = I − 11ᵀ/3`.
5. Check: `J·(1,1,1)ᵀ = (2/3 − 1/3 − 1/3, …) = (0, 0, 0)`. The all-ones direction is killed.

**By hand: the initialization in `code/transformer.py`.** Opened on 2026-12-08:

- Lines 289 to 298, `_init_weights`: for every parameter with `p.dim() > 1` (line 294), if `"lut"` is in its name (the embedding tables) it calls `nn.init.normal_(p, mean=0.0, std=self.cfg.d_model ** -0.5)` (line 296); otherwise `nn.init.xavier_uniform_(p)` (line 298). The current comment on line 290 says: "Xavier/Glorot uniform for non-embedding weight matrices."
- That describes the loop, not the final state. With the default `share_embeddings=True`, lines 282 to 287 then make the target embedding and `generator.weight` refer to the source embedding weight. This is **weight tying**: the three uses share one parameter. The final output projection therefore has the embedding's normal initialization. Vectors (biases, layer-norm scales and shifts) are skipped and keep PyTorch's defaults; for an `nn.Linear` bias that default is `U(−1/√fan_in, 1/√fan_in)` (the installed `reset_parameters`, section 7).

The numbers, at the defaults `d_model = 512`, `d_ff = 2048` (lines 30 and 33):

1. An attention projection `w_q = nn.Linear(512, 512)` (line 88): `a = √(6/1024) ≈ 0.07655`, `Var = 2/1024 = 1/512`, forward factor `512/512 = 1`.
2. The first feed-forward matrix `w_1 = nn.Linear(512, 2048)` (line 118): `a = √(6/2560) ≈ 0.04841`, `Var = 1/1280`, forward factor `512/1280 = 0.4`.
3. The ReLU after it (line 123, `F.relu(self.w_1(x))`): for a symmetric pre-activation, the second moment is halved (section 9): `0.4·½ = 0.2`.
4. The second matrix `w_2 = nn.Linear(2048, 512)` (line 119): `Var = 1/1280`, forward factor `2048/1280 = 1.6`.
5. Through the feed-forward block **with dropout disabled**, for unit-second-moment input: expected output second moment `0.2·1.6 = 0.32` (ignoring the biases). The actual block's line 123 inserts dropout between ReLU and `w_2`. In training mode at its default `p=0.1`, an independent mask M keeps a value with probability `1−p` and returns `Mr/(1−p)`. Since `M²=M`, its second moment is multiplied by `(1−p)/(1−p)²=1/(1−p)`. The prediction becomes `0.32/0.9 = 16/45 ≈ 0.3556` (four decimal places). This is the internal dropout; the surrounding residual sublayer has another dropout operation.
6. Embeddings: standard deviation `512^(−1/2) ≈ 0.04419`; the comment on lines 291 and 292 says that after the `√d_model` scaling of the embedding output they have unit variance: `(512^(−1/2))²·512 = 1`.
7. The tied output projection uses that same table, whose initialization variance is `1/512`. Xavier on an untied `37,000 × 512` output matrix would instead give `2/(37,000+512)=1/18,756`. These are ensemble variances, not exact finite-table measurements.

**In Python, line by line.** The mean-removal Jacobian by finite differences, then the feed-forward block re-typed with this repository's initialization and dropout disabled. The snippet does not import `code/transformer.py`; it mirrors the linear layers, ReLU and Xavier calls, while omitting the internal dropout on line 123. Its predictions are for that disabled-dropout calculation. PyTorch's [Dropout documentation](https://docs.pytorch.org/docs/2.15/generated/torch.nn.Dropout.html) specifies the training rescaling by `1/(1−p)` and identity behavior during evaluation (opened 2026-12-08).

<!-- run:DOC05-24 -->
```python
import math

import numpy as np
import torch

def center(x):
    return x - x.mean()

x0, h = np.array([1.0, 4.0, -2.0]), 1e-6
J = np.column_stack([(center(x0 + h * e) - center(x0)) / h for e in np.eye(3)])
print("finite-difference Jacobian of mean removal:\n", np.round(J, 4))
print("largest |entry| of J @ ones:", f"{np.abs(J @ np.ones(3)).max():.0e}")

torch.manual_seed(0)
d_model, d_ff = 512, 2048
w_1, w_2 = torch.nn.Linear(d_model, d_ff), torch.nn.Linear(d_ff, d_model)
for layer in (w_1, w_2):
    torch.nn.init.xavier_uniform_(layer.weight)                 # as code/transformer.py line 298
print(f"xavier bound w_1: {math.sqrt(6 / (d_model + d_ff)):.5f}  max|w| = {w_1.weight.abs().max().item():.5f}")
x = torch.randn(4000, d_model)
with torch.no_grad():
    y = w_1(x)
    r = torch.relu(y)
    out = w_2(r)
for name, t, predicted in (("input x", x, 1.0), ("w_1(x)", y, 0.4), ("relu", r, 0.2), ("w_2(relu)", out, 0.32)):
    print(f"{name:10s} E[t^2] = {(t ** 2).mean().item():.3f}   predicted {predicted}")
```

<!-- out:DOC05-24 -->
```text
finite-difference Jacobian of mean removal:
 [[ 0.6667 -0.3333 -0.3333]
 [-0.3333  0.6667 -0.3333]
 [-0.3333 -0.3333  0.6667]]
largest |entry| of J @ ones: 2e-10
xavier bound w_1: 0.04841  max|w| = 0.04841
input x    E[t^2] = 1.000   predicted 1.0
w_1(x)     E[t^2] = 0.400   predicted 0.4
relu       E[t^2] = 0.200   predicted 0.2
w_2(relu)  E[t^2] = 0.320   predicted 0.32
```

- Lines 6 and 7: `center` removes the mean.
- Lines 9 and 10: column k of the Jacobian is the change of `center` when coordinate k moves by h, divided by h; `np.eye(3)` supplies the three coordinate directions.
- Line 11 prints `2/3` on the diagonal and `−1/3` elsewhere; line 12 shows the all-ones direction mapped to zero, up to the finite-difference error (about 10⁻¹⁰).
- Lines 15 to 18: two `nn.Linear` layers with the shapes of lines 118 and 119, weights re-initialized with `xavier_uniform_` as in line 298; biases keep PyTorch's default.
- Line 19: the hand bound 0.04841 and the largest drawn entry.
- Lines 20 to 24: 4000 random inputs through `w_1`, ReLU, `w_2`, with no dropout operation.
- Lines 25 and 26: the measured second moments beside the hand predictions 1, 0.4, 0.2, 0.32.

**Common mistake.** Concluding from the factor 0.32 that this Transformer's signal collapses with depth. That factor describes the feed-forward branch with dropout disabled and biases neglected. The block sits inside a residual connection with layer normalization (lines 129 to 143 of `code/transformer.py`, the `SublayerConnection`, whose default is the paper's `LayerNorm(x + Dropout(Sublayer(x)))`), so the branch output is added to its input and normalized. How to notice: write down the Jacobian of the whole block, including its residual path, normalization and dropout mode, before multiplying factors. The repair: measure the residual stream itself, as [Chapter 18, section 18.5](../../../tutorial/18_optimization_deep_dive.md) does for pre-norm and post-norm.

**Picture.** The figure of section 9 (`DOC05_depth_30_layers.png`) measures plain chains. Replacing each block by a residual map changes its Jacobian to `I + J_F`; the resulting depth curves must be measured. This figure contains no residual run, and the examples above show why the formula alone does not guarantee flatter curves.

**Why a researcher cares.** A paper's initialization section is short, and a reader who rebuilds the model must recover the full rule from it and from the code. `code/transformer.py` line 298 is equation (16) of a 2010 paper written for tanh networks, applied to a ReLU feed-forward block inside residual, normalized blocks: none of the 2010 assumptions hold exactly there. The [Transformer line-by-line chapter, section 5.9](../../../tutorial/00_transformer_line_by_line_5_decoder_and_full_model.md) walks this code, and [Chapter 9](../../../tutorial/09_build_it_yourself.md) asks you to write the same initialization loop yourself. When you change the architecture (no layer norm, a deeper stack), the initialization is one of the first things to re-derive.

## Translation practice

The goal is to predict the readable model from a mathematical sentence before inspecting its implementation. These stipulated examples add no initialized-network observations.

**Translate the probability space first.** “Fix w=(1,1) and let H=(S,−S), with one equally likely sign S.” Z is zero in both outcomes, so its data variance is zero. Changing the sentence to “draw independent centered signs W₁,W₂, independently of S” makes Z=S(W₁−W₂), with values −2,0,+2 and probabilities 1/4,1/2,1/4. Its ensemble second moment is two. The marginal input variances remain one in both statements. The changed averaging space and weight covariance explain the different output spread.

**By hand: enumerate the changed probability space.** In `Z=S(W₁−W₂)`, the three signs S, W₁ and W₂ are independent and fair, so each row below has probability `1/8`.

<!-- run:DOC05-30 -->
```python
from collections import Counter
from fractions import Fraction
from itertools import product

counts = Counter()
print("S W1 W2 -> Z")
for s, w1, w2 in product((-1, 1), repeat=3):
    z = s * (w1 - w2)
    counts[z] += 1
    print(s, w1, w2, "->", z)
print("probabilities:", {z: str(Fraction(c, 8)) for z, c in sorted(counts.items())})
print("second moment:", sum(Fraction(c, 8) * z*z for z, c in counts.items()))
```

<!-- out:DOC05-30 -->
```text
S W1 W2 -> Z
-1 -1 -1 -> 0
-1 -1 1 -> 2
-1 1 -1 -> -2
-1 1 1 -> 0
1 -1 -1 -> 0
1 -1 1 -> -2
1 1 -1 -> 2
1 1 1 -> 0
probabilities: {-2: '1/4', 0: '1/2', 2: '1/4'}
second moment: 2
```

The loop enumerates eight outcomes and `Counter` counts their outputs: two give −2, four give 0 and two give +2. Thus `E[Z²]=(1/4)·4+(1/2)·0+(1/4)·4=1+0+1=2`. This is an expectation over all three signs; fixing the weights to `(1,1)` would give zero in every row.

**Translate an indexed sum into matrix axes.** With B=2, n_in=3 and n_out=2, H has shape (2,3), W (3,2), Z/dZ (2,2), dW (3,2) and db (2,). The sentence “weight W_ij contributes to both examples' outgoing coordinate j” becomes dW_ij=H_1i dZ_1j+H_2i dZ_2j, hence dW=HᵀdZ. The bias derivative is db_j=dZ_1j+dZ_2j. These sums accumulate reuse; neither averages by the feature width. A mean-loss normalization, when present, enters through the scalar's upstream seed, not a second arbitrary division at every layer.

**Translate a forward direction into its reverse pairing.** For J=[[2,1],[0,1]], input direction v=(1,−1) and output sensitivity q=(1,2), Jv=(1,−1) and Jᵀq=(2,3). The forward/reverse pairing is qᵀJv=−1=(Jᵀq)ᵀv. Shapes and this independently calculated value make the column convention explicit. A noncommuting multilayer assembly also needs an independently specified order; using the same wrongly ordered map on both sides can still satisfy the pairing identity.

## Exercises

Attempt the [24 reconstruction exercises](EXERCISES.md) in order. They move from probability laws and uniform moments through full manual reverse assembly to diagnostic/probe limitations and scientific interpretation. Before checking any answer, name each axis, define the scalar being differentiated and state which variables are fixed or random. A numerical match without those premises is not a complete reconstruction.

For additional transfers that change a hypothesis rather than repeat the reconstruction, use the [fourteen NN08 problems](../../research/neural_networks/initialization/EXERCISES.md). They are a separate teaching supplement. Neither problem collection requests a new principal run or changes the frozen 330-cell manifest.

## Worked solutions

The [full 24 solutions](SOLUTIONS.md) include the intermediate algebra and interpretation limits, not only final numbers. Compare your own cache and reverse dependencies to the nonsquare and generic-depth assemblies before reading implementation internals. Explain a deliberate wrong reduction or independence assumption and identify the witness that detects it.

The [NN08 solutions](../../research/neural_networks/initialization/SOLUTIONS.md) supply its fourteen additional transfers. Use them after your attempts; they do not replace this tutorial's line-by-line derivation or the accepted first-study evidence.

## Checkpoint

Without notes, explain three probability spaces, expand one variance sum, derive the uniform conversion and both fan factors, and calculate the complete nonsquare reverse pass. Give a counterexample to each claim: equal marginal variances imply independent contributions; equal average singular value implies equal volume; positive returned singular values imply injectivity; a small activation variance implies saturation; correct gradients imply learning success.

Predict the proposed study's labels and denominators before its eventual code exists. Then distinguish an exact finite model, an initialized pseudorandom record, a learning trajectory and a benchmark result. This draft has taught calculations and proposed observations; it has supplied no principal observations, delivered implementation or completed paper recreation.

**A correction to the text above.** The paragraph's “before its eventual code exists” and “no principal observations, delivered implementation” describe an earlier draft. Predict the study's labels and denominators before inspecting its implementation. The implementation, first initialization-only study and exact replays are now retained, as the introduction, section 10 and report (not included in public edition) explain. The report records all 330 cells and both prescribed replays. These are initialized-network observations, not a training result or a reproduction of the original benchmark.

## Thinking like a researcher

### Questions to ask every time

Use this list, in this order, whenever a paper or a piece of code states an initialization rule or a signal-propagation argument.

1. **Probability space.** What is random: the weights, the data, the gradient probe, or all three? Is the claim about an ensemble of networks or about one drawn network?
2. **Assumptions, line by line.** Where is each of these used: zero-mean weights, mutually independent weights, weights independent of the inputs (and, backward, of the gradients), equal second moments, a linear regime or a symmetric pre-activation?
3. **Which moment.** Does the derivation multiply by `Var(x)` or by `E[x²]`? Do the inputs have zero mean (a sigmoid has positive mean; a ReLU does if its input has positive values with nonzero probability)?
4. **Which width.** Fan-in or fan-out? Read it from the shapes and the code's convention (`x @ W` or `W @ x`), not from the words.
5. **Which law.** Uniform or normal? Convert a variance into a bound (`a = √(3v)`) or a standard deviation (`√v`) and check by sampling.
6. **Which direction.** Forward activations, back-propagated gradients, or weight gradients? They can behave completely differently (Glorot and Bengio's equation 14).
7. **Depth.** What is the per-layer factor, and what does it become after L layers? Plot on a log axis and read the slope.
8. **Architecture.** Are there residual connections, normalization, or a nonlinearity that the derivation ignores? Then the rule is a starting size, not a guarantee.
9. **Evidence.** Is a claim about "healthy signals" backed by per-layer measurements of all three objects, with every seed shown? Is it a statement about initialization or about training?

### Where this lives in real systems

Every pointer below was opened and checked on 2026-12-08.

- `code/transformer.py` lines 289 to 298 (`_init_weights`): Xavier uniform for non-embedding matrices and normal initialization for the embedding tables. The default weight tying on lines 282 to 287 then makes the output projection share the normally initialized source embedding. Line 123 applies ReLU, internal dropout and the second feed-forward matrix in that order. Walked line by line in the [Transformer line-by-line chapter, section 5.9](../../../tutorial/00_transformer_line_by_line_5_decoder_and_full_model.md).
- [Chapter 18, section 18.8](../../../tutorial/18_optimization_deep_dive.md) derives both rules and measures activation standard deviations through 30 ReLU layers (Xavier falling to `3.4 × 10⁻⁵`, Kaiming holding); section 18.5 of the same chapter measures per-layer gradient norms of a Transformer at initialization.
- [NN foundations 1, section 3.1](../../../tutorial/00_nn_foundations_1_from_neuron_to_deep_mlp.md) plots 20-layer signal propagation for small, Xavier, He and large scales.
- [Chapter 3, section 3.9](../../../tutorial/03_neural_networks_from_zero.md) gives the one-paragraph version: "Too big and signals explode through the layers; too small and they vanish."
- [Chapter 9](../../../tutorial/09_build_it_yourself.md) has you write the Xavier initialization loop yourself.
- PyTorch's `nn.Linear` default (`kaiming_uniform_(self.weight, a=math.sqrt(5))`, read in the installed torch 2.15.0 source) is Glorot and Bengio's equation (1), the heuristic their paper argues against for deep tanh networks.

### A small investigation

Glorot and Bengio, section 4.2.2, report a number we have not checked: "With our normalized initialization, this ratio [the average singular value of the layer Jacobian `J^i = ∂z^{i+1}/∂z^i`] is around 0.8 whereas with the standard initialization, it drops down to 0.5." Their measurement used their Shapeset data and trained-from-scratch tanh networks; we have neither the data nor their exact widths. Can the numbers be rebuilt at initialization with random inputs?

- **Prediction, written before running.** At equal widths, equation (1)'s bound `1/√n` is `1/√3` times equation (16)'s bound `√3/√n`, and multiplying a matrix by c multiplies every singular value by `|c|`. So I predict the eq. (1) mean singular value is about `1/√3 ≈ 0.58` of the eq. (16) one. Including the tanh slopes (each at most 1) can only lower both. I predict both are near the paper's values, about 0.8 and 0.5, in the deeper layers.
- **Method.** A 5-layer tanh network of width 500, one standard normal input vector, seed 0. At each layer compute the pre-activation `s = x W`, the Jacobian `J = diag(tanh′(s)) Wᵀ`, and the mean of its 500 singular values. Repeat with the bound of equation (1) and of equation (16).
- **Criterion, decided before running.** This toy reconstruction matches the paper's reported range if, at layers 3 to 5, the eq. (16) mean singular value lies between 0.7 and 0.9 and the eq. (1) mean lies between 0.4 and 0.6. Passing this criterion is not a reproduction of the paper's experiment.

<!-- run:DOC05-25 -->
```python
import numpy as np

n, L = 500, 5
for name, bound in (("eq. (1) ", 1 / np.sqrt(n)), ("eq. (16)", np.sqrt(6 / (2 * n)))):
    rng = np.random.default_rng(0)
    x = rng.standard_normal(n)
    row_J, row_W = [], []
    for layer in range(L):
        W = rng.uniform(-bound, bound, (n, n))
        s = x @ W
        J = (1 - np.tanh(s) ** 2)[:, None] * W.T          # diag(tanh'(s)) @ W.T, without building the diagonal
        row_J.append(np.linalg.svd(J, compute_uv=False).mean())
        row_W.append(np.linalg.svd(W, compute_uv=False).mean())
        x = np.tanh(s)
    print(name, "mean singular value of J per layer:", " ".join(f"{m:.3f}" for m in row_J))
    print(name, "  ... of W alone (no tanh slopes):  ", " ".join(f"{m:.3f}" for m in row_W))
print("predicted ratio of the W-alone values, 1/sqrt(3) =", round(1 / np.sqrt(3), 3))
```

<!-- out:DOC05-25 -->
```text
eq. (1)  mean singular value of J per layer: 0.395 0.464 0.481 0.487 0.489
eq. (1)    ... of W alone (no tanh slopes):   0.490 0.491 0.490 0.490 0.490
eq. (16) mean singular value of J per layer: 0.545 0.667 0.713 0.746 0.766
eq. (16)   ... of W alone (no tanh slopes):   0.848 0.850 0.849 0.849 0.848
predicted ratio of the W-alone values, 1/sqrt(3) = 0.577
```

How the snippet works: line 11 multiplies row j of `Wᵀ` by `tanh′(s_j)`, which is what `diag(tanh′(s)) @ W.T` does, without building a 500×500 diagonal matrix (broadcasting, lesson 062). `np.linalg.svd(..., compute_uv=False)` returns the 500 singular values.

![Mean singular value of the layer Jacobian at layers 1 to 5 of a tanh network of width 500. The normalized-initialization line rises from about 0.55 to about 0.77, approaching a dotted reference line at the paper's 0.8; the standard-initialization line rises from about 0.40 to about 0.49, slightly under a dotted reference line at the paper's 0.5.](../../figures/DOC05_jacobian_singular.png)

**Picture.** Read the two dotted horizontal lines first: the paper's 0.8 and 0.5. Then the two measured lines: each rises with depth and levels off slightly under its reference line. The horizontal axis is the layer; the vertical axis is the mean singular value of that layer's Jacobian.

- **Result.** The eq. (16) values at layers 3 to 5 are inside 0.7 to 0.9 and the eq. (1) values inside 0.4 to 0.6, so the criterion passes there. Layer 1 fails it for eq. (16) (about 0.55): the standard normal input has larger pre-activations than the later tanh outputs, so more tanh slopes are below one. For W alone, the two means are about 0.849 and 0.490, and their ratio is `1/√3` to three digits, as predicted.
- **What would have changed my mind.** An eq. (16) value near 1 at every layer would fail this toy reconstruction's criterion. It would not identify the cause of the mismatch: width, depth, realized weights and inputs all affect `J=diag(1−tanh²(xW))Wᵀ`, without any training. A W-alone ratio far from `1/√3` would prompt a check of the paired draws, scaling and SVD calculation against the identity proved in Problem 7.
- **What this shows and does not show.** This one initialization-only configuration gives values in the stated ranges at layers 3 to 5; its W-alone mean is about 0.849 before the tanh slopes reduce it. This establishes that a similar scale can occur without training. It does not isolate why the paper obtained its numbers or reproduce its measurement, which used different data. Nor does it make the average singular value a volume ratio (section 13 gives a counterexample).

### Say it in one minute

Practise this aloud until you can say it without reading.

"A unit's pre-activation is a sum of n products of a weight and an input. If the weights are independent, have mean zero, and are independent of the inputs, every cross term has expectation zero, so the expected square of the sum is n times the weight variance times the input second moment. Glorot and Bengio assume a linear regime and centered inputs, so the forward factor per layer is fan-in times weight variance; running the same argument backward gives fan-out times weight variance. Both equal to one is impossible when the widths differ, so they choose the variance two over fan-in plus fan-out, and for a uniform law, whose variance is a squared over three, that is a bound of root six over root of fan-in plus fan-out. He and colleagues track the second moment after ReLU: for a symmetric pre-activation, ReLU keeps exactly half of the second moment, so the factor is one half times fan-in times variance, and the variance must be two over fan-in. Over thirty layers these factors are multiplied thirty times, so a factor of one over root two per layer shrinks that size by exactly `2¹⁵ = 32,768`, about thirty-three thousand. The layer-1 to layer-30 comparison in section 9 has only twenty-nine transitions. The weight gradients can look equal across layers while the back-propagated gradients vanish. In this repository's Transformer, the initialization loop uses Glorot's uniform rule for non-embedding matrices. Default weight tying then makes the output projection share the normally initialized source embedding. Residual connections and normalization change propagation; their full effect must be measured."

## More practice, fully worked

Work each problem on paper before you read its solution. The problems go from routine to hard.

**Problem 1 (by hand).** A layer maps 300 units to 100 units. Compute Glorot and Bengio's equation (12) variance, the equation (16) bound, and the forward and backward factors. Which direction grows?

*Solution.*

1. Fan-in `n_in = 300`, fan-out `n_out = 100`.
2. Equation (12): `Var(W) = 2/(300 + 100) = 2/400 = 1/200 = 0.005`.
3. Equation (16): `a = √(3·(1/200)) = √(3/200) = √(6/400) = √0.015 ≈ 0.12247`.
4. Check: `a²/3 = 0.015/3 = 0.005`. The same as step 2.
5. Forward factor: `n_in·Var = 300/200 = 1.5`. The forward second moment grows by half.
6. Backward factor: `n_out·Var = 100/200 = 0.5`. The backward second moment halves.
7. The forward direction grows, because this layer narrows: each output sums 300 terms but the variance was set by the average width 200.

**Problem 2 (by hand: He's PReLU factor).** He et al.'s equation (15) states `½(1 + a²) n_l Var[w_l] = 1` for a leaky rectifier `f(y) = y` for `y > 0` and `a·y` for `y ≤ 0`. Derive the factor `(1 + a²)/2` from the symmetry argument of section 9, and check it on the four-point law `{−2, −1, 1, 2}` with `a = 1/4`.

*Solution.*

1. `E[f(Y)²] = ∫_0^∞ y² p(y) dy + ∫_{−∞}^0 (a y)² p(y) dy` (split at 0, definition of f).
2. The second integral is `a²∫_{−∞}^0 y² p(y) dy` (the constant `a²` comes out).
3. By symmetry (section 9, steps 5 and 6), each half-integral is `½E[Y²]`.
4. `E[f(Y)²] = ½E[Y²] + a²·½E[Y²] = ((1 + a²)/2)·E[Y²]`.
5. Four-point check: `E[Y²] = 5/2`. Values of f: `−2/4 = −1/2`, `−1/4`, `1`, `2`. Squares: `1/4`, `1/16`, `1`, `4`. Average: `(4/16 + 1/16 + 16/16 + 64/16)/4 = (85/16)/4 = 85/64`.
6. Formula: `((1 + 1/16)/2)·(5/2) = (17/32)·(5/2) = 85/64`. The same.
7. So `Var(w) = 2/((1 + a²)n) = 32/(17n)` for `a = 1/4`. With `a = 0` this is He's `2/n`; with `a = 1` (identity) it is `1/n`, Glorot's forward condition, as He et al. note ("if a = 1, it becomes the linear case").

**Problem 3 (find and repair the error).** A student writes He initialization for a 256-wide ReLU stack as `W = rng.normal(0.0, 2 / n, size=(n, n))`. Find the error, compute the per-layer factor it produces, and repair it.

*Solution.*

1. NumPy's `normal(loc, scale)` takes a standard deviation as `scale`. The student passed the variance `2/n`.
2. Actual variance: `(2/n)² = (2/256)² = 1/16384 ≈ 6.1 × 10⁻⁵`.
3. Per-layer factor `½·n·Var = ½·256·(1/16384) = 1/128 ≈ 0.0078`.
4. After 30 layers: `(1/128)^30 ≈ 6 × 10⁻⁶⁴` of the starting second moment.

<!-- run:DOC05-26 -->
```python
import numpy as np

n, L = 256, 30
rng = np.random.default_rng(0)
x = rng.standard_normal((512, n))
for name, scale in (("wrong: scale = 2/n      ", 2 / n), ("right: scale = sqrt(2/n)", np.sqrt(2 / n))):
    h = x
    for layer in range(L):
        h = np.maximum(h @ rng.normal(0.0, scale, size=(n, n)), 0)
    print(f"{name}: weight variance {scale ** 2:.2e}, per-layer factor {0.5 * n * scale ** 2:.4f},"
          f" E[h^2] after {L} layers = {np.mean(h ** 2):.2e}")
```

<!-- out:DOC05-26 -->
```text
wrong: scale = 2/n      : weight variance 6.10e-05, per-layer factor 0.0078, E[h^2] after 30 layers = 1.30e-63
right: scale = sqrt(2/n): weight variance 7.81e-03, per-layer factor 1.0000, E[h^2] after 30 layers = 6.99e-01
```

5. Repair: `scale = np.sqrt(2 / n)`. How to catch it: print `W.var()` and compare with `2/n`.

**Problem 4 (explain aloud).** A colleague shows a plot of per-layer weight-gradient norms at initialization for a 30-layer network: all bars have the same height. "Gradients flow fine," they say. Explain aloud what the plot does and does not show.

*Model answer.* "Equal bar heights alone say nothing about their absolute size. Glorot and Bengio’s linear, equal-width model predicts equal single-example weight-gradient second moments across layers, even when signals contract. The input activation and output adjoint depend on disjoint upstream and downstream weights; their propagation counts add to L minus one. With thirty maps, unit input and terminal-probe second moments, and factor one third, the predicted entrywise second moment is about `1.46 × 10⁻¹⁴`. Its square root, the entrywise RMS, is about `1.21 × 10⁻⁷`. At width 128 the root of the expected squared Frobenius norm is about `1.55 × 10⁻⁵`. That is an ensemble summary, not the exact norm of any sampled gradient or a batched sum. I would ask which aggregation the plot uses and inspect absolute activation and adjoint scales too. Flat nonzero scales support scale preservation in that probe; they do not prove successful learning. A flat line is also straight on a log axis: it is a nonzero slope that shows systematic growth or decay."

The conversion follows from `‖dW‖_F² = Σ_ij dW_ij²`. There are `128²` entries, so `E‖dW‖_F² = 128² E[dW_ij²]`. Linearity of expectation suffices; the entries need not be independent. In general `√E‖dW‖_F²` is not `E‖dW‖_F`.
<!-- run:DOC05-29 -->
```python
from fractions import Fraction
import math

second = Fraction(1, 3) ** 29
print("entrywise second moment:", second, "~", f"{float(second):.3e}")
print("entrywise RMS:", f"{math.sqrt(second):.3e}")
print("sqrt E||dW||_F^2 at width 128:", f"{128 * math.sqrt(second):.3e}")
print("thirty factors of 1/sqrt(2):", Fraction(1, 2) ** 15)
```

<!-- out:DOC05-29 -->
```text
entrywise second moment: 1/68630377364883 ~ 1.457e-14
entrywise RMS: 1.207e-07
sqrt E||dW||_F^2 at width 128: 1.545e-05
thirty factors of 1/sqrt(2): 1/32768
```

The fraction is exact. `math.sqrt` converts the squared quantities to their original units; multiplying by 128 accounts for the number of matrix entries under the square root. The last line checks the one-minute explanation’s thirty-factor calculation.

**Problem 5 (coding).** Write a function `uniform_bound(shape, rule, layout)` that returns the uniform bound for `rule` in `{"xavier", "kaiming_relu"}` and a 2-D weight `shape` stored either as PyTorch does (`layout="out_in"`) or as `x @ W` code does (`layout="in_out"`). Check it against PyTorch for three shapes.

*Solution.*

<!-- run:DOC05-27 -->
```python
import math

import torch


def uniform_bound(shape, rule, layout):
    if layout == "out_in":
        fan_out, fan_in = shape
    elif layout == "in_out":
        fan_in, fan_out = shape
    else:
        raise ValueError(f"unknown layout {layout!r}")
    if rule == "xavier":
        return math.sqrt(6 / (fan_in + fan_out))          # Glorot and Bengio eq. (16)
    if rule == "kaiming_relu":
        return math.sqrt(2) * math.sqrt(3 / fan_in)       # He et al. eq. (10), uniform form
    raise ValueError(f"unknown rule {rule!r}")


torch.manual_seed(0)
for shape in ((128, 256), (2048, 512), (10, 1000)):
    w = torch.empty(shape)
    torch.nn.init.xavier_uniform_(w)
    x_max = w.abs().max().item()
    torch.nn.init.kaiming_uniform_(w, nonlinearity="relu")
    k_max = w.abs().max().item()
    print(f"shape {shape}: xavier bound {uniform_bound(shape, 'xavier', 'out_in'):.5f} (max drawn {x_max:.5f})"
          f"  kaiming bound {uniform_bound(shape, 'kaiming_relu', 'out_in'):.5f} (max drawn {k_max:.5f})")
print("same weight in x @ W layout:", round(uniform_bound((256, 128), "kaiming_relu", "in_out"), 5))
try:
    uniform_bound((3, 4), "xavier", "rows")
except ValueError as e:
    print(type(e).__name__ + ":", e)
```

<!-- out:DOC05-27 -->
```text
shape (128, 256): xavier bound 0.12500 (max drawn 0.12500)  kaiming bound 0.15309 (max drawn 0.15309)
shape (2048, 512): xavier bound 0.04841 (max drawn 0.04841)  kaiming bound 0.10825 (max drawn 0.10825)
shape (10, 1000): xavier bound 0.07708 (max drawn 0.07707)  kaiming bound 0.07746 (max drawn 0.07745)
same weight in x @ W layout: 0.15309
ValueError: unknown layout 'rows'
```

How it works. `layout` decides which dimension is the fan-in; then each rule is one line from its equation. The displayed maximum matches the computed bound to five decimal places for the two larger shapes and lies visibly below it for `(10, 1000)`. These draws are consistent with the formula and fan convention; the rounded maxima do not establish a strict gap in every case. The `(256, 128)` weight in `x @ W` layout is the same layer as `(128, 256)` in PyTorch's layout, and gets the same Kaiming bound 0.15309. An unknown layout raises a clear error instead of silently guessing.

**Problem 6 (connects to machine learning).** [Chapter 18, section 18.8](../../../tutorial/18_optimization_deep_dive.md) reports that with Xavier initialization and ReLU the activation standard deviation goes from 0.584 at layer 1 to `3.4 × 10⁻⁵` at layer 30. Compute the per-layer factor these two numbers imply and compare it with the prediction of section 9.

*Solution.*

1. Between layer 1 and layer 30 there are 29 layer-to-layer steps.
2. Total ratio: `3.4 × 10⁻⁵ / 0.584 ≈ 5.82 × 10⁻⁵`.
3. Keep the full ratio from the stated endpoints: `c=(0.000034/0.584)^(1/29)`. Its natural logarithm is `ln(c)=ln(0.000034/0.584)/29 ≈ −0.33625158` (eight decimal places), so `c ≈ 0.71444335` (eight decimal places). Round only for display.
4. Prediction: at equal widths, Xavier gives `n·Var = 1`. Under the ensemble assumptions, the **preactivation** variance factor is ½, and its standard-deviation factor is `1/√2 ≈ 0.7071`. The measured post-ReLU standard deviations also have approximately that factor if successive symmetric preactivation laws keep approximately the same shape up to scaling, as section 9 explains.
5. Using the unrounded values in `100·(c/(1/√2)−1)` gives approximately `1.03755%` (five decimal places), or about 1.04% above the prediction, slightly more than one percent. The cited chapter says "0.715 per layer"; the displayed endpoints imply the value calculated here. They are themselves rounded observations. These endpoints alone do not isolate finite-width variation from changes in distribution shape or rounding.

**In Python, line by line.** Check the comparison at 50-digit decimal precision, then round for display. Decimal arithmetic still rounds its operations at the chosen precision; it avoids the coarse intermediate rounding in the earlier calculation.

<!-- run:DOC05-32 -->
```python
from decimal import Decimal, localcontext

with localcontext() as ctx:
    ctx.prec = 50
    ratio = Decimal("0.000034") / Decimal("0.584")
    factor = (ratio.ln() / Decimal(29)).exp()
    reference = 1 / Decimal(2).sqrt()
    print(f"endpoint ratio = {ratio:.12g}")
    print(f"per-layer factor = {factor:.8f}; 1/sqrt(2) = {reference:.8f}")
    print(f"relative excess = {100 * (factor / reference - 1):.5f}%")
```

<!-- out:DOC05-32 -->
```text
endpoint ratio = 0.0000582191780822
per-layer factor = 0.71444335; 1/sqrt(2) = 0.70710678
relative excess = 1.03755%
```

The string inputs preserve the stated decimal endpoints. `localcontext` limits the precision setting to this block. Dividing the log ratio by 29 finds the log of the per-step factor; exponentiating recovers the factor. The final line divides by the unrounded reference before converting the difference to percent.

**Problem 7 (hard: a proof and its use).** Prove that multiplying a matrix W by a real number c multiplies each of its singular values by `|c|`. Use it to predict, without sampling, the ratio of the mean singular values of equation (1) and equation (16) weight matrices at equal width n, and compare with the investigation above.

*Solution.*

- What is to be shown: the singular values of `cW` are `|c|` times those of W.
- What may be assumed: the singular values of a matrix A are the square roots of the eigenvalues of `AᵀA` (lesson 028).

1. `(cW)ᵀ(cW) = c²·WᵀW` (transpose of a scalar multiple; scalars commute with matrices).
2. If `WᵀW v = λ v`, then `c²WᵀW v = c²λ v`: the eigenvalues of `(cW)ᵀ(cW)` are `c²λ`, with the same eigenvectors.
3. Singular values: `√(c²λ) = |c|·√λ` (`√(c²) = |c|` for every real c).
4. A uniform law on `[−b, b]` is c times a uniform law on `[−1, 1]` with `c = b`, so a whole matrix of equation (1) entries is `(1/√n)/(√3/√n) = 1/√3` times a matrix of equation (16) entries drawn from the same uniform numbers.
5. So the singular values, and hence their mean, are in ratio `1/√3 ≈ 0.577`.
6. The investigation's W-alone values were about 0.490 and 0.849 (the same seed-0 underlying draws, scaled by `1/√3`: DOC05-25 resets `default_rng(0)` for each rule): `0.490/0.849 ≈ 0.577`. The same.

## Notebook

The companion notebook is [pqDOC05_initialization.ipynb](../../../notebooks/prereq_steps/pqDOC05_initialization.ipynb) (source of truth: `pqDOC05_initialization.py` in the same folder, in Jupytext percent format). It follows this tutorial's order: the product of gains, the exact 64-outcome variance sum, the uniform integral, the fan factors, the linear depth products, He's factor ½, the 30-layer measurement, the reverse pass and the investigation. Each code cell is preceded by what it does, a "Say it aloud" line and a "Predict first" prompt, and followed by "What to notice". Values you can change are marked `# <- edit me`: the gain, the widths, the depth, the weight scales, the activation and the seed. The notebook draws this tutorial's eight figures live from `code/prereq_steps/figures/fDOC05.py`, adds a depth plot that redraws for your own scales and activation, and ends with five "Try it" exercises, each with a worked answer cell that runs. Open it with `.venv/bin/jupyter lab notebooks/prereq_steps/pqDOC05_initialization.ipynb` from the repository root.

## Sources

The original layer's source checks, dated 2026-12-08, are recorded in `runs/prereq_steps_20261208/DOC05_sources_checked.md`. The second-review additions below give their own checked phrases and access date.

**Primary sources**

1. X. Glorot and Y. Bengio, "Understanding the difficulty of training deep feedforward neural networks", *Proceedings of the Thirteenth International Conference on Artificial Intelligence and Statistics (AISTATS)*, PMLR volume 9, 2010, pages 249–256. <https://proceedings.mlr.press/v9/glorot10a/glorot10a.pdf>. Accessed 2026-12-08. Section 2.3: equation (1), the "commonly used heuristic" `U[−1/√n, 1/√n]`; section 4.2.1 "Theoretical Considerations and a New Normalized Initialization": equations (2) to (16), the hypothesis sentence ("linear regime at the initialization", "initialized independently", equal input variances), the forward and backward conditions (10) and (11), the compromise (12), the weight-gradient remark after (14), `n Var[W] = 1/3` (15) and the normalized initialization (16); section 4.2.2: the Jacobian (17), the "around 0.8" and "0.5" average singular values, and the Figure 8 remark on weight gradients. Used in: the steps of sections 1, 2, 5 to 10, 12 to 14, the investigation, Problems 1, 4, 6, 7.
2. K. He, X. Zhang, S. Ren and J. Sun, "Delving Deep into Rectifiers: Surpassing Human-Level Performance on ImageNet Classification", arXiv:1502.01852, version 1, 6 February 2015. <https://arxiv.org/abs/1502.01852> (abstract page; full text read through the arXiv/alphaXiv text of v1). Accessed 2026-12-08. Section 2.2 "Initialization of Filter Weights for Rectifiers": the independence assumptions, equations (6) to (10) ("E[x_l²] ≠ Var[x_l] unless x_l has zero mean"; "E[x_l²] = ½ Var[y_{l−1}] when f is ReLU"; std `√(2/n_l)`), the backward case (11) to (14) ("f′(y_l) is zero or one, and their probabilities are equal"; "it is sufficient to use either Eqn.(14) or Eqn.(10) alone"), the "Discussions" paragraph (`β^L`), equation (15) for PReLU, the comparison with "Xavier" (std `1/√2^L`), Figure 3 (30-layer model, Xavier "completely stalls"), and the remark that "the derivation in [7] only considers the linear case". Used in: the steps of sections 1, 2, 3, 5, 7, 9, Problems 2 and 3.
3. PyTorch Contributors, *PyTorch documentation*, version 2.15, `torch.nn.init`. <https://docs.pytorch.org/docs/2.15/nn.init.html>. Accessed 2026-12-08. `xavier_uniform_(tensor, gain=1.0, generator=None)` with `a = gain × √(6/(fan_in + fan_out))`, "Also known as Glorot initialization"; `kaiming_uniform_(tensor, a=0, mode='fan_in', nonlinearity='leaky_relu', generator=None)` with `bound = gain × √(3/fan_mode)`; "Choosing 'fan_in' preserves the magnitude of the variance of the weights in the forward pass"; the `calculate_gain` table (ReLU √2, tanh 5/3, leaky ReLU `√(2/(1 + negative_slope²))`); the note to pass a transposed matrix for code that uses `x @ w`. The installed source (torch 2.15.0+cpu in `.venv`) of `_calculate_fan_in_and_fan_out` (`tensor.size(1)` is the input dimension), `xavier_uniform_` and `kaiming_uniform_` (`bound = math.sqrt(3.0) * std`) and `nn.Linear.reset_parameters` (`kaiming_uniform_(self.weight, a=math.sqrt(5))`) was read with `inspect.getsource`. Used in: the steps of sections 6, 7, 15, Problem 5.
4. NumPy Developers, *NumPy v2.5 Manual*, `numpy.var`. <https://numpy.org/doc/2.5/reference/generated/numpy.var.html>. Accessed 2026-12-08. "the divisor used in the calculation is N - ddof"; "By default ddof is zero". Used in: the step of section 3.
5. NumPy Developers, *NumPy v2.5 Manual*, `numpy.random.Generator.uniform`. <https://numpy.org/doc/2.5/reference/random/generated/numpy.random.Generator.uniform.html>. Accessed 2026-12-08. "Samples are uniformly distributed over the half-open interval [low, high)". Used in: every sampled uniform weight matrix.
6. NumPy Developers, *NumPy v2.5 Manual*, `numpy.linalg.svd`. <https://numpy.org/doc/2.5/reference/generated/numpy.linalg.svd.html>. Accessed 2026-12-08. Singular values "sorted in descending order"; `compute_uv` controls whether U and Vh are returned; with `full_matrices=True` they have shapes `(M, M)` and `(N, N)`. Used in: the step of section 13 and the investigation.
7. Python Software Foundation, *The Python Standard Library*, version 3.13, `statistics`. <https://docs.python.org/3.13/library/statistics.html>. Accessed 2026-12-08. `pvariance`: "Population variance of data"; `variance`: "Sample variance of data", "with Bessel's correction, also known as variance with N-1 degrees of freedom". Used in: the step of section 3.

8. NumPy Developers, *Random Generator*, NumPy v2.5 Manual. <https://numpy.org/doc/stable/reference/random/generator.html>. Opened 2026-12-08 in this repair pass: “Construct a new Generator with the default BitGenerator (PCG64).” Used for the PCG64 definition in section 2.
9. SymPy Developers, *Assumptions*. <https://docs.sympy.org/latest/guides/assumptions.html>. Opened 2026-12-08 in this repair pass: “represents a positive real number”. Used for the domain correction to the uniform integral in section 6.

10. PyTorch Contributors, *torch.var*, PyTorch 2.15 documentation. <https://docs.pytorch.org/docs/2.15/generated/torch.var.html>. Opened 2026-12-08 in this repair pass; the signature specifies `correction=1`. Used for the variance-divisor note in section 7.

11. PyTorch Contributors, *Dropout*, PyTorch 2.15 documentation. <https://docs.pytorch.org/docs/2.15/generated/torch.nn.Dropout.html>. Opened in this second-review repair, 2026-12-08. The outputs are “scaled by a factor of” `1/(1−p)` during training; during evaluation the module “computes an identity function.” Used for the mode distinction and second-moment calculation in section 15.

12. Python Software Foundation, *decimal*, Python 3.13 documentation. <https://docs.python.org/3.13/library/decimal.html>. Opened in this second-review repair, 2026-12-08. The `localcontext` description says it will “restore the previous context when exiting the with-statement.” Its string-construction examples and precision controls support Problem 6's decimal calculation.

**Secondary sources to expand with**

- A. Zhang, Z. C. Lipton, M. Li and A. J. Smola, *Dive into Deep Learning*, section 4.4.2.1 "Xavier Initialization". <https://d2l.ai/chapter_multilayer-perceptrons/numerical-stability-and-init.html>. Accessed 2026-12-08. The same forward and backward conditions (`n_in τ² = 1`, `n_out τ² = 1`) and the averaged compromise, with runnable code in several frameworks.
- Stanford CS231n, "Neural Networks Part 2: Setting up the Data and the Loss", section "Weight Initialization". <https://cs231n.github.io/neural-networks-2/>. Accessed 2026-12-08. A short practitioner's account: "normalize the variance of each neuron's output to 1 by scaling its weight vector by the square root of its fan-in", and He et al.'s `2.0/n` for ReLU.
- This repository's [Chapter 18](../../../tutorial/18_optimization_deep_dive.md), sections 18.5 and 18.8, for the same measurements on a Transformer and on a 30-layer ReLU stack with this repository's code.

**Unverified**

- Glorot and Bengio's measured "around 0.8" and "0.5" were made on their Shapeset data with their network widths; the investigation above rebuilds similar numbers at initialization with random inputs and does not reproduce their setting.
- The statement that residual connections and layer normalization keep this repository's Transformer's scale under control is supported by the cited chapters' measurements, not by a measurement made in this tutorial.
