# Adam: from weighted gradient histories to a reproducible update

<!-- steps-layer: 2026-12-08 -->

This walkthrough has a step-by-step layer added on 2026-12-08. The original text is unchanged. After each section there is a "Step by step" part that slows the section down: the paper's own words or equation (with its algorithm line, section or equation number), how to say each formula aloud, the questions to ask about it, the arithmetic by hand with one operation per step, the same calculation in Python explained line by line, and a picture. You will read Kingma and Ba's Algorithm 1 one line at a time and run its first three steps by hand on a one-parameter problem and on a two-parameter problem whose gradients differ by a factor of 1000; derive the bias correction and see step 1 with and without it; test the paper's step-size bound numerically and find exactly when it holds; watch Adam, gradient descent and momentum on a badly scaled bowl; find a case where epsilon matters; match `torch.optim.Adam` digit by digit for five steps; and compare Adam with an L2 penalty against AdamW. Run every snippet yourself and predict its output before you run it. Each snippet is a complete program: it runs alone in an empty folder, and it re-types the small pieces of [adam.py](adam.py) that it needs. The numbers in the layer avoid the ones used in [EXERCISES.md](EXERCISES.md), so the exercises stay unspoiled.

## Prerequisites

Work through derivatives, gradients, and gradient descent through lesson 046; finite sums and geometric sequences; and the distinction between an expectation and a particular observation. This tutorial defines the probability terms it uses. Implementation prerequisites are [NumPy ownership and numerical contracts](../../lessons/07_scientific_python/064_numpy_dtypes_ownership_and_numerical_contracts.md), the [manual dense model](../../research/neural_networks/arrays/README.md), and the [array reverse-mode tape](../../research/neural_networks/array_autodiff/README.md). [Document 01](../01_automatic_differentiation/README.md) explains how derivatives are obtained. This document explains how an optimizer uses them.

Read [SOURCE.md](SOURCE.md) for the exact paper version and [PROTOCOL.md](PROTOCOL.md) for the local experiment chosen before execution. A successful run of our small experiment is not evidence that all of the paper's empirical claims have been reproduced.

## Learning goals

By the end, derive a finite exponential moving average, remove the missing weight caused by zero initialization, and distinguish a second raw moment from a variance. Calculate Adam's first updates with a non-negligible epsilon. Explain why parameters alone cannot resume a run. Connect a gradient-producing array tape to an optimizer without differentiating through the optimizer. Read a small optimization comparison without turning it into a universal ranking.

## Mental model

The problem and the state Adam remembers

Let theta be a vector containing every trainable number in a model. A scalar loss f(theta) assigns a cost to those numbers. Its gradient g lists one partial derivative per parameter. Plain gradient descent makes the update `theta_new = theta_old - alpha*g`, where the positive number alpha is the learning rate. When the gradient is nonzero, the negative gradient gives a direction of local decrease for a smooth objective; sufficiently small positive steps decrease the loss. A zero gradient gives no movement under this rule. An arbitrary finite step need not decrease every objective at every iteration.

A stochastic gradient uses a random example or minibatch rather than necessarily the whole dataset. A minibatch is a subset used for one gradient evaluation. Our recreated training runs use the full four-row truth table every time, so their gradients are deterministic. They exercise the same Adam update mechanism without claiming to measure stochastic training behavior.

Adam keeps two histories per coordinate. The first remembers the signed gradient direction. The second remembers squared gradient magnitude. It normalizes the first by the square root of the second, with a positive stabilizer in the denominator. The histories change after each accepted gradient, so the next update depends on past inputs as well as the current one. [Kingma and Ba, Algorithm 1](https://arxiv.org/pdf/1412.6980v9).

Picture three columns next to every parameter: the parameter itself, a signed memory, and a nonnegative magnitude memory. There is also one shared step counter. These columns have different meanings; a small current gradient does not erase either memory immediately.

## Speaking the language

| Symbol or term | Read it aloud | Meaning |
| --- | --- | --- |
| theta_t | “theta at step t” | Parameters after t updates. |
| g_t | “g at step t” | Gradient evaluated at theta_(t-1). |
| m_t | “m at step t” | Moving average of signed gradients. |
| v_t | “v at step t” | Moving average of squared gradients. |
| beta^t | “beta to the power t” | A power, not multiplication by t. |
| mhat_t, vhat_t | “m hat” and “v hat” | Moments normalized to remove missing initial weight. |
| E[G] | “expected value of G” | Probability-weighted average across possible outcomes. |
| Raw moment | “moment about zero” | E[G] or E[G squared], before centering around the mean. |
| Variance | “expected squared deviation from the mean” | E[(G-E[G]) squared]. |
| Coordinatewise | “one coordinate at a time” | Multiplication, squaring, division, and square root act separately on each entry. |
| State | “information retained between calls” | Parameters, moments, step count, and update settings. |
| Hyperparameter | “a setting of the procedure” | Alpha, beta1, beta2, and epsilon here; it is not a learned parameter. |

An expectation does not require an infinite population to understand. If G is equally likely to be -2 or 2, E[G]=(-2+2)/2=0, while E[G squared]=(4+4)/2=4. Averaging first and then squaring gives zero instead. The order matters.

## Derive one exponential moving average

Start with a sequence a1,a2,... and choose beta in [0,1). Define r0=0 and

`r_t = beta*r_(t-1) + (1-beta)*a_t`.

For t=1, r1=(1-beta)*a1. For t=2, substitute the first expression:

`r2 = (1-beta)*(beta*a1 + a2)`.

For t=3, substitute again:

`r3 = (1-beta)*(beta^2*a1 + beta*a2 + a3)`.

The general expression is

`r_t = (1-beta) * sum_{i=1..t} beta^(t-i) * a_i`.

The newest observation has weight 1-beta, the previous one has an additional factor beta, and older observations have progressively more factors. This is why the word *exponential* appears: age is in an exponent. The total weight of observed values is the finite geometric sum

`(1-beta)*(1+beta+...+beta^(t-1)) = 1-beta^t`.

The remaining weight beta^t belongs to the initialized zero. Dividing by 1-beta^t makes the observed weights sum to one. At beta=0, the average is just the newest observation. As beta approaches one, old observations decay more slowly. The often-used scale 1/(1-beta) is a rough memory-length description, not an exact number of equally weighted observations. For 0<beta<1, the half-life of an individual weight is `log(1/2)/log(beta)` updates.

### Step by step: one exponential moving average, by hand and in Python

This part reads the paper's own form of the average, unrolls it by hand on four numbers with exact fractions, counts the weights, and then runs the same calculation two ways in Python.

**Say it aloud.** Kingma and Ba (Section 3, printed page 3, their Eq. 1) write the second-moment average as a sum over all past gradients:

`v_t = (1 − β₂) Σ_{i=1}^{t} β₂^{t−i} · g_i²`.

- Symbol by symbol: "v at step t equals one minus beta two, times the sum, for i from one to t, of beta two to the power t minus i, times g i squared."
- Each symbol: `t` is the current step number (1, 2, 3, …); `i` is the step at which an old gradient arrived; `g_i` is the gradient of step i (one number per coordinate); `β₂` ("beta two") is a fixed number in [0, 1); `t − i` is the **age** of gradient i, how many steps ago it arrived; `β₂^{t−i}` is β₂ multiplied by itself `t − i` times.
- By meaning: "today's average is a weighted sum of every squared gradient so far; a gradient that is k steps old gets the weight `(1 − β₂)β₂^k`."
- How not to say it: not "beta two times t minus i" (the `t − i` is an exponent), and not "the average of the last t gradients" (the weights are not equal).
- The original text writes the same thing for any sequence: `r_t = (1-beta) * sum_{i=1..t} beta^(t-i) * a_i`. With `a_i = g_i` it is the first moment m; with `a_i = g_i²` it is the second moment v.

**How to think about it.**

1. *What kind of object is r_t?* One number per coordinate, updated once per step. It needs only the previous r and the new a: the recursion `r_t = β r_{t−1} + (1 − β) a_t` stores no history.
2. *Why is the sum form the same thing?* Unrolling the recursion substitutes each earlier r into the next. The sum form is what the recursion computes; the recursion is how a program computes it cheaply.
3. *Where do the weights go?* Weight `(1 − β)β^k` to the value of age k. The weights of the t observed values add up to `1 − β^t`, less than 1. The rest, `β^t`, sits on the starting value r₀ = 0.
4. *What does β control?* How slowly old values fade. β = 0 keeps only the newest value; β close to 1 fades slowly.
5. *What would break it?* β = 1 (every update keeps r at 0 and ignores the data) or β outside [0, 1) (weights that grow with age or change sign).
6. *What is it NOT?* It is not the plain mean of the last few values, and it is not an estimate that is already correct at step 1: at step 1 it is `(1 − β) a₁`, a fraction of the first value.

**By hand, every step.** Take β = 1/2 and the values a₁ = 4, a₂ = 2, a₃ = 6, a₄ = 8, with r₀ = 0. (These are new numbers; the exercises use their own.)

1. `r₁ = β·r₀ + (1 − β)·a₁ = (1/2)·0 + (1/2)·4 = 0 + 2 = 2`.
2. `r₂ = (1/2)·r₁ + (1/2)·a₂ = (1/2)·2 + (1/2)·2 = 1 + 1 = 2`.
3. `r₃ = (1/2)·2 + (1/2)·6 = 1 + 3 = 4`.
4. `r₄ = (1/2)·4 + (1/2)·8 = 2 + 4 = 6`.
5. Now the sum form for t = 4: the ages are 3, 2, 1, 0 for a₁, a₂, a₃, a₄. Weights `(1/2)·(1/2)^age`: 1/16, 1/8, 1/4, 1/2.
6. `r₄ = (1/16)·4 + (1/8)·2 + (1/4)·6 + (1/2)·8 = 1/4 + 1/4 + 3/2 + 4 = 6`. The same as step 4.
7. Total weight on observed values: `1/16 + 1/8 + 1/4 + 1/2 = 1/16 + 2/16 + 4/16 + 8/16 = 15/16`.
8. Check with the formula `1 − β^t = 1 − (1/2)⁴ = 1 − 1/16 = 15/16`. The same.
9. The missing weight `β⁴ = 1/16` belongs to r₀ = 0, which contributes `(1/16)·0 = 0` to the sum. That is why r₄ is smaller than a fair weighted average of the data.
10. Divide by the observed weight: `r₄ / (15/16) = 6 · 16/15 = 96/15 = 32/5 = 6.4`. Now the weights `(1/15, 2/15, 4/15, 8/15)` add up to 1, and 6.4 is a proper weighted average of 4, 2, 6, 8.

The geometric sum, slowed down: let `S = 1 + β + … + β^{t−1}`. Then `βS = β + β² + … + β^t`. Subtract: `S − βS = 1 − β^t` (every middle term cancels). So `S(1 − β) = 1 − β^t`, and the observed weights `(1 − β)S` add up to `1 − β^t`.

**By hand, every step.** The half-life of one weight. A weight halves after k more steps when `β^k = 1/2`. Take logarithms: `k ln β = ln(1/2)`, so `k = ln(1/2)/ln β`. For β = 0.9: `ln 0.5 ≈ −0.693147`, `ln 0.9 ≈ −0.105361` (six decimal places). Using the unrounded logs gives `k ≈ 6.58` steps (two decimal places). For β = 0.999: `ln 0.999 ≈ −0.0010005` (five significant figures), and `k ≈ 692.8` steps (one decimal place). Compare the "memory length" `1/(1 − β)`: 10 steps and 1000 steps. The two descriptions differ (6.58 against 10), which is why the original calls `1/(1 − β)` "a rough memory-length description".

**In Python, line by line.** The recursion and the sum form, with exact fractions, then the half-lives.

<!-- run:DOC02-01 -->
```python
import math
from fractions import Fraction

beta = Fraction(1, 2)
values = [4, 2, 6, 8]

r = Fraction(0)                                   # r_0 = 0
for t, a in enumerate(values, start=1):
    r = beta * r + (1 - beta) * a                 # the recursion
    print(f"r_{t} = {r}")

t = len(values)
weights = [(1 - beta) * beta ** (t - i) for i in range(1, t + 1)]
print("weights by age 3, 2, 1, 0:", [str(w) for w in weights])
print("sum form:", sum(w * a for w, a in zip(weights, values)))
print("observed weight:", sum(weights), "  1 - beta^t:", 1 - beta ** t)
print("normalized average:", r / (1 - beta ** t))

for b in (0.9, 0.99, 0.999):
    print(f"beta = {b}: half-life {math.log(0.5) / math.log(b):.2f} steps, 1/(1-beta) = {1 / (1 - b):.0f}")
```

<!-- out:DOC02-01 -->
```text
r_1 = 2
r_2 = 2
r_3 = 4
r_4 = 6
weights by age 3, 2, 1, 0: ['1/16', '1/8', '1/4', '1/2']
sum form: 6
observed weight: 15/16   1 - beta^t: 15/16
normalized average: 32/5
beta = 0.9: half-life 6.58 steps, 1/(1-beta) = 10
beta = 0.99: half-life 68.97 steps, 1/(1-beta) = 100
beta = 0.999: half-life 692.80 steps, 1/(1-beta) = 1000
```

- Line 1 imports `math` for the logarithm; line 2 imports `Fraction`, which keeps exact ratios of integers, so 1/16 stays 1/16 instead of becoming a decimal.
- Line 4 makes β the exact fraction 1/2; line 5 lists the four values.
- Line 7 sets `r₀ = 0` as a fraction.
- Line 8: `enumerate(values, start=1)` yields pairs (1, 4), (2, 2), (3, 6), (4, 8), so `t` is the step number and `a` the value.
- Line 9 is the recursion, one line.
- Line 12: `len(values)` is 4. Line 13 builds the weight list: for `i` from 1 to 4 the weight is `(1 − β)·β^(t−i)`. `range(1, t + 1)` gives 1, 2, 3, 4.
- Line 14 prints the weights as strings (`str(w)` shows `1/16`, not `Fraction(1, 16)`).
- Line 15: `zip(weights, values)` pairs each weight with its value; the sum of products is the sum form.
- Line 16 compares the total observed weight with `1 − β^t`. Line 17 divides by it.
- Lines 19 and 20 print the half-life `ln(1/2)/ln β` and the memory length `1/(1 − β)` for three common betas.

Read the output against the hand steps: r₁ to r₄ are 2, 2, 4, 6; the sum form gives 6; both weight totals are 15/16; the normalized average is 32/5.

**Picture.**

![Two panels. Left: bar chart of the weight each past value receives at step t = 20 with beta = 0.9, by age 0 to 19; the bars shrink geometrically from 0.1; a separate grey bar labelled "r0 = 0" has height 0.9 to the 20th power, about 0.12. Right: the observed weight 1 − beta^t against t from 1 to 60 for beta = 0.5, 0.9 and 0.99; the beta = 0.99 curve is still far below 1 at t = 60.](../../figures/DOC02_ema_weights.png)

Left panel: at step 20 with β = 0.9 the newest value gets weight 0.1, the one before 0.09, then 0.081, and so on; the grey bar is the weight still sitting on the starting zero, `0.9²⁰ ≈ 0.12`. Right panel: the total weight on real data, `1 − β^t`. With β = 0.5 it reaches 0.99 after 7 steps; with β = 0.9 after 44 steps; with β = 0.99 it is only 0.45 after 60 steps. Conclude: the larger β, the longer the average stays short of the data's scale, and the longer the correction of the next section matters.

**Common mistake.** Swapping the two weights: writing `r = (1 − β)·r + β·a` instead of `r = β·r + (1 − β)·a`. With β = 0.9 the swapped version keeps 10 percent of the old average and takes 90 percent of the new value, so it barely averages at all. A second mistake is to correct by dividing by t (as for a plain mean) instead of by `1 − β^t`.

<!-- run:DOC02-02 -->
```python
values = [1.0, 1.0, 1.0, 9.0, 1.0, 1.0]      # one outlier at step 4
beta = 0.9
right = swapped = 0.0
for t, a in enumerate(values, start=1):
    right = beta * right + (1 - beta) * a
    swapped = (1 - beta) * swapped + beta * a
    print(f"t={t}: a={a}  right={right:.4f}  corrected={right / (1 - beta ** t):.4f}  "
          f"divided by t={right / t:.4f}  swapped={swapped:.4f}")
```

<!-- out:DOC02-02 -->
```text
t=1: a=1.0  right=0.1000  corrected=1.0000  divided by t=0.1000  swapped=0.9000
t=2: a=1.0  right=0.1900  corrected=1.0000  divided by t=0.0950  swapped=0.9900
t=3: a=1.0  right=0.2710  corrected=1.0000  divided by t=0.0903  swapped=0.9990
t=4: a=9.0  right=1.1439  corrected=3.3263  divided by t=0.2860  swapped=8.1999
t=5: a=1.0  right=1.1295  corrected=2.7582  divided by t=0.2259  swapped=1.7200
t=6: a=1.0  right=1.1166  corrected=2.3830  divided by t=0.1861  swapped=1.0720
```

Read the output. With the right weights, the outlier 9 at step 4 moves the corrected average from 1 to about 3.3 and then it fades: the average remembers it. The swapped version jumps to about 8.2 at step 4 and is back near 1.7 at step 5: it follows the newest value. Dividing by t gives numbers that shrink toward zero even though every value except one is 1 (at t = 3 it shows 0.0903 instead of 1). How to notice: feed a constant sequence. A correct, corrected average returns that constant exactly at every step; both mistakes do not.

**Why a researcher cares.** Exponential moving averages appear across machine learning beyond Adam: the momentum buffer of SGD in [Chapter 18, section 18.3 (b)](../../../tutorial/18_optimization_deep_dive.md), smoothed loss curves, the running statistics of batch normalization, and averaged ("EMA") model weights used for evaluation. Each time, you need the same three facts: the weight by age, the missing weight `β^t` at the start, and the memory scale. Chapter 18's table in section 18.3 (f) shows how β₂ = 0.98 against 0.999 changes the window from about 50 to about 1000 steps.

## Bias correction: what it does and does not assume

For Adam, substitute a_i=g_i in one average and a_i=g_i squared in another. Initialize both at zero:

`m_t = beta1*m_(t-1) + (1-beta1)*g_t`

`v_t = beta2*v_(t-1) + (1-beta2)*(g_t*g_t)`.

Suppose a coordinate's random gradients have the same finite first moment mu at every time: E[g_i]=mu. Taking expectations in the explicit weighted sum gives `E[m_t]=mu*(1-beta1^t)`. Linearity of expectation is enough; independence between times is not needed for this identity. Then `mhat_t=m_t/(1-beta1^t)` has expectation mu.

Separately suppose all gradients have the same finite second raw moment nu: E[g_i squared]=nu. Then `E[v_t]=nu*(1-beta2^t)` and `vhat_t=v_t/(1-beta2^t)` has expectation nu. These stationary-moment assumptions are the conditions behind this unbiasedness statement. For a deterministic constant gradient c, the corrected moments equal c and c squared directly, without probability.

During optimization, parameters and gradient distributions change. Dividing by the missing weight still forms a normalized weighted history, but it does not make old gradients describe today's distribution perfectly. Nor does it make the nonlinear ratio `mhat/sqrt(vhat)` an unbiased estimate of a corresponding population ratio. In general, the expectation of a ratio is not the ratio of expectations. The zero-initialization correction in [the paper's Section 3](https://arxiv.org/pdf/1412.6980v9) should be read with these distinctions in mind.

### Step by step: the bias correction, derived and then switched off

This part follows the paper's derivation of the correction factor equation by equation, names the one assumption it uses, computes step 1 with and without the correction, checks the expectation by simulation, and shows what the correction does not fix.

**Say it aloud.** Kingma and Ba (Section 3, printed page 3) take expectations of their Eq. (1) and arrive at their Eq. (4):

`E[v_t] = E[g_t²] · (1 − β₂^t) + ζ`,

"where ζ = 0 if the true second moment E[g_i²] is stationary". In Algorithm 1 (printed page 2) the corrected moments are the lines `m̂_t ← m_t/(1 − β₁^t)` ("Compute bias-corrected first moment estimate") and `v̂_t ← v_t/(1 − β₂^t)`.

- Symbol by symbol: "the expected value of v at step t equals the expected value of g t squared, times one minus beta two to the t, plus zeta."
- Each symbol: `E[·]` is the expected value, the probability-weighted average over all the gradients the random batches could have produced; `g_t²` is the gradient squared, coordinate by coordinate; `β₂^t` is β₂ to the power t; `ζ` ("zeta") is an error term that collects the effect of the gradient distribution changing over time; **stationary** means "the same at every step".
- By meaning: "if the squared gradient has the same average at every step, the moving average v is, on average, that true value shrunk by the factor `1 − β₂^t`; so divide by that factor."
- How not to say it: not "one minus beta two times t" (it is a power); not "the correction makes v exact" (it makes v correct *on average*, under an assumption).
- The paper adds (printed page 3): "the derivation for the first moment estimate is completely analogous". The original text above does exactly that analogous derivation for m.

**How to think about it.**

1. *What is biased, and toward what?* m and v start at zero, so early on they carry the weight `β^t` on that zero (the previous part). They are pulled toward zero: "biased towards zero", in the paper's words (Section 2, printed page 2).
2. *What makes the fix exact?* Linearity of expectation (the expectation of a weighted sum is the weighted sum of expectations) plus the assumption that every `E[g_i]` (or `E[g_i²]`) is the same number. No independence between steps is needed.
3. *What does the fix not do?* It does not make the ratio `m̂/√v̂` unbiased; it does not make a changing distribution stationary (ζ stays); it does not change anything once `β^t` is negligible.
4. *When does it matter most?* At small t and for β close to 1. With β₂ = 0.999, `1 − β₂^t` is 0.001 at t = 1 and still only 0.095 at t = 100.
5. *What would break it?* Using the wrong t (the correction must use the count of gradients already averaged, starting at 1), or t = 0 (division by zero).
6. *What is it NOT?* It is not a learning-rate warmup, although both change the early steps.

**By hand, every step.** The derivation of `E[v_t]`, one rule per line.

1. Start from the sum form (the paper's Eq. 1): `v_t = (1 − β₂) Σ_{i=1}^{t} β₂^{t−i} g_i²`.
2. Take the expected value of both sides: `E[v_t] = E[(1 − β₂) Σ β₂^{t−i} g_i²]` (the paper's Eq. 2).
3. Linearity: constants come out and the expectation of a sum is the sum of expectations: `E[v_t] = (1 − β₂) Σ β₂^{t−i} E[g_i²]`.
4. Assume stationarity: `E[g_i²] = ν` ("nu") for every i. Then `E[v_t] = ν (1 − β₂) Σ_{i=1}^{t} β₂^{t−i}` (the paper's Eq. 3 with ζ = 0).
5. The sum `Σ_{i=1}^{t} β₂^{t−i} = 1 + β₂ + … + β₂^{t−1} = (1 − β₂^t)/(1 − β₂)` (the geometric sum of the previous part).
6. Multiply: `(1 − β₂) · (1 − β₂^t)/(1 − β₂) = 1 − β₂^t`. So `E[v_t] = ν (1 − β₂^t)` (the paper's Eq. 4 with ζ = 0).
7. Divide by the known number `1 − β₂^t`, which is positive for t ≥ 1: `E[v_t/(1 − β₂^t)] = ν`. That is, `E[v̂_t] = ν`.
8. Where the assumption was used: only in step 4. Without it, the expectation remains `(1 − β₂) Σ_{i=1}^{t} β₂^{t−i} E[g_i²]`, a weighted sum with total weight `1 − β₂^t`. Subtracting `E[g_t²](1 − β₂^t)` gives `ζ = (1 − β₂) Σ_{i=1}^{t} β₂^{t−i}(E[g_i²] − E[g_t²])`. Constant second moments make ζ zero. They are sufficient, not necessary: at t = 3, β₂ = 1/2 and second moments (3, 0, 1), `ζ = (1/8)(3 − 1) + (1/4)(0 − 1) + (1/2)(1 − 1) = 0`.

**By hand, every step.** Step 1 with and without the correction. Use the paper's defaults α = 0.001, β₁ = 0.9, β₂ = 0.999, ε = 10⁻⁸, and a gradient g₁ = 0.4.

1. `m₁ = 0.9·0 + 0.1·0.4 = 0.04`.
2. `v₁ = 0.999·0 + 0.001·0.4² = 0.001·0.16 = 0.00016`.
3. Without correction: `√v₁ = √0.00016 ≈ 0.0126491`. The step is `α·m₁/(√v₁ + ε) = 0.001·0.04/(√0.00016 + 10⁻⁸) ≈ 0.00316228` (six significant figures, computed before rounding the root). More than three times α.
4. If ε = 0 and g > 0, the ratio is independent of g: `m₁/√v₁ = (1 − β₁)g/(√(1 − β₂)·|g|) = 0.1/√0.001 ≈ 3.16228` (six significant figures).
5. With correction: `m̂₁ = 0.04/(1 − 0.9) = 0.04/0.1 = 0.4`; `v̂₁ = 0.00016/(1 − 0.999) = 0.00016/0.001 = 0.16`.
6. `√v̂₁ = 0.4`. Step `= 0.001 · 0.4/(0.4 + 10⁻⁸) ≈ 0.001 · 0.999999975` (nine decimal places for the ratio). It is slightly smaller than α because ε is positive.
7. Why: at t = 1 the corrected moments are `m̂₁ = g₁` and `v̂₁ = g₁²` for any g₁, so the step is `α·g₁/(|g₁| + ε)`.

The paper itself names this danger (Section 3, printed page 3): for small `1 − β₂` "a lack of initialisation bias correction would lead to initial steps that are much larger."

**In Python, line by line.** Five steps with one constant gradient, with and without the correction.

<!-- run:DOC02-03 -->
```python
import math

alpha, beta1, beta2, eps = 0.001, 0.9, 0.999, 1e-8     # the paper's defaults
g = 0.4                                                 # one constant gradient, used at every step
m = v = 0.0
print(" t   m_t        v_t          step/alpha uncorrected   step/alpha corrected")
for t in range(1, 6):
    m = beta1 * m + (1 - beta1) * g
    v = beta2 * v + (1 - beta2) * g * g
    raw = alpha * m / (math.sqrt(v) + eps)
    mhat, vhat = m / (1 - beta1 ** t), v / (1 - beta2 ** t)
    fixed = alpha * mhat / (math.sqrt(vhat) + eps)
    print(f"{t:2d}  {m:.6f}  {v:.9f}  {raw / alpha:22.6f}  {fixed / alpha:20.9f}")
print("limit of the uncorrected ratio at t = 1:", (1 - beta1) / math.sqrt(1 - beta2))
```

<!-- out:DOC02-03 -->
```text
 t   m_t        v_t          step/alpha uncorrected   step/alpha corrected
 1  0.040000  0.000160000                3.162275           0.999999975
 2  0.076000  0.000319840                4.249589           0.999999975
 3  0.108400  0.000479520                4.950233           0.999999975
 4  0.137560  0.000639041                5.441614           0.999999975
 5  0.163804  0.000798402                5.797138           0.999999975
limit of the uncorrected ratio at t = 1: 3.1622776601683773
```

- Line 3 sets the four hyperparameters on one line (tuple unpacking: the four names receive the four values in order).
- Line 4 fixes the gradient at 0.4 for every step, so the right answer for both averages is known: mean 0.4, second raw moment 0.16.
- Line 5 sets both moments to zero (`m = v = 0.0` gives both names the same starting value).
- Lines 8 and 9 are Algorithm 1's two moment lines. Line 10 is the uncorrected step. Line 11 computes both corrected moments. Line 12 is the corrected step.
- Line 13 prints each step divided by α, so 1.0 means "a step of exactly α".
- Line 14 prints the t = 1 ratio from the formula of hand step 4.

Read the output: the uncorrected step is 3.16 times α at t = 1 and grows to 5.8 times α by t = 5 (the uncorrected m catches up with its target faster than the uncorrected v does, since β₁ < β₂). The corrected step is 0.999999975 α at every step: for a constant gradient, the corrected update is the same at every step.

**In Python, line by line.** The standard deviation is `σ = √Var(G)` ("sigma"), so the variance is σ². A normal, or Gaussian, distribution is the symmetric bell-shaped distribution specified by its mean μ and standard deviation σ. `rng.normal(mu, sigma, ...)` samples that distribution [from docs: NumPy Generator.normal](https://numpy.org/doc/stable/reference/random/generated/numpy.random.Generator.normal.html). The expectation itself, by simulation: 200 000 independent runs of random gradients with mean μ = 1 and standard deviation σ = 2, so `E[g] = 1` and `E[g²] = μ² + σ² = 5`.

<!-- run:DOC02-04 -->
```python
import numpy as np

rng = np.random.default_rng(0)
beta1, beta2 = 0.9, 0.99
mu, sigma = 1.0, 2.0                       # each gradient: mean 1, standard deviation 2
runs, steps = 200_000, 10
g = rng.normal(mu, sigma, size=(runs, steps))
m = np.zeros(runs)
v = np.zeros(runs)
print(" t   mean m_t   mu(1-b1^t)   mean v_t   nu(1-b2^t)   mean mhat   mean vhat")
nu = mu ** 2 + sigma ** 2                  # second raw moment E[g^2] = mu^2 + sigma^2 = 5
for t in range(1, steps + 1):
    m = beta1 * m + (1 - beta1) * g[:, t - 1]
    v = beta2 * v + (1 - beta2) * g[:, t - 1] ** 2
    if t in (1, 2, 5, 10):
        print(f"{t:2d}  {m.mean():9.4f}  {mu * (1 - beta1 ** t):11.4f}  {v.mean():9.4f}  "
              f"{nu * (1 - beta2 ** t):11.4f}  {(m / (1 - beta1 ** t)).mean():10.4f}  "
              f"{(v / (1 - beta2 ** t)).mean():10.4f}")
```

<!-- out:DOC02-04 -->
```text
 t   mean m_t   mu(1-b1^t)   mean v_t   nu(1-b2^t)   mean mhat   mean vhat
 1     0.1000       0.1000     0.0500       0.0500      0.9999      4.9987
 2     0.1895       0.1900     0.0994       0.0995      0.9975      4.9973
 5     0.4098       0.4095     0.2452       0.2450      1.0007      5.0038
10     0.6529       0.6513     0.4783       0.4781      1.0024      5.0022
```

- Line 3: `default_rng(0)` makes a random-number generator with seed 0, so every run prints the same numbers.
- Line 7 draws a table of normal random numbers, one row per run and one column per step: `size=(runs, steps)` is 200 000 rows by 10 columns.
- Lines 8 and 9: one m and one v per run, as arrays of zeros.
- Line 11: for a random G, `E[G²] = Var(G) + (E[G])² = 4 + 1 = 5` (the next part derives this identity).
- Lines 13 and 14 update all 200 000 runs at once: `g[:, t - 1]` is column t − 1, the gradients of step t in every run.
- Line 15 prints only at steps 1, 2, 5 and 10. `.mean()` averages over the runs, which estimates the expectation.

Read the output: the mean of m_t sits on `μ(1 − β₁^t)` (0.1000 against 0.1000 at t = 1, 0.6529 against 0.6513 at t = 10) and the mean of v_t on `ν(1 − β₂^t)`; after division, the mean of m̂ is about 1 and of v̂ about 5 at every t. The small differences in the third decimal are simulation noise from a finite number of runs, not bias.

**Picture.**

![Two panels for a constant gradient 0.4 with beta1 = 0.9 and beta2 = 0.999, steps 1 to 200 on the horizontal axis. Left: m_t over 0.4 rises from 0.1 toward 1, while v_t over 0.16 rises slowly; corrected m-hat over 0.4 and v-hat over 0.16 are flat at 1. Right: the step divided by alpha, uncorrected (rising from 3.16 to a peak of about 6.6 near step 12 and then falling slowly) and corrected (a flat line just below 1 because ε is positive).](../../figures/DOC02_bias_correction.png)

Left panel: both raw moments, divided by their true values (0.4 and 0.16) so 1.0 means "correct"; m reaches 0.9 of its target after 22 steps, v after 2302, far beyond the plot; the corrected versions are 1 from the first step. Right panel: the step size. Uncorrected, it starts at 3.16α, rises to a peak of about 6.6α at step 12, and decays toward α over thousands of steps; corrected, it is approximately α throughout (the ratio is about 0.999999975). Conclude: without the correction, the early steps are several times larger than α, exactly where the parameters are furthest from a good value and the moment estimates are least reliable.

**Common mistake.** Getting t wrong: using the count before it is incremented (t = 0 at the first step, so `1 − β^0 = 0` and the division fails) or restarting t at 1 after loading a saved state (the correction then rescales well-established moments as if they were new).

<!-- run:DOC02-05 -->
```python
beta1 = 0.9
m = 0.0
try:
    t = 0                                   # bug: counter not yet incremented
    m = beta1 * m + (1 - beta1) * 0.4
    print(m / (1 - beta1 ** t))
except ZeroDivisionError as error:
    print("t = 0:", type(error).__name__, error)

# A run resumed after 50 steps of the constant gradient 0.4, with t wrongly reset to 1:
m = 0.4 * (1 - beta1 ** 50)                 # the true m_50 for a constant gradient
print("correct t = 51:", (beta1 * m + 0.1 * 0.4) / (1 - beta1 ** 51))
print("reset   t = 1: ", (beta1 * m + 0.1 * 0.4) / (1 - beta1 ** 1))
```

<!-- out:DOC02-05 -->
```text
t = 0: ZeroDivisionError float division by zero
correct t = 51: 0.4000000000000001
reset   t = 1:  3.9814464092536492
```

Read the output: at t = 0 the division raises `ZeroDivisionError` (`0.9 ** 0` is 1, so the denominator is 0). The `except` block catches it and prints the message. Execution then continues to the correct-counter and reset-counter calculations. The reset counter is harder to detect because it raises no exception: it divides an m that already holds almost all of its weight by 0.1, giving m̂ ≈ 3.98 instead of 0.4, a first-moment estimate almost ten times too large. How to notice: save and restore t with the moments (the original's state contract does, in `state_dict`), and test that a constant gradient gives m̂ equal to that constant at every step, before and after a reload.

**Why a researcher cares.** The correction is why PyTorch's `torch.optim.Adam` keeps a `step` count per parameter in its state, and why resuming a run needs that count (the original's section on the training loop). It also explains a practical recipe: [Chapter 18, section 18.3 (d)](../../../tutorial/18_optimization_deep_dive.md) shows that without it the first step with β₂ = 0.999 would be about 3α, the factor computed above; and [the line-by-line lesson 6, section 6.9](../../../tutorial/00_transformer_line_by_line_6_loss_schedule_training_step.md) computes the same first steps with the Transformer paper's β₂ = 0.98, where the uncorrected factor is 0.707. When a paper proposes a new moving-average optimizer, ask: does it start from zero, and does it correct for that?

## Second raw moment is not variance

For a random scalar G with finite second moment, write mu=E[G]. Expanding the square shows

`Var(G)=E[(G-mu)^2]=E[G^2]-mu^2`.

For a constant gradient 2, the mean is 2, the second raw moment is 4, and the variance is 0. Adam's denominator uses the square root of a second raw moment, so a persistent nonzero gradient still has nonzero magnitude. Replacing it with a centered variance changes the optimizer.

Even `vhat-mhat*mhat` is not automatically a valid variance estimate: the two histories may have different weights because beta1 and beta2 differ. That subtraction can be negative. We never center v and never silently take an absolute value to hide a negative result. The restored-state contract requires v to be nonnegative.

### Step by step: the second raw moment, the variance, and why Adam uses the first

This part reads what the paper calls v, proves the identity that links the two quantities, computes both for two small random variables, and shows what happens to Adam's step if the variance is used instead.

**Say it aloud.** Kingma and Ba (Section 3, printed page 3) say they "wish to estimate its second raw moment (uncentered variance)", and Algorithm 1 labels its v line "Update biased second raw moment estimate". The original text proves

`Var(G) = E[(G − μ)²] = E[G²] − μ²`.

- Symbol by symbol: "the variance of G equals the expected value of G minus mu, squared, which equals the expected value of G squared, minus mu squared."
- Each symbol: G is a random number (here: one coordinate of the gradient of a random batch); `μ = E[G]` ("mu") is its mean; `E[G²]` is the **second raw moment**, the average of the square, measured from zero; `Var(G)` is the **variance**, the average squared distance from the mean, measured from μ.
- By meaning: "the average of the square is the spread around the mean plus the square of the mean."
- How not to say it: not "the variance of g" for v. The paper's own parenthesis "(uncentered variance)" is a name for the raw moment, not a variance.
- The paper calls the ratio `m̂_t/√v̂_t` "the signal-to-noise ratio (SNR)", "with a slight abuse of terminology" (Section 2.1, printed page 2). The abuse is exactly this: the denominator is the root of a raw moment, not a standard deviation.

**How to think about it.**

1. *What does each quantity measure?* `E[G²]` measures how large G is, sign ignored. `Var(G)` measures how much G varies. A constant has a large raw moment and zero variance.
2. *Why does Adam want the raw moment?* The population ratio is between −1 and 1 when the raw second moment is positive, and equals ±1 for a steady nonzero gradient with ε omitted: `|E[G]| ≤ √E[G²]` always (because `E[G²] − μ² = Var(G) ≥ 0`).
3. *What would the variance do?* For a steady gradient it is zero, so the denominator would be ε alone and the step would explode.
4. *What would break the identity?* Nothing, as long as `E[G²]` is finite; it is pure algebra plus linearity.
5. *What is it NOT?* `v̂ − m̂²` is not a variance estimate in general (the original explains why: different betas give different weights), and rounding can perturb the subtraction. The constant-gradient snippet below shows zero and small positive residues, not a negative result. Different history weights can also make this subtraction negative in exact arithmetic.

**By hand, every step.** The identity, one rule per line, with `μ = E[G]`.

1. Expand the square: `(G − μ)² = G² − 2μG + μ²`.
2. Take expectations: `E[(G − μ)²] = E[G² − 2μG + μ²]`.
3. Linearity (μ is a constant number): `= E[G²] − 2μE[G] + μ²`.
4. Substitute `E[G] = μ`: `= E[G²] − 2μ² + μ²`.
5. Collect: `= E[G²] − μ²`.

**By hand, every step.** Two random variables. (New numbers; Exercise 3 uses its own.)

1. G equally likely to be 1 or 3. `E[G] = (1 + 3)/2 = 2`.
2. `E[G²] = (1² + 3²)/2 = (1 + 9)/2 = 5`.
3. `Var(G) = E[G²] − μ² = 5 − 2² = 5 − 4 = 1`. Check directly: `((1 − 2)² + (3 − 2)²)/2 = (1 + 1)/2 = 1`. The same.
4. `√E[G²] = √5 ≈ 2.236`, so the population ratio is `E[G]/√E[G²] = 2/√5 ≈ 0.894` (three decimal places). It approximates Adam's step divided by α when m̂ and v̂ approximate these population moments and ε is negligible.
5. Now G always 2: `E[G] = 2`, `E[G²] = 4`, `Var(G) = 4 − 4 = 0`. The population ratio is `2/√4 = 1`. For this constant history, the corrected moments equal the population moments, so Adam takes a full step α if ε = 0.
6. With the variance in the denominator instead: `2/(√0 + ε) = 2/10⁻⁸ = 2 × 10⁸`. With α = 0.001 that is a step of 200 000.

**In Python, line by line.** SymPy confirms the identity for a general two-point variable; then the two examples.

<!-- run:DOC02-06 -->
```python
import sympy as sp

a, b = sp.symbols("a b", real=True)
p = sp.Rational(1, 2)                           # each of the two values with probability 1/2
mean = p * a + p * b
raw = p * a**2 + p * b**2                       # second raw moment E[G^2]
centered = p * (a - mean)**2 + p * (b - mean)**2
print("E[(G-mu)^2] - (E[G^2] - mu^2) simplifies to:", sp.simplify(centered - (raw - mean**2)))
print("variance of a two-point variable:", sp.factor(centered))
for values in [(1, 3), (2, 2)]:
    sub = {a: values[0], b: values[1]}
    m, r, c = mean.subs(sub), raw.subs(sub), centered.subs(sub)
    print(f"G in {values}: E[G] = {m}, E[G^2] = {r}, Var = {c}, E[G]/sqrt(E[G^2]) = {sp.N(m / sp.sqrt(r), 6)}")
```

<!-- out:DOC02-06 -->
```text
E[(G-mu)^2] - (E[G^2] - mu^2) simplifies to: 0
variance of a two-point variable: (a - b)**2/4
G in (1, 3): E[G] = 2, E[G^2] = 5, Var = 1, E[G]/sqrt(E[G^2]) = 0.894427
G in (2, 2): E[G] = 2, E[G^2] = 4, Var = 0, E[G]/sqrt(E[G^2]) = 1.00000
```

- Line 3 makes two SymPy symbols, the two possible values of G; `real=True` tells SymPy they are real numbers.
- Line 4 is the exact probability 1/2. Lines 5 to 7 write the mean, the raw moment and the centered moment as formulas in a and b.
- Line 8 asks SymPy to simplify the difference between the two sides of the identity; it prints 0.
- Line 9 factors the variance: for two equally likely values it is `(a − b)²/4`, a quarter of the squared gap.
- Lines 10 to 13 substitute the two examples: `subs` replaces symbols by numbers; `sp.N(…, 6)` gives a decimal to 6 significant digits.

**Picture.**

![Bar chart for three gradient distributions: always 2; 1 or 3; −1 or 5. For each, three bars: the mean, the root of the second raw moment, and the standard deviation. Below each group, the ratio mean over root raw moment: 1.00, 0.89, 0.55.](../../figures/DOC02_moment_vs_variance.png)

Each group is one gradient distribution with mean 2 and increasing spread. The middle bar of each group, `√E[G²]`, is never smaller than the first, `|E[G]|`, so the ratio printed below is at most 1. The third bar, the standard deviation, is zero for the steady gradient: dividing by it would be dividing by zero. For a fixed nonzero mean μ, increasing the variance enlarges the denominator of `|μ|/√(μ² + Var(G))`, so this population ratio decreases (1.00, 0.89, 0.55, rounded to two decimal places). This helps interpret Adam when its moment estimates approximate the population moments and ε is negligible. It does not order individual steps. At step 1 with ε = 0, both G always 2 and G equally likely 1 or 3 give `m̂₁/√v̂₁ = g₁/|g₁| = 1` for every possible draw, despite their different population ratios.

**Common mistake.** Centering the second moment: using `√(v̂ − m̂²)` in the denominator because "Adam divides by the standard deviation". The snippet uses a steady gradient 2 and the paper's defaults.

<!-- run:DOC02-07 -->
```python
import math

alpha, beta1, beta2, eps = 0.001, 0.9, 0.999, 1e-8
m = v = 0.0
for t in range(1, 4):
    g = 2.0                                          # a steady gradient of 2
    m = beta1 * m + (1 - beta1) * g
    v = beta2 * v + (1 - beta2) * g * g
    mhat, vhat = m / (1 - beta1 ** t), v / (1 - beta2 ** t)
    centered = vhat - mhat * mhat                    # the bug: a "variance" instead of a raw moment
    print(f"t={t}: mhat={mhat!r} vhat={vhat!r} vhat-mhat^2={centered!r}")
    print(f"      Adam step {alpha * mhat / (math.sqrt(vhat) + eps):.6g}   "
          f"centered step {alpha * mhat / (math.sqrt(max(centered, 0.0)) + eps):.6g}")
```

<!-- out:DOC02-07 -->
```text
t=1: mhat=2.0 vhat=4.0 vhat-mhat^2=0.0
      Adam step 0.001   centered step 200000
t=2: mhat=2.0 vhat=4.000000000000057 vhat-mhat^2=5.684341886080802e-14
      Adam step 0.001   centered step 8050.93
t=3: mhat=2.0 vhat=4.000000000000004 vhat-mhat^2=4.440892098500626e-15
      Adam step 0.001   centered step 26096
```

Read the output. Adam's step is approximately 0.001 (approximately α) at every step. The centered version is 200 000 at t = 1 and then a few thousand to tens of thousands, set by rounding noise: `v̂` comes out as 4.000000000000057 instead of 4, and the root of that tiny excess, about 2.4 × 10⁻⁷, becomes the denominator. The `max(centered, 0.0)` is there only so the demonstration does not crash on a negative rounding error; it silently clamps negative values to zero. A clamp is not an absolute value: for −10⁻¹⁴, `max(x, 0)` gives 0 and `abs(x)` gives +10⁻¹⁴. Both hide a negative result, which is the danger the original describes. How to notice: a steady nonzero gradient gives a step magnitude `α|g|/(|g| + ε)`, approximately α when |g| greatly exceeds ε; if a modified optimizer gives anything else, it has changed the algorithm.

**Why a researcher cares.** Some later optimizers do track a centered quantity on purpose (for example, a variance of the gradient around its moving average), and they are different algorithms with different stability properties. When you read "Adam divides by the standard deviation of the gradient" in a blog post, it is this mistake. The distinction also matters for [Chapter 18, section 18.1](../../../tutorial/18_optimization_deep_dive.md): at a fixed nonzero mean, minibatch noise raises `E[g²]` and lowers the population ratio `|E[g]|/√E[g²]`. That is an interpretation of the moment estimates, not a guarantee that every noisier history gives smaller Adam steps.

## The published coordinate update and epsilon placement

For each coordinate j, our recreated Algorithm 1 takes

`theta[t,j] = theta[t-1,j] - alpha*mhat[t,j] / (sqrt(vhat[t,j]) + epsilon)`.

The counter becomes 1 before the first correction. At t=0 the correction denominator would be zero. Squaring a vector here means squaring its individual entries, not taking a dot product or forming a matrix. The optimizer accepts a gradient; it does not itself know how the loss produced that gradient.

Epsilon is positive and sits outside the square root. It keeps a zero second moment from producing a zero denominator, but it also changes the update when gradient magnitudes are small. It is not merely decorative protection that can always be ignored. Adding epsilon inside the square root defines a different expression and gives epsilon different units: outside it has gradient units; inside it has squared-gradient units.

For a constant nonzero coordinate g, bias correction gives mhat=g and vhat=g squared. The update is `alpha*g/(abs(g)+epsilon)`. Its magnitude approaches alpha only when abs(g) greatly exceeds epsilon. A zero gradient throughout gives zero updates. A zero current gradient after a nonzero history can still yield a nonzero update because m retains memory.

To understand the alternative ordering below Algorithm 1, let c1=1-beta1^t and c2=1-beta2^t. Both are positive after at least one step. Algebra gives

`alpha*(m/c1)/(sqrt(v/c2)+epsilon)`

`= [alpha*sqrt(c2)/c1] * m / [sqrt(v)+epsilon*sqrt(c2)]`.

Therefore a rearranged learning rate `alpha_t=alpha*sqrt(c2)/c1` must be paired with a denominator stabilizer `epsilon*sqrt(c2)` to reproduce the fixed corrected-moment epsilon exactly. Keeping a fixed epsilon in the uncorrected denominator is another convention; the epsilon symbol alone does not establish equivalence. Our implementation intentionally uses the explicit corrected moments.

Likewise, positive rescaling of the entire gradient history by c changes the normalized update to `alpha*mhat/(sqrt(vhat)+epsilon/c)`. Exact scale cancellation requires epsilon zero and a nonzero denominator. With fixed positive epsilon, scale invariance is approximate only when epsilon is negligible. No general assertion that every Adam step has magnitude at most alpha is made here.

### Step by step: Algorithm 1 one line at a time, three steps by hand, the step-size bound, and epsilon

This part quotes every line of the paper's Algorithm 1 and says it aloud; runs three steps by hand on a one-parameter problem and on a two-parameter problem whose gradients differ by a factor of 1000; checks the paper's step-size bound numerically and states exactly when it holds; finds where ε matters; and checks the paper's faster "rearranged" form.

**Say it aloud.** Algorithm 1 (Kingma and Ba, printed page 2), line by line. The caption says "All operations on vectors are element-wise" and "With β₁^t and β₂^t we denote β₁ and β₂ to the power t."

| Line of Algorithm 1 (quoted) | Say it | What it means |
|---|---|---|
| "Require: α: Stepsize" | "given alpha, the step size" | the learning rate, a positive number |
| "Require: β₁, β₂ ∈ [0, 1): Exponential decay rates for the moment estimates" | "given beta one and beta two, each at least zero and below one" | how slowly each average forgets |
| "Require: f(θ): Stochastic objective function with parameters θ" | "given a random objective f of theta" | each call may use a different random batch |
| "Require: θ₀: Initial parameter vector" | "given the starting parameters theta zero" | one number per trainable weight |
| "m₀ ← 0 (Initialize 1st moment vector)" | "m zero gets zero" | the signed memory starts empty |
| "v₀ ← 0 (Initialize 2nd moment vector)" | "v zero gets zero" | the magnitude memory starts empty |
| "t ← 0 (Initialize timestep)" | "t gets zero" | no gradient has been used yet |
| "while θ_t not converged do" | "repeat until done" | the stopping rule is left to the user |
| "t ← t + 1" | "t gets t plus one" | count this step first, so the first step has t = 1 |
| "g_t ← ∇_θ f_t(θ_{t−1}) (Get gradients w.r.t. stochastic objective at timestep t)" | "g t gets the gradient of f t at theta t minus one" | the gradient at the *old* parameters, from this step's batch |
| "m_t ← β₁ · m_{t−1} + (1 − β₁) · g_t (Update biased first moment estimate)" | "m t gets beta one times the old m plus one minus beta one times g t" | the moving average of signed gradients |
| "v_t ← β₂ · v_{t−1} + (1 − β₂) · g_t² (Update biased second raw moment estimate)" | "v t gets beta two times the old v plus one minus beta two times g t squared" | the moving average of squared gradients; `g_t²` is each entry squared |
| "m̂_t ← m_t/(1 − β₁^t) (Compute bias-corrected first moment estimate)" | "m hat t gets m t over one minus beta one to the t" | remove the weight still on m₀ = 0 |
| "v̂_t ← v_t/(1 − β₂^t) (Compute bias-corrected second raw moment estimate)" | "v hat t gets v t over one minus beta two to the t" | the same for v |
| "θ_t ← θ_{t−1} − α · m̂_t/(√v̂_t + ε) (Update parameters)" | "theta t gets theta t minus one, minus alpha times m hat t divided by the sum of the square root of v hat t and epsilon" | ε is added *after* the square root |
| "return θ_t (Resulting parameters)" | "return theta t" | only θ is returned; m, v and t are the state a resumed run also needs |

**How to think about it.**

1. *What does each step need?* The old θ, m, v and t, and one new gradient. Nothing else from the past.
2. *Why "coordinate by coordinate"?* Every operation is element-wise, so Adam is really one small algorithm per parameter, run side by side. Coordinate j never sees coordinate k's gradient.
3. *What is the size of one step?* `|Δ| = α·|m̂|/(√v̂ + ε)`. For a steady gradient g it is `α|g|/(|g| + ε)`, close to α when |g| is much larger than ε. That is why the scale of the gradient hardly matters, and why α can be read as "roughly how far one coordinate moves per step".
4. *What would break it?* A t that does not start at 1; ε = 0 with a zero gradient history (0/0); ε inside the root (a different algorithm).
5. *What is it NOT?* Not gradient descent with a cleverer learning rate shared by all parameters: each coordinate has its own effective rate `α/(√v̂ + ε)`.

**By hand, every step.** Problem A: `f(θ) = θ²/2`, so g = θ. Start θ₀ = 1 with α = 0.1, β₁ = 0.9, β₂ = 0.999 and ε = 10⁻⁸. Keep the exact expressions in each next step; values after ≈ are rounded to nine decimal places.

1. Step 1: `g₁ = 1`, `m₁ = 0.1`, `v₁ = 0.001`, `m̂₁ = 1`, `v̂₁ = 1`.
2. `Δ₁ = 0.1/(1 + 10⁻⁸) ≈ 0.099999999`. Thus `θ₁ = 1 − Δ₁ ≈ 0.900000001`.
3. Step 2: `g₂ = θ₁`. `m₂ = 0.9·0.1 + 0.1θ₁ ≈ 0.180000000`; `v₂ = 0.999·0.001 + 0.001θ₁² ≈ 0.001809000`.
4. The correction factors are `1 − 0.9² = 0.19` and `1 − 0.999² = 0.001999`. Thus `m̂₂ = m₂/0.19 ≈ 0.947368422`; `v̂₂ = v₂/0.001999 ≈ 0.904952477`; `√v̂₂ ≈ 0.951289902`.
5. `Δ₂ = 0.1m̂₂/(√v̂₂ + 10⁻⁸) ≈ 0.099587771`; `θ₂ = θ₁ − Δ₂ ≈ 0.800412230`. The rounded numerator and root above are display values, not inputs to this calculation.
6. Step 3: `g₃ = θ₂`; `m₃ = 0.9m₂ + 0.1θ₂ ≈ 0.242041223`; `v₃ = 0.999v₂ + 0.001θ₂² ≈ 0.002447851`.
7. Divide by `1 − 0.9³ = 0.271` and `1 − 0.999³ = 0.002997001`: `m̂₃ ≈ 0.893141045`, `v̂₃ ≈ 0.816766741`, `√v̂₃ ≈ 0.903751482`.
8. `Δ₃ = 0.1m̂₃/(√v̂₃ + 10⁻⁸) ≈ 0.098825955`; `θ₃ = θ₂ − Δ₃ ≈ 0.701586275`. Compare each step with the loop below.

**In Python, line by line.** Problem A, the same three steps, one printed line per algorithm line.

<!-- run:DOC02-08 -->
```python
import math

alpha, beta1, beta2, eps = 0.1, 0.9, 0.999, 1e-8
theta, m, v, t = 1.0, 0.0, 0.0, 0                 # theta_0 = 1; m_0 = v_0 = 0; t = 0
for _ in range(3):
    t = t + 1                                     # t <- t + 1
    g = theta                                     # g_t: gradient of theta^2/2 at theta_{t-1}
    m = beta1 * m + (1 - beta1) * g               # m_t
    v = beta2 * v + (1 - beta2) * g * g           # v_t
    mhat = m / (1 - beta1 ** t)                   # m-hat_t
    vhat = v / (1 - beta2 ** t)                   # v-hat_t
    step = alpha * mhat / (math.sqrt(vhat) + eps)
    theta = theta - step                          # theta_t
    print(f"t={t}: g={g:.6g} m={m:.6g} v={v:.6g} mhat={mhat:.6g} vhat={vhat:.6g} "
          f"step={step:.6g} theta={theta:.6g}")
```

<!-- out:DOC02-08 -->
```text
t=1: g=1 m=0.1 v=0.001 mhat=1 vhat=1 step=0.1 theta=0.9
t=2: g=0.9 m=0.18 v=0.001809 mhat=0.947368 vhat=0.904952 step=0.0995878 theta=0.800412
t=3: g=0.800412 m=0.242041 v=0.00244785 mhat=0.893141 vhat=0.816767 step=0.098826 theta=0.701586
```

- Line 4 sets the starting state, four names in one line.
- Line 5: `for _ in range(3)` repeats three times; `_` is a name for a loop counter we do not use (t is counted by hand on line 6, as in the algorithm).
- Line 7: for `f(θ) = θ²/2` the derivative is θ, evaluated at the old θ.
- Lines 8 to 13 are the six remaining lines of the loop body of Algorithm 1, in order.
- Line 14: `:.6g` prints six significant digits; the hand steps above show nine decimal places.

Compare each printed number with the hand steps: t = 2 gives m = 0.18, v = 0.001809, m̂ = 0.947368, v̂ = 0.904952, step = 0.0995878 (the hand value 0.099587771 rounded to six significant figures), θ = 0.800412.

**By hand, every step.** Problem B, two parameters with very different gradient scales: `f(a, b) = ½(a² + 1000b²)`, gradient `g = (a, 1000b)`. Write the parameter vector after t updates as `θ_t = (a_t, b_t)`: t counts time, while a and b name coordinates. Start θ₀ = (1, 1), with the same α, β₁ and β₂. Set ε = 0 for this hand calculation; the snippet keeps ε = 10⁻⁸.

Step 1:

1. `g₁ = (1, 1000)`. The second gradient is 1000 times the first.
2. `m₁ = 0.1·g₁ = (0.1, 100)`.
3. `v₁ = 0.001·(1², 1000²) = 0.001·(1, 1 000 000) = (0.001, 1000)`. Element-wise square: each entry squared on its own.
4. `m̂₁ = m₁/0.1 = (1, 1000)`. `v̂₁ = v₁/0.001 = (1, 1 000 000)`. `√v̂₁ = (1, 1000)`.
5. Step `= 0.1·(1/1, 1000/1000) = (0.1, 0.1)` (ε dropped). Both coordinates move by α.
6. `θ₁ = (0.9, 0.9)`.

Step 2:

1. `g₂ = (0.9, 900)`. Again the second is exactly 1000 times the first.
2. Every quantity of coordinate 2 is the matching quantity of coordinate 1 times 1000 (for m, m̂ and √v̂) or times 1000² (for v and v̂): `m₂ = (0.18, 180)`, `v₂ = (0.001809, 1809)`.
3. The ratio `m̂/√v̂` is therefore the same for both: `(1000·m̂)/(1000·√v̂) = m̂/√v̂ ≈ 0.995878` (six decimal places). Each step is about 0.0995878; `θ₂ ≈ (0.800412, 0.800412)` (six decimal places).

Step 3: the same argument gives `θ₃ ≈ (0.701586, 0.701586)` (six decimal places), the numbers of Problem A.

The two coordinates move identically, although one gradient is 1000 times the other: the scale cancels exactly in this ε = 0 hand calculation. The paper says so (Section 2.1, printed page 3): "rescaling the gradients g with factor c will scale m̂_t with a factor c and v̂_t with a factor c², which cancel out". Gradient descent with α = 0.1 on the same problem: coordinate 2 is multiplied by `1 − 0.1·1000 = −99` per step, so it goes to −99, then 9801, then −970 299: divergence.

<!-- run:DOC02-09 -->
```python
import numpy as np

c = np.array([1.0, 1000.0])                     # curvatures: f = 0.5*(theta1^2 + 1000*theta2^2)
alpha, beta1, beta2, eps = 0.1, 0.9, 0.999, 1e-8
theta = np.array([1.0, 1.0])
m = np.zeros(2)
v = np.zeros(2)
for t in range(1, 4):
    g = c * theta                               # gradient of f, coordinate by coordinate
    m = beta1 * m + (1 - beta1) * g
    v = beta2 * v + (1 - beta2) * g * g         # elementwise square, not a dot product
    mhat = m / (1 - beta1 ** t)
    vhat = v / (1 - beta2 ** t)
    step = alpha * mhat / (np.sqrt(vhat) + eps)
    theta = theta - step
    print(f"t={t}: g={g}  step={step}  theta={theta}")
print("relative gap between the two coordinates:", abs(theta[0] - theta[1]) / theta[0])

theta_gd = np.array([1.0, 1.0])
for t in range(1, 4):
    theta_gd = theta_gd - alpha * c * theta_gd  # plain gradient descent, same alpha
    print(f"GD t={t}: theta={theta_gd}")
```

<!-- out:DOC02-09 -->
```text
t=1: g=[   1. 1000.]  step=[0.1 0.1]  theta=[0.9 0.9]
t=2: g=[  0.9 900. ]  step=[0.09958777 0.09958777]  theta=[0.80041223 0.80041223]
t=3: g=[  0.80041223 800.41222767]  step=[0.09882596 0.09882596]  theta=[0.70158627 0.70158627]
relative gap between the two coordinates: 4.438018219823899e-09
GD t=1: theta=[  0.9 -99. ]
GD t=2: theta=[8.100e-01 9.801e+03]
GD t=3: theta=[ 7.29000e-01 -9.70299e+05]
```

- Line 3: `c * theta` (line 9) multiplies entry by entry, so the gradient is `(a, 1000b)` for the two coordinates of theta.
- Line 11: `g * g` is the element-wise square; `g @ g` would be one number (the squared length), a different and wrong quantity.
- Line 14: `np.sqrt` takes the root of each entry; the division is also entry by entry.
- Line 17 measures how far apart the two coordinates ended, relative to their size.
- Lines 19 to 22: plain gradient descent with the same α, for contrast.

Read the output: the two Adam coordinates agree to about 4 × 10⁻⁹ relative gap after three steps (the only difference is ε, which matters slightly more for the smaller gradient of coordinate 1); gradient descent multiplies coordinate 2 by −99 each step.

**By hand, every step.** The step-size bound. The paper (Section 2.1, printed pages 2 and 3) states: "Assuming ε = 0, the effective step taken in parameter space at timestep t is Δ_t = α · m̂_t/√v̂_t", and "The effective stepsize has two upper bounds: |Δ_t| ≤ α · (1 − β₁)/√(1 − β₂) in the case (1 − β₁) > √(1 − β₂), and |Δ_t| ≤ α otherwise." It adds that the steps are "approximately bounded by the stepsize setting α". Check the statement in the cases where it can be proved, then numerically.

1. With the paper's defaults, `1 − β₁ = 0.1` and `√(1 − β₂) = √0.001 ≈ 0.0316` (three significant figures). Since 0.1 > 0.0316, the defaults fall in the *first* case: the paper's bound is `α·0.1/√0.001 ≈ 3.16α` (three significant figures), not α.
2. Step 1, any nonzero gradient, ε = 0: `m̂₁ = g₁`, `√v̂₁ = |g₁|`, so `|Δ₁| = α` exactly. Proved.
3. A steady nonzero gradient g: `m̂_t = g`, `v̂_t = g²` at every t (previous part), so `|Δ_t| = α`. Proved. With ε > 0: `α|g|/(|g| + ε) < α`.
4. For the general bound, assume `0 ≤ β₁ < 1`, `0 < β₂ < 1`, t ≥ 1 and a nonzero gradient history, so `v̂_t > 0`. These conditions make every u_k positive and every division below valid. Write the corrected moments as weighted sums over ages k = 0, 1, …, t − 1: `m̂_t = Σ w_k g_{t−k}` with `w_k = (1 − β₁)β₁^k/(1 − β₁^t)`, and `v̂_t = Σ u_k g_{t−k}²` with `u_k = (1 − β₂)β₂^k/(1 − β₂^t)`. Both weight lists add up to 1.
5. Cauchy–Schwarz inequality (lesson 022): `|Σ w_k g_{t−k}| = |Σ (w_k/√u_k)(√u_k g_{t−k})| ≤ √(Σ w_k²/u_k) · √(Σ u_k g_{t−k}²)`.
6. The second root is `√v̂_t`. So `|m̂_t|/√v̂_t ≤ √(Σ w_k²/u_k)`, and the bound is reached when `g_{t−k}` is proportional to `w_k/u_k` (the equality case of Cauchy–Schwarz). This is the exact worst case over nonzero gradient histories under these conditions.
7. If β₁ = β₂, then `w_k = u_k`, so `Σ w_k²/u_k = Σ w_k = 1`, and `|Δ_t| ≤ α` for every nonzero history in this domain. Proved.
8. If β₁ ≠ β₂, then `Σ w_k²/u_k > 1` for t ≥ 2 (Cauchy–Schwarz again: `1 = (Σ w_k)² ≤ Σ (w_k²/u_k) · Σ u_k = Σ w_k²/u_k`, with equality only when `w ∝ u`). Some gradient history gives a step larger than α.
9. When β₁ > 0, the worst-case history `g_{t−k} ∝ w_k/u_k ∝ (β₁/β₂)^k`: same sign every step, each gradient `β₂/β₁` times the one before it. With the defaults that is a gradient growing by 11 percent per step, the pattern of a run that has started to diverge. If β₁ = 0, only the newest first-moment weight is nonzero; a history with only its newest gradient nonzero reaches the bound.

The excluded cases matter. With ε = 0 an all-zero history gives 0/0, which is undefined. With β₁ = β₂ = 0 and g_t ≠ 0 the step magnitude is α. With β₂ = 0 < β₁, take gradients (1, 0): at step 2, `m̂₂ = β₁/(1 + β₁) > 0` but `v̂₂ = 0`, so the ratio is undefined. No finite bound covers that history. A positive ε makes the denominator nonzero, as Algorithm 1 requires.

**In Python, line by line.** The exact worst case, the paper's bound and the sparse case the paper describes ("when a gradient has been zero at all timesteps except at the current timestep"), each confirmed by running Adam's moment lines on the history itself.

<!-- run:DOC02-10 -->
```python
import math


def ratio_after(grads, b1, b2):
    """|m-hat| / sqrt(v-hat) after running Algorithm 1's moment lines on grads (eps = 0)."""
    m = v = 0.0
    for g in grads:
        m = b1 * m + (1 - b1) * g
        v = b2 * v + (1 - b2) * g * g
    t = len(grads)
    return abs(m / (1 - b1 ** t)) / math.sqrt(v / (1 - b2 ** t))


T = 2000
print(" beta1  beta2   paper's bound   sparse case   worst case (formula)   worst case (run)")
for b1, b2 in [(0.9, 0.999), (0.9, 0.99), (0.5, 0.9), (0.9, 0.9)]:
    w = [(1 - b1) * b1 ** k / (1 - b1 ** T) for k in range(T)]   # first-moment weight by age k
    u = [(1 - b2) * b2 ** k / (1 - b2 ** T) for k in range(T)]   # second-moment weight by age k
    worst = math.sqrt(sum(wk * wk / uk for wk, uk in zip(w, u)))
    history = [w[k] / u[k] for k in reversed(range(T))]          # oldest first, age T-1 down to 0
    paper = (1 - b1) / math.sqrt(1 - b2) if (1 - b1) > math.sqrt(1 - b2) else 1.0
    sparse = [0.0] * (T - 1) + [1.0]
    print(f"{b1:6} {b2:6} {paper:14.4f} {ratio_after(sparse, b1, b2):13.4f} "
          f"{worst:22.4f} {ratio_after(history, b1, b2):18.4f}")
```

<!-- out:DOC02-10 -->
```text
 beta1  beta2   paper's bound   sparse case   worst case (formula)   worst case (run)
   0.9  0.999         3.1623        2.9407                 6.7610             6.7610
   0.9   0.99         1.0000        1.0000                 2.3452             2.3452
   0.5    0.9         1.5811        1.5811                 1.8605             1.8605
   0.9    0.9         1.0000        0.3162                 1.0000             1.0000
```

- Lines 4 to 11 run the two moment lines and the two corrections on a given list of gradients and return `|m̂|/√v̂`, the step in units of α with ε = 0.
- Line 14: T = 2000 steps. For β ≤ 0.99, `β^T ≤ 0.99^2000 ≈ 1.864 × 10⁻⁹` (four significant figures). But `0.999^2000 ≈ 0.1352`, so the first row still has a substantial correction. Its sparse and worst-case values contain the factor `√(1 − 0.999^2000) ≈ 0.929946` (six significant figures); these are finite-step values, below their large-T limits.
- Lines 17 and 18 build the weight lists of hand step 4. Line 19 is the worst-case formula of hand step 6.
- Line 20 builds the worst history: gradient proportional to `w_k/u_k` at age k; `reversed(range(T))` lists ages from T − 1 down to 0, so the list runs oldest first, as the loop in `ratio_after` expects.
- Line 21 is the paper's bound, with its two cases. Line 22 is the paper's sparse example: zeros, then one gradient at the last step.

Read the output. With the defaults (0.9, 0.999) the paper's bound is 3.1623; the sparse case reaches 2.94 (close to it; with longer runs it approaches 3.16); but the worst history gives 6.76α, more than twice the paper's bound. With (0.9, 0.99) the paper's bound is α, and the worst history gives 2.35α. With β₁ = β₂ = 0.9 the worst case is exactly 1, as proved in hand step 7. The α bound holds in the nonzero cases proved above (step 1, steady gradients, equal betas), with the stated denominator conditions; otherwise it is the "approximately bounded" behavior the paper also describes, which this worst-case experiment does not establish for arbitrary noisy gradients. The original text is careful here: "No general assertion that every Adam step has magnitude at most alpha is made here."

**By hand, every step.** Where ε matters. For a steady gradient of size s the step is `α·s/(s + ε)`.

1. s = 1: `1/(1 + 10⁻⁸) ≈ 0.99999999` (eight decimal places). ε has a very small effect.
2. s = 10⁻⁶: `10⁻⁶/(10⁻⁶ + 10⁻⁸) = 1/1.01 ≈ 0.990` (three decimal places). One percent smaller.
3. s = 10⁻⁸ = ε: `10⁻⁸/(2·10⁻⁸) = 0.5`. Half a step.
4. s = 10⁻⁹: `10⁻⁹/(1.1·10⁻⁸) = 1/11 ≈ 0.0909` (four decimal places). A tenth of a step.
5. ε inside the root instead, with s = 10⁻⁴: `s/√(s² + ε) = 10⁻⁴/√(10⁻⁸ + 10⁻⁸) = 1/√2 ≈ 0.707` (three decimal places). Inside the root, ε = 10⁻⁸ acts like a gradient scale of `√ε = 10⁻⁴`, ten thousand times larger. This is the units argument of the original: inside, ε is compared with s², outside with s.

<!-- run:DOC02-11 -->
```python
import math

alpha, beta1, beta2, eps = 0.001, 0.9, 0.999, 1e-8
print(" gradient scale   step/alpha after 1 step   after 100 steps   predicted s/(s+eps)")
for s in [1.0, 1e-4, 1e-6, 1e-8, 1e-9, 1e-10]:
    m = v = 0.0
    for t in range(1, 101):
        g = s                                     # a steady gradient of size s
        m = beta1 * m + (1 - beta1) * g
        v = beta2 * v + (1 - beta2) * g * g
        step = alpha * (m / (1 - beta1 ** t)) / (math.sqrt(v / (1 - beta2 ** t)) + eps)
        if t == 1:
            first = step
    print(f"{s:14.0e}   {first / alpha:22.6f}   {step / alpha:15.6f}   {s / (s + eps):18.6f}")

g = 1e-4                                          # epsilon inside the square root instead
print("outside:", alpha * g / (math.sqrt(g * g) + eps) / alpha,
      " inside:", alpha * g / math.sqrt(g * g + eps) / alpha)
```

<!-- out:DOC02-11 -->
```text
 gradient scale   step/alpha after 1 step   after 100 steps   predicted s/(s+eps)
         1e+00                 1.000000          1.000000             1.000000
         1e-04                 0.999900          0.999900             0.999900
         1e-06                 0.990099          0.990099             0.990099
         1e-08                 0.500000          0.500000             0.500000
         1e-09                 0.090909          0.090909             0.090909
         1e-10                 0.009901          0.009901             0.009901
outside: 0.9999000099990003  inside: 0.7071067811865476
```

Read the output: the measured step matches the prediction `s/(s + ε)` to six decimals at every scale, after 1 step and after 100; and moving ε inside the root turns a 0.9999α step into 0.707α at a gradient of 10⁻⁴. When does this happen in practice? When a loss is multiplied by a small constant (a sum turned into a mean over many elements), for parameters that barely affect the loss, and in low precision where small gradients are common. Then "Adam does not see the gradient scale" stops being true: parameters with gradients near or below ε move more slowly. [The line-by-line lesson 6, section 6.9](../../../tutorial/00_transformer_line_by_line_6_loss_schedule_training_step.md) shows this for the tiny model's parameters with ε = 10⁻⁹.

**By hand, every step.** The paper's faster ordering (Section 2, printed page 2): "the efficiency of algorithm 1 can, at the expense of clarity, be improved upon by changing the order of computation", with `α_t = α · √(1 − β₂^t)/(1 − β₁^t)` and `θ_t ← θ_{t−1} − α_t · m_t/(√v_t + ε̂)`. Note the paper writes ε̂ ("epsilon hat"), a different symbol. Take a steady gradient g = 10⁻⁷, defaults, t = 1:

1. Algorithm 1: step `= α·g/(g + ε) = α·10⁻⁷/(1.1·10⁻⁷) = (10/11)α ≈ 0.909091α` (six significant figures).
2. Rearranged with ε̂ = ε: `α₁ = α·√0.001/0.1`; `m₁ = 10⁻⁸`; `√v₁ = √0.001·10⁻⁷`.
3. The step is `α(√0.001/0.1)·10⁻⁸/(√0.001·10⁻⁷ + 10⁻⁸) ≈ 0.240253α` (six significant figures). It differs from Algorithm 1.
4. For equivalence, multiply Algorithm 1's numerator and denominator by `√(1 − β₂^t)`. The denominator becomes `√v_t + ε√(1 − β₂^t)`. Thus set `ε̂ = ε√(1 − β₂^t)`: at t = 1 it is `10⁻⁸√0.001 ≈ 3.16228 × 10⁻¹⁰` (six significant figures). Substitution gives exactly `(10/11)α`, the same step as Algorithm 1.

<!-- run:DOC02-12 -->
```python
import math

alpha, beta1, beta2, eps = 0.001, 0.9, 0.999, 1e-8
g = 1e-7                                          # a steady small gradient, comparable to eps
m = v = 0.0
print(" t   corrected form   efficient form, eps_hat = eps   efficient form, eps_hat = eps*sqrt(1-b2^t)")
for t in range(1, 6):
    m = beta1 * m + (1 - beta1) * g
    v = beta2 * v + (1 - beta2) * g * g
    c1, c2 = 1 - beta1 ** t, 1 - beta2 ** t
    corrected = alpha * (m / c1) / (math.sqrt(v / c2) + eps)        # Algorithm 1
    alpha_t = alpha * math.sqrt(c2) / c1                            # the paper's rearrangement
    same_eps = alpha_t * m / (math.sqrt(v) + eps)
    matched = alpha_t * m / (math.sqrt(v) + eps * math.sqrt(c2))
    print(f"{t:2d}   {corrected / alpha:14.10f}   {same_eps / alpha:29.10f}   {matched / alpha:40.10f}")
```

<!-- out:DOC02-12 -->
```text
 t   corrected form   efficient form, eps_hat = eps   efficient form, eps_hat = eps*sqrt(1-b2^t)
 1     0.9090909091                    0.2402530734                               0.9090909091
 2     0.9090909091                    0.3089636022                               0.9090909091
 3     0.9090909091                    0.3537750313                               0.9090909091
 4     0.9090909091                    0.3872478916                               0.9090909091
 5     0.9090909091                    0.4139709426                               0.9090909091
```

Read the output: the matched version equals Algorithm 1 to ten decimals at every step; the version that reuses the same ε gives 0.240α at t = 1, creeping up (0.414α at t = 5) as `√(1 − β₂^t)` grows. Rescaling ε̂ gives exact algebraic equivalence for every state. A sufficient condition for reusing ε to give nearly the same update is that ε is negligible relative to `√v_t`, and therefore also to `√v̂_t`, which is at least as large. At step 1, `√v₁ = √(1 − β₂)·|g₁|`, so this condition requires `|g₁|` much larger than `ε/√(1 − β₂)`. With the defaults and g₁ = 10⁻⁶ = 100ε, Algorithm 1 gives a step divided by α of approximately 0.990099; the unchanged-ε rearrangement gives approximately 0.759747 (six decimal places). Comparing g with ε alone misses this difference. The forms can also approach agreement as `1 − β₂^t` approaches 1, even when ε matters.

**Picture.**

![Two panels. Left: step size divided by alpha against the gradient scale s on a log axis from 1e-12 to 1, for epsilon outside the root (an S-curve that reaches one half at s = 1e-8) and epsilon inside the root (an S-curve that reaches 0.707 at s = 1e-4). Right: the worst-case step divided by alpha against the step number t from 1 to 3000 on a log axis, for (beta1, beta2) = (0.9, 0.999), (0.9, 0.99) and (0.9, 0.9); the first rises to about 7.1 by step 3000, the second levels off at about 2.35, the third stays at 1; dotted horizontal lines mark the paper's bounds 3.16 and 1.](../../figures/DOC02_step_size.png)

Left panel: how ε shapes the step. Outside the root, the step is approximately α for gradients much larger than ε = 10⁻⁸ and falls to half at s = ε; inside the root the fall happens at s = √ε = 10⁻⁴, four orders of magnitude earlier. Right panel: the exact worst case of hand step 6 as t grows. At t = 1 all curves start at 1 (hand step 2). With β₁ = β₂ the curve stays at 1 (hand step 7). With the defaults it climbs past the paper's 3.16 (dotted line) to about 7.1 by step 3000; with β₂ = 0.99 it levels off at 2.35. Conclude: "about α per step" holds for steady nonzero gradients far above ε; these plots do not establish it for every noisy history.

**Common mistake.** Sharing one second moment across all coordinates: writing `v = β₂·v + (1 − β₂)·(g @ g)`, the squared length of the whole gradient, instead of the element-wise square. The update is then no longer per coordinate.

<!-- run:DOC02-13 -->
```python
import numpy as np

c = np.array([1.0, 1000.0])
alpha, beta1, beta2, eps = 0.1, 0.9, 0.999, 1e-8
for name in ("elementwise g*g", "shared g@g"):
    theta = np.array([1.0, 1.0])
    m = np.zeros(2)
    v = np.zeros(2) if name.startswith("elementwise") else 0.0
    for t in range(1, 4):
        g = c * theta
        m = beta1 * m + (1 - beta1) * g
        v = beta2 * v + (1 - beta2) * (g * g if name.startswith("elementwise") else g @ g)
        theta = theta - alpha * (m / (1 - beta1 ** t)) / (np.sqrt(v / (1 - beta2 ** t)) + eps)
    print(f"{name:16s}: theta after 3 steps = {theta}")
```

<!-- out:DOC02-13 -->
```text
elementwise g*g : theta after 3 steps = [0.70158627 0.70158627]
shared g@g      : theta after 3 steps = [0.99968425 0.70158644]
```

Read the output: with the element-wise square, both coordinates reach 0.7016. With the shared `g @ g`, the denominator is dominated by the large gradient 1000, so coordinate 2 still moves by about α per step but coordinate 1 moves by about α/1000: it is left almost where it started. How to notice: check that `v` has the same shape as `theta` (the original's translation practice: "v has the same shape as theta; it is not one scalar norm shared by all parameters").

**Why a researcher cares.** The step-size behavior is what makes Adam's α easy to choose: in [Chapter 18, section 18.2](../../../tutorial/18_optimization_deep_dive.md) Adam moves about η per coordinate per step on a 100-to-1 bowl; that chapter writes η ("eta") for the learning rate α. But the worst-case calculation above shows why practitioners still add gradient clipping (Chapter 18, section 18.6) and warmup: a run whose gradients grow step after step can take Adam steps several times α. When a paper states a bound "approximately", find the cases where it is exact, and test the others, as done here.

## Worked examples

Use theta0=[1,-2,3], beta1=beta2=1/2, alpha=1/10, epsilon=1/2. The relatively large epsilon makes its placement observable. These are local teaching values, not a recommended training configuration.

For g1=[2,-1,0], m1=[1,-1/2,0] and v1=[2,1/2,0]. Both correction denominators are 1/2, so mhat1=[2,-1,0] and vhat1=[4,1,0]. The update is `[2/25,-1/15,0]`, yielding theta1=`[23/25,-29/15,3]`.

For g2=[-1,2,0], the old moments matter. The first signed moment becomes `[0,3/4,0]`, because `(.5*1)+(.5*-1)=0` for the first coordinate. The second becomes `[3/2,9/4,0]`. Now the denominator is 1-(1/2)^2=3/4. Thus mhat2=[0,1,0] and vhat2=[2,3,0]. The first coordinate does not move, despite a current gradient of -1. The second moves downward by `.1/(sqrt(3)+.5)`.

For g3=[1/2,-1/2,0], m3=[1/4,1/8,0] and v3=[7/8,5/4,0]. Their common correction denominator is 7/8. The resulting mhat is [2/7,1/7,0], and vhat is [1,10/7,0]. The executable trace records all values and compares them with the separate 80-digit calculation.

### Step by step: the hand fixture slowed down, then torch.optim.Adam digit by digit

This part redoes the original's fixture one coordinate at a time with every fraction shown, extends it to five steps, and compares an exact calculation with `torch.optim.Adam` digit by digit.

**Say it aloud.** The fixture: `θ₀ = [1, −2, 3]`, `β₁ = β₂ = 1/2`, `α = 1/10`, `ε = 1/2`. With β = 1/2 each moment is "half the old value plus half the new one", and the correction factor at step t is `1 − (1/2)^t`: 1/2, 3/4, 7/8, 15/16, 31/32. Say the update for one coordinate: "theta j becomes theta j minus one tenth times m hat j divided by the sum of the square root of v hat j and one half."

**How to think about it.**

1. *Why such odd settings?* With ε = 1/2 the stabilizer is as large as the gradients, so its placement changes the numbers visibly (the original: "The relatively large epsilon makes its placement observable"). With β = 1/2 the arithmetic stays in small fractions.
2. *Why does each coordinate need its own column?* Each coordinate has its own m and v. The third coordinate sees zero gradients for three steps, and its m and v stay 0, so it does not move.
3. *What changes from step to step?* m, v, t and θ. The correction factor depends only on t.
4. *What would break it?* Mixing coordinates, forgetting that the old m enters the new m, or using `1 − β^(t−1)`.

**By hand, every step.** Step 1, `g₁ = [2, −1, 0]`, correction factor `1 − 1/2 = 1/2`.

1. Coordinate 1: `m = ½·0 + ½·2 = 1`; `v = ½·0 + ½·4 = 2`; `m̂ = 1/(1/2) = 2`; `v̂ = 2/(1/2) = 4`; `√v̂ = 2`.
2. Update: `(1/10)·2/(2 + 1/2) = (2/10)/(5/2) = (2/10)·(2/5) = 4/50 = 2/25 = 0.08`. `θ = 1 − 2/25 = 23/25`.
3. Coordinate 2: `m = ½·(−1) = −1/2`; `v = ½·1 = 1/2`; `m̂ = −1`; `v̂ = 1`; `√v̂ = 1`.
4. Update: `(1/10)·(−1)/(1 + 1/2) = (−1/10)·(2/3) = −2/30 = −1/15`. `θ = −2 − (−1/15) = −2 + 1/15 = −29/15`.
5. Coordinate 3: g = 0, so m = v = 0, `m̂ = 0`, update `(1/10)·0/(0 + 1/2) = 0`. ε prevents 0/0. `θ = 3`.

Without ε (ε = 0) the first update would be `[1/10, −1/10, 0/0]`: α per coordinate, and an undefined third coordinate. With ε = 1/2 the moves are 0.08 and 0.0667, smaller than α: ε is not negligible here.

Step 2, `g₂ = [−1, 2, 0]`, factor `1 − 1/4 = 3/4`.

1. Coordinate 1: `m = ½·1 + ½·(−1) = 0`. The old +1 and the new −1 cancel. `m̂ = 0`, so the update is 0, whatever v is. `θ` stays 23/25.
2. Coordinate 2: `m = ½·(−1/2) + ½·2 = −1/4 + 1 = 3/4`; `v = ½·(1/2) + ½·4 = 1/4 + 2 = 9/4`.
3. `m̂ = (3/4)/(3/4) = 1`; `v̂ = (9/4)/(3/4) = 3`; `√v̂ = √3 ≈ 1.7320508` (seven decimal places).
4. Update: `Δ = (1/10)/(√3 + 1/2) ≈ 0.044801848`; `θ = −29/15 − Δ ≈ −1.978135181` (nine decimal places, carrying the exact root and fraction).

Step 3, `g₃ = [1/2, −1/2, 0]`, factor `7/8`.

1. Coordinate 1: `m = ½·0 + ½·(1/2) = 1/4`; `v = ½·(3/2) + ½·(1/4) = 3/4 + 1/8 = 7/8`. (v₂ for coordinate 1 was `½·2 + ½·1 = 3/2`.)
2. `m̂ = (1/4)/(7/8) = (1/4)·(8/7) = 2/7`; `v̂ = (7/8)/(7/8) = 1`.
3. Update: `(1/10)·(2/7)/(1 + 1/2) = (2/70)·(2/3) = 4/210 = 2/105 ≈ 0.019047619`. `θ = 23/25 − 2/105 = 483/525 − 10/525 = 473/525 ≈ 0.900952381` (nine decimal places).

**In Python, line by line.** Five steps (the original's three gradients plus `g₄ = [1, 1, 1]` and `g₅ = [−2, 0, 1]`), three ways: exact with SymPy, Algorithm 1 typed in plain Python floats, and `torch.optim.Adam` in float64.

<!-- run:DOC02-14 -->
```python
import math

import sympy as sp
import torch

theta0 = [1.0, -2.0, 3.0]
alpha, beta1, beta2, eps = 0.1, 0.5, 0.5, 0.5
grads = [[2.0, -1.0, 0.0], [-1.0, 2.0, 0.0], [0.5, -0.5, 0.0], [1.0, 1.0, 1.0], [-2.0, 0.0, 1.0]]

# Route 1: exact. SymPy keeps fractions and square roots as exact symbols.
R = sp.Rational
th, m, v = [R(x) for x in theta0], [R(0)] * 3, [R(0)] * 3
exact = []
for t, g in enumerate(grads, start=1):
    g = [R(x) for x in g]
    m = [R(1, 2) * mi + R(1, 2) * gi for mi, gi in zip(m, g)]
    v = [R(1, 2) * vi + R(1, 2) * gi * gi for vi, gi in zip(v, g)]
    c = 1 - R(1, 2) ** t
    th = [ti - R(1, 10) * (mi / c) / (sp.sqrt(vi / c) + R(1, 2)) for ti, mi, vi in zip(th, m, v)]
    exact.append([sp.N(x, 20) for x in th])

# Route 2: Algorithm 1 in plain floats.
thf, mf, vf = list(theta0), [0.0] * 3, [0.0] * 3
plain = []
for t, g in enumerate(grads, start=1):
    for j in range(3):
        mf[j] = beta1 * mf[j] + (1 - beta1) * g[j]
        vf[j] = beta2 * vf[j] + (1 - beta2) * g[j] * g[j]
        thf[j] -= alpha * (mf[j] / (1 - beta1 ** t)) / (math.sqrt(vf[j] / (1 - beta2 ** t)) + eps)
    plain.append(list(thf))

# Route 3: torch.optim.Adam, float64; we hand it each gradient directly.
p = torch.tensor(theta0, dtype=torch.float64, requires_grad=True)
opt = torch.optim.Adam([p], lr=alpha, betas=(beta1, beta2), eps=eps)
worst = 0.0
for t, g in enumerate(grads, start=1):
    p.grad = torch.tensor(g, dtype=torch.float64)
    opt.step()
    print(f"step {t}")
    for j in range(3):
        print(f"  theta[{j}]  exact {exact[t - 1][j]}  plain {plain[t - 1][j]!r:21}  torch {p[j].item()!r}")
        worst = max(worst, abs(p[j].item() - plain[t - 1][j]))
print("largest |torch - plain| over all steps:", worst)
```

<!-- out:DOC02-14 -->
```text
step 1
  theta[0]  exact 0.92000000000000000000  plain 0.92                   torch 0.92
  theta[1]  exact -1.9123456789005333333  plain -1.9123456789005333    torch -1.9123456789005333
  theta[2]  exact 3.0000000000000000000  plain 3.0                    torch 3.0
step 2
  theta[0]  exact 0.92000000000000000000  plain 0.92                   torch 0.92
  theta[1]  exact -1.9781351808812925076  plain -1.9781351808812926    torch -1.9781351808812926
  theta[2]  exact 3.0000000000000000000  plain 3.0                    torch 3.0
step 3
  theta[0]  exact 0.90095238095238095238  plain 0.900952380952381      torch 0.900952380952381
  theta[1]  exact -1.9865621943277700063  plain -1.98656219432777      torch -1.98656219432777
  theta[2]  exact 3.0000000000000000000  plain 3.0                    torch 3.0
step 4
  theta[0]  exact 0.85650793650793650794  plain 0.8565079365079366     torch 0.8565079365079366
  theta[1]  exact -2.0241692542231594101  plain -2.0241692542231595    torch -2.0241692542231595
  theta[2]  exact 2.9566500247830171323  plain 2.956650024783017      torch 2.956650024783017
step 5
  theta[0]  exact 0.89036066709247340552  plain 0.8903606670924734     torch 0.8903606670924734
  theta[1]  exact -2.0471741991793573322  plain -2.0471741991793575    torch -2.0471741991793575
  theta[2]  exact 2.9005442736256332945  plain 2.9005442736256333     torch 2.9005442736256333
largest |torch - plain| over all steps: 0.0
```

- Lines 11 to 20, the exact route: `sp.Rational` builds exact fractions; `sp.sqrt` of a fraction stays an exact root (for example `√3`); line 19 is Algorithm 1's update line for all three coordinates; line 20 turns each exact θ into a 20-digit decimal for printing.
- Lines 23 to 30, the plain route: the moment lines and the update line, one coordinate at a time; `thf[j] -= …` subtracts in place.
- Lines 33 and 34, the torch route: `requires_grad=True` enables autograd to track differentiable operations involving `p`. This fixture assigns `p.grad` directly, so that flag is unnecessary here: `opt.step()` consumes the supplied gradient. The constructor receives the same four hyperparameters (`lr` is α, `betas` the pair (β₁, β₂)). See the [PyTorch definition of requires_grad](https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.requires_grad.html).
- Line 37: instead of computing a loss and calling `backward`, we place the fixture's gradient into `p.grad` ourselves. `opt.step()` reads `p.grad` and updates `p` in place.
- Line 42 tracks the largest disagreement between torch and the plain float route.

Read the output column by column. Step 1: 0.92, −1.9333…, 3 in all three routes (the exact values 23/25 and −29/15). Step 2: coordinate 1 unchanged at 0.92 (m₂ = 0), coordinate 2 at −1.97813518088129…, matching the rounded hand value −1.978135181. Step 3: `473/525 ≈ 0.900952380952381` (15 decimal places). In steps 4 and 5 coordinate 3 finally moves. Every torch value agrees with the 20-digit exact value in all the digits a float64 holds (about 16 significant digits), and the last line shows the largest difference between torch and the plain route: 0.0. On this fixture `torch.optim.Adam` and the eight-line plain loop agree bit for bit.

**Picture.**

![A grid of three rows (coordinates 1, 2, 3) by five columns (steps 1 to 5). Each cell shows m, v and the update for that coordinate and step; the cell for coordinate 1 at step 2 is highlighted with m = 0 and update 0; coordinate 3's cells for steps 1 to 3 are grey with m = v = 0. Below, a line plot shows each coordinate's change from its starting value, theta_t,j minus theta_0,j, over steps 0 to 5.](../../figures/DOC02_fixture_grid.png)

Each row is one coordinate's private state; nothing passes between rows. The highlighted cell is the step where the signed memory cancels to zero and the parameter does not move, despite a current gradient of −1. The grey cells are the coordinate whose gradient is zero: its memories stay at zero and ε keeps the update at 0 instead of 0/0. The lower panel subtracts each coordinate's starting value, so every curve starts at zero. At step 1, coordinate 1 has value `23/25 = 0.92`, but its plotted change is `23/25 − 1 = −2/25 = −0.08`. Conclude: Adam is three independent one-dimensional optimizers run side by side for these supplied gradients; to predict one coordinate, look only at its own row.

**Common mistake.** Creating a new optimizer at every step (for example inside the training loop), so that m, v and t restart at zero each time. Every step is then a "first step", whose size is `α·g/(|g| + ε)`, and the history never counts.

<!-- run:DOC02-15 -->
```python
import torch

grads = [[2.0, -1.0, 0.0], [-1.0, 2.0, 0.0], [0.5, -0.5, 0.0]]
for fresh in (False, True):
    p = torch.tensor([1.0, -2.0, 3.0], dtype=torch.float64, requires_grad=True)
    opt = torch.optim.Adam([p], lr=0.1, betas=(0.5, 0.5), eps=0.5)
    for g in grads:
        if fresh:
            opt = torch.optim.Adam([p], lr=0.1, betas=(0.5, 0.5), eps=0.5)   # the bug
        p.grad = torch.tensor(g, dtype=torch.float64)
        opt.step()
    label = "new optimizer every step" if fresh else "one optimizer"
    print(f"{label:25s}: theta = {p.detach().tolist()}")
```

<!-- out:DOC02-15 -->
```text
one optimizer            : theta = [0.900952380952381, -1.98656219432777, 3.0]
new optimizer every step : theta = [0.9366666666666666, -1.9612345678900532, 3.0]
```

Read the output: with one optimizer, coordinate 1 ends at 0.900952… as computed by hand. With a new optimizer each step, step 2 moves coordinate 1 by `0.1·(−1)/(1 + 0.5) = −1/15 ≈ −0.0667` (four decimal places) (upward, because the gradient is negative), since the memory that cancelled it is gone; step 3 then moves it by a full first-step amount `0.1·0.5/(0.5 + 0.5) = 0.05`, and it ends at 0.9367 instead of 0.9010. How to notice: after a few steps, `opt.state[p]["step"]` should equal the number of steps taken; with the bug it is always 1.

**Why a researcher cares.** Matching a library digit by digit is how you know you understand an algorithm and how you catch silent convention differences (ε placement, bias correction, decay coupling). [Chapter 18, section 18.3 (d)](../../../tutorial/18_optimization_deep_dive.md) does the same check for 20 steps against `torch.optim.Adam` (largest difference 1.67 × 10⁻¹⁶), and [the line-by-line lesson 6, section 6.9](../../../tutorial/00_transformer_line_by_line_6_loss_schedule_training_step.md) for three steps with the Transformer paper's settings. When an experiment depends on an optimizer's exact behavior, write this kind of three-route test before trusting any result.

## Translation practice

Translate each statement into the appropriate operation before reading code.

“Remember 90 percent of the old signed gradient and add 10 percent of the new one” becomes `m=.9*m+.1*g`; it does not mean updating theta directly with the old gradient. “Keep one second raw moment per parameter” means v has the same shape as theta; it is not one scalar norm shared by all parameters. “Correct missing initial weight at step t” means divide by 1-beta^t; it does not mean divide by t. “Resume after step k” means the next accepted gradient uses step k+1 and the previous moments, not newly initialized zeros.

In [adam.py](adam.py), `Adam(parameters)` owns a copied parameter vector. `step(gradient)` returns independent arrays for m,v,mhat,vhat,update,theta and the new counter. The `parameters` property returns another copy. `state_dict()` emits JSON-compatible lists and numbers, while `from_state_dict()` validates and copies all fields. Supplying malformed data or encountering nonfinite arithmetic leaves an existing optimizer unchanged.

## From a gradient engine to a training loop

At each step, build a fresh array tape at the current parameters, evaluate the loss, call backward, flatten parameter gradients in the established order, then call Adam.step. The order is W1 rows, b1 row, W2 column, and the single coordinate of b2 with shape `(1,1)`, exactly as the delivered manual array model packs them. The tape computes derivatives; Adam consumes numerical derivatives. We do not record Adam's operations on the tape or calculate derivatives through training.

The local dense graph has X `(4,2)`, W1 `(3,2)`, b1 `(1,3)`, W2 `(3,1)`, b2 `(1,1)`. Its equations are `H=tanh(X@W1.T+b1)` and `Z=H@W2+b2`, followed by a mean binary loss. There are 13 parameters. Targets are the XOR truth table: zero for equal inputs and one for unequal inputs. This is a complete toy truth table, not a held-out dataset.

State preservation is part of the computation. The same theta can coexist with different m,v,t histories and then produce different next updates. Exact resume therefore saves parameters, both moments, the count, and hyperparameters together. For stochastic training, full reproducibility also needs data order, random-generator states, schedule position, and other model/training state. This project's fixed full batches have no evolving sampler or schedule; the initial random seed has already been consumed when parameters are created. Loading a state does not prove it has an authentic history or make untrusted contents correct.

### Step by step: one training loop, an exact resume, and Adam with L2 against AdamW

This part writes a complete small training loop in which a hand-derived gradient feeds Adam, saves and restores the full state, shows what is lost when only θ is kept, and then compares the two ways of adding weight decay, with the update lines from Loshchilov and Hutter and from the PyTorch 2.15 documentation.

**Say it aloud.** Algorithm 1's gradient line, "g_t ← ∇_θ f_t(θ_{t−1})", says the gradient is taken at the *old* parameters θ_{t−1}. The loop is: "evaluate the loss and its gradient at the current theta; hand the gradient to Adam; Adam changes theta; repeat." The optimizer state is the five things Adam needs for its next step: θ, m, v, t and the settings (α, β₁, β₂, ε).

**How to think about it.**

1. *Who computes what?* The model and its gradient code (a tape, or a formula) compute g at the current θ. Adam only receives g. It does not know where g came from, and nothing is differentiated through Adam.
2. *Why rebuild the tape every step?* The gradient must be evaluated at the parameters that Adam has now changed; a tape recorded at old parameters would give the old gradient.
3. *What is the state, exactly?* θ, m, v (one number each per parameter), t (one number), and the settings. Losing m, v or t changes every later step (the bias-correction part showed the t case).
4. *What would break a resume?* Saving only θ (the model's weights), resetting t, or loading m and v into the wrong parameter order.
5. *What is NOT state here?* The data order and random-number generators are state for stochastic training; this loop uses the full fixed dataset every step, so it has none.

Here `σ(z) = 1/(1 + e^(−z))` is the **sigmoid function**, not the standard deviation σ of the simulation. It turns a score z into a probability p between 0 and 1. For label y in {0, 1}, the per-example logistic loss is `ℓ(z, y) = −y ln p − (1 − y) ln(1 − p)`, with p = σ(z); L averages ℓ over the four examples.

Derive the gradient before using it:

1. Differentiate the sigmoid: `dp/dz = e^(−z)/(1 + e^(−z))² = p(1 − p)`.
2. Differentiate the loss with respect to p: `dℓ/dp = −y/p + (1 − y)/(1 − p)`.
3. Chain rule: `dℓ/dz = (−y/p + (1 − y)/(1 − p))p(1 − p) = −y(1 − p) + (1 − y)p = p − y`.
4. Since `z = w₁x₁ + w₂x₂ + b`, its derivatives with respect to w₁, w₂ and b are x₁, x₂ and 1. Multiply p − y by each, then average over examples.

**By hand, every step.** One gradient of the logistic loss used below, at θ = (w₁, w₂, b) = (0, 0, 0), for the four points (0, 1), (1, 0.5), (2, −0.5), (3, −1) with labels 0, 0, 1, 1.

1. At θ = 0 every score `z = w₁x₁ + w₂x₂ + b = 0`, so every predicted probability `p = σ(0) = 1/2`.
2. The derivative of one example's loss with respect to z is `p − y`: for the two points labelled 0 it is `1/2 − 0 = 1/2`; for the two labelled 1 it is `1/2 − 1 = −1/2`.
3. `∂L/∂w₁ = mean of (p − y)·x₁ = (½·0 + ½·1 − ½·2 − ½·3)/4 = (0 + 0.5 − 1 − 1.5)/4 = −2/4 = −0.5`.
4. `∂L/∂w₂ = mean of (p − y)·x₂ = (½·1 + ½·0.5 − ½·(−0.5) − ½·(−1))/4 = (0.5 + 0.25 + 0.25 + 0.5)/4 = 1.5/4 = 0.375`.
5. `∂L/∂b = mean of (p − y) = (½ + ½ − ½ − ½)/4 = 0`.
6. Adam's first step with α = 0.1 is `α·g/(|g| + ε)` per coordinate: w₁ moves by approximately +0.1 (gradient negative), w₂ by approximately −0.1, and b does not move (gradient exactly 0). Thus `θ₁ ≈ (0.1, −0.1, 0)`; positive ε makes the nonzero moves slightly smaller.

**In Python, line by line.** Ten steps straight; then five steps, a JSON save, a restore and five more; then a restart from θ alone.

<!-- run:DOC02-16 -->
```python
import json
import math

X = [(0.0, 1.0), (1.0, 0.5), (2.0, -0.5), (3.0, -1.0)]    # four inputs, two features each
Y = [0.0, 0.0, 1.0, 1.0]                                    # their labels


def loss_and_gradient(theta):
    """Mean logistic loss of p = sigmoid(w1*x1 + w2*x2 + b), and its gradient (by hand)."""
    w1, w2, b = theta
    loss, grad = 0.0, [0.0, 0.0, 0.0]
    for (x1, x2), y in zip(X, Y):
        p = 1 / (1 + math.exp(-(w1 * x1 + w2 * x2 + b)))
        loss += -(y * math.log(p) + (1 - y) * math.log(1 - p)) / len(X)
        for j, xj in enumerate((x1, x2, 1.0)):
            grad[j] += (p - y) * xj / len(X)                # d loss / d z = p - y
    return loss, grad


class Adam:
    def __init__(self, theta, alpha=0.1, beta1=0.9, beta2=0.999, eps=1e-8):
        self.state = {"theta": list(theta), "m": [0.0] * len(theta), "v": [0.0] * len(theta), "t": 0,
                      "alpha": alpha, "beta1": beta1, "beta2": beta2, "eps": eps}

    def step(self, grad):
        s = self.state
        s["t"] += 1
        for j, g in enumerate(grad):
            s["m"][j] = s["beta1"] * s["m"][j] + (1 - s["beta1"]) * g
            s["v"][j] = s["beta2"] * s["v"][j] + (1 - s["beta2"]) * g * g
            mhat = s["m"][j] / (1 - s["beta1"] ** s["t"])
            vhat = s["v"][j] / (1 - s["beta2"] ** s["t"])
            s["theta"][j] -= s["alpha"] * mhat / (math.sqrt(vhat) + s["eps"])


def train(opt, steps):
    for _ in range(steps):
        loss, grad = loss_and_gradient(opt.state["theta"])   # gradient at the CURRENT parameters
        opt.step(grad)
    return loss_and_gradient(opt.state["theta"])[0]


straight = Adam([0.0, 0.0, 0.0])
print("10 steps straight:     loss", train(straight, 10), "theta", straight.state["theta"])

first = Adam([0.0, 0.0, 0.0])
train(first, 5)
saved = json.dumps(first.state)                              # everything: theta, m, v, t, settings
resumed = Adam([0.0, 0.0, 0.0])
resumed.state = json.loads(saved)
print("5 + 5, full state:     loss", train(resumed, 5), "theta", resumed.state["theta"])

theta_only = Adam(json.loads(saved)["theta"])                # m, v and t restart at zero
print("5 + 5, theta only:     loss", train(theta_only, 5), "theta", theta_only.state["theta"])
print("full-state resume identical:", resumed.state["theta"] == straight.state["theta"])
```

<!-- out:DOC02-16 -->
```text
10 steps straight:     loss 0.23497135989819756 theta [0.8725495981439692, -0.9474593998083294, -0.8388805097986931]
5 + 5, full state:     loss 0.23497135989819756 theta [0.8725495981439692, -0.9474593998083294, -0.8388805097986931]
5 + 5, theta only:     loss 0.22730001667315336 theta [0.9480376421461261, -0.9846988969101249, -0.8447741870552627]
full-state resume identical: True
```

- Lines 4 and 5 are the fixed dataset: four inputs with two features, and their labels.
- Lines 8 to 17: the loss and its gradient written by hand. Line 13 is the sigmoid `σ(z) = 1/(1 + e^(−z))`. Line 14 is the mean cross-entropy. Lines 15 and 16 add `(p − y)·x_j / 4` for each parameter, with the constant input 1.0 for the bias b.
- Lines 20 to 33: a minimal Adam whose whole state is one dictionary, so it can be saved as JSON. `step` follows Algorithm 1 line by line, with t incremented first (line 27).
- Lines 36 to 40: the training loop. Line 38 computes the gradient at the current θ every step; line 39 hands it to Adam.
- Line 48: `json.dumps` turns the state dictionary into a text string; line 50 turns it back with `json.loads`. JSON keeps Python floats exactly (it writes the shortest decimal that reads back to the same float).
- Line 53 builds an optimizer from θ alone: m, v and t start again at zero.

Read the output: the straight run and the saved-and-restored run end with the same θ in every digit (the last line confirms `True`). The θ-only restart ends somewhere else (loss 0.2273 instead of 0.2350), because its step 6 is treated as a first step of magnitude `α|g|/(|g| + ε)` in each coordinate. Here the restart happened to reach a lower loss. Saving θ alone is insufficient to resume the uninterrupted trajectory exactly. The θ-only restart itself is reproducible when its reset rule, data and settings are specified: repeating this construction gives the same restart loss and optimizer state.

**How to think about it.** An **L2 penalty** adds `(λ/2)‖θ‖₂² = (λ/2)Σ_j θ_j²` to the loss, with λ ≥ 0. The L2 norm `‖θ‖₂ = √(Σ_j θ_j²)` is the vector's Euclidean length; its square is the sum of squared parameter values. This penalty makes large parameter magnitudes costly. For coordinate j, the other coordinates are held fixed, so their derivatives are zero. The power rule gives `∂[(λ/2)θ_j²]/∂θ_j = (λ/2)·2θ_j = λθ_j`. Adding this derivative to the loss gradient gives `g_j + λθ_j`. The factor one half in this convention cancels the 2 from differentiation; a penalty written as `λΣ_j θ_j²` instead would contribute `2λθ_j`. Say it aloud: "add half lambda times the squared length to the loss; add lambda theta to its gradient."

**Say it aloud.** Weight decay, two ways. Loshchilov and Hutter's Algorithm 2 (printed page 3, "Adam with L2 regularization and Adam with decoupled weight decay (AdamW)") puts the decay in one of two places:

- line 6: "g_t ← ∇f_t(θ_{t−1}) + λθ_{t−1}" (L2 regularization: the penalty's derivative is added to the loss gradient);
- line 12: "θ_t ← θ_{t−1} − η_t (α m̂_t/(√v̂_t + ε) + λθ_{t−1})" (decoupled weight decay: the decay is added after Adam's normalization).

The PyTorch 2.15 documentation writes the same two choices. For `torch.optim.Adam` with `weight_decay` λ: "if λ≠0 g_t ← g_t + λθ_{t−1}", and the parameter is described as "weight decay (L2 penalty) (default: 0)". For `torch.optim.AdamW`: "θ_t ← θ_{t−1} − γλθ_{t−1}" before the moment lines, then "θ_t ← θ_t − γ m̂_t/(√v̂_t + ϵ)", where γ is the learning rate; `weight_decay` defaults to 1e-2.

- Say line 6: "g t gets the gradient of f t at theta t minus one, plus lambda theta t minus one."
- Say PyTorch's AdamW decay line: "theta t gets theta t minus one, minus gamma lambda theta t minus one": shrink every weight by the fraction γλ.
- Each symbol: λ ("lambda") is the decay coefficient; `η_t` ("eta t") in the paper is a schedule multiplier (1 for a fixed schedule) that multiplies both the Adam step and the decay; γ ("gamma") in PyTorch is the learning rate.
- The paper's reason (Section 1, printed page 2): "when combined with adaptive gradients, L2 regularization leads to weights with large historic parameter and/or gradient amplitudes being regularized less than they would be when using weight decay."

**By hand, every step.** One step of each, for two weights both equal to 2, with loss gradients 50 and 0.02, λ = 0.1, α = γ = 0.01, defaults otherwise. For this hand comparison set ε = 0; the code restores 10⁻⁸, causing the small differences in its trailing digits. (Chapter 18 uses its own numbers; these are new.)

Adam + L2:

1. Gradients with the decay term: `g = (50 + 0.1·2, 0.02 + 0.1·2) = (50.2, 0.22)`.
2. Step 1 of Adam is `α·g/(|g| + ε)`: `(0.01·50.2/50.2, 0.01·0.22/0.22) = (0.01, 0.01)` (ε dropped).
3. `θ₁ = (1.99, 1.99)`. Without any decay the step would also be (0.01, 0.01): the decay term changed the gradient but the normalization removed its effect.

AdamW (PyTorch's form):

1. Decay first: `θ ← θ − γλθ = 2 − 0.01·0.1·2 = 2 − 0.002 = 1.998`, for both weights.
2. Moments from the loss gradients alone: step 1 moves each weight by `α·g/(|g| + ε) = 0.01`.
3. `θ₁ = 1.998 − 0.01 = 1.988` for both. The decay removed exactly 0.002 from each, whatever its gradient.

**In Python, line by line.** Our two update lines against `torch.optim.Adam(weight_decay=λ)` and `torch.optim.AdamW(weight_decay=λ)`, for one and three steps.

<!-- run:DOC02-17 -->
```python
import math

import torch

alpha, beta1, beta2, eps, lam = 0.01, 0.9, 0.999, 1e-8, 0.1
loss_grad = [50.0, 0.02]                          # gradients of the loss alone, held fixed


def ours(kind, steps):
    theta, m, v = [2.0, 2.0], [0.0, 0.0], [0.0, 0.0]
    for t in range(1, steps + 1):
        for j in range(2):
            g = loss_grad[j]
            if kind == "L2":
                g = g + lam * theta[j]                         # Adam + L2: g_t <- g_t + lambda*theta_{t-1}
            else:
                theta[j] = theta[j] - alpha * lam * theta[j]   # AdamW: theta <- theta - lr*lambda*theta
            m[j] = beta1 * m[j] + (1 - beta1) * g
            v[j] = beta2 * v[j] + (1 - beta2) * g * g
            theta[j] -= alpha * (m[j] / (1 - beta1 ** t)) / (math.sqrt(v[j] / (1 - beta2 ** t)) + eps)
    return theta


def library(cls, steps):
    p = torch.tensor([2.0, 2.0], dtype=torch.float64, requires_grad=True)
    opt = cls([p], lr=alpha, betas=(beta1, beta2), eps=eps, weight_decay=lam)
    for _ in range(steps):
        p.grad = torch.tensor(loss_grad, dtype=torch.float64)
        opt.step()
    return p.detach().tolist()


for steps in (1, 3):
    print(f"after {steps} step(s)")
    print("  Adam + L2, ours        ", ours("L2", steps))
    print("  torch Adam(weight_decay)", library(torch.optim.Adam, steps))
    print("  AdamW, ours            ", ours("W", steps))
    print("  torch AdamW            ", library(torch.optim.AdamW, steps))
```

<!-- out:DOC02-17 -->
```text
after 1 step(s)
  Adam + L2, ours         [1.990000000001992, 1.9900000004545455]
  torch Adam(weight_decay) [1.990000000001992, 1.9900000004545455]
  AdamW, ours             [1.988000000002, 1.9880000049999975]
  torch AdamW             [1.988000000002, 1.9880000049999975]
after 3 step(s)
  Adam + L2, ours         [1.9700000190338889, 1.9700044550392022]
  torch Adam(weight_decay) [1.9700000190338889, 1.9700044550392022]
  AdamW, ours             [1.9640359880059939, 1.9640360029849975]
  torch AdamW             [1.9640359880059939, 1.9640360029849975]
```

- Lines 14 and 15: the L2 version changes the gradient before the moment lines, as in Algorithm 2's line 6 and PyTorch's Adam.
- Lines 16 and 17: the decoupled version shrinks θ by the fraction `α·λ` before the moment lines, as in PyTorch's AdamW. The moments then see only the loss gradient.
- Lines 24 to 30 run the library optimizers with the same settings; `weight_decay=lam` means L2 for `Adam` and decoupled decay for `AdamW`.

Read the output: after one step, 1.99 for both weights under L2 and 1.988 under AdamW, as by hand (the trailing digits come from ε). Our lines and PyTorch agree in every printed digit for both optimizers.

**Picture.**

![Two panels, 500 steps of mean-zero random loss gradients, scale 10 for weight A and 0.01 for weight B, alpha = 0.01, lambda = 0.1. Left, Adam with L2: weight A stays near the no-decay path; weight B is driven to about zero. Right, AdamW: both weights fall together along a curve close to 0.999 to the power t, ending near 0.69.](../../figures/DOC02_adamw.png)

Both weights start at 1. Here "shrink" means the no-decay final weight minus the decay-run final weight, not the change from the start. The no-decay baseline ends at about 1.1098. The two weights receive random loss gradients of the same sign pattern but very different sizes (±10 for A, ±0.01 for B). Left panel, Adam with L2: for A the decay term 0.1θ is tiny next to gradients of size 10, and Adam's normalization divides it by about 10, so A barely decays (the snippet below measures a shrink of 0.05); for B the decay term dominates the gradient and the normalization turns it into nearly full α-sized steps toward zero (shrink 1.10, ending at 0.008). Right panel, AdamW: both final differences round to 0.415. AdamW applies the same direct fractional decay αλ to each selected weight, independently of its moment estimates. The final difference from a no-decay run can still depend on the gradient sequence. The near equality here follows from the matched sign patterns and nearly identical normalized updates; it is not a general property of that final difference.

**By hand, every step.** Separate the direct fraction from the final difference. Set `q = 1 − αλ`. For a prescribed gradient sequence shared by the two runs, let u₁ and u₂ be the signed Adam updates before any decay. The moments, and hence these u values, agree between runs because the supplied gradients agree.

1. Without decay, `θ₁ = θ₀ − u₁` and `θ₂ = θ₀ − u₁ − u₂`.
2. With AdamW, `θ₁ = qθ₀ − u₁` and `θ₂ = q(qθ₀ − u₁) − u₂ = q²θ₀ − qu₁ − u₂`.
3. Subtract the AdamW endpoint from the no-decay endpoint: `θ₂(no decay) − θ₂(AdamW) = (1 − q²)θ₀ − (1 − q)u₁`. The u₂ terms cancel, but u₁ remains.
4. With θ₀ = 1, α = 0.01, λ = 0.1 and ε = 0, q = 0.999. Constant positive gradients give u₁ = 0.01 and difference `0.001999 − 0.00001 = 0.001989`. Constant negative gradients give u₁ = −0.01 and difference `0.001999 + 0.00001 = 0.002009`. The direct fraction αλ is the same in both cases. In a training run, decay can also change future loss gradients by changing θ.

<!-- run:DOC02-18 -->
```python
import math
import random

alpha, beta1, beta2, eps, lam, steps = 0.01, 0.9, 0.999, 1e-8, 0.1, 500
random.seed(0)
signs = [random.choice((-1.0, 1.0)) for _ in range(steps)]    # a mean-zero loss gradient: +-scale
scales = [10.0, 0.01]                                          # weight A: large gradients; B: small


def run(kind):
    theta, m, v = [1.0, 1.0], [0.0, 0.0], [0.0, 0.0]
    for t in range(1, steps + 1):
        for j in range(2):
            g = scales[j] * signs[t - 1]
            if kind == "Adam+L2":
                g = g + lam * theta[j]                         # Algorithm 2, line 6 (L2)
            elif kind == "AdamW":
                theta[j] -= alpha * lam * theta[j]             # PyTorch AdamW's decay line
            m[j] = beta1 * m[j] + (1 - beta1) * g
            v[j] = beta2 * v[j] + (1 - beta2) * g * g
            theta[j] -= alpha * (m[j] / (1 - beta1 ** t)) / (math.sqrt(v[j] / (1 - beta2 ** t)) + eps)
    return theta


base = run("none")
for kind in ("Adam+L2", "AdamW"):
    th = run(kind)
    print(f"{kind:8s}: theta = [{th[0]:.4f}, {th[1]:.4f}]   shrink caused by the decay = "
          f"[{base[0] - th[0]:.4f}, {base[1] - th[1]:.4f}]")
print(f"no decay: theta = [{base[0]:.4f}, {base[1]:.4f}]")
print("AdamW with zero loss gradient would give 1*(1 - alpha*lam)^steps =", (1 - alpha * lam) ** steps)
```

<!-- out:DOC02-18 -->
```text
Adam+L2 : theta = [1.0595, 0.0080]   shrink caused by the decay = [0.0503, 1.1018]
AdamW   : theta = [0.6945, 0.6945]   shrink caused by the decay = [0.4153, 0.4153]
no decay: theta = [1.1098, 1.1098]
AdamW with zero loss gradient would give 1*(1 - alpha*lam)^steps = 0.6063789448611847
```

**Common mistake.** Reading AdamW's `weight_decay` as "the fraction removed per step". In PyTorch the per-step fraction is `lr × weight_decay` (the documented line `θ_t ← θ_{t−1} − γλθ_{t−1}`); with the defaults lr = 0.001 and weight_decay = 0.01 that is 10⁻⁵ per step, not 1 percent. In Loshchilov and Hutter's line 12, the decay is multiplied by the schedule multiplier `η_t`, not by α, so the paper's λ and PyTorch's `weight_decay` are not the same number: the same decay needs `λ_paper = α × weight_decay_torch`.

<!-- run:DOC02-19 -->
```python
import torch

p = torch.tensor([1.0], dtype=torch.float64, requires_grad=True)
opt = torch.optim.AdamW([p], lr=1e-3, weight_decay=1e-2)       # the documented defaults
for _ in range(1000):
    p.grad = torch.zeros(1, dtype=torch.float64)               # no loss gradient: decay only
    opt.step()
print("after 1000 steps:", p.item())
print("(1 - lr*wd)^1000:", (1 - 1e-3 * 1e-2) ** 1000, "   the misreading (1 - wd)^1000:", (1 - 1e-2) ** 1000)
```

<!-- out:DOC02-19 -->
```text
after 1000 steps: 0.9900497842463938
(1 - lr*wd)^1000: 0.9900497842463927    the misreading (1 - wd)^1000: 4.317124741065786e-05
```

Read the output: after 1000 steps of pure decay the weight is 0.990, matching `(1 − 10⁻⁵)^1000`; the misreading would predict 4.3 × 10⁻⁵. How to notice: run a few steps with a zero gradient and measure the shrink factor per step; it should equal `1 − lr·weight_decay`. When a learning-rate schedule changes `lr`, PyTorch's decay changes with it, which matches the paper's use of `η_t` for both terms.

**Why a researcher cares.** Large language models are trained with AdamW ([Chapter 18, section 18.3 (e)](../../../tutorial/18_optimization_deep_dive.md) and section 18.7 on which parameters to decay; [the line-by-line lesson 6, section 6.10](../../../tutorial/00_transformer_line_by_line_6_loss_schedule_training_step.md) builds the optimizer). A paper that reports "weight decay 0.1" may mean a coefficient multiplied by the learning rate (PyTorch) or by a schedule multiplier only (Loshchilov and Hutter's notation); check which before copying the number. And always save the whole optimizer state with a checkpoint, as the snippet above shows.

## What our recreation measures

The fixed hand and mixed traces compare NumPy updates with 80-digit Decimal moments rebuilt from explicit weighted sums. The quadratic has known minimum theta*=[1,-2,.5] and curvature coefficients [1,10,100]. Its loss is `.5*sum(c*(theta-theta*)^2)`, so its gradient is `c*(theta-theta*)`. A plain gradient-descent coordinate follows `theta_t-theta*=(1-alpha*c)^t*(theta0-theta*)`; our baseline rate 0.01 is below 2/max(c)=.02. The independently evolving Decimal trajectory checks Adam on this objective.

The dense demonstration then compares an Adam-driven array tape with a separate indexed optimizer using manual array gradients. Plain gradient descent is checked against the manual scalar network. Three fixed seeds and 500 fixed updates are all reported. Both rates were declared before execution. Loss decrease within a configured run is a mechanism demonstration. Unequal rates, a tiny training table, and no timing or tuning study cannot establish optimizer dominance. The exact comparison counts and acceptance tolerances live in [PROTOCOL.md](PROTOCOL.md), with observed values in REPORT.md (not included in public edition).

### Step by step: Adam, gradient descent and momentum on one badly scaled bowl

This part works out why plain gradient descent on a quadratic follows the closed form the original states, runs the first two steps of three optimizers by hand on a bowl that is 25 times steeper in one direction, draws their paths, and then multiplies every gradient by 100 to see which optimizer notices.

**Say it aloud.** The original states, for the quadratic `.5*sum(c*(theta-theta*)^2)`, that "A plain gradient-descent coordinate follows `theta_t-theta*=(1-alpha*c)^t*(theta0-theta*)`".

- Say it: "theta t minus theta star equals one minus alpha c, to the power t, times theta zero minus theta star."
- Each symbol: `θ*` ("theta star") is the minimum; `c` is the curvature of that coordinate (how steep the bowl is along it); `1 − αc` is the factor by which the distance to the minimum is multiplied at each step.
- By meaning: "each gradient-descent step multiplies the distance to the bottom by one minus alpha c."
- Momentum here is the heavy-ball form used by PyTorch's SGD and in [Chapter 18, section 18.3 (b)](../../../tutorial/18_optimization_deep_dive.md): `vel_t = β·vel_{t−1} + g_t`, `θ_t = θ_{t−1} − η·vel_t`, starting with `vel₀ = 0`. Here η ("eta") is the learning rate of GD or momentum. It is not the dimensionless schedule multiplier η_t in the AdamW paper above.

**How to think about it.**

1. *Why the power of t?* The gradient of `½c(θ − θ*)²` is `c(θ − θ*)`, so one step gives `θ_t − θ* = (θ_{t−1} − θ*) − αc(θ_{t−1} − θ*) = (1 − αc)(θ_{t−1} − θ*)`. Repeat t times.
2. *When does gradient descent converge?* When `|1 − αc| < 1` for every coordinate, that is `0 < α < 2/c_max`. The steepest direction sets the limit, and the shallow directions then move slowly.
3. *What does Adam change?* For these initial gradients, each coordinate's step is about α in size, so the shallow direction is no longer starved. But near the bottom Adam's steps must shrink for it to settle, which (for noisy gradients) needs a decaying α.
4. *What would a fair comparison need?* Rates chosen before the run for each method, several problems, and a stated measure. The original insists on this: "Unequal rates, a tiny training table, and no timing or tuning study cannot establish optimizer dominance."

**By hand, every step.** The bowl `f(x, y) = ½(x² + 25y²)`, gradient `(x, 25y)`, start (−4, 1.5), where `f = ½(16 + 25·2.25) = ½(16 + 56.25) = 36.125`. Gradient descent is stable for `η < 2/25 = 0.08`; take η = 0.075 for GD, η = 0.02 with β = 0.9 for momentum, and α = 0.2 for Adam (rates chosen once, not tuned).

Gradient descent, η = 0.075. The factors are `1 − 0.075·1 = 0.925` for x and `1 − 0.075·25 = 1 − 1.875 = −0.875` for y (negative: y changes sign every step).

1. Step 1: `g = (−4, 25·1.5) = (−4, 37.5)`. `θ₁ = (−4 − 0.075·(−4), 1.5 − 0.075·37.5) = (−4 + 0.3, 1.5 − 2.8125) = (−3.7, −1.3125)`.
2. Step 2: `g = (−3.7, −32.8125)`. `θ₂ = (−3.7 + 0.2775, −1.3125 + 2.4609375) = (−3.4225, 1.1484375)` exactly.

Momentum, η = 0.02, β = 0.9.

1. Step 1: `vel = 0.9·0 + (−4, 37.5) = (−4, 37.5)`. `θ₁ = (−4 + 0.08, 1.5 − 0.75) = (−3.92, 0.75)`.
2. Step 2: `g = (−3.92, 25·0.75) = (−3.92, 18.75)`. `vel = 0.9·(−4, 37.5) + (−3.92, 18.75) = (−3.6 − 3.92, 33.75 + 18.75) = (−7.52, 52.5)`.
3. `θ₂ = (−3.92 + 0.02·7.52, 0.75 − 0.02·52.5) = (−3.92 + 0.1504, 0.75 − 1.05) = (−3.7696, −0.3)`.

Adam, α = 0.2, defaults otherwise. Set ε = 0 for this hand comparison; DOC02-20 uses 10⁻⁸. Keep exact expressions until their displayed rounding to nine decimal places.

1. Step 1: both gradients are nonzero, so each coordinate moves by α against its gradient sign: `θ₁ = (−4 + 0.2, 1.5 − 0.2) = (−3.8, 1.3)`.
2. Step 2, x: `g = −3.8`; `m = 0.9·(−0.4) + 0.1·(−3.8) = −0.74`; `v = 0.999·0.016 + 0.001·14.44 = 0.030424`.
3. `m̂ = −0.74/0.19 ≈ −3.894736842`; `v̂ = 0.030424/0.001999 ≈ 15.219609805`; `√v̂ ≈ 3.901231832`. The signed step `Δ_x = 0.2m̂/√v̂ ≈ −0.199667029`; `x₂ = −3.8 − Δ_x ≈ −3.600332971`.
4. Step 2, y: `g = 25·1.3 = 32.5`; `m = 0.9·3.75 + 0.1·32.5 = 6.625`; `v = 0.999·1.40625 + 0.001·1056.25 = 1.40484375 + 1.05625 = 2.46109375`.
5. `m̂ = 6.625/0.19 ≈ 34.868421053`; `v̂ = 2.46109375/0.001999 ≈ 1231.162456228`; `√v̂ ≈ 35.087924650`. The signed step `Δ_y = 0.2m̂/√v̂ ≈ 0.198748837`; `y₂ = 1.3 − Δ_y ≈ 1.101251163`.

Adam moved both coordinates by almost exactly 0.2 per step, although the y-gradient is about nine times the x-gradient.

**In Python, line by line.** The three optimizers for 100 steps on the bowl, then the same bowl with every gradient 100 times larger, with the same rates.

<!-- run:DOC02-20 -->
```python
import numpy as np


def run(scale, steps):
    c = scale * np.array([1.0, 25.0])             # f(x, y) = 0.5*scale*(x^2 + 25*y^2)
    f = lambda p: 0.5 * float(c @ (p * p))

    def gd(p, state, eta=0.075):
        return p - eta * c * p

    def momentum(p, state, eta=0.02, beta=0.9):
        state["vel"] = beta * state.get("vel", 0.0) + c * p     # v_t = beta*v_{t-1} + g_t
        return p - eta * state["vel"]

    def adam(p, state, alpha=0.2, b1=0.9, b2=0.999, eps=1e-8):
        t = state["t"] = state.get("t", 0) + 1
        g = c * p
        state["m"] = b1 * state.get("m", 0.0) + (1 - b1) * g
        state["v"] = b2 * state.get("v", 0.0) + (1 - b2) * g * g
        return p - alpha * (state["m"] / (1 - b1 ** t)) / (np.sqrt(state["v"] / (1 - b2 ** t)) + eps)

    start = np.array([-4.0, 1.5])
    print(f"scale {scale}: start {start}, f = {f(start)}")
    for name, step in [("GD, eta=0.075", gd), ("momentum, eta=0.02", momentum), ("Adam, alpha=0.2", adam)]:
        p, state, report = start.copy(), {}, []
        for t in range(1, steps + 1):
            p = step(p, state)
            if t == 2:
                report.append(f"theta_2={np.round(p, 4)}")
            if t in (10, 30, 100):
                report.append(f"f_{t}={f(p):.4g}")
        print(f"  {name:19s} " + "  ".join(report))


run(1.0, 100)
run(100.0, 30)                                    # the same bowl with every gradient 100 times larger
```

<!-- out:DOC02-20 -->
```text
scale 1.0: start [-4.   1.5], f = 36.125
  GD, eta=0.075       theta_2=[-3.4225  1.1484]  f_10=3.629  f_30=0.08373  f_100=1.354e-06
  momentum, eta=0.02  theta_2=[-3.7696 -0.3   ]  f_10=0.971  f_30=1.212  f_100=0.0003779
  Adam, alpha=0.2     theta_2=[-3.6003  1.1013]  f_10=2.778  f_30=0.5862  f_100=0.00074
scale 100.0: start [-4.   1.5], f = 3612.5
  GD, eta=0.075       theta_2=[ -169.    52173.375]  f_10=7.289e+48  f_30=4.896e+139
  momentum, eta=0.02  theta_2=[3.200e+00 3.534e+03]  f_10=1.274e+37  f_30=2.422e+104
  Adam, alpha=0.2     theta_2=[-3.6003  1.1013]  f_10=277.8  f_30=58.62
```

- Line 5: `scale` multiplies every curvature, so the second call makes every gradient 100 times larger while the minimum stays at (0, 0).
- Line 6: a `lambda` is a one-line function; `c @ (p * p)` is `c_x x² + c_y y²`.
- Lines 8 to 20: three step functions with the same signature `(p, state)`. `state` is a dictionary that keeps each optimizer's memory between calls (`state.get("vel", 0.0)` returns 0.0 on the first call, before anything is stored).
- Line 12: momentum's velocity, as in PyTorch's `SGD(momentum=0.9)`. Lines 15 to 20: Algorithm 1.
- Lines 24 to 32: run each optimizer, record θ after 2 steps and the loss at steps 10, 30 and 100.
- Line 36: the scaled bowl is run for only 30 steps, because the diverging methods would overflow to infinity before step 100.

Read the output. On the original bowl, θ₂ matches the hand values for all three. At step 100, gradient descent has the lowest loss (1.4 × 10⁻⁶), then momentum (3.8 × 10⁻⁴), then Adam (7.4 × 10⁻⁴); at step 10 momentum is ahead; at step 30 gradient descent. So the ranking depends on the step at which you look, and on these particular rates: no "best optimizer" follows. On the scaled bowl, gradient descent and momentum diverge (η = 0.075 is now far above the limit `2/2500`), while Adam's θ₂ agrees to the printed four decimal places and its printed losses scale by 100. With positive ε the paths are approximately, not exactly, scale invariant. That is the scale invariance of the previous parts, seen in a whole run.

**Picture.**

![Contour plot of f(x, y) = 0.5(x^2 + 25 y^2) for x from −4.5 to 1 and y from −2 to 2, with three paths of 30 steps from (−4, 1.5): gradient descent zigzags in y while moving steadily in x; momentum overshoots in wide swings; Adam moves diagonally in nearly equal x and y steps at first and then curves in. A second panel shows the loss against the step on a log scale for the three methods over 100 steps.](../../figures/DOC02_bowl_paths.png)

**Moving picture.** [Three update rules on one badly scaled bowl](../../viz/pages/DOC02_adam_on_a_badly_scaled_bowl.html) Follow gradient descent, momentum and Adam from (−4, 1.5) on f(x, y) = ½(x² + 25y²), using the lesson’s rates 0.075, 0.02 and 0.2. Inspect Adam’s moments and its signed update, then replay with bias correction off. Open the file in a browser (double-click it; it needs no server and no internet). It has 7 steps with a line to say aloud at each, a shared step slider and an Adam bias-correction switch, 2 questions to answer before you look, and a Python program that prints the same numbers. First calculate the initial gradient (−4, 37.5), the first GD point and Adam’s first raw moments by hand.

Left panel: gradient descent flips the sign of y every step (factor −0.875) while x shrinks by 0.925 per step; momentum builds speed and swings past the axis; Adam's first steps go diagonally, because it moves each coordinate by about α = 0.2, and then it curves toward the bottom. Right panel: the loss curves cross; which method is "ahead" depends on the step chosen. Conclude: the picture explains each method's mechanism; it does not rank them.

**Common mistake.** Choosing a gradient-descent rate from the shallow direction. Here the limit is set by the steep direction, `η < 2/25 = 0.08`; a rate slightly above it, η = 0.085, gives the y-factor `1 − 0.085·25 = −1.125`, and the run diverges slowly while x still improves.

<!-- run:DOC02-21 -->
```python
c = (1.0, 25.0)
for eta in (0.075, 0.08, 0.085):
    x, y = -4.0, 1.5
    for t in range(1, 41):
        x, y = x - eta * c[0] * x, y - eta * c[1] * y
    factors = (1 - eta * c[0], 1 - eta * c[1])
    print(f"eta = {eta}: factors {factors[0]:.3f}, {factors[1]:.3f};  after 40 steps x = {x:.4f}, y = {y:.4g}")
```

<!-- out:DOC02-21 -->
```text
eta = 0.075: factors 0.925, -0.875;  after 40 steps x = -0.1769, y = 0.007185
eta = 0.08: factors 0.920, -1.000;  after 40 steps x = -0.1424, y = 1.5
eta = 0.085: factors 0.915, -1.125;  after 40 steps x = -0.1145, y = 166.8
```

Read the output: with η = 0.075 both coordinates shrink; with η = 0.08 the y-factor is exactly −1 and y flips between ±1.5 forever; with η = 0.085, |y| has grown from 1.5 to more than 100 after 40 steps while x looks healthy. How to notice: compute `1 − ηc` for the largest curvature before running, or watch one coordinate's sign alternate with growing size.

**Why a researcher cares.** This is the cartoon behind the original's quadratic test (curvatures 1, 10, 100) and behind [Chapter 18, section 18.2](../../../tutorial/18_optimization_deep_dive.md), which uses a 100-to-1 bowl. Real losses have curvatures spread over many orders of magnitude, so gradient descent's rate is capped by the steepest direction. Adam's per-coordinate normalization removes that cap for directions aligned with the coordinates; a bowl rotated away from the axes would mix them, and Adam's advantage would shrink. When you compare optimizers, fix the rates before the run, report several checkpoints, and try a rescaled problem, as done here.

## Convergence and the boundary of the evidence

Convergence is a limiting claim about a sequence, not simply that one finite run ended with lower loss. A convex function lies at or below the line segment joining any two points on its graph; such a structure is already more restrictive than general neural-network objectives. An online regret analysis compares accumulated losses with those of one best fixed choice in hindsight. It does not automatically describe every constant-rate neural training run.

The original paper's theoretical discussion considered convex losses, bounded gradients and iterates, and particular decaying schedules. The later primary work by [Reddi, Kale, and Kumar](https://www.satyenkale.com/papers/amsgrad.pdf) identified a problem with that analysis and supplied a convex nonconvergence example. Its AMSGrad proposal changes second-moment memory; it is a distinct algorithm. We neither substitute it for Algorithm 1 nor reproduce its counterexample here. This tutorial claims no general convergence guarantee for Adam, and a finite quadratic success would not repair a faulty universal proof.

### Step by step: what "converges" means, and Reddi, Kale and Kumar's counterexample run

This part defines the words the original uses (convergence, convex, regret), then runs the convex counterexample that Reddi, Kale and Kumar published against the paper's convergence argument, by hand for three steps and in Python for 30 000 steps. The original recreation deliberately does not reproduce it ("We neither substitute it for Algorithm 1 nor reproduce its counterexample here"); this layer does, as a separate demonstration, so you can see the claim instead of taking it on trust.

**Say it aloud.** Reddi, Kale and Kumar (ICLR 2018, Section 3, printed page 4) consider, on the feasible set F = [−1, 1], the sequence of linear functions

`f_t(x) = Cx` for t mod 3 = 1, and `f_t(x) = −x` otherwise, with C > 2,

and write: "Suppose β₁ = 0 and β₂ = 1/(1 + C²). We show that ADAM converges to a highly suboptimal solution of x = +1 for this setting." Their Theorem 1: "There is an online convex optimization problem where ADAM has non-zero average regret".

- Say it: "f t of x equals C x when t leaves remainder one on division by three, and minus x otherwise."
- Each symbol: `t mod 3` is the remainder of t divided by 3 (so steps 1, 4, 7, … use Cx); `x` is the single parameter, kept inside [−1, 1] by **projection**, written `Π(x)` ("Pi of x"): `Π(x) = max(−1, min(1, x))` clips x to [−1, 1], moving an outside point to the nearest end; C is a constant larger than 2; the **regret** after T steps is `R_T = Σ_t f_t(x_t) − min_x Σ_t f_t(x)`: the total loss of the algorithm minus the total loss of the best single fixed point, chosen with hindsight. Here x_t in the regret formula is the choice before update t; the snippet prints x after the update.
- By meaning: "every three steps the loss pushes x down hard once and up gently twice; on balance, down is right, but Adam goes up."
- **Convergence** (the original's definition) is a statement about the limit of an infinite sequence; "average regret → 0" (`R_T/T → 0`) is the version used in this online setting.
- **Convex** means the graph lies on or below every chord; linear functions are convex, so this is the friendliest possible setting.

**How to think about it.**

1. *Which point is best?* Over one cycle of three steps the total loss is `Cx − x − x = (C − 2)x`, which is smallest at x = −1 because C − 2 > 0.
2. *Why does Adam go the wrong way?* With β₂ = 1/(1 + C²) = 0.1 for C = 3, v forgets almost everything each step. The large gradient C arrives with a large v (so its step is divided by about C), while the two −1 gradients arrive immediately after v has collapsed back near 1 (so their steps are hardly divided at all). The authors: "The large gradient C is unable to counteract this effect since it is scaled down by a factor of almost C".
3. *What fixes it?* AMSGrad (their Algorithm 2) uses "v̂_t = max(v̂_{t−1}, v_t)". Their hat means the running maximum of raw v, not Kingma and Ba's bias correction. Call it `v_max,t = max(v_max,t−1, v_t)`, starting at 0. In this uncorrected form the denominator never shrinks; projected gradient descent (their "SGD") has no denominator at all.
4. *What is the setting exactly?* Their analysis framework has no bias correction, ε = 0, a decaying step `α_t = α/√t`, and projection. The snippet also runs Kingma and Ba's Algorithm 1 (bias correction and ε) with the same projection, to show the conclusion does not depend on those details here.
5. *What does it NOT show?* That Adam fails on neural networks. It shows that the paper's general convergence proof cannot be correct, because a counterexample exists inside its own assumptions (convex losses, bounded gradients).

**By hand, every step.** C = 3, β₁ = 0 (so m_t = g_t), β₂ = 0.1, α = 0.5, start x = 0, step `α_t = 0.5/√t`, update `x ← Π(x − α_t g_t/√v_t)`.

The decimal approximations below keep six decimal places. Carry the exact expressions between steps.

1. t = 1, g = 3: `v₁ = 0.1·0 + 0.9·9 = 8.1`; `√v₁ ≈ 2.846050`; `x₁ = −1.5/√8.1 ≈ −0.527046`. Projection does not change this point.
2. t = 2, g = −1: `v₂ = 0.1·8.1 + 0.9 = 1.71`. The upward move is `δ₂ = 0.5/(√2·√1.71) ≈ 0.270369`; `x₂ = −1.5/√8.1 + δ₂ ≈ −0.256677`.
3. t = 3, g = −1: `v₃ = 0.1·1.71 + 0.9 = 1.071`. The upward move is `δ₃ = 0.5/(√3·√1.071) ≈ 0.278942`; `x₃ = x₂ + δ₃ ≈ +0.022265`, with x₂ evaluated before rounding.
4. After one cycle x is above its start. In the limiting repeating cycle, solve `v_C = 0.1v_b + 8.1`, `v_a = 0.1v_C + 0.9`, `v_b = 0.1v_a + 0.9`: `v_C = 911/111`, `v_a = 191/111`, `v_b = 119/111`. Before projection, and treating α_t as nearly constant over a late cycle, the signed movement in units of α_t is `D = −3/√(911/111) + 1/√(191/111) + 1/√(119/111) ≈ +0.680950`. Problem 7 derives this formula. Positive D pushes x toward +1; a C step still pulls x below the boundary before the two −1 steps return it.
5. Under the same nearly constant-step approximation, projected gradient descent has unconstrained cycle movement `−3 + 1 + 1 = −1` units: down, toward the best point.
6. If every loss were evaluated exactly at x = +1, the loss per cycle would be `3 − 1 − 1 = 1`, versus `−3 + 1 + 1 = −1` at x = −1. The regret would be 2 per cycle, or `2/3 ≈ 0.666667` per step. The actual finite trajectory dips below +1, so its measured average need not equal 2/3.

**In Python, line by line.**

<!-- run:DOC02-22 -->
```python
import math

C = 3.0                                           # the counterexample needs C > 2
beta2 = 1 / (1 + C * C)                           # = 0.1, the theorem's choice; beta1 = 0
alpha, T = 0.5, 30_000


def grad(t):
    return C if t % 3 == 1 else -1.0              # f_t(x) = C*x when t mod 3 = 1, otherwise -x


def project(x):
    return max(-1.0, min(1.0, x))                 # the feasible set F = [-1, 1]


def run(method):
    x, v, vmax = 0.0, 0.0, 0.0
    regret = 0.0
    for t in range(1, T + 1):
        g = grad(t)
        regret += g * x - g * (-1.0)              # loss of x minus loss of the best fixed point -1
        v = beta2 * v + (1 - beta2) * g * g
        vmax = max(vmax, v)
        step = alpha / math.sqrt(t)               # alpha_t = alpha / sqrt(t)
        if method == "Adam":
            x = project(x - step * g / math.sqrt(v))
        elif method == "Alg. 1":                  # Kingma and Ba: bias correction and eps, then project
            x = project(x - step * g / (math.sqrt(v / (1 - beta2 ** t)) + 1e-8))
        elif method == "AMSGrad":
            x = project(x - step * g / math.sqrt(vmax))
        else:                                     # projected gradient descent (SGD in the paper)
            x = project(x - step * g)
        if t in (3, 300, 30000):
            print(f"  {method:8s} t={t:6d}: x = {x:+.4f}   average regret R_t/t = {regret / t:.4f}")
    return x


for method in ("Adam", "Alg. 1", "AMSGrad", "SGD"):
    run(method)
```

<!-- out:DOC02-22 -->
```text
  Adam     t=     3: x = +0.0223   average regret R_t/t = 0.5946
  Adam     t=   300: x = +1.0000   average regret R_t/t = 0.6680
  Adam     t= 30000: x = +1.0000   average regret R_t/t = 0.6690
  Alg. 1   t=     3: x = +0.0478   average regret R_t/t = 0.5770
  Alg. 1   t=   300: x = +1.0000   average regret R_t/t = 0.6690
  Alg. 1   t= 30000: x = +1.0000   average regret R_t/t = 0.6690
  AMSGrad  t=     3: x = -0.3014   average regret R_t/t = 0.6433
  AMSGrad  t=   300: x = -0.9798   average regret R_t/t = 0.0517
  AMSGrad  t= 30000: x = -0.9980   average regret R_t/t = 0.0035
  SGD      t=     3: x = -0.3578   average regret R_t/t = 0.8821
  SGD      t=   300: x = -0.9422   average regret R_t/t = 0.0998
  SGD      t= 30000: x = -0.9942   average regret R_t/t = 0.0097
```

- Lines 3 and 4: C = 3 and the theorem's β₂ = 1/(1 + C²) = 0.1; β₁ = 0 is built in by using g itself instead of a moving average m.
- Line 9: the gradient of `f_t` is the constant C or −1. Line 13: projection onto [−1, 1] is "clip to the interval".
- Line 21 adds this step's regret against the fixed point −1: `f_t(x_t) − f_t(−1) = g·x − g·(−1)`.
- Lines 22 and 23: the second moment and its running maximum (the AMSGrad change).
- Line 24 is the decaying step size `α/√t`. Lines 25 to 32: four update rules, all followed by projection.

Read the output. Adam (Reddi et al.'s version) and Algorithm 1 are both at x = +1 at the ends of the cycles reported at steps 300 and 30 000. They dip below +1 on each C step and return during the two −1 steps. At step 30 000 their average regret rounds to 0.6690, above `2/3 ≈ 0.6667` (four decimal places). Once the cycle returns to +1, its dips are proportional to 1/√t; their cumulative contribution divided by T tends to zero. This explains the limiting 2/3, without calling 0.6690 equal to it. AMSGrad and projected gradient descent approach −1, and their average regret falls toward 0 (0.0035 and 0.0097 at step 30 000). The first Adam line matches hand step 3: +0.0223. The other three methods were not calculated step by step in that hand example.

**Picture.**

![Two panels for 3000 steps of the counterexample, with C = 3. Left: x_t against t on a log axis; the Adam and Algorithm 1 curves rise to +1 at cycle ends within about 100 steps, with shrinking dips between them; the AMSGrad and projected gradient descent curves fall toward −1. Right: the average regret R_t / t against t; the two Adam curves remain near 2/3, the other two decrease toward 0.](../../figures/DOC02_reddi.png)

Left panel: the four methods start together at x = 0; within a hundred steps the two Adam variants return to the worst point of the cycle-averaged objective, +1, at cycle ends, the other two head for −1. Right panel: average regret, the quantity in Theorem 1; a method "converges" in this setting when its curve goes to 0. At step 3000 the Adam averages are about 0.6723 and 0.6725 (four decimal places), close to the reference line 2/3. The left panel still contains small dips below +1; it does not show a constant iterate. Conclude: a convex, one-dimensional, bounded problem is enough to make Adam with these betas fail, which is why the original says it "claims no general convergence guarantee for Adam".

**Common mistake.** Reading a falling loss in one finite run as convergence. The snippet runs Adam with a constant α = 0.1 on `f(θ) = |θ|`, a convex function with its minimum at 0.

At θ > 0 the derivative is +1; at θ < 0 it is −1. At zero, the difference quotient is `(|h| − |0|)/h = |h|/h`: it is −1 for h < 0 and +1 for h > 0. The two limits disagree, so no derivative exists there. For a convex scalar function f, a **subgradient** s at a point a is a slope whose line lies below the whole graph: `f(z) ≥ f(a) + s(z − a)` for every z. At a = 0 for absolute value this requires `|z| ≥ sz`. Positive z requires s ≤ 1; negative z requires s ≥ −1. Thus every s in [−1, 1] works, and the code chooses −1 at zero. Say it aloud: "use the derivative away from the corner and a subgradient at the corner." This choice is part of the update rule; it does not make the function differentiable at zero.

<!-- run:DOC02-23 -->
```python
import math

alpha, beta1, beta2, eps = 0.1, 0.9, 0.999, 1e-8
theta, m, v = 1.0, 0.0, 0.0
history = []
for t in range(1, 401):
    g = 1.0 if theta > 0 else -1.0                # derivative off zero; chosen subgradient -1 at zero
    m = beta1 * m + (1 - beta1) * g
    v = beta2 * v + (1 - beta2) * g * g
    theta -= alpha * (m / (1 - beta1 ** t)) / (math.sqrt(v / (1 - beta2 ** t)) + eps)
    history.append(abs(theta))
for t in (5, 10, 20, 50, 100, 200, 400):
    print(f"t = {t:3d}: loss |theta| = {history[t - 1]:.4f}")
print("largest loss over steps 301-400:", round(max(history[300:]), 4),
      "  smallest:", round(min(history[300:]), 6))
```

<!-- out:DOC02-23 -->
```text
t =   5: loss |theta| = 0.5000
t =  10: loss |theta| = 0.0000
t =  20: loss |theta| = 0.1574
t =  50: loss |theta| = 0.0009
t = 100: loss |theta| = 0.0173
t = 200: loss |theta| = 0.0197
t = 400: loss |theta| = 0.0002
largest loss over steps 301-400: 0.0302   smallest: 0.000218
```

Read the output. The loss falls from 1 to about 0 at step 10 (ten steps of size α = 0.1 from θ = 1), and a report written at step 10 would announce success. But the momentum in m carries θ past 0, the loss is 0.157 at step 20, and over steps 301 to 400 it still swings between 0.0002 and 0.03: this 400-step run still oscillates. A finite window does not prove what an infinite continuation does. How to notice: report the loss at several checkpoints and its range over a late window, not one number; and state the step-size schedule, since convergence results such as Reddi et al.'s need `α_t → 0`.

**Why a researcher cares.** A published proof can be wrong; the way to find out is to look for a counterexample inside its assumptions, as Reddi, Kale and Kumar did, and a few lines of code can then show it to anyone. In practice, β₂ close to 1 (0.98 to 0.999) makes the failure above much less likely; the authors note "using large β₂ helps", although Theorem 2 of their paper extends the failure to any constant β₁ < √β₂. The feasible set and projection used here are the constrained-optimization setting of [lesson 049](../../lessons/05_calculus/049_constraints_and_lagrange_multipliers.md): a minimum on a boundary of the feasible set need not have a zero gradient. A projection can remove an outward step. It does not remove an inward step, such as Adam's C step at +1 here. [Chapter 18, section 18.4](../../../tutorial/18_optimization_deep_dive.md) shows the practical counterpart: Adam with a decaying learning rate.

## Exercises

Attempt all 18 tasks in [EXERCISES.md](EXERCISES.md), including algebra, shape reasoning, state recovery, code reading, and evidence criticism. Write predictions before running code. Questions about expectation require stating the moment assumptions, not just reciting the correction factor.

## Worked solutions

[SOLUTIONS.md](SOLUTIONS.md) gives each derivation and implementation decision. Use it after a genuine attempt, then compare your reasoning with the independent controls: omitting correction, moving epsilon, centering the second moment, using the wrong time, reversing the update sign, and resetting state.

## Checkpoint

Without code, derive the geometric weight sum, calculate the first two hand updates, and show why preserving only theta changes continuation. State why an unbiased corrected moment does not imply an unbiased ratio or universal convergence. Then execute the unit suite and the complete replay from an unrelated working directory. You are ready to build a broader optimizer study when you can explain both the successful comparisons and the claims this small recreation cannot support.

## Thinking like a researcher

### Questions to ask every time

Use this list whenever a paper, a library or your own code says "we use Adam".

1. **Which algorithm, exactly?** Bias correction or not? ε inside or outside the root, and at what value? The corrected-moment form or the rearranged form with ε̂? AMSGrad? Decay as L2 or decoupled, and multiplied by the learning rate or not?
2. **Settings.** α, β₁, β₂, ε, the schedule, and how many steps. The Transformer paper's β₂ = 0.98 and ε = 10⁻⁹ differ from the library defaults 0.999 and 10⁻⁸.
3. **State.** Is m, v and t saved with each checkpoint? Is t per parameter or global? What happens to a parameter that receives no gradient on a step (PyTorch skips a `None` gradient but steps on a zero gradient)?
4. **Scale.** How large are the gradients compared with ε? Which parameters have gradients near or below ε?
5. **Assumptions behind a claim.** Is a stated bound exact, or "approximately"? Is a convergence statement for convex losses, with which schedule? Is an unbiasedness statement about m̂ alone, or about the ratio?
6. **Evidence.** Which comparisons were fixed before the run (rates, seeds, checkpoints)? Would the conclusion survive a rescaled problem, a different checkpoint, a different seed?

### Where this lives in real systems

Every pointer below was opened and checked on 2026-12-08.

- `code/03_train_tiny_gpt.py` lines 120 and 121: the course's small GPT is trained with `torch.optim.AdamW(model.parameters(), lr=3e-3, betas=(0.9, 0.98), weight_decay=0.1)`, with warmup and cosine decay (lines 122 to 124).
- `code/12_optimization_experiments.py` line 208: `adam_step`, a NumPy Adam with both decay conventions; `code/test_optimizers.py` lines 33, 48 and 64 test it against `torch.optim.Adam` and `torch.optim.AdamW` and test that L2 and decoupled decay differ.
- [Chapter 18](../../../tutorial/18_optimization_deep_dive.md): section 18.2 (SGD, momentum and Adam on a 100-to-1 bowl), 18.3 (d) to (f) (bias correction, AdamW, β₂ = 0.98 against 0.999), 18.4 (warmup and decay), 18.6 (clipping), 18.7 (which parameters to decay).
- [The Transformer, line by line 6](../../../tutorial/00_transformer_line_by_line_6_loss_schedule_training_step.md): section 6.9 (Adam derived slowly, three steps against `torch.optim.Adam`), 6.10 (`make_optimizer_and_scheduler`), 6.13 (one complete training step for one parameter).
- [Lesson 046](../../lessons/05_calculus/046_multivariable_chain_rule_and_reverse_mode.md) (where the gradients come from) and [document 01](../01_automatic_differentiation/TUTORIAL.md); [lesson 049](../../lessons/05_calculus/049_constraints_and_lagrange_multipliers.md) for the constrained setting of the counterexample.
- This folder's [adam.py](adam.py): the owned, atomic implementation whose `step` commits state only after every check passes.

### A small investigation

Reddi, Kale and Kumar's counterexample uses β₂ = 1/(1 + C²) = 0.1 for C = 3, and they remark that "using large β₂ helps". How large must β₂ be before projected Adam (β₁ = 0, α_t = 0.5/√t) stops drifting to the wrong end on their sequence?

- **Prediction, written before running.** Adam fails (ends at x = +1) for β₂ < 0.99 and succeeds for β₂ ≥ 0.99, because the default-like values are "large" and 0.5 or 0.9 are not.
- **Method.** Run 30 000 steps for β₂ in {0.1, 0.5, 0.9, 0.99, 0.999}. Use a finite-run success criterion: x ends below −0.9 and its average regret is below 0.05. The printed column named "converged" records this criterion, not a proof about an infinite sequence. Then compute the drift per cycle in the steady cycle (the formula of hand step 4 in the convergence part, with v solved exactly) and locate where it changes sign by bisection.
- **Criterion, decided before running.** The prediction passes if exactly the runs with β₂ ≥ 0.99 converge.

<!-- run:DOC02-24 -->
```python
import math

C, alpha, T = 3.0, 0.5, 30_000


def final_state(beta2):
    """Projected Adam (beta1 = 0, eps = 0, alpha_t = alpha/sqrt(t)) on Reddi et al.'s sequence."""
    x, v, regret = 0.0, 0.0, 0.0
    for t in range(1, T + 1):
        g = C if t % 3 == 1 else -1.0
        regret += g * x + g                       # f_t(x) - f_t(-1)
        v = beta2 * v + (1 - beta2) * g * g
        x = max(-1.0, min(1.0, x - alpha / math.sqrt(t) * g / math.sqrt(v)))
    return x, regret / T


def drift(beta2):
    """Net movement of x per cycle (in units of alpha_t) in the steady cycle; > 0 means upward."""
    b = beta2
    v_c = (1 - b) * (b * b + b + C * C) / (1 - b ** 3)   # v immediately after the C step
    v_a = b * v_c + (1 - b)                              # after the first -1 step
    v_b = b * v_a + (1 - b)                              # after the second -1 step
    return -C / math.sqrt(v_c) + 1 / math.sqrt(v_a) + 1 / math.sqrt(v_b)


print(" beta2    x after 30000 steps   average regret   converged   drift per cycle")
for beta2 in (0.1, 0.5, 0.9, 0.99, 0.999):
    x, avg = final_state(beta2)
    print(f"{beta2:6}   {x:+19.4f}   {avg:14.4f}   {str(x < -0.9 and avg < 0.05):9s}   {drift(beta2):+15.4f}")

lo, hi = 0.1, 0.5                                 # drift > 0 at 0.1 and < 0 at 0.5: bisect between
for _ in range(50):
    mid = (lo + hi) / 2
    lo, hi = (mid, hi) if drift(mid) > 0 else (lo, mid)
print(f"the drift changes sign at beta2 = {lo:.4f}")
```

<!-- out:DOC02-24 -->
```text
 beta2    x after 30000 steps   average regret   converged   drift per cycle
   0.1               +1.0000           0.6690   False               +0.6809
   0.5               -0.9964           0.0104   True                -0.0362
   0.9               -0.9969           0.0053   True                -0.4431
  0.99               -0.9970           0.0055   True                -0.5146
 0.999               -0.9970           0.0069   True                -0.5215
the drift changes sign at beta2 = 0.4723
```

How the snippet works: `final_state` is the convergence part's Adam, for one β₂, returning the final x and the average regret. `drift` solves the steady cycle exactly: the three v values satisfy three linear equations (`v_C = βv_b + (1 − β)C²`, `v_a = βv_C + (1 − β)`, `v_b = βv_a + (1 − β)`), whose solution for v_C is the formula on line 20; the drift is the C-step's move down plus the two −1 steps' moves up, in units of α_t. The last loop halves the interval [0.1, 0.5] fifty times, keeping the half where the drift changes sign.

- **Result.** The prediction fails. Only β₂ = 0.1 ends at +1; β₂ = 0.5 already passes the finite-run criterion (x = −0.9964, average regret 0.0104), as do 0.9, 0.99 and 0.999. The steady-cycle drift explains it: +0.68 per cycle at 0.1, already negative (−0.036) at 0.5, with the sign change at β₂ ≈ 0.472 for C = 3.
- **What I learned.** "Large β₂" here means "large enough that v cannot forget the C gradient between two of its arrivals", and for C = 3 that happens near 0.47, far below the defaults. My prediction confused "large" with "the values people use".
- **What this shows and does not show.** It locates the threshold for this one sequence and C = 3. It does not show that β₂ ≥ 0.5 is safe in general: the authors' Theorem 2 builds a failing sequence for any constant β₁ < √β₂, so a larger β₂ only moves the counterexample to a different sequence.

### Say it in one minute

Practise this aloud until you can say it without reading.

"Adam keeps two moving averages per parameter: m, the average of the gradient, and v, the average of the squared gradient. Both start at zero, so early on they are too small by the factor one minus beta to the t; dividing by that factor gives m hat and v hat, which are correct on average if the gradient's distribution does not change. The update subtracts alpha times m hat divided by the sum of the square root of v hat and epsilon. For a nonzero steady gradient much larger than epsilon, that is almost exactly alpha per step, which is why alpha is easy to choose and why a coordinate a thousand times steeper moves no faster. It is not a hard bound: when beta one differs from beta two, a growing gradient can produce steps several times alpha. Epsilon matters when gradients are as small as epsilon, and it must sit outside the root. v is a raw second moment, not a variance; a variance would be zero for a steady gradient. The state to save is theta, m, v and t. An L2 penalty is added to the loss, and its derivative is added to the gradient. This differs from decoupled weight decay under Adam, because the penalized gradient enters the moment estimates and normalization; AdamW applies its direct decay outside the normalization. And the paper's convergence proof was wrong: Reddi, Kale and Kumar found a simple convex problem on which Adam converges to the worst point."

## More practice, fully worked

Work each problem on paper before you read its solution. The problems go from routine to hard.

**Problem 1 (by hand: two steps with a sign change).** One parameter, θ₀ = 0, β₁ = 0.8, β₂ = 0.9, α = 0.1, ε = 0.1. The gradients are g₁ = 4 and g₂ = −2. Compute θ₂. Which way does θ move at step 2, and why?

*Solution.*

1. `m₁ = 0.8·0 + 0.2·4 = 0.8`; `v₁ = 0.9·0 + 0.1·16 = 1.6`.
2. `m̂₁ = 0.8/0.2 = 4`; `v̂₁ = 1.6/0.1 = 16`; `√v̂₁ = 4`.
3. Step `Δ₁ = 0.1·4/(4 + 0.1) = 4/41 ≈ 0.097560976`; `θ₁ = −4/41 ≈ −0.097560976`. Displayed approximations in this solution keep nine decimal places; retain the exact expressions between steps.
4. `m₂ = 0.8·0.8 + 0.2·(−2) = 0.64 − 0.4 = 0.24`; `v₂ = 0.9·1.6 + 0.1·4 = 1.44 + 0.4 = 1.84`.
5. `1 − 0.8² = 0.36`, so `m̂₂ = 0.24/0.36 = 2/3 ≈ 0.666666667`; `1 − 0.9² = 0.19`, so `v̂₂ = 1.84/0.19 = 184/19 ≈ 9.684210526`; `√v̂₂ ≈ 3.111946421`.
6. Step `Δ₂ = 0.1·(2/3)/(√(184/19) + 0.1) ≈ 0.020755846`; `θ₂ = −4/41 − Δ₂ ≈ −0.118316822`.
7. θ kept decreasing although the new gradient −2 points the other way: m still remembers the earlier +4 (weight 0.8 against 0.2), so m̂₂ is positive. Plain gradient descent would have moved θ up at step 2.

**Problem 2 (by hand: bias correction under a changing mean).** Suppose `E[g₁] = μ₁` and `E[g₂] = μ₂` (different). Compute `E[m̂₂]` and say what the correction does and does not achieve.

*Solution.*

1. `m₂ = β₁m₁ + (1 − β₁)g₂ = β₁(1 − β₁)g₁ + (1 − β₁)g₂`.
2. Linearity: `E[m₂] = (1 − β₁)(β₁μ₁ + μ₂)`.
3. `1 − β₁² = (1 − β₁)(1 + β₁)` (difference of squares).
4. `E[m̂₂] = E[m₂]/(1 − β₁²) = (1 − β₁)(β₁μ₁ + μ₂)/((1 − β₁)(1 + β₁)) = (β₁μ₁ + μ₂)/(1 + β₁)`.
5. This is a weighted average of the two means with weights `β₁/(1 + β₁)` and `1/(1 + β₁)`, adding up to 1. With β₁ = 0.9: `(0.9μ₁ + μ₂)/1.9`, about 47 percent on the old mean.
6. So the correction removes the weight on the starting zero (the weights sum to 1), but it does not make m̂ unbiased for today's mean μ₂: for β₁ > 0 that would need μ₁ = μ₂. At β₁ = 0 the old mean has zero weight. Here the uncorrected error is `ζ = β₁(1 − β₁)(μ₁ − μ₂)`. The corrected difference is `E[m̂₂] − μ₂ = ζ/(1 − β₁²) = β₁(μ₁ − μ₂)/(1 + β₁)`. At β₁ = 0.9 it is `(100/19)ζ ≈ 5.26316ζ` (six significant figures).

**Problem 3 (find and repair the error).** A student's Adam crashes on the second step. Find the error, explain the message, and repair it.

<!-- run:DOC02-25 -->
```python
import math


def adam(grads, fixed):
    alpha, beta1, beta2, eps = 0.1, 0.9, 0.999, 1e-8
    theta, m, v = 1.0, 0.0, 0.0
    for t, g in enumerate(grads, start=1):
        m = beta1 * m + (1 - beta1) * g
        v = beta2 * v + (1 - beta2) * (g * g if fixed else g)    # the bug: g instead of g*g
        theta -= alpha * (m / (1 - beta1 ** t)) / (math.sqrt(v / (1 - beta2 ** t)) + eps)
    return theta


try:
    print("buggy:", adam([0.5, -2.0, 1.0], fixed=False))
except ValueError as error:
    print("buggy: ValueError:", error)
print("fixed:", adam([0.5, -2.0, 1.0], fixed=True))
```

<!-- out:DOC02-25 -->
```text
buggy: ValueError: math domain error
fixed: 0.9669677173323049
```

*Solution.*

1. The error: line 9 averages g instead of `g·g` when `fixed` is False. Algorithm 1's line is "v_t ← β₂ · v_{t−1} + (1 − β₂) · g_t²".
2. Step 1 with g = 0.5: `v = 0.001·0.5 = 0.0005`, positive, so no crash, but already wrong (the right value is `0.001·0.25 = 0.00025`).
3. Step 2 with g = −2: `v = 0.999·0.0005 + 0.001·(−2) = 0.0004995 − 0.002 = −0.0015005`, negative.
4. `math.sqrt` of a negative number raises `ValueError: math domain error` (the Python documentation lists such "invalid operations" as raising `ValueError`). NumPy would instead return `nan` with a warning, and training would continue with `nan` parameters.
5. Repair: square the gradient. The fixed version runs and returns a number. A protective habit: assert `v >= 0` after the update, as the original's state contract does ("The restored-state contract requires v to be nonnegative").

**Problem 4 (explain aloud).** A colleague asks: "Why do people use AdamW instead of Adam with weight decay? Isn't weight decay the same as an L2 penalty?" Give a model answer of about one minute.

*Model answer.* "For plain gradient descent they are the same: adding λθ to the gradient and then stepping by η is the same as shrinking θ by ηλ and then stepping. Adam breaks this, because it divides the whole gradient, including the λθ term, by the square root of v, the running average of the squared gradient. A weight with large gradients has a large v, so its penalty term is divided by a large number and it is barely regularized; a weight with tiny gradients gets its penalty blown up to almost a full step. Loshchilov and Hutter's AdamW takes the decay out of the gradient and applies it directly to the weights, after Adam's normalization, so the direct decay removes the same fraction per step from each selected weight. The total difference from a no-decay run can still depend on the gradient sequence. Their Proposition 2 shows no choice of the L2 coefficient reproduces this for an adaptive method. In PyTorch, Adam's weight_decay is the L2 version, AdamW's is the decoupled version, and the per-step shrink is the learning rate times weight_decay."

**Problem 5 (coding: AMSGrad, matched to PyTorch).** Add the AMSGrad option to an Adam loop and match `torch.optim.Adam(amsgrad=True)` for five steps on the hand fixture. PyTorch's documented lines are "v_t^max ← max(v_{t−1}^max, v_t)" and "v̂_t ← v_t^max/(1−β₂^t)".

<!-- run:DOC02-26 -->
```python
import math

import torch

theta0 = [1.0, -2.0, 3.0]
alpha, beta1, beta2, eps = 0.1, 0.5, 0.5, 0.5
grads = [[2.0, -1.0, 0.0], [-1.0, 2.0, 0.0], [0.5, -0.5, 0.0], [1.0, 1.0, 1.0], [-2.0, 0.0, 1.0]]

theta, m, v, vmax = list(theta0), [0.0] * 3, [0.0] * 3, [0.0] * 3
p = torch.tensor(theta0, dtype=torch.float64, requires_grad=True)
opt = torch.optim.Adam([p], lr=alpha, betas=(beta1, beta2), eps=eps, amsgrad=True)
for t, g in enumerate(grads, start=1):
    for j in range(3):
        m[j] = beta1 * m[j] + (1 - beta1) * g[j]
        v[j] = beta2 * v[j] + (1 - beta2) * g[j] * g[j]
        vmax[j] = max(vmax[j], v[j])                       # the AMSGrad line
        vhat = vmax[j] / (1 - beta2 ** t)                  # correction applied to the maximum
        theta[j] -= alpha * (m[j] / (1 - beta1 ** t)) / (math.sqrt(vhat) + eps)
    p.grad = torch.tensor(g, dtype=torch.float64)
    opt.step()
    print(f"step {t}: ours {[round(x, 12) for x in theta]}  torch {[round(x, 12) for x in p.tolist()]}")
print("identical:", theta == p.tolist())
```

<!-- out:DOC02-26 -->
```text
step 1: ours [0.92, -1.933333333333, 3.0]  torch [0.92, -1.933333333333, 3.0]
step 2: ours [0.92, -1.978135180881, 3.0]  torch [0.92, -1.978135180881, 3.0]
step 3: ours [0.905798485726, -1.984926365198, 3.0]  torch [0.905798485726, -1.984926365198, 3.0]
step 4: ours [0.871795176463, -2.014206179295, 2.956650024783]  torch [0.871795176463, -2.014206179295, 2.956650024783]
step 5: ours [0.905647907047, -2.028550169515, 2.900544273626]  torch [0.905647907047, -2.028550169515, 2.900544273626]
identical: True
```

*Solution.*

1. The only change to Adam is line 16: keep the largest v seen so far, per coordinate, and use it in the denominator (line 17).
2. Note PyTorch's order: the maximum is taken over the *uncorrected* v, then the current step's correction is applied. The convergence part's AMSGrad (Reddi et al.'s form) has no correction at all; both are called AMSGrad, so check which one a paper means.
3. By hand, coordinate 2 at step 3: v₂ = 9/4 at step 2 and `v₃ = ½·(9/4) + ½·(1/4) = 9/8 + 1/8 = 5/4`. Adam would use 5/4; AMSGrad keeps 9/4. Its denominator is larger, so its step is smaller than Adam's.
4. The output agrees with PyTorch to 12 decimals at every step, and the last line checks that all three final floats, at step 5, are identical. That final comparison does not test bit-for-bit equality at the earlier steps.

**Problem 6 (connects to machine learning: unscaled features).** A linear regression has two features on very different scales: x₁ between 1 and 4, x₂ between 1000 and 5000. Compare gradient descent and Adam for 2000 steps, and explain what Adam's per-coordinate normalization does here.

**By hand, every step.** The matrix version of the bowl calculation.

1. A **Hessian** H is the matrix of second partial derivatives of a scalar loss. Here `L(w) = (1/8) Σ_{i=1}^4 (x_i·w − y_i)²`, so `∇L = Xᵀ(Xw − y)/4` and `H = XᵀX/4`.
2. Multiply the columns: `H₁₁ = (1 + 4 + 9 + 16)/4 = 7.5`; `H₁₂ = (1000 + 6000 + 6000 + 20000)/4 = 8250`; `H₂₂ = (1000² + 3000² + 2000² + 5000²)/4 = 9750000`. Thus `H = [[7.5, 8250], [8250, 9750000]]`. The off-diagonal entries couple the coordinates.
3. An **eigenvector** q is a nonzero direction with `Hq = λq`. The **eigenvalue** λ is the curvature along that direction when q has length 1. Here λ means curvature, not weight decay. A real symmetric H has perpendicular eigenvector directions, so express the parameter error `e = w − w*` in those directions.
4. Gradient descent gives `e_new = (I − ηH)e`, where I leaves a vector unchanged. Each eigenvector component is multiplied by `1 − ηλ`. Both eigenvalues here are positive. Every component shrinks when `|1 − ηλ| < 1`, hence `0 < η < 2/λ_max`. This is the earlier bowl argument after rotating the axes.
5. `np.linalg.eigvalsh(H)` returns the eigenvalues of this symmetric matrix; `.max()` selects λ_max. `np.linalg.solve(H, X.T @ y / 4)` solves `Hw* = Xᵀy/4`, the equation obtained by setting the gradient to zero. It uses floating-point arithmetic. Here the exact solution is `(1, 1/500)` because it predicts every y exactly, and the independent columns of X make it unique. [From docs: eigvalsh](https://numpy.org/doc/stable/reference/generated/numpy.linalg.eigvalsh.html), [solve](https://numpy.org/doc/stable/reference/generated/numpy.linalg.solve.html).
6. A **diagonal preconditioner** rescales each coordinate separately. Adam's factors `1/(√v̂_j + ε)` do this before applying the first-moment direction. They do not rotate the coordinates to remove the off-diagonal coupling.

<!-- run:DOC02-27 -->
```python
import numpy as np

X = np.array([[1.0, 1000.0], [2.0, 3000.0], [3.0, 2000.0], [4.0, 5000.0]])   # feature 2 is ~1000x larger
y = np.array([3.0, 8.0, 7.0, 14.0])                                           # y = 1*x1 + 0.002*x2


def loss_grad(w):
    r = X @ w - y                                  # residuals
    return 0.5 * np.mean(r * r), X.T @ r / len(y)


H = X.T @ X / len(y)                               # the loss is quadratic with this Hessian
lam_max = np.linalg.eigvalsh(H).max()
w_best = np.linalg.solve(H, X.T @ y / len(y))
print(f"largest curvature {lam_max:.4g}, GD limit 2/lam_max = {2 / lam_max:.3g}, exact w = {w_best}")

steps = 2000
w = np.zeros(2)
for _ in range(steps):                             # gradient descent at 90% of its stability limit
    w = w - 0.9 * (2 / lam_max) * loss_grad(w)[1]
print(f"GD   after {steps}: w = {w}, loss = {loss_grad(w)[0]:.3e}")

w, m, v = np.zeros(2), np.zeros(2), np.zeros(2)
alpha, b1, b2, eps = 0.01, 0.9, 0.999, 1e-8
for t in range(1, steps + 1):                      # Adam, alpha chosen once
    g = loss_grad(w)[1]
    m = b1 * m + (1 - b1) * g
    v = b2 * v + (1 - b2) * g * g
    w = w - alpha * (m / (1 - b1 ** t)) / (np.sqrt(v / (1 - b2 ** t)) + eps)
print(f"Adam after {steps}: w = {w}, loss = {loss_grad(w)[0]:.3e}")
```

<!-- out:DOC02-27 -->
```text
largest curvature 9.75e+06, GD limit 2/lam_max = 2.05e-07, exact w = [1.    0.002]
GD   after 2000: w = [0.00019411 0.00284599], loss = 2.595e-01
Adam after 2000: w = [0.96021863 0.00203366], loss = 4.109e-04
```

*Solution.*

1. The loss `½·mean((Xw − y)²)` is quadratic with Hessian `H = XᵀX/4` (line 12). Its largest eigenvalue is about 9.75 × 10⁶, set by the large feature, so gradient descent needs `η < 2/λ_max ≈ 2 × 10⁻⁷`.
2. With such a small η, the shallow eigenvector direction (curvature about 0.519, mostly along w₁) barely moves: after 2000 steps w₁ is 0.0002 instead of 1, and the loss is 0.26.
3. Adam with α = 0.01 uses a separate gradient scale in each coordinate. Its first nonzero steps are about α; later steps depend on the histories. After 2000 steps w is about (0.96, 0.00203) and the loss about 4 × 10⁻⁴. The digits printed beyond these belong to the machine that ran the program; see "On another machine" below.
4. What Adam did amounts to rescaling each coordinate by its own typical gradient size: a diagonal preconditioner. Standardizing the features (subtract the mean, divide by the standard deviation, fitted on training data only) can reduce this scale disparity; that is a separate comparison, not tested here; Adam does not remove correlations between features, which a diagonal rescaling cannot fix.
5. Adam's remaining error in w₁ (0.96 instead of 1) is its slow final approach with a fixed α: the coordinate is still moving at step 2000. A different schedule or a longer run would need its own check; this finite run does not establish continued improvement.

**On another machine.** The Adam line of the output, `w = [0.96021863 0.00203366], loss = 4.109e-04`, belongs to the machine that recorded it: an x86_64 processor (the 64-bit Intel and AMD family) with torch 2.15.0 installed, on 2026-12-08 (this program uses only NumPy). On the same day an aarch64 machine (the 64-bit ARM family) with the same NumPy version printed the first two lines identically and the third as:

```text
Adam after 2000: w = [0.96072784 0.00203323], loss = 4.004e-04
```

Why the same program prints other digits, one step at a time:

1. Each step computes the gradient `X.T @ r / 4`: for each coordinate, a sum of four products. A float result is rounded after every operation, so the sum depends on the order in which the four products are added, and on whether a multiply and the add after it are done as one rounded operation (a fused multiply-add, which some processors and libraries use and others do not). Two machines running the same NumPy can make different choices here, and their two gradients then differ in the last bit, about one part in 10¹⁶.
2. The loop is a feedback loop: step t + 1 starts from the w, m and v that step t produced. A last-bit difference made at one step is carried into every later step.
3. Whether it stays small depends on the loop. On the x86_64 machine, while writing this note, the gradient was computed a second way that changes only the order of the four additions (rows 4, 3, 2, 1 added in turn instead of `X.T @ r`). The two runs then differed by less than 10⁻¹⁵ in w at every step up to step 1400. From about step 1410 the difference grew by a factor of about 40 every ten steps (6 × 10⁻¹⁵ at step 1410, 5 × 10⁻⁷ at step 1460, 4 × 10⁻³ at step 1480). In the same stretch Adam began to overshoot in the steep direction w₂: the gradient of w₂ changed sign 40 times in the 50 steps from step 1450 on, where before step 1450 it had kept one sign for hundreds of steps. At step 2000 the reordered run printed `w = [0.96074835 0.00203322]` and loss `4.000e-04`. That is not the aarch64 line (nobody can reproduce another processor's choices exactly on this one), but it is a change of the same size, caused by nothing except the order of four additions.
4. There are no random numbers in this program, so no seed is involved. The difference comes from rounding alone.

What is the same on both machines: the first two lines, every digit; Adam's w within 0.04 of the exact (1, 0.002), with w₂ = 0.00203 to three significant figures; Adam's loss about 4 × 10⁻⁴, which is about 630 times smaller than gradient descent's 0.2595 on the first machine (0.2595/0.0004109 ≈ 632) and about 650 times on the second (0.2595/0.0004004 ≈ 648). So every conclusion of the solution above holds on both sets of numbers: gradient descent is stuck at the step-size limit set by the large feature, and Adam's per-coordinate scaling reaches the neighbourhood of the answer. What does not carry from one machine to the other is the third significant digit of w₁ and the second significant digit of the loss. Read this comparison only to the precision shared by the recorded results: two significant figures for w₁ (0.96), three for w₂ (0.00203), and one for the loss (4 × 10⁻⁴). At three significant figures w₁ rounds to 0.960 versus 0.961; at two the loss rounds to 4.1 × 10⁻⁴ versus 4.0 × 10⁻⁴. There is no universal safe digit count for an optimizer trajectory, and when a comparison matters, repeat it on more than one run.

**Problem 7 (hard: the threshold in the counterexample).** For Reddi et al.'s sequence with β₁ = 0, derive the steady-cycle values of v and the condition on β₂ under which projected Adam drifts toward x = +1. Check that the formula reproduces the convergence part's numbers for C = 3, β₂ = 0.1.

*Solution.*

- *What is to be shown:* closed forms for v after each of the three steps of a cycle, once the cycle repeats; and the sign of the net movement per cycle.
- *What may be assumed:* the v recursion; gradients C, −1, −1 repeating; α_t changes slowly, so it is nearly constant over one cycle.

1. Let v_C, v_a, v_b be v immediately after the C step and the two −1 steps. In the steady cycle: `v_C = βv_b + (1 − β)C²`, `v_a = βv_C + (1 − β)`, `v_b = βv_a + (1 − β)`, with β = β₂.
2. Substitute the third into the first: `v_C = β(βv_a + 1 − β) + (1 − β)C²`.
3. Substitute the second: `v_C = β(β(βv_C + 1 − β) + 1 − β) + (1 − β)C² = β³v_C + β²(1 − β) + β(1 − β) + (1 − β)C²`.
4. Collect v_C: `v_C(1 − β³) = (1 − β)(β² + β + C²)`, so `v_C = (1 − β)(β² + β + C²)/(1 − β³)`.
5. Then `v_a = βv_C + 1 − β` and `v_b = βv_a + 1 − β`.
6. With β₁ = 0 each step moves x by `−α_t g/√v`: the C step by `−α_t C/√v_C`, the −1 steps by `+α_t/√v_a` and `+α_t/√v_b`.
7. Net movement per cycle, in units of α_t: `D(β) = −C/√v_C + 1/√v_a + 1/√v_b`. For a sufficiently late cycle away from a boundary, D > 0 means upward drift. At the upper boundary, projection clips an overshoot; it does not prevent the next C step from moving down. D treats the three decaying step sizes as nearly equal, not exactly equal.
8. Check at C = 3, β = 0.1: `1 − β³ = 0.999`; `β² + β + C² = 9.11`; `v_C = 0.9·9.11/0.999 = 911/111 ≈ 8.207207`; `v_a = 191/111 ≈ 1.720721`; `v_b = 119/111 ≈ 1.072072` (six decimal places).
9. Using the exact fractions, `D = −3/√(911/111) + 1/√(191/111) + 1/√(119/111) ≈ 0.680949602` (nine decimal places). The three terms, rounded separately to five decimal places, are −1.04719, +0.76233 and +0.96580. Their sum is 0.68094; that is a sum of rounded terms. Rounding the full-precision D instead gives 0.68095 at five decimal places, or 0.6809 at four, as the investigation prints.
10. Cancel `1 − β` in step 4: `v_C = (β² + β + C²)/(1 + β + β²)`. As β → 1, every v tends to `(C² + 2)/3`, and `D → (−C + 2)/√((C² + 2)/3) < 0` because C > 2. For C = 3 this is `−1/√(11/3) ≈ −0.522233` (six decimal places). The investigation found the sign change at β₂ ≈ 0.472 for C = 3.

## Notebook

The companion notebook is [pqDOC02_adam.ipynb](../../../notebooks/prereq_steps/pqDOC02_adam.ipynb) (source of truth: `pqDOC02_adam.py` in the same folder, in Jupytext percent format). It follows this walkthrough's order: the moving average and its weights, the bias correction with and without, raw moment against variance, Algorithm 1 on the one- and two-parameter problems, the step-size bound and ε, the hand fixture, a training loop with an exact resume, Adam with L2 against AdamW, the bowl comparison, and the counterexample. Each code cell is preceded by what it does, a "Say it aloud" line and a "Predict first" prompt, and is followed by "What to notice". Values you can change are marked `# <- edit me`: the betas, α, ε, the gradients, the bowl's curvatures and scale, the decay coefficient and the counterexample's C. The notebook draws this walkthrough's figures live from `code/prereq_steps/figures/fDOC02.py`, adds a bowl-paths plot and a bias-correction plot that redraw for your own settings, and ends with five "Try it" exercises, each with a worked answer cell that runs. It uses only the standard library, NumPy, Matplotlib and SymPy (no PyTorch). Open it with `.venv/bin/jupyter lab notebooks/prereq_steps/pqDOC02_adam.ipynb` from the repository root.

## Sources

Every URL below was opened on 2026-12-08 and the cited statement was found on the page.

**Primary sources**

1. D. P. Kingma and J. L. Ba, "Adam: A Method for Stochastic Optimization", ICLR 2015, arXiv:1412.6980v9. <https://arxiv.org/pdf/1412.6980v9>. Accessed 2026-12-08. Algorithm 1 and its caption (printed page 2: every line quoted in the update part; "All operations on vectors are element-wise"; default settings α = 0.001, β₁ = 0.9, β₂ = 0.999, ε = 10⁻⁸); Section 2 (the "biased towards zero" moments; the efficient ordering with `α_t` and ε̂); Section 2.1 (printed pages 2 and 3: `Δ_t`, the two upper bounds and their case condition, "approximately bounded by the stepsize setting α", the "signal-to-noise ratio (SNR)", the scale-invariance sentence); Section 3 (printed page 3: "second raw moment (uncentered variance)", Eqs. (1) to (4), "ζ = 0 if the true second moment E[g_i²] is stationary", the remark on initial steps without correction). Used in: every step-by-step part.
2. I. Loshchilov and F. Hutter, "Decoupled Weight Decay Regularization", ICLR 2019, arXiv:1711.05101v3. <https://arxiv.org/abs/1711.05101>. Accessed 2026-12-08. Algorithm 2 (printed page 3), line 6 "g_t ← ∇f_t(θ_{t−1}) + λθ_{t−1}" and line 12 "θ_t ← θ_{t−1} − η_t (α m̂_t/(√v̂_t + ε) + λθ_{t−1})"; Section 1 ("L2 regularization and weight decay are not identical", "weights with large historic parameter and/or gradient amplitudes being regularized less"); Proposition 2. Used in: the training-loop part and Problem 4.
3. S. J. Reddi, S. Kale and S. Kumar, "On the Convergence of Adam and Beyond", ICLR 2018. <https://www.satyenkale.com/papers/amsgrad.pdf>. Accessed 2026-12-08. Section 3 (printed page 4): the sequence `f_t(x) = Cx` for t mod 3 = 1, otherwise −x, on F = [−1, 1] with C > 2; "Suppose β₁ = 0 and β₂ = 1/(1 + C²)"; "the algorithm converges to 1 rather than −1"; Theorem 1 ("non-zero average regret"); "using large β₂ helps"; Theorem 2; Algorithm 2 AMSGrad (printed page 5) with "v̂_t = max(v̂_{t−1}, v_t)"; the framework of their Algorithm 1 with projection and `α_t = α/√t` (Section 2). Used in: the convergence part, the investigation, Problem 7.
4. PyTorch Contributors, *PyTorch documentation*, version 2.15, `torch.optim.Adam`. <https://docs.pytorch.org/docs/2.15/generated/torch.optim.Adam.html>. Accessed 2026-12-08. The algorithm block ("if λ≠0 g_t ← g_t + λθ_{t−1}", the moment and correction lines, the AMSGrad branch "v_t^max ← max(v_{t−1}^max, v_t)", the update "θ_t ← θ_{t−1} − γ m̂_t/(√v̂_t + ϵ)"); signature defaults `lr=0.001, betas=(0.9, 0.999), eps=1e-08, weight_decay=0, amsgrad=False`; "weight decay (L2 penalty) (default: 0)"; `decoupled_weight_decay`: "if True, this optimizer is equivalent to AdamW". Used in: DOC02-14, DOC02-15, DOC02-17, DOC02-26.
5. PyTorch Contributors, *PyTorch documentation*, version 2.15, `torch.optim.AdamW`. <https://docs.pytorch.org/docs/2.15/generated/torch.optim.AdamW.html>. Accessed 2026-12-08. The decay line "θ_t ← θ_{t−1} − γλθ_{t−1}" before the moment lines, the update "θ_t ← θ_t − γ m̂_t/(√v̂_t + ϵ)"; `weight_decay` "weight decay coefficient (default: 1e-2)"; reference to "Decoupled Weight Decay Regularization". Used in: DOC02-17, DOC02-19.
6. Python Software Foundation, *The Python Standard Library*, version 3.13, "math" and "fractions". <https://docs.python.org/3.13/library/math.html>, <https://docs.python.org/3.13/library/fractions.html>. Accessed 2026-12-08. `math.sqrt` and `math.log`; the module raises `ValueError` "for invalid operations like sqrt(-1.0) or log(0.0)"; "The fractions module provides support for rational number arithmetic." Used in: DOC02-01, DOC02-25.

7. NumPy Developers, *NumPy 2.5 Manual*, [Generator.normal](https://numpy.org/doc/stable/reference/random/generated/numpy.random.Generator.normal.html). Opened 2026-12-08: “Draw random samples from a normal (Gaussian) distribution.” Its notes define variance as the square of standard deviation. Used before DOC02-04.
8. NumPy Developers, [numpy.linalg.eigvalsh](https://numpy.org/doc/stable/reference/generated/numpy.linalg.eigvalsh.html). Opened 2026-12-08: “Compute the eigenvalues of a complex Hermitian or real symmetric matrix.” Used in Problem 6.
9. NumPy Developers, [numpy.linalg.solve](https://numpy.org/doc/stable/reference/generated/numpy.linalg.solve.html). Opened 2026-12-08: “Solve a linear matrix equation, or system of linear scalar equations.” Used in Problem 6.

10. PyTorch Contributors, *PyTorch 2.15 documentation*, [Tensor.requires_grad](https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.requires_grad.html). Opened 2026-12-08: “Is `True` if gradients need to be computed for this Tensor, `False` otherwise.” Used in the explanation of DOC02-14 to distinguish autograd recording from an optimizer consuming an assigned gradient.

**Secondary sources to expand with**

- [Chapter 18: Optimization deep dive](../../../tutorial/18_optimization_deep_dive.md) of this course, sections 18.2 to 18.7: momentum, RMSProp, Adam and AdamW derived, with experiments.
- [The Transformer, line by line 6](../../../tutorial/00_transformer_line_by_line_6_loss_schedule_training_step.md), section 6.9: Adam derived slowly with the Transformer paper's β₂ = 0.98 and ε = 10⁻⁹.
- G. Goh, "Why Momentum Really Works", *Distill*, 2017. <https://distill.pub/2017/momentum/>. Accessed 2026-12-08. An interactive treatment of gradient descent and momentum on quadratics; it states the gradient-descent condition "All workable step-sizes, therefore, fall in the interval 0<αλᵢ<2", the limit used in the bowl part, and the wider momentum range 0 < αλᵢ < 2 + 2β.

**Unverified**

- The step-size bound analysis in the update part (the exact worst case `√(Σ w_k²/u_k)` and the statement that, for ε = 0 and 0 < β₂ < 1, the α bound holds for every nonzero history at every step only when β₁ = β₂) is derived here and checked numerically; it was not found in a published source during this work.
- The paper's history and empirical claims (its experiments on MNIST, CIFAR-10 and IMDB) were not reproduced; see the original's [PROTOCOL.md](PROTOCOL.md) for what the local recreation does check.
