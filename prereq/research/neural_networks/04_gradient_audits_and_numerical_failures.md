# 04 Gradient audits and numerical failures

<!-- steps-layer: 2026-12-08 -->

This chapter has a step-by-step layer added on 2026-12-08. The original text is unchanged. After each section there is a "Step by step" part that slows the section down: how to say each formula aloud, which questions to ask, the algebra and arithmetic by hand with one operation per step, the same thing in Python explained line by line, and a picture. The layer treats the gradient audit as a method: it derives the central difference from a Taylor approximation with the error terms written out, measures the trade-off between truncation and rounding in 64-bit and 32-bit floats, and produces the false alarm that a kink gives. After the last content section a second part produces the five numerical failures that every practitioner meets (overflow in `exp`, `log(0)`, a saturated sigmoid, dead ReLU units, exploding and vanishing products of matrices), each for real, and repairs each. Every snippet is complete and runs alone in an empty folder. Run each one yourself, and predict its output first.

How to run the companion audit in this repository: from the repository root, `.venv/bin/python -B prereq/research/neural_networks/from_scratch/gradient_audit.py`. Its test file reports one failure on this machine, "recorded runtime differs": the saved record was made with another Python version on another machine, and the [audit report](GRADIENT_AUDIT_REPORT.md) says that exact reproduction of the saved file is a same-runtime check. The other four test methods pass (checked on 2026-12-08).

## Prerequisites

Complete neural-network chapters [01](01_neurons_and_representations.md), [02](02_gradients_and_backpropagation.md), and [03](03_building_testing_and_training.md). Mathematics lessons 021–030 supply coordinates, shapes, and linear maps; Python lessons 031–036 supply functions, mutation, exceptions, and meaningful tests. This chapter introduces the local approximation needed for its error analysis. It does not replace the full calculus sequence or introduce a complete automatic-differentiation system.

## Learning goals

Design a gradient check whose numerical and analytic calculations ask the same question. Explain central-difference error, cancellation, tolerances, and state restoration. Detect deliberately wrong gradients, distinguish sum and mean objectives, and recognize where a passing check cannot support a derivative or scientific claim. Interpret an epsilon sweep without selecting a favorable result after observing it.

## Two routes to a local sensitivity

Let θ be the ordered vector of P model parameters. Let L(θ) be one scalar loss with data and other settings fixed. Its **analytic gradient** g contains partial derivatives derived from the computation, evaluated using the current parameter values. In our network, the formulas come from the chain rule. They still execute in floating-point arithmetic; “analytic” does not mean the computed numbers are exact real numbers.

A **numerical derivative** estimates a sensitivity from nearby function values. Let e_r be the vector with one in coordinate r and zero elsewhere. Adding `h e_r` changes only that coordinate by h. For h>0, the **central difference** is:

```text
d_r(h) = [L(θ+h e_r) − L(θ−h e_r)] / (2h).
```

Read this as “the loss at the plus perturbation minus the loss at the minus perturbation, divided by their total separation.” It estimates `∂L/∂θ_r`, holding the other coordinates fixed. It does not update a parameter toward a better solution. A full coordinate check needs two loss evaluations per parameter, making it useful for small diagnostics but expensive as a training method.

For `L(w,b)=(2w+b−5)²`, at w=1,b=0 the derivative with respect to w is −12 and with respect to b is −6. Perturbing w changes the prediction by twice the perturbation; perturbing b changes it by once. Swapping the coordinate labels can therefore invalidate a correct-looking list of numbers. Parameter order is part of the contract.

### Step by step: two routes to a local sensitivity

Words used below, each defined once:

- A **sensitivity** of the loss to a parameter is the change in the loss per unit change in that parameter, for a very small change, with all other parameters held fixed. It is the partial derivative.
- The **analytic** route computes that number from formulas (the chain rule).
- The **numerical** route computes it by evaluating the loss at nearby points and dividing a difference of losses by a difference of parameter values.
- A **step** h is the size of the nudge. Some code calls it `epsilon`. Later ε also denotes machine epsilon, a property of the float format; these uses are distinct.
- A **forward difference** uses the points `θ` and `θ+h`. A **central difference** uses `θ−h` and `θ+h`.

**Say it aloud.**

```text
d_r(h) = [L(θ + h e_r) − L(θ − h e_r)] / (2h)
```

- Symbol by symbol: "d sub r of h equals L at theta plus h e r, minus L at theta minus h e r, all over two h."
- By meaning: "nudge parameter r up by h and down by h, and divide the change in the loss by the distance 2h between the two nudged values."
- `e_r` reads "e sub r", "the r-th unit vector": a list of zeros with a single one at position r. `θ + h e_r` therefore means "θ with h added to coordinate r only".
- Do not say "the numerical gradient is the true gradient". It is an estimate with its own error. Do not say "analytic means exact" either: the formula is exact, and the floats that evaluate it are rounded.

**How to think about it.**

1. What kind of object is `d_r(h)`? One number for each parameter r and each step h. The analytic derivative has no h in it; the numerical one always does.
2. What is fixed and what varies? The data, the loss definition and all other coordinates are fixed. Only coordinate r moves, by `+h` and by `−h`.
3. What does it cost? Two loss evaluations per parameter. A model with a million parameters would need two million forward passes for one gradient, which is why this is a check and not a training method.
4. What would break it? Comparing entry r of one list with entry s of the other. The parameter order is part of the comparison.
5. What is the smallest example? The original's `L(w,b) = (2w + b − 5)²` at `w=1`, `b=0`.
6. What is it not saying? Agreement of the two routes says that the backward code matches the forward code near this point. It does not say that the forward code is the model you intended.

**By hand, every step.** `L(w,b) = (2w + b − 5)²` at `w=1`, `b=0`, step `h = 0.5`.

Analytic route:

1. Inner value: `2·1 + 0 − 5 = −3`. Loss: `(−3)² = 9`.
2. `∂L/∂w = 2·(inner)·(∂inner/∂w) = 2·(−3)·2 = −12`. (Chain rule; the inner value changes by 2 per unit of w.)
3. `∂L/∂b = 2·(−3)·1 = −6`. (The inner value changes by 1 per unit of b.)

Numerical route, coordinate w:

4. Plus point `(1.5, 0)`: inner `2·1.5 − 5 = −2`, loss 4.
5. Minus point `(0.5, 0)`: inner `2·0.5 − 5 = −4`, loss 16.
6. `d_w = (4 − 16)/(2·0.5) = −12/1 = −12`.

Numerical route, coordinate b:

7. Plus point `(1, 0.5)`: inner `−2.5`, loss 6.25.
8. Minus point `(1, −0.5)`: inner `−3.5`, loss 12.25.
9. `d_b = (6.25 − 12.25)/1 = −6`.

10. Both central differences equal the analytic values exactly, even with the large step 0.5. The reason is in the next section: for a quadratic the central difference has no truncation error.
11. Compare with a forward difference for w: `(L(1.5,0) − L(1,0))/0.5 = (4 − 9)/0.5 = −10`. It is off by 2.
12. Check of the labels: perturbing w moved the inner value by `2h`, perturbing b by `h`. If the two analytic numbers were stored in the order `[b, w]`, the comparison would read −6 against −12 and −12 against −6: both entries "wrong", although each number is a correct derivative of something.

**In Python, line by line.** The function `central_difference` mirrors the one in `from_scratch/gradient_audit.py`: it perturbs fresh copies, so the caller's list is never changed.

<!-- run:NN04-01 -->
```python
import torch

calls = 0


def loss(theta):
    global calls
    calls += 1
    w, b = theta
    return (2 * w + b - 5) ** 2


def analytic_gradient(theta):
    w, b = theta
    error = 2 * w + b - 5
    return [2 * error * 2, 2 * error * 1]          # chain rule: d(error)/dw = 2, d(error)/db = 1


def central_difference(function, theta, h):
    result = []
    for r in range(len(theta)):
        plus, minus = list(theta), list(theta)     # two fresh copies; theta itself is never changed
        plus[r] = theta[r] + h
        minus[r] = theta[r] - h
        result.append((function(plus) - function(minus)) / (2 * h))
    return result


theta = [1.0, 0.0]
print("loss at theta:", loss(theta))
print("analytic gradient [dL/dw, dL/db]:", analytic_gradient(theta))
calls = 0
print("central differences, h = 0.5:   ", central_difference(loss, theta, 0.5))
print("loss evaluations used:", calls, "for", len(theta), "parameters")
forward = [(loss([1.5, 0.0]) - loss(theta)) / 0.5, (loss([1.0, 0.5]) - loss(theta)) / 0.5]
print("forward differences, h = 0.5:   ", forward)
print("after all of this theta is still", theta)

swapped = list(reversed(analytic_gradient(theta)))
print("analytic gradient with the two labels swapped:", swapped, " numerical:", central_difference(loss, theta, 0.5))

t = torch.tensor(theta, dtype=torch.float64, requires_grad=True)
(2 * t[0] + t[1] - 5).pow(2).backward()
print("torch autograd:", t.grad.tolist())
```

<!-- out:NN04-01 -->
```text
loss at theta: 9.0
analytic gradient [dL/dw, dL/db]: [-12.0, -6.0]
central differences, h = 0.5:    [-12.0, -6.0]
loss evaluations used: 4 for 2 parameters
forward differences, h = 0.5:    [-10.0, -5.5]
after all of this theta is still [1.0, 0.0]
analytic gradient with the two labels swapped: [-6.0, -12.0]  numerical: [-12.0, -6.0]
torch autograd: [-12.0, -6.0]
```

- `calls` counts loss evaluations. `global calls` lets the function change the counter that lives outside it.
- `analytic_gradient` is steps 2 and 3.
- In `central_difference`, `plus, minus = list(theta), list(theta)` makes two new lists. `plus[r] = theta[r] + h` changes coordinate r of the copy only. Say: "plus is a copy of theta with h added at position r."
- `(function(plus) - function(minus)) / (2 * h)` is the formula.
- The last three lines do the same derivative with PyTorch: `requires_grad=True` asks for derivatives, `.backward()` computes them, `.grad` holds them. This is the analytic route done by the library.

What to notice: central differences give `[-12.0, -6.0]`, the analytic values; 4 evaluations for 2 parameters; the forward differences `[-10.0, -5.5]` are visibly worse at the same step; `theta` is unchanged afterwards; PyTorch agrees.

**Common mistake.** Comparing lists in different orders. The snippet's line "labels swapped" shows `[-6.0, -12.0]` against `[-12.0, -6.0]`: every entry disagrees, and every number is a true derivative. How to notice: the mismatched values of one list appear in the other at other positions. The repair: one function that defines the order, used by both routes (the audit's `parameter_labels`).

**Why a researcher cares.** Automatic differentiation removes most hand-written derivatives, but every custom operation, every hand-written backward pass and every new loss still needs this comparison. The main tutorial uses it on attention in [Chapter 60, section 60.2, "Gradients: an independent numerical experiment"](../../../tutorial/60_testing_ml_code.md), and the repository's tests call `torch.autograd.gradcheck` at `code/nn/test_nn_nn2.py` lines 71 and 93 (opened 2026-12-08). A wrong derivative usually still trains, more slowly or to a worse result, so without the check the error is paid for in every later experiment.

## Why symmetric differences can have error proportional to h squared

Fix one coordinate and write `f(t)` for the loss along that coordinate while all others remain fixed. A **second derivative**, written f″, describes the rate of change of the first derivative. A local **Taylor approximation** represents nearby values by a polynomial using derivatives at the center:

```text
f(t+s) = f(t) + f′(t)s + (1/2)f″(t)s² + R(s).
```

R(s) is the **remainder**, the exact difference between the function and this quadratic expression. We assume that, in the neighborhood being checked, `|R(s)| ≤ M|s|³` for a fixed finite M. Sufficient smoothness, such as a bounded third derivative (the rate of change of f″) on that neighborhood, can justify such a bound. The later calculus sequence will prove remainder results; here the reasoning is explicitly conditional on this assumption.

Substitute s=h and s=−h, then subtract. The constant terms cancel, and so do the quadratic terms because h²=(−h)². The linear terms leave `2h f′(t)`. Therefore:

```text
d(h) − f′(t) = [R(h)−R(−h)]/(2h)
|d(h)−f′(t)| ≤ [M h³ + M h³]/(2h) = M h².
```

This is the source of **second-order truncation error**: under the assumptions, the error is bounded by a constant times h² for sufficiently small h. “Truncation” here means neglecting higher terms in a local approximation, not rounding a decimal display. A bound does not promise that every observed error equals exactly M h².

For `f(t)=t³`, the ordinary difference quotient expands to `3t²+3th+h²`, which approaches 3t² as h approaches zero. Direct expansion of the symmetric difference gives `d(h)=3t²+h²` exactly in real arithmetic. At t=2 the derivative is twelve. Predict all three rows before running:

```python
def f(value):
    return value**3

center = 2.0
analytic = 12.0
for step in (0.5, 0.25, 0.125):
    numerical = (f(center + step) - f(center - step)) / (2 * step)
    print(step, numerical, numerical - analytic)
```

Expect `0.5 12.25 0.25`, `0.25 12.0625 0.0625`, and `0.125 12.015625 0.015625`. Halving h quarters the error in this example. These binary fractions and small polynomial values are exactly represented in the demonstrated calculations. For a quadratic, central differences have no truncation error in exact arithmetic; that makes a quadratic alone a weak fixture for studying truncation behavior.

### Step by step: why the error of a symmetric difference shrinks like h squared

Words used below:

- The **second derivative** `f″` is the derivative of `f′`; the **third derivative** `f‴` is the derivative of `f″`.
- A **Taylor approximation** of f near t is a polynomial in the distance s from t whose value and first derivatives at `s=0` equal those of f. Lesson 042 of the mathematics course ("A Taylor polynomial matches derivatives at its center", then the Lagrange remainder) proves the statements used here.
- **Truncation error** is the error made by cutting the Taylor expansion off, that is, by using a finite step where the definition uses a limit. It exists in exact arithmetic.
- "Error of order h²" means: at most a constant times h², for all small enough h.

**Say it aloud.**

```text
f(t+s) = f(t) + f′(t)s + (1/2)f″(t)s² + (1/6)f‴(t)s³ + R₄(s)
```

For this cubic expansion, assume a bounded fourth derivative on the interval. Taylor’s remainder then gives `|R₄(s)| ≤ C|s|⁴` for a fixed C. This is a stronger assumption than the original’s quadratic remainder bound. For example, `f(s) = |s|^(7/2)` at zero has its first three derivatives zero and satisfies `|f(s)| ≤ |s|³` for `|s| ≤ 1`, but its cubic remainder divided by `|s|⁴` is `|s|^(−1/2)`, which grows without bound. The original’s proof below needs only its stated quadratic remainder bound.

- Symbol by symbol: "f of t plus s equals f of t, plus f prime of t times s, plus one half f double prime of t times s squared, plus one sixth f triple prime of t times s cubed, plus the remainder R four of s."
- By meaning: "near t the function is its value, plus a straight-line part, plus a bending part, plus a part that makes the bending unequal on the two sides."
- The original writes the expansion up to `s²` and calls everything else `R(s)`, with the assumption `|R(s)| ≤ M|s|³`: "the absolute value of R of s is at most M times the absolute value of s cubed."
- Do not say "the error is h squared". Say "the error is bounded by a constant times h squared, when the assumption holds".

**How to think about it.**

1. What is to be shown? That `d(h) − f′(t)`, the error of the central difference, is at most `M h²`.
2. What may be assumed? The expansion above with the remainder bound, on the interval from `t−h` to `t+h`.
3. Why should symmetry help? Terms with an even power of s have the same value at `s=h` and `s=−h`, so a difference removes them. Terms with an odd power change sign, so they survive, doubled.
4. Which term is the answer and which is the error? The `s¹` term gives `f′`. The `s³` term is the first one left over; after division by `2h` it has size `h²`.
5. What would break it? A function without the needed smoothness at t (a kink: see the section on kinks), or unequal half-steps (Problem 7 at the end).
6. What is it not saying? Nothing about floats. This whole section is exact arithmetic.

**By hand, every step.** First the general derivation with the `s³` term kept, then numbers.

1. Put `s = h`: `f(t+h) = f + f′h + (1/2)f″h² + (1/6)f‴h³ + …` (all derivatives at t).
2. Put `s = −h`: `f(t−h) = f − f′h + (1/2)f″h² − (1/6)f‴h³ + …`. (`(−h)² = h²` and `(−h)³ = −h³`.)
3. Subtract line 2 from line 1. The `f` terms cancel. The `f″` terms cancel. Left: `f(t+h) − f(t−h) = 2f′h + (1/3)f‴h³ + …`.
4. Divide by `2h` (allowed: `h > 0`): `d(h) = f′ + (1/6)f‴h² + …`.
5. So the error of the central difference is `(1/6)f‴(t)h²` plus smaller terms. If `f‴(t) ≠ 0`, halving a sufficiently small h approximately quarters the error; the ratio tends to 4 in exact arithmetic.
6. The same for the forward difference: from line 1, `[f(t+h) − f(t)]/h = f′ + (1/2)f″h + …`. Its error is `(1/2)f″(t)h` plus smaller terms. If `f″(t) ≠ 0`, halving a sufficiently small h approximately halves the error; the ratio tends to 2 in exact arithmetic.

The original's bound, slowed down. Assumption: `f(t+s) = f + f′s + (1/2)f″s² + R(s)` with `|R(s)| ≤ M|s|³`.

7. `f(t+h) − f(t−h) = 2f′h + R(h) − R(−h)`. (As in step 3; the constant and quadratic terms cancel.)
8. `d(h) − f′ = [R(h) − R(−h)]/(2h)`. (Divide by 2h, subtract f′.)
9. `|R(h) − R(−h)| ≤ |R(h)| + |R(−h)|`. (Triangle inequality.)
10. `|R(h)| ≤ Mh³` and `|R(−h)| ≤ M|−h|³ = Mh³`. (The assumption, used twice. This is the only place it is used.)
11. `|d(h) − f′| ≤ (Mh³ + Mh³)/(2h) = Mh²`.

Numbers, case A: `f(t) = t³` at `t = 2`, `h = 1/2`. Here `f′ = 3t² = 12`, `f″ = 6t = 12`, `f‴ = 6`, and all higher derivatives are zero.

12. `f(2.5) = 15.625`, `f(1.5) = 3.375`. Central: `(15.625 − 3.375)/1 = 12.25`. Error `0.25`.
13. Prediction from step 5: `(1/6)·6·(1/2)² = 0.25`. Equal, because for a cubic there are no smaller terms.
14. Forward: `(15.625 − 8)/0.5 = 15.25`. Error `3.25`. Prediction from step 6 with the next term: `(1/2)·12·(1/2) + (1/6)·6·(1/4) = 3 + 0.25 = 3.25`. Equal.

Case B: `f(t) = 1/t` at `t = 1`, `h = 1/10`. `f′ = −1`, `f″ = 2`, `f‴ = −6`.

15. Central: `[1/1.1 − 1/0.9]/0.2`. With fractions: `10/11 − 10/9 = (90 − 110)/99 = −20/99`; divided by `1/5`: `−100/99 ≈ −1.010101`. Error `−1/99 ≈ −0.0101`.
16. Prediction: `(1/6)·(−6)·(1/100) = −0.01`. Close, not equal: `1/t` has higher terms.
17. Forward: `[10/11 − 1]/(1/10) = −10/11 ≈ −0.9091`. Error `1/11 ≈ +0.0909` (four decimal places). Prediction: `(1/2)·2·(1/10) = 0.1`.

**In Python, line by line.** Exact arithmetic with `fractions.Fraction`, so that only truncation error is present.

<!-- run:NN04-02 -->
```python
from fractions import Fraction


def cube(t):
    return t ** 3


def reciprocal(t):
    return 1 / t


def forward(f, t, h):
    return (f(t + h) - f(t)) / h


def central(f, t, h):
    return (f(t + h) - f(t - h)) / (2 * h)


print("f(t) = t^3 at t = 2, true derivative 12 (exact fractions)")
print("   h       forward error   central error   central error / h^2")
previous = None
for h in (Fraction(1, 2), Fraction(1, 4), Fraction(1, 8), Fraction(1, 16)):
    fe = forward(cube, Fraction(2), h) - 12
    ce = central(cube, Fraction(2), h) - 12
    print(f"   {str(h):<7} {str(fe):<15} {str(ce):<15} {ce / h**2}")

print("f(t) = 1/t at t = 1, true derivative -1 (exact fractions, shown as decimals)")
print("   h       forward error   ratio to previous   central error   ratio to previous")
previous = None
for h in (Fraction(1, 10), Fraction(1, 20), Fraction(1, 40), Fraction(1, 80)):
    fe = forward(reciprocal, Fraction(1), h) + 1
    ce = central(reciprocal, Fraction(1), h) + 1
    if previous is None:
        print(f"   {str(h):<7} {float(fe):<15.8f} {'':<19} {float(ce):<15.8f}")
    else:
        print(f"   {str(h):<7} {float(fe):<15.8f} {float(previous[0] / fe):<19.4f} {float(ce):<15.8f} {float(previous[1] / ce):.4f}")
    previous = (fe, ce)
print("central error for 1/t in closed form, -h^2/(1-h^2), at h = 1/10:", -Fraction(1, 100) / (1 - Fraction(1, 100)))

center, analytic = 2.0, 12.0
for step in (0.5, 0.25, 0.125):                      # the original block, in floats
    numerical = ((center + step) ** 3 - (center - step) ** 3) / (2 * step)
    print(step, numerical, numerical - analytic)
```

<!-- out:NN04-02 -->
```text
f(t) = t^3 at t = 2, true derivative 12 (exact fractions)
   h       forward error   central error   central error / h^2
   1/2     13/4            1/4             1
   1/4     25/16           1/16            1
   1/8     49/64           1/64            1
   1/16    97/256          1/256           1
f(t) = 1/t at t = 1, true derivative -1 (exact fractions, shown as decimals)
   h       forward error   ratio to previous   central error   ratio to previous
   1/10    0.09090909                          -0.01010101    
   1/20    0.04761905      1.9091              -0.00250627     4.0303
   1/40    0.02439024      1.9524              -0.00062539     4.0075
   1/80    0.01234568      1.9756              -0.00015627     4.0019
central error for 1/t in closed form, -h^2/(1-h^2), at h = 1/10: -1/99
0.5 12.25 0.25
0.25 12.0625 0.0625
0.125 12.015625 0.015625
```

- `Fraction(1, 2)` is the exact number one half. Arithmetic on fractions is exact, so `t ** 3` and `1 / t` carry no rounding.
- `forward` and `central` are the two formulas.
- The first loop prints, for the cubic, the two errors and the central error divided by `h²`.
- The second loop keeps the previous errors in `previous` and prints the ratio "previous error over this error" when h is halved.
- The last three lines are the original's own block, in floats.

What to notice: for the cubic the central error divided by `h²` is exactly 1 at every step (`f‴/6 = 1`), and the forward error is far larger (13/4 against 1/4 at `h = 1/2`). For `1/t` the forward error ratio tends to 2 (1.9091, 1.9524, 1.9756) and the central error ratio tends to 4 (4.0303, 4.0075, 4.0019): first order against second order. The original's three rows print `12.25 0.25`, `12.0625 0.0625`, `12.015625 0.015625`, as it predicted.

**Picture.**

![Two panels. Left: the curve f(t) = 1/t near t = 1 with the tangent line at t = 1 drawn solid, the central secant through the points at t = 0.6 and t = 1.4 drawn dashed and nearly parallel to the tangent, and the forward secant through t = 1 and t = 1.4 drawn dotted and visibly less steep. Right: on logarithmic axes, the absolute error of the forward difference and of the central difference against the step h from 0.001 to 0.5, computed in exact arithmetic; the forward and central error curves approach slopes 1 and 2 as h shrinks.](../../figures/NN04_forward_central.png)

Left panel first: the solid line is the tangent at `t = 1`, whose slope is the derivative. The dashed line joins the two points at `t − h` and `t + h`; the dotted line joins the points at `t` and `t + h`. The dashed line is almost parallel to the tangent, and the dotted one is not: the bending of the curve tilts a one-sided secant, and it tilts the two halves of a symmetric secant in opposite ways. Right panel: both axes are logarithmic, so a power law `error = C·hᵖ` is a straight line of slope p. Squares are forward differences, whose slope approaches 1; circles are central differences, whose slope approaches 2. Here the exact absolute errors are `h/(1+h)` and `h²/(1−h²)`. Both equal `1/3` at `h = 0.5`; the central error is smaller for `0 < h < 0.5` and falls faster as h shrinks.

**Common mistake.** Testing a gradient checker on a quadratic only. The first section showed that the central difference is exact for a quadratic at any step in exact arithmetic. Thus a quadratic cannot demonstrate its nonzero second-order truncation term. A quadratic with a nonzero squared coefficient can distinguish forward from central differences: for `At² + Bt + C` the forward error is `Ah`, while the central error is zero. In the opening example, `A = 4` and `h = 0.5` give error 2 (−10 against −12), subject to the comparison tolerance and rounding. The original text says the same: a quadratic alone is a weak fixture for studying truncation. The repair: include a cubic, where the error must be exactly `h²` times `f‴/6`; the companion test file does this.

**Why a researcher cares.** The same expansion is the tool behind every statement of the form "this approximation is accurate to second order": it appears in the analysis of optimizers, in the second-order estimate of the initial loss in chapter 03, and in the main tutorial's warning that "a very large perturbation instead measures an average slope over a wide interval, biased by the function's higher-order terms" ([Chapter 60, section 60.2](../../../tutorial/60_testing_ml_code.md)). A researcher who knows the order of an error can test a numerical tool by halving the step and looking for the factor 4.

## Smaller perturbations can amplify numerical error

Suppose the two computed losses have absolute evaluation errors bounded by η. Their subtraction can contribute an error of at most 2η, which division by 2h amplifies to at most η/h. A simplified error model is therefore `A h² + B/h`, with positive constants representing local approximation and evaluation effects. This model assumes a smooth neighborhood and bounded evaluation error; it is not a universal formula for every program.

**Cancellation** occurs when nearby values are subtracted, leaving a small difference whose accuracy can be dominated by errors already present in the larger values. A large constant offset changes no exact derivative but can reduce the information available in stored losses.

```python
def shifted_square(value):
    return 1e16 + value**2

center = 2.0
step = 0.125
shifted = (shifted_square(center + step)
           - shifted_square(center - step)) / (2 * step)
unshifted = ((center + step)**2 - (center - step)**2) / (2 * step)
print(shifted)
print(unshifted)
print(center + 1e-20 == center)
```

Expect `0.0`, `4.0`, and `True` in the course runtime. The shifted losses round to the same stored value, hiding a real slope. The last line demonstrates another limit: a requested perturbation can be too small to change the stored parameter at all. An auditor must detect this condition instead of reporting the resulting zero difference as a useful derivative estimate.

There is no universal best h. Parameter units, local changes in slope, loss scale, numeric representation, and evaluation procedure affect the useful region. Relative steps such as `h_r=ε max(1,|θ_r|)` are a possible policy, not a theorem of accuracy. They also presume a meaningful choice of coordinate scale. Our accompanying audit instead declares fixed absolute perturbations for moderate-scale fixtures and reports their sweep without claiming they transfer unchanged to every model.

The actual audit records its **stencil**, the pair of represented evaluation points. Their separation can differ from the nominal 2h after rounding. It divides the loss difference by that actual separation and records both half-steps. If the forward half-step is u and backward half-step v, their midpoint is shifted by `(u−v)/2` from the intended center. The resulting slope is a symmetric difference about that shifted midpoint, not exactly the requested coordinate. Smoothness and the shift's size determine whether that distinction matters. Reporting it exposes an additional error source; using the actual span does not magically eliminate roundoff. The h² derivation above assumes exactly symmetric points about its stated center.

### Step by step: truncation against rounding, measured

Words used below:

- A **float** stores a number with a fixed number of binary digits: 53 for a 64-bit float (`float64`, Python's `float`) and 24 for a 32-bit float (`float32`, the default in PyTorch).
- **Machine epsilon**, written ε or `eps`, is the distance from 1.0 to the next larger float: about `2.2·10⁻¹⁶` for float64 and `1.2·10⁻⁷` for float32. Rounding one normal-range result has an error scale of about `ε` times its magnitude. Evaluating a whole loss can accumulate much more error through its intermediate operations; `ε|f|` is only a heuristic for that evaluation error. Lesson 063 of the course ("Floating point, rounding and error") proves the rounding bound and treats cancellation.
- **Rounding error** is the error made because results are stored in floats. **Cancellation** is the loss of accurate digits when two nearly equal numbers are subtracted.

**Say it aloud.**

```text
error(h) ≈ A h² + B / h          with  A = |f‴|/6  and  B = ε|f|
```

- "The error is about A h squared plus B over h." By meaning: "the first part is truncation and shrinks when h shrinks; the second part is rounding and grows when h shrinks."
- Do not say "smaller h is more accurate". Say "smaller h lowers truncation and raises rounding; the total has a minimum".

**How to think about it.**

1. Where does `B/h` come from? If each loss evaluation has a proved absolute error bound η, the triangle inequality bounds the error in their difference by `2η`. Division by `2h` bounds that contribution by `η/h`, before rounding the quotient itself. Substituting the heuristic `η ≈ ε|f|` gives the model, not a general bound. For example, computing `(10¹⁶+t)−10¹⁶` at `t = 2 ± 0.125` returns 2.0 both times: its numerical derivative is 0 instead of 1, although `ε|f(2)|/h ≈ 3.55·10⁻¹⁵`. The large intermediate value caused the loss of information.
2. What shape does the sum have? On logarithmic axes, `A h²` is a line rising to the right with slope 2 and `B/h` is a line rising to the left with slope −1. Their sum is a V.
3. Where is the bottom of the V? Where the two parts are of similar size: near `h ≈ ε^(1/3)`. That is about `6·10⁻⁶` in float64 and `5·10⁻³` in float32.
4. What minimum does this model predict? With comparable scale factors and a nonzero leading truncation term, an error of order `ε^(2/3)`: about `4·10⁻¹¹` in float64 and `2·10⁻⁵` in float32. This is not a lower bound on actual relative error. In float32, `f(t)=t²`, `t=2`, `h=0.5` give `(6.25−2.25)/1 = 4`, exactly the derivative: zero relative error.
5. What would change the answer? The scale of the parameter, the size of `f‴`, a large constant added to the loss (it raises `|f|` and so B), and the precision.
6. What is it not saying? The model is a guide, not a law: rounding errors are irregular, so the left arm of the measured V is jagged.

**By hand, every step.** The minimum of `E(h) = A h² + B/h` for positive A, B, h.

1. Differentiate with respect to h: `E′(h) = 2A h − B/h²`. (Power rule: the derivative of `h²` is `2h`, of `h⁻¹` is `−h⁻²`.)
2. Set `E′(h) = 0`: `2A h = B/h²`.
3. Multiply both sides by `h²`: `2A h³ = B`.
4. Divide by `2A`: `h³ = B/(2A)`.
5. Take the cube root: `h* = (B/(2A))^(1/3)`.
6. It is a minimum: for smaller h the term `−B/h²` makes `E′` negative, for larger h the term `2Ah` makes it positive, so E falls and then rises.
7. Insert `A = |f‴|/6` and `B = ε|f|`: `h* = (3ε|f|/|f‴|)^(1/3)`. When `|f|` and `|f‴|` are of similar size this is about `ε^(1/3)`.
8. The value at the minimum: from step 2, `B/h* = 2A h*²`, so `E(h*) = A h*² + 2A h*² = 3A h*²`.
Before inserting numbers, derive the third derivative for `f(t) = (1+t²)⁻¹`:

- Chain rule: `f′(t) = −(1+t²)⁻²·2t = −2t(1+t²)⁻²`.
- Product rule: `f″(t) = −2(1+t²)⁻² + (−2t)(−2)(1+t²)⁻³·2t`.
- Use one denominator: `f″(t) = [−2(1+t²)+8t²]/(1+t²)³ = (6t²−2)(1+t²)⁻³`.
- Product and chain rules again: `f‴(t) = 12t(1+t²)⁻³ − 6t(6t²−2)(1+t²)⁻⁴`.
- Combine numerators: `12t(1+t²) − 6t(6t²−2) = 24t−24t³`. Thus `f‴(t) = 24t(1−t²)/(1+t²)⁴`.

9. Numbers for the function of the next snippet, `f(t) = 1/(1+t²)` at `t = 0.7`: `|f| ≈ 0.671141`, `|f‴| ≈ 1.738339` (six decimal places), float64 `ε ≈ 2.22·10⁻¹⁶`. `3ε|f|/|f‴| ≈ 3·2.22·10⁻¹⁶·0.671141/1.738339 ≈ 2.57·10⁻¹⁶`. Cube root: `h* ≈ 6.4·10⁻⁶`.
10. `E(h*) ≈ 3·(1.738339/6)·(6.4·10⁻⁶)² ≈ 3·0.2897·4.1·10⁻¹¹ ≈ 3.6·10⁻¹¹`. Divided by `|f′| ≈ 0.6306`: a relative error of about `5.6·10⁻¹¹`.
11. The same with float32 (`ε ≈ 1.19·10⁻⁷`): `3ε|f|/|f‴| ≈ 1.38·10⁻⁷`, `h* ≈ 5.2·10⁻³`, `E(h*) ≈ 3·0.2897·2.7·10⁻⁵ ≈ 2.3·10⁻⁵`, relative about `3.7·10⁻⁵`.
12. Check against the measurement below: float64 has its smallest errors, `5.0·10⁻¹¹` and `5.6·10⁻¹¹`, at `h = 10⁻⁵` and `10⁻⁶`; float32 has `4.3·10⁻⁵` and `2.4·10⁻⁵` at `h = 10⁻²` and `10⁻³`. Both agree with the model in place and in size.

**In Python, line by line.** The function uses only `+`, `*` and `/`. Correctly rounded basic operations reproduce their results when the input values, binary formats, rounding mode and sequence of intermediate operations are identical (source 12). Fixing only the final dtype is not enough: intermediate precision also matters. For example, `1 + 2⁻⁵³` is halfway between the binary64 numbers `1` and `1 + 2⁻⁵²`. Rounding to nearest with ties to even gives 1; rounding upward gives `1 + 2⁻⁵²`. The output below records this runtime, not every possible configuration. The reference derivative is calculated with fractions, then rounded once to a float.

<!-- run:NN04-03 -->
```python
from fractions import Fraction

import numpy as np


def f(t):
    return 1.0 / (1.0 + t * t)                     # basic operations; reproduction also needs matching rounding and precision


T = Fraction(7, 10)
exact = float(-2 * T / (1 + T * T) ** 2)           # f'(t) = -2t/(1+t^2)^2, computed with exact fractions
third = 1.7383386413967683                         # f'''(0.7), from the closed form 24t(1-t^2)/(1+t^2)^4
print("f(0.7) =", round(f(0.7), 6), "  f'(0.7) =", round(exact, 12), "  f'''(0.7) =", round(24 * 0.7 * (1 - 0.49) / 1.49 ** 4, 6))

eps64, eps32 = float(np.finfo(np.float64).eps), float(np.finfo(np.float32).eps)
print("machine epsilon: float64", eps64, "  float32", eps32)
print("model: truncation (|f'''|/6) h^2, rounding eps |f| / h")
print("float64")
print("   h        measured rel. error   truncation model   rounding model")
t = 0.7
for h in (1e-1, 1e-2, 1e-3, 1e-4, 1e-5, 1e-6, 1e-7, 1e-8, 1e-9, 1e-10, 1e-11, 1e-12):
    estimate = (f(t + h) - f(t - h)) / (2 * h)
    print(f"   {h:<8g} {abs(estimate - exact) / abs(exact):<21.2e} {third / 6 * h * h / abs(exact):<18.2e} "
          f"{eps64 * f(t) / h / abs(exact):.2e}")

print("float32")
t32, one, two = np.float32(0.7), np.float32(1.0), np.float32(2.0)
for h in (1e-1, 1e-2, 1e-3, 1e-4, 1e-5, 1e-6, 1e-7):
    h32 = np.float32(h)
    estimate = (one / (one + (t32 + h32) * (t32 + h32)) - one / (one + (t32 - h32) * (t32 - h32))) / (two * h32)
    print(f"   {h:<8g} {abs(float(estimate) - exact) / abs(exact):<21.2e} {third / 6 * h * h / abs(exact):<18.2e} "
          f"{eps32 * f(t) / h / abs(exact):.2e}")

for name, eps in (("float64", eps64), ("float32", eps32)):
    best = (3 * eps * f(t) / third) ** (1 / 3)
    print(f"{name}: step that minimises the model = (3 eps |f| / |f'''|)^(1/3) = {best:.1e};  eps^(1/3) = {eps ** (1 / 3):.1e}")
```

<!-- out:NN04-03 -->
```text
f(0.7) = 0.671141   f'(0.7) = -0.630602225125   f'''(0.7) = 1.738339
machine epsilon: float64 2.220446049250313e-16   float32 1.1920928955078125e-07
model: truncation (|f'''|/6) h^2, rounding eps |f| / h
float64
   h        measured rel. error   truncation model   rounding model
   0.1      4.62e-03              4.59e-03           2.36e-15
   0.01     4.59e-05              4.59e-05           2.36e-14
   0.001    4.59e-07              4.59e-07           2.36e-13
   0.0001   4.59e-09              4.59e-09           2.36e-12
   1e-05    5.00e-11              4.59e-11           2.36e-11
   1e-06    5.57e-11              4.59e-13           2.36e-10
   1e-07    3.84e-10              4.59e-15           2.36e-09
   1e-08    1.38e-09              4.59e-17           2.36e-08
   1e-09    6.90e-08              4.59e-19           2.36e-07
   1e-10    1.90e-08              4.59e-21           2.36e-06
   1e-11    1.74e-06              4.59e-23           2.36e-05
   1e-12    7.06e-06              4.59e-25           2.36e-04
float32
   0.1      4.62e-03              4.59e-03           1.27e-06
   0.01     4.25e-05              4.59e-05           1.27e-05
   0.001    2.36e-05              4.59e-07           1.27e-04
   0.0001   2.37e-05              4.59e-09           1.27e-03
   1e-05    6.64e-03              4.59e-11           1.27e-02
   1e-06    7.54e-03              4.59e-13           1.27e-01
   1e-07    5.48e-02              4.59e-15           1.27e+00
float64: step that minimises the model = (3 eps |f| / |f'''|)^(1/3) = 6.4e-06;  eps^(1/3) = 6.1e-06
float32: step that minimises the model = (3 eps |f| / |f'''|)^(1/3) = 5.2e-03;  eps^(1/3) = 4.9e-03

```

- `exact = float(-2 * T / (1 + T * T) ** 2)` evaluates `f′(t) = −2t/(1+t²)²` with exact fractions and converts the result to a float once.
- `np.finfo(np.float64).eps` is NumPy's record of machine epsilon for a float type.
- The float64 loop computes the central difference for twelve steps and prints the measured relative error beside the two parts of the model, each divided by `|f′|`.
- In the float32 loop every number is made a `np.float32` first (`t32`, `one`, `two`, `h32`), so that every operation is done in 32 bits. These explicit constants document the intended precision. In NumPy 2.x a Python float does not by itself force float64: both `np.float32(0.7) + 1.0` and `1.0 / (1.0 + np.float32(0.7) * np.float32(0.7))` stay float32. Adding `np.float64(1.0)` instead gives float64 (source 11).
- The last loop evaluates the formula of step 7.

What to notice: read the float64 column from the top. At `h = 0.1` the measured relative error is `4.62·10⁻³`, close to the leading truncation estimate `4.59·10⁻³`. From `h = 0.01` through `10⁻⁴`, the displayed values agree to three significant digits and decrease by approximately a factor of 100 per row. The smallest tested error is at `10⁻⁵`, about `5·10⁻¹¹`; the error at `10⁻⁶` is close. Below that it rises again, irregularly, staying below the rounding-model curve in this displayed sweep. That observation does not establish a bound on evaluation error. At `h = 10⁻¹²` the displayed error is `7.06·10⁻⁶`: the step is ten million times smaller than the best tested step (`10⁻⁵/10⁻¹² = 10⁷`). The ratio of the displayed errors is `7.06·10⁻⁶/(5.00·10⁻¹¹) = 141200`, so the error is about 140,000 times larger. In float32 the minimum is near `10⁻²` to `10⁻⁴` at about `2·10⁻⁵`, and at `h = 10⁻⁵`, a good step for float64, the float32 error is `6.6·10⁻³`.

**Picture.**

![A plot on logarithmic axes of the relative error of a central difference against the step h from 1e-12 to 1e-1. The float64 measurements (circles, solid line) fall along a line of slope 2 from the right, reach a minimum near h = 1e-5 at about 5e-11, and rise irregularly to the left. The float32 measurements (squares, dashed line) follow the same line from the right, reach a minimum near h = 1e-3 at about 2e-5 and rise to the left. A dotted line of slope 2 marks the truncation model and two dotted lines of slope minus 1 mark the rounding models for the two precisions. The two predicted best steps are marked with vertical lines.](../../figures/NN04_v_curve.png)

**Moving picture.** [Find the useful step in a finite-difference valley](../../viz/pages/NN04_finite_difference_error_valley.html) It moves the secant step h on f(t) = 1/(1 + t²) at t = 0.7 and marks the measured forward and central errors on logarithmic axes. At the ReLU kink the symmetric slope is 0.5, which is neither branch slope. Open the file in a browser (double-click it; it needs no server and no internet). It has 7 steps with a line to say aloud at each, a step-size slider, a function choice and a ReLU-point choice, 2 questions to answer before you look, and a Python program that prints the same numbers. First compute the central error h² for the cubic at h = 1/4 and the ReLU secant at t = 0.00002, h = 0.0001.

Look first at the right-hand side: both sets of points lie near the same dotted line of slope 2, the truncation model `(|f‴|/6)h²`. Truncation does not depend on the precision. Moving left, each set departs from that trend as rounding becomes important. The vertical lines mark the model's predicted best steps `5.2·10⁻³` and `6.4·10⁻⁶`; the best tested steps are `10⁻³` for float32 and `10⁻⁵` for float64. The horizontal axis is the step, the vertical axis the relative error, both logarithmic. Here the ratio of the displayed minimum errors is `2.36·10⁻⁵/(5.00·10⁻¹¹) = 472000`, about 470,000. This large precision-dependent gap supports using float64 for this gradient check.

**In Python, line by line.** The original's cancellation block, with the reasons printed, then the stencil record of the companion auditor and the relative-step policy.

<!-- run:NN04-04 -->
```python
import math


def shifted_square(value):
    return 1e16 + value**2


center = 2.0
step = 0.125
shifted = (shifted_square(center + step) - shifted_square(center - step)) / (2 * step)
unshifted = ((center + step)**2 - (center - step)**2) / (2 * step)
print(shifted)
print(unshifted)
print(center + 1e-20 == center)

print("spacing of floats near 1e16:", math.ulp(1e16), "  the two squares:", (center + step)**2, (center - step)**2)
print("stored plus value:", shifted_square(center + step), " stored minus value:", shifted_square(center - step))
print("spacing of floats near 2.0:", math.ulp(2.0), "  so 2.0 + 1e-20 is stored as", 2.0 + 1e-20)

t, h = 0.7, 1e-8
plus, minus = t + h, t - h
record = {"plus_step": plus - t, "minus_step": t - minus, "span": plus - minus, "nominal_span": 2 * h,
          "midpoint_offset": ((plus - t) - (t - minus)) / 2}
for key, value in record.items():
    print(f"{key:<16} {value!r}")
print("relative difference between the actual and the nominal span:", f"{abs(record['span'] - 2 * h) / (2 * h):.1e}")

for theta in (1e-3, 1.0, 1e3, 1e6):
    relative_step = 1e-6 * max(1.0, abs(theta))
    print(f"theta = {theta:<8g} relative policy step {relative_step:<8g} fixed step 1e-6 changes theta: {theta + 1e-6 != theta}"
          f"   spacing of floats near theta: {math.ulp(theta):.1e}")
```

<!-- out:NN04-04 -->
```text
0.0
4.0
True
spacing of floats near 1e16: 2.0   the two squares: 4.515625 3.515625
stored plus value: 1.0000000000000004e+16  stored minus value: 1.0000000000000004e+16
spacing of floats near 2.0: 4.440892098500626e-16   so 2.0 + 1e-20 is stored as 2.0
plus_step        1.0000000050247593e-08
minus_step       1.0000000050247593e-08
span             2.0000000100495186e-08
nominal_span     2e-08
midpoint_offset  0.0
relative difference between the actual and the nominal span: 5.0e-09
theta = 0.001    relative policy step 1e-06    fixed step 1e-6 changes theta: True   spacing of floats near theta: 2.2e-19
theta = 1        relative policy step 1e-06    fixed step 1e-6 changes theta: True   spacing of floats near theta: 2.2e-16
theta = 1000     relative policy step 0.001    fixed step 1e-6 changes theta: True   spacing of floats near theta: 1.1e-13
theta = 1e+06    relative policy step 1        fixed step 1e-6 changes theta: True   spacing of floats near theta: 1.2e-10
```

- The first block is the original's. `math.ulp(x)` returns the spacing between x and the next float. Near `10¹⁶` the spacing is 2.0, so adding 4.515625 or 3.515625 lands on the same stored value `1.0000000000000004e+16`, and the difference is `0.0`.
- Near 2.0 the spacing is about `4.4·10⁻¹⁶`, far more than `10⁻²⁰`, so `2.0 + 1e-20` is stored as `2.0`.
- The `record` mirrors `difference_details` in `from_scratch/gradient_audit.py`: the actual half-steps `plus − t` and `t − minus`, the actual span, and the midpoint offset.
- The last loop compares a fixed step with the policy `h = ε·max(1, |θ|)`. Here ε is the chosen relative perturbation `10⁻⁶`, not machine epsilon. To separate the meanings, write `h = δ·max(1, |θ|)` with user-chosen δ and reserve `ε_machine` for the float format. The earlier `ε^(1/3)` model uses machine epsilon.

What to notice: the requested step was `10⁻⁸` and the stored half-steps are both `1.0000000050247593e-08`. Here the two are equal, so the midpoint is not shifted, and the actual span differs from the nominal `2e-08` by a relative `5·10⁻⁹`. The auditor divides by the actual span. In the last block the fixed step `10⁻⁶` still changes `θ = 10⁶` (the spacing there is `1.2·10⁻¹⁰`), but it is a relative nudge of `10⁻¹²`, which may be too small for a particular loss evaluation; this table does not evaluate a loss there. The relative policy would use a step of 1.

**Common mistake.** Choosing a tiny step "to be safe", for example `h = 10⁻¹²`. What it produces: the table above shows an error near `10⁻⁵` where `10⁻¹¹` was available, and with `h = 10⁻²⁰` the nudge vanishes and the difference is exactly `0.0`, which looks like a clean result. How to notice: check that `θ + h != θ`, as the auditor does (it raises "epsilon is not representable"), and sweep the step over several decades. The repair: a step near `ε^(1/3)` times the scale of the parameter, in float64, declared before the run.

**Why a researcher cares.** Mixed and low precision are normal in training today, and the main tutorial's [Chapter 40](../../../tutorial/40_numerics_and_mixed_precision.md) is about what each format can and cannot represent (section 40.2 on rounding and catastrophic cancellation, section 40.3 on overflow and underflow). The rule of this section carries over: a finite-difference test designed for float64 does not transfer to float32, and for 16-bit formats the main tutorial says to compare against a higher-precision reference instead ([Chapter 60, section 60.2](../../../tutorial/60_testing_ml_code.md)). A researcher who misses this either "fixes" a correct gradient or loosens a tolerance until a wrong one passes.

## Tolerances need both a scale and a near-zero policy

Let a be an analytic component and n its numerical estimate. The absolute discrepancy is `|a−n|`. A pure relative discrepancy divides by a magnitude, making it unstable or undefined when both derivatives are near zero. Use an explicit combined allowance:

```text
allowed = atol + rtol × max(|a|, |n|)
ratio = |a−n| / allowed.
```

Here atol is a positive **absolute tolerance**, in the same units as the derivative; rtol is a nonnegative dimensionless **relative tolerance**. This audit accepts a coordinate when ratio≤1. The sum convention above is our stated policy; other comparison functions may combine tolerances differently. Specify the actual rule rather than assuming every “is close” operation means the same thing.

With atol=10⁻⁸ and rtol=10⁻⁵, near-zero derivatives receive approximately 10⁻⁸ absolute allowance. Around magnitude 100, the relative term supplies approximately 0.001. One fixed absolute tolerance alone would judge those scales differently. Predict the Boolean results:

```python
import math

def acceptable(analytic, numerical):
    if not math.isfinite(analytic) or not math.isfinite(numerical):
        raise ValueError("derivatives must be finite")
    allowance = 1e-8 + 1e-5 * max(abs(analytic), abs(numerical))
    return abs(analytic - numerical) <= allowance

print(acceptable(0.0, 5e-9))
print(acceptable(0.0, 5e-7))
print(acceptable(100.0, 100.0005))
print(acceptable(2.0, -2.0))
```

Expect `True`, `False`, `True`, `False`. These finite fixtures illustrate the policy; they do not calibrate it for arbitrary extreme magnitudes. A full-vector pass requires every required coordinate to pass. Report the worst ratio and its coordinate as well as aggregate summaries, because a small average discrepancy can hide one seriously wrong parameter.

### Step by step: absolute error, relative error and the combined rule

**Say it aloud.**

```text
absolute error = |a − n|        relative error = |a − n| / max(|a|, |n|)
allowed = atol + rtol × max(|a|, |n|)        ratio = |a − n| / allowed
```

- "The absolute error is the absolute value of a minus n." "The relative error is that, divided by the larger of the two sizes." "Allowed equals a-tol plus r-tol times the larger size." "The ratio is the error over the allowance; at most one passes."
- By meaning: absolute error answers "how far apart, in the units of the derivative?"; relative error answers "how far apart, as a fraction of their size?"; the combined rule answers "is the distance within a floor plus a fraction of the size?".
- Do not say "the error is 1e-7, so it passes" without saying which error and against which scale.

**How to think about it.**

1. Why does absolute error mislead? It has units. A difference of `10⁻⁷` is nothing for a derivative of size 1000 and is total disagreement for derivatives of size `10⁻⁷`. One fixed threshold cannot serve both.
2. Why does pure relative error mislead? When both numbers are near zero, the denominator is near zero. Two numbers that are both rounding noise (0 and `4·10⁻¹¹`) have relative error 1.
3. What does the combined rule do? Near zero the floor `atol` decides. For large values the fraction `rtol` decides.
4. What is fixed and what varies? `atol` and `rtol` are fixed before the run. The allowance varies from coordinate to coordinate.
5. What must be reported? The worst ratio and its coordinate. A mean hides a single wrong parameter.
6. What is it not saying? Other libraries use other rules. `numpy.isclose` uses `atol + rtol·|b|`, which treats its two arguments differently; `math.isclose` uses the larger of a relative and an absolute allowance, not their sum.

**By hand, every step.** With `atol = 10⁻⁸`, `rtol = 10⁻⁵` (the audit's values).

1. `a = 0`, `n = 5·10⁻⁹`: error `5·10⁻⁹`; allowed `10⁻⁸ + 10⁻⁵·5·10⁻⁹ = 10⁻⁸ + 5·10⁻¹⁴ ≈ 1.000005·10⁻⁸`; `5·10⁻⁹ ≤ 1.000005·10⁻⁸`: pass.
2. `a = 0`, `n = 5·10⁻⁷`: error `5·10⁻⁷`; allowed `10⁻⁸ + 5·10⁻¹² ≈ 1.0005·10⁻⁸`; fail.
3. `a = 100`, `n = 100.0005`: error `5·10⁻⁴`; allowed `10⁻⁸ + 10⁻⁵·100.0005 ≈ 1.000015·10⁻³`; pass. An absolute threshold of `10⁻⁶` alone would have failed this correct pair.
4. `a = 2`, `n = −2`: error 4; allowed `10⁻⁸ + 2·10⁻⁵`; fail. Ratio `4/(2.001·10⁻⁵) ≈ 199900`.
5. A tiny wrong pair, `a = 2·10⁻⁷`, `n = 10⁻⁷`: absolute error `10⁻⁷`, which passes an absolute threshold of `10⁻⁶`; relative error `10⁻⁷/(2·10⁻⁷) = 0.5`; allowed `10⁻⁸ + 2·10⁻¹² ≈ 1.0002·10⁻⁸`, ratio about 10: fail. The absolute test let through a derivative that is wrong by a factor of two.
6. Exercise 4 of the chapter, `atol = 0.01`, `rtol = 0.02`, `a = 10`, `n = 10.1`: allowed `0.01 + 0.02·10.1 = 0.212`; error `0.1`; pass.

**In Python, line by line.**

<!-- run:NN04-05 -->
```python
import math

import numpy as np

ATOL, RTOL = 1e-8, 1e-5


def acceptable(analytic, numerical):
    if not math.isfinite(analytic) or not math.isfinite(numerical):
        raise ValueError("derivatives must be finite")
    allowance = ATOL + RTOL * max(abs(analytic), abs(numerical))
    return abs(analytic - numerical) <= allowance


print(acceptable(0.0, 5e-9))
print(acceptable(0.0, 5e-7))
print(acceptable(100.0, 100.0005))
print(acceptable(2.0, -2.0))

print()
print("case                              a          n          |a-n|     relative   ratio    abs<1e-6  rel<1e-5  combined")
cases = [("large and correct", 1000.0, 1000.004),
         ("tiny and wrong by a factor 2", 2e-7, 1e-7),
         ("tiny, wrong sign", 3e-7, -3e-7),
         ("both zero", 0.0, 0.0),
         ("zero against rounding noise", 0.0, 4e-11),
         ("moderate and correct", 0.4136, 0.41360001),
         ("moderate, 1 percent off", 0.4136, 0.4177)]
for name, a, n in cases:
    difference = abs(a - n)
    scale = max(abs(a), abs(n))
    relative = difference / scale if scale > 0 else float("nan")
    ratio = difference / (ATOL + RTOL * scale)
    rel_pass = "n/a" if scale == 0 else str(relative < 1e-5)
    print(f"{name:<32} {a:<10g} {n:<10g} {difference:<9.1e} {relative:<10.1e} {ratio:<8.3g} {str(difference < 1e-6):<9} "
          f"{rel_pass:<9} {ratio <= 1}")

errors = [0.001] * 99 + [50.0]
print()
print("100 coordinates, 99 with ratio 0.001 and one with ratio 50: mean ratio", round(sum(errors) / 100, 4), " worst ratio", max(errors))
print("math.isclose(100.0, 100.0005, rel_tol=1e-5, abs_tol=1e-8):", math.isclose(100.0, 100.0005, rel_tol=1e-5, abs_tol=1e-8))
print("np.isclose(1e-9, 2e-9) with its defaults:", bool(np.isclose(1e-9, 2e-9)), "  ours:", acceptable(1e-9, 2e-9))
print("np.isclose(1e-7, 2e-7) with its defaults:", bool(np.isclose(1e-7, 2e-7)), "  ours:", acceptable(1e-7, 2e-7))
```

<!-- out:NN04-05 -->
```text
True
False
True
False

case                              a          n          |a-n|     relative   ratio    abs<1e-6  rel<1e-5  combined
large and correct                1000       1000       4.0e-03   4.0e-06    0.4      False     True      True
tiny and wrong by a factor 2     2e-07      1e-07      1.0e-07   5.0e-01    10       True      False     False
tiny, wrong sign                 3e-07      -3e-07     6.0e-07   2.0e+00    60       True      False     False
both zero                        0          0          0.0e+00   nan        0        True      n/a       True
zero against rounding noise      0          4e-11      4.0e-11   1.0e+00    0.004    True      False     True
moderate and correct             0.4136     0.4136     1.0e-08   2.4e-08    0.00241  True      True      True
moderate, 1 percent off          0.4136     0.4177     4.1e-03   9.8e-03    979      False     False     False

100 coordinates, 99 with ratio 0.001 and one with ratio 50: mean ratio 0.501  worst ratio 50.0
math.isclose(100.0, 100.0005, rel_tol=1e-5, abs_tol=1e-8): True
np.isclose(1e-9, 2e-9) with its defaults: True   ours: True
np.isclose(1e-7, 2e-7) with its defaults: False   ours: False
```

- `acceptable` is the original's function; its four calls print `True False True False`.
- The table computes, for seven pairs, the three measures and three verdicts: an absolute threshold `10⁻⁶`, a relative threshold `10⁻⁵`, and the combined rule.
- `errors = [0.001] * 99 + [50.0]` is a list of 100 ratios with one bad coordinate.

What to notice, row by row: "large and correct" fails the absolute threshold and passes the other two. "tiny and wrong by a factor 2" and "tiny, wrong sign" pass the absolute threshold: this is how absolute error misleads. "zero against rounding noise" fails the pure relative test (relative error 1) and passes the combined rule: this is how relative error misleads. "both zero" has no relative error at all. The mean of the 100 ratios is 0.501, below 1, while the worst is 50. `np.isclose(1e-9, 2e-9)` is `True` with NumPy's defaults: its floor `atol = 10⁻⁸` swallows any pair of tiny numbers, and our rule has the same floor, which is why the audit also demands a gradient of size at least `10⁻³` somewhere (the signal floor).

**Common mistake.** Loosening the tolerance until the check passes. What it produces: a "passing" check with `rtol = 10⁻²` accepts the pair in the last row of the table, a derivative that is 1 percent off, which is the size of error a missing factor in a rarely active path produces. How to notice: the tolerance in the code differs from the one in the protocol, or was changed in the same commit that made the test pass. The repair: fix `atol`, `rtol` and the step before the run; when the check fails, find the cause.

**Why a researcher cares.** Every comparison of floats in research code is a policy, and the main tutorial says so in those words: [Chapter 60, section 60.5, "Floating-point comparison is a policy, not a ritual"](../../../tutorial/60_testing_ml_code.md). The same question (absolute, relative, or both, and against which scale) decides whether two runs "reproduce", whether a refactoring "changed nothing", and whether a low-precision implementation "matches" its reference.

## Kinks and boundaries change the question

At a **kink**, a function has different slopes from opposite sides. For `f(t)=|t|` at zero, the left derivative is −1 and the right derivative is one, so the ordinary derivative does not exist. Nevertheless the central difference is zero for every positive h. An analytic routine returning zero could agree perfectly with that difference without establishing a derivative.

The rectified linear unit, **ReLU(t)=max(0,t)**, has the same kind of issue at zero: its central difference is 1/2, while implementations often choose a particular convention for a training signal at the kink. Check smooth points on both sides separately and state any convention used at the kink. Do not relax the tolerance until a nonsmooth comparison happens to pass.

A domain boundary can make the negative perturbation illegal, as with `sqrt(t)` at t=0 or a parameter constrained to be nonnegative. One-sided differences ask a different question and generally have a different error order. A constrained optimization direction is also different from an unconstrained coordinate derivative. The tanh laboratory uses smooth unconstrained real parameters, so its chosen fixtures avoid these boundary questions; the method itself does not remove them.

### Step by step: kinks, boundaries and false alarms

Words used below:

- A **kink** is a point where a function is continuous and its slope jumps. `|t|` has one at 0. ReLU, `max(0, t)`, has one at 0: slope 0 on the left, slope 1 on the right.
- A **one-sided slope** is the limit of `(f(t+h) − f(t))/h` using only positive h (right) or only negative h (left).
- A function on an interval is **convex** if its graph lies on or below every straight segment joining two points on its graph: `f((1−α)u + αv) ≤ (1−α)f(u) + αf(v)` for every u, v in the interval and `0 ≤ α ≤ 1`. Say: "the function at a weighted average of inputs is at most the same weighted average of outputs." ReLU meets this condition: the right side is nonnegative and is at least `(1−α)u + αv`, so it is at least `max(0, (1−α)u + αv)`, which is the left side. For example, `u = −1`, `v = 1`, `α = 1/2` give ReLU at the midpoint 0 and the segment height `1/2`.
- For a convex function, a **subgradient** g at t is a slope whose line stays below the function: `f(u) ≥ f(t) + g(u−t)` for every u. For ReLU at zero this reads `max(0,u) ≥ gu`. For positive u it requires `g ≤ 1`; for negative u it requires `g ≥ 0`. Thus exactly `0 ≤ g ≤ 1` work. Say: "a supporting-line slope", not "the ordinary derivative".
- A **preactivation** is the number that enters an activation function (here: enters the ReLU).
- A **false alarm** is a failed check when the code is correct.

**Say it aloud.** "At a kink the left slope and the right slope differ, so there is no derivative there. For the piecewise linear functions ReLU and absolute value, a central difference with endpoints strictly on opposite sides of the kink is a weighted average of the two branch slopes. Nonlinear branches also contribute approximation error."

For example, `f(t) = max(0,t) + t³` has left derivative 0 and right derivative 1 at zero: the cubic's derivative there is zero. At `h = 1`, however, `f(1) = 2`, `f(−1) = −1`, and the central difference is `(2−(−1))/2 = 1.5`, outside `[0,1]`. The interval between the one-sided derivatives does not bound every finite-step estimate.

- Do not say "the derivative of ReLU at zero is zero". Say "the library returns zero there by convention; mathematically any value between 0 and 1 is a subgradient".

**How to think about it.**

1. What does the central difference assume? A Taylor expansion valid on the whole interval from `t−h` to `t+h`. A kink inside that interval breaks the assumption.
2. When does the stencil straddle? When the distance from the point to the kink is smaller than h. So: record the smallest `|preactivation|` and compare it with the size of the change that the step causes.
3. What does the analytic code return? The slope of the side the point is on.
4. What does the numeric code return for ReLU? A weighted average of its two constant branch slopes. With the kink at distance `0 ≤ a < h` on the left, the positive-side portion has length `a+h` and the negative-side portion length `h−a`. The quotient is `[1·(a+h) + 0·(h−a)]/(2h) = (a+h)/(2h)`.
5. What helps separate a kink alarm from a bug? Shrink the step until the stencil stays on one smooth branch. For ReLU alone the remaining truncation error is zero in exact arithmetic; a curved branch can still have truncation error, and floats still round. A bug may persist, but one passing check cannot rule out every bug.
6. What is it not saying? It does not say ReLU networks cannot be checked. Almost all points are away from kinks; the check must record that it was.

**By hand, every step.** ReLU with `h = 10⁻⁴`.

1. At `t = 1`: `relu(1.0001) = 1.0001`, `relu(0.9999) = 0.9999`; `(1.0001 − 0.9999)/0.0002 = 1`. Correct: both points are on the right side.
2. At `t = 0`: `relu(0.0001) = 0.0001`, `relu(−0.0001) = 0`; `0.0001/0.0002 = 0.5`. Neither one-sided slope (0 and 1).
3. At `t = 2·10⁻⁵` (on the right side; true slope 1): `relu(1.2·10⁻⁴) = 1.2·10⁻⁴`, `relu(−8·10⁻⁵) = 0`; `1.2·10⁻⁴/(2·10⁻⁴) = 0.6`. The formula of point 4: `(a + h)/(2h) = (0.2 + 1)/2 = 0.6` in units of h.
4. At `t = −2·10⁻⁵` (true slope 0): `relu(8·10⁻⁵) = 8·10⁻⁵`, `relu(−1.2·10⁻⁴) = 0`; `0.4`.
5. `|t|` at `t = 0`: `(0.0001 − 0.0001)/0.0002 = 0`. The original's point: the symmetric quotient is 0 for every h, the limit of the symmetric quotient exists, and the derivative still does not.
6. Shrink the step to `h = 10⁻⁶` at `t = 2·10⁻⁵`: both points `2.1·10⁻⁵` and `1.9·10⁻⁵` are positive, and the quotient is `(2.1 − 1.9)·10⁻⁵/(2·10⁻⁶) = 1`. The disagreement is gone.

**In Python, line by line.**

<!-- run:NN04-06 -->
```python
import math

import torch


def relu(t):
    return max(0.0, t)


h = 1e-4
print("point t     central difference of |t|   central difference of ReLU   one-sided finite-difference estimates of ReLU (left, right)")
for t in (1.0, 2e-5, 0.0, -2e-5, -1.0):
    c_abs = (abs(t + h) - abs(t - h)) / (2 * h)
    c_relu = (relu(t + h) - relu(t - h)) / (2 * h)
    left = (relu(t) - relu(t - h)) / h
    right = (relu(t + h) - relu(t)) / h
    print(f"{t:<10g}  {c_abs:<27.4f} {c_relu:<28.4f} {left:.4f}, {right:.4f}")

for name, function in (("relu", torch.relu), ("abs", torch.abs)):
    t = torch.tensor(0.0, requires_grad=True)
    function(t).backward()
    print(f"torch's derivative of {name} at exactly 0:", t.grad.item())

try:
    math.sqrt(0.0 - h)
except ValueError as error:
    print("math.sqrt(0 - h) raises", type(error).__name__)
print("f(t) = t*sqrt(t) at t = 0, right derivative 0, one-sided difference (f(h) - f(0))/h:")
for step in (1e-2, 1e-4, 1e-6):
    print(f"   h = {step:g}: {step * math.sqrt(step) / step:.6f}")
```

<!-- out:NN04-06 -->
```text
point t     central difference of |t|   central difference of ReLU   one-sided finite-difference estimates of ReLU (left, right)
1           1.0000                      1.0000                       1.0000, 1.0000
2e-05       0.2000                      0.6000                       0.2000, 1.0000
0           0.0000                      0.5000                       0.0000, 1.0000
-2e-05      -0.2000                     0.4000                       0.0000, 0.8000
-1          -1.0000                     0.0000                       0.0000, 0.0000
torch's derivative of relu at exactly 0: 0.0
torch's derivative of abs at exactly 0: 0.0
math.sqrt(0 - h) raises ValueError
f(t) = t*sqrt(t) at t = 0, right derivative 0, one-sided difference (f(h) - f(0))/h:
   h = 0.01: 0.100000
   h = 0.0001: 0.010000
   h = 1e-06: 0.001000

```

- The loop evaluates four quotients at five points. `left` and `right` are finite-step estimates, not limits. At `t = 2·10⁻⁵`, the left estimate is `(2·10⁻⁵−0)/10⁻⁴ = 0.2`, although the left derivative is 1; once `0 < h < t`, both stencil points are positive and the quotient is 1. At `t = −2·10⁻⁵`, the right estimate 0.8 likewise differs from the right derivative 0.
- The `torch` loop asks PyTorch for its derivative at exactly 0; `.item()` turns a one-element tensor into a Python number.
- The `try` block shows a boundary: `sqrt` is not defined on the minus side, so a centered stencil at 0 cannot be evaluated at all.
- The last loop uses a right-sided difference for `t·sqrt(t)` at the boundary 0. For `h > 0`, `[h√h−0]/h = √h`, which tends to 0. Negative h is outside the real domain, so this establishes a right derivative, not an ordinary two-sided derivative.

What to notice: away from 0 everything agrees. At `2e-05` and `-2e-05` the central difference of ReLU gives 0.6 and 0.4 where the true derivatives are 1 and 0. At 0 it gives 0.5, and PyTorch returns `0.0` for ReLU and `0.0` for `abs`: conventions, not derivatives. `math.sqrt` raises `ValueError` on the minus side. The right-sided quotient for `t·sqrt(t)` is `sqrt(h)`: 0.1, 0.01, 0.001. It converges to the right derivative 0 only like the square root of the step, far more slowly than `h` or `h²`.

**Picture.**

![Two panels. Left: the ReLU function near zero as a thick line with its kink at t = 0 marked, the point t = 2e-5 marked with a circle, and the two stencil points of a central difference with h = 1e-4 marked with squares on either side of the kink, joined by a dashed secant whose slope 0.6 is written beside it; the true slope 1 on the right side is written beside the curve. Right: the central-difference estimate of the ReLU slope as a function of the position t for h = 1e-4, a ramp from 0 at t = -h to 1 at t = +h drawn solid, with the true derivative drawn as a dashed step from 0 to 1 at t = 0; the region between -h and +h is shaded and labelled as the region where the check gives a false alarm.](../../figures/NN04_kink.png)

Left panel first: the thick line is ReLU, the circle is the point being checked, and the two squares are the stencil points. They lie on different sides of the kink, so the dashed secant has slope 0.6 where the derivative at the circle is 1. Right panel: the horizontal axis is the position of the point, in units of the step; the solid ramp is what the central difference returns and the dashed step is the true derivative. They differ only inside the shaded band of half-width h around the kink. Conclude: the false alarm has a known width, which shrinks with the step.

**In Python, line by line.** A false alarm in a network. A correct ReLU network passes; the same network with one input placed so that one preactivation is `2·10⁻⁶` fails at step `10⁻⁵` and passes at step `10⁻⁸`.

Trace the backward expression before running it. Let n count examples, d input features and H hidden units. Use zero-based indices i for examples, j for hidden units and k for input features. The loss is `L = (1/n)Σᵢ(ŷᵢ−yᵢ)²`, with `preᵢⱼ = Σₖ XᵢₖWⱼₖ` and `ŷᵢ = Σⱼ ReLU(preᵢⱼ)vⱼ`.

1. Differentiate the mean squared loss with respect to `ŷᵢ`: `eᵢ = (2/n)(ŷᵢ−yᵢ)`. The code calls this vector `error`; it includes the derivative factor `2/n`.
2. Differentiate the output with respect to hidden activation j: the factor is `vⱼ`.
3. Differentiate ReLU at a nonzero preactivation: the factor is `1[preᵢⱼ > 0]`. The bracket is 1 if the condition holds and 0 otherwise. At zero, the code uses its stated zero convention.
4. Differentiate `preᵢⱼ` with respect to `Wⱼₖ`: the factor is `Xᵢₖ`.
5. Multiply those factors and sum the contributions from every example: `∂L/∂Wⱼₖ = Σᵢ (2/n)(ŷᵢ−yᵢ)vⱼ1[preᵢⱼ > 0]Xᵢₖ`. Say: "sum over examples of the loss signal, times the output weight, times the activation slope, times the input feature."

The shapes explain the array expression:

| Expression | Shape | Entry or role |
|---|---|---|
| `X`, `W`, `v`, `y` | `(n,d)`, `(H,d)`, `(H,)`, `(n,)` | Inputs, hidden weights, output weights, targets |
| `pre = X @ W.T`, `hidden` | `(n,H)` | One preactivation and activation per example and hidden unit |
| `error = 2*(hidden @ v - y)/n` | `(n,)` | The vector e |
| `np.outer(error, v)` | `(n,H)` | Entry `(i,j)` is `eᵢvⱼ` (source 14) |
| `B = np.outer(error, v) * (pre > 0)` | `(n,H)` | Elementwise multiplication applies the ReLU mask |
| `B.T @ X` | `(H,n) @ (n,d) → (H,d)` | Entry `(j,k)` sums `BᵢⱼXᵢₖ` over i, exactly the component formula |

For example, with `n = 2`, one example's residual 2, output weight 2, active unit and input feature 4, its contribution is `(2/2)·2·2·1·4 = 16`. The other example adds its own contribution to the same weight. In this snippet `n = 5`, `H = 3`, `d = 2`, so the result has the same `(3,2)` shape as W.

<!-- run:NN04-07 -->
```python
import numpy as np


def loss(W, v, X, y):
    hidden = np.maximum(X @ W.T, 0.0)                 # ReLU
    return float(np.mean((hidden @ v - y) ** 2))


def gradient_W(W, v, X, y):
    pre = X @ W.T
    hidden = np.maximum(pre, 0.0)
    error = 2.0 * (hidden @ v - y) / len(y)
    return (np.outer(error, v) * (pre > 0)).T @ X     # ReLU slope: 1 where pre > 0, else 0


def check(W, v, X, y, step):
    analytic = gradient_W(W, v, X, y)
    before = X @ W.T > 0
    worst, crossings = 0.0, 0
    for j in range(W.shape[0]):
        for k in range(W.shape[1]):
            old = W[j, k]
            W[j, k] = old + step
            plus, on_plus = loss(W, v, X, y), X @ W.T > 0
            W[j, k] = old - step
            minus, on_minus = loss(W, v, X, y), X @ W.T > 0
            W[j, k] = old
            crossings += int((on_plus != before).any() or (on_minus != before).any())
            numeric = (plus - minus) / (2 * step)
            if not np.isfinite([numeric, analytic[j, k]]).all():
                raise ValueError("derivatives must be finite")
            ratio = abs(numeric - analytic[j, k]) / max(abs(numeric), abs(analytic[j, k]), 1e-12)
            if not np.isfinite(ratio):
                raise ValueError("relative discrepancy must be finite")
            worst = max(worst, ratio)
    return worst, crossings


rng = np.random.default_rng(3)
W = rng.normal(size=(3, 2))
v = rng.normal(size=3)
X = rng.normal(size=(5, 2))
y = rng.normal(size=5)

worst, crossings = check(W, v, X, y, 1e-5)
print("smallest |preactivation| in the fixture:", round(float(np.abs(X @ W.T).min()), 4))
print(f"ordinary fixture, step 1e-5: worst relative error below 1e-6: {worst < 1e-6}; coordinates that cross a kink: {crossings}")

X_kink = X.copy()
X_kink[0] = np.array([W[0, 1], -W[0, 0]]) * 0.5 + 2e-6 * W[0] / (W[0] @ W[0])   # row 0 of W gives preactivation 2e-6
print("planted preactivation:", f"{float(X_kink[0] @ W[0]):.2e}")
for step in (1e-5, 1e-8):
    worst, crossings = check(W, v, X_kink, y, step)
    print(f"fixture with a preactivation of 2e-6, step {step:.0e}: worst relative error {worst:.3f}; "
          f"coordinates that cross a kink: {crossings}")
```

<!-- out:NN04-07 -->
```text
smallest |preactivation| in the fixture: 0.0008
ordinary fixture, step 1e-5: worst relative error below 1e-6: True; coordinates that cross a kink: 0
planted preactivation: 2.00e-06
fixture with a preactivation of 2e-6, step 1e-05: worst relative error 0.071; coordinates that cross a kink: 2
fixture with a preactivation of 2e-6, step 1e-08: worst relative error 0.000; coordinates that cross a kink: 0

```

- `gradient_W` is the hand-written backward pass. `(pre > 0)` is an array of `True`/`False` that acts as the ReLU slope (1 or 0).
- `check` perturbs each weight, restores it, and counts in `crossings` the coordinates for which either perturbed point switches some unit on or off (`on_plus != before`).
- `X_kink[0] = ...` builds an input for which row 0 of `W` gives the preactivation `2e-6`: a vector perpendicular to that row, plus a small multiple of the row. Write the row as `w = (a,b)`, which is nonzero in this fixture. Then `w·(b,−a) = ab−ba = 0`, while `w·w = a²+b² > 0`. Its dot product with the planted input is therefore `0.5·0 + 2·10⁻⁶·(w·w)/(w·w) = 2·10⁻⁶`, apart from rounding.

What to notice: the ordinary fixture passes with 0 crossings; its smallest `|preactivation|` is 0.0008, far above the change a step of `10⁻⁵` causes. With the planted preactivation the worst relative error is 0.071 and 2 coordinates cross. The backward pass did not change. At step `10⁻⁸` there are 0 crossings and the error prints as 0.000.

**Common mistake.** "Fixing" the backward pass after a kink alarm. What it produces: a wrong derivative everywhere else, introduced to satisfy one unlucky point. How to notice: the failures are confined to a few coordinates; the crossing count is not zero; the failure disappears at a smaller step or at a slightly moved input. The repair: move the fixture away from the kink or use a smooth activation for the check (the companion audit uses tanh for this reason), and record the smallest distance to a kink.

**Why a researcher cares.** Modern networks are full of kinks and hard choices: ReLU, max pooling, clipping, `argmax` in sampling, top-k selection. CS231n lists "kinks in the objective" among the first things to suspect when a gradient check fails (see Sources). The habit of asking "did the two evaluations take the same branch?" also applies to comparisons between implementations: two correct programs can disagree at a branch point.

## Hold the entire objective and state fixed

Both perturbed evaluations must use the same examples, targets, loss definition, reduction, parameter coordinates, and relevant state. **Reduction** means combining per-example losses, for example by sum or arithmetic mean. If two examples contribute parameter derivatives two and six, their summed-loss derivative is eight and their mean-loss derivative is four. Dividing the already averaged gradient by two again produces two, the derivative scale of a different objective.

A **regularizer** is an additional objective term expressing a preference for parameter values. If `J(θ)=L(θ)+(λ/2)Σ_r θ_r²`, with fixed λ≥0 and specified penalized coordinates, then `∂J/∂θ_r=∂L/∂θ_r+λθ_r` for those coordinates. At θ_r=3 and λ=0.1, the extra derivative is 0.3. The numerical loss and analytic gradient must include the same term. Specify whether biases are included. Our current audit uses the lab's mean BCE without this added regularizer.

If one parameter is used twice, both paths contribute to its derivative. For `L(t)=t²+t²`, the derivative is 4t, not 2t. Perturbing that shared coordinate changes both uses. Two separately stored parameters that happen to have equal values are different coordinates unless the model explicitly ties them together. A checker that perturbs an unused copy can appear to measure a different function correctly.

Determinism involves more than naming a seed. Resetting a random generator once before two successive noisy evaluations does not ensure they use identical random draws. The tested lab consumes randomness during initialization, then uses a fixed full batch and deterministic forward calculation. Later dropout, data augmentation, shuffled batches, or stateful layers will require additional control. Randomness and intermediate state must not change between the plus and minus losses unless the audit is explicitly designed to analyze such variation.

If a checker temporarily changes the original parameter list, save a coordinate before perturbing it and restore it in finally, including when loss evaluation raises an exception. The accompanying auditor instead evaluates fresh parameter-list copies, leaving the source network unchanged even on failure. Both strategies must reject nonfinite results and perturbations that do not change the represented coordinate. State preservation does not prove that the derivative or the forward model was correct.

### Step by step: hold the entire objective and state fixed

**Say it aloud.** "Both routes must differentiate the same scalar function of the same parameters, with the same data, the same reduction, the same regularizer and the same random state."

- "Reduction" means how per-example losses become one number: the sum or the mean.
- Do not say "the gradient check failed, so backpropagation is wrong". Say "the two routes disagree; first make sure they compute the same objective".

**How to think about it.**

1. What is the function being differentiated? Write it as one line: `J(θ) = (1/n) Σ ℓᵢ(θ) + R(θ)`. Every piece must be present in both routes.
2. What is fixed? Examples, their order, the mode of the model, any random mask, the precision.
3. What changes between the plus and the minus evaluation? Exactly one coordinate. If anything else changes (a new dropout mask, a batch-norm statistic that is updated), the difference of the two losses contains that change, divided by a tiny 2h.
4. What does a ratio between the two routes tell? A ratio near `n` or `1/n` points at the reduction. A ratio near 2 points at a shared parameter used twice. An offset proportional to θ points at a regularizer.
5. What must be true afterwards? The parameters are bit-for-bit what they were.
6. What is it not saying? A loss with randomness can still be checked: fix the randomness.

**By hand, every step.** Two examples with `ℓ₁ = (t−1)²` and `ℓ₂ = 3(t−1)²` at `t = 2`.

1. Per-example derivatives: `2(t−1) = 2` and `6(t−1) = 6`.
2. Derivative of the sum: `2 + 6 = 8`. Derivative of the mean: `8/2 = 4`.
3. Numerical derivative of a summed loss against an analytic mean gradient: 8 against 4. Ratio 2 = n. Relative error `|4−8|/8 = 0.5`.
4. A gradient averaged twice: `4/2 = 2` against 4. Ratio `1/n`.
5. Regularizer: `J = (t−1)² + (0.1/2)t²` at `t = 3`: derivative `2·2 + 0.1·3 = 4.3`. An analytic route that forgets the regularizer returns 4. Relative error `0.3/4.3 ≈ 0.070`.
6. Shared parameter: `L = t² + t²` at `t = 2`: derivative `2t + 2t = 8`. A route that counts one use returns 4.
7. A mean gradient `[6, −3]` over three examples, when the gradient of the summed objective is wanted: `3·[6, −3] = [18, −9]`.

**In Python, line by line.**

<!-- run:NN04-08 -->
```python
import random


def central(loss, theta, step=1e-4):
    result = []
    for r in range(len(theta)):
        plus, minus = list(theta), list(theta)
        plus[r] += step
        minus[r] -= step
        result.append((loss(plus) - loss(minus)) / (2 * step))
    return result


def show(title, analytic, numeric):
    import math
    if any(not math.isfinite(x) for x in (*analytic, *numeric)):
        raise ValueError("derivatives must be finite")
    ratios = [abs(a - n) / max(abs(a), abs(n), 1e-12) for a, n in zip(analytic, numeric)]
    if any(not math.isfinite(ratio) for ratio in ratios):
        raise ValueError("relative discrepancies must be finite")
    worst = max(ratios)
    print(f"{title:<46} analytic {[round(a, 4) for a in analytic]}  numeric {[round(n, 4) for n in numeric]}"
          f"  worst relative error {worst:.3f}")


# 1. Reduction: two examples with per-example losses (t-1)^2 and 3(t-1)^2; at t = 2 their derivatives are 2 and 6.
per_example = [lambda t: (t - 1) ** 2, lambda t: 3 * (t - 1) ** 2]
per_example_derivative = [lambda t: 2 * (t - 1), lambda t: 6 * (t - 1)]
theta = [2.0]
mean_loss = lambda th: sum(f(th[0]) for f in per_example) / 2
sum_loss = lambda th: sum(f(th[0]) for f in per_example)
mean_gradient = [sum(g(theta[0]) for g in per_example_derivative) / 2]
show("mean loss against mean gradient", mean_gradient, central(mean_loss, theta))
show("SUM loss against mean gradient", mean_gradient, central(sum_loss, theta))
show("mean loss against twice-averaged gradient", [mean_gradient[0] / 2], central(mean_loss, theta))

# 2. Regularizer: J = L + (lam/2) theta^2 with L = (theta - 1)^2, lam = 0.1, theta = 3.
lam, theta = 0.1, [3.0]
plain = lambda th: (th[0] - 1) ** 2
regularized = lambda th: plain(th) + lam / 2 * th[0] ** 2
show("regularized loss against plain gradient", [2 * (theta[0] - 1)], central(regularized, theta))
show("regularized loss against full gradient", [2 * (theta[0] - 1) + lam * theta[0]], central(regularized, theta))

# 3. A shared parameter: L = t^2 + t^2 at t = 2.
theta = [2.0]
shared = lambda th: th[0] ** 2 + th[0] ** 2
show("shared parameter, one use forgotten", [2 * theta[0]], central(shared, theta))
show("shared parameter, both uses", [4 * theta[0]], central(shared, theta))

# 4. Randomness between the two evaluations: a loss with a random on/off mask (as dropout has).
def masked_loss(th, rng):
    keep = [rng.random() < 0.5 for _ in range(4)]
    return sum((th[0] * x) ** 2 for x, k in zip((1.0, 2.0, 3.0, 4.0), keep) if k)


theta = [1.0]
rng = random.Random(0)
noisy = central(lambda th: masked_loss(th, rng), theta)                 # a new mask at every evaluation
fixed = central(lambda th: masked_loss(th, random.Random(7)), theta)     # the same mask at every evaluation
generator = random.Random(7)
keep = [generator.random() < 0.5 for _ in range(4)]
analytic = [sum(2 * theta[0] * x * x for x, k in zip((1.0, 2.0, 3.0, 4.0), keep) if k)]
show("random mask redrawn between plus and minus", analytic, noisy)
show("the same mask on both sides", analytic, fixed)
```

<!-- out:NN04-08 -->
```text
mean loss against mean gradient                analytic [4.0]  numeric [4.0]  worst relative error 0.000
SUM loss against mean gradient                 analytic [4.0]  numeric [8.0]  worst relative error 0.500
mean loss against twice-averaged gradient      analytic [2.0]  numeric [4.0]  worst relative error 0.500
regularized loss against plain gradient        analytic [4.0]  numeric [4.3]  worst relative error 0.070
regularized loss against full gradient         analytic [4.3]  numeric [4.3]  worst relative error 0.000
shared parameter, one use forgotten            analytic [4.0]  numeric [8.0]  worst relative error 0.500
shared parameter, both uses                    analytic [8.0]  numeric [8.0]  worst relative error 0.000
random mask redrawn between plus and minus     analytic [42.0]  numeric [25045.0003]  worst relative error 0.998
the same mask on both sides                    analytic [42.0]  numeric [42.0]  worst relative error 0.000

```

- `central` is the numerical route for any loss function of a list.
- `show` prints both routes and the worst relative error.
- `lambda th: ...` defines a small unnamed function; `th[0]` is the single parameter.
- In part 4, `masked_loss` draws a random on/off mask from the generator `rng` it is given. In `noisy` one generator is shared, so the plus and the minus evaluation draw different masks. In `fixed` a new generator with seed 7 is made for each evaluation, so both draw the same mask.

What to notice: rows 2 and 3 show the factor `n = 2` in both directions, row 4 the missing regularizer (4.0 against 4.3), row 6 the forgotten second use (4 against 8). The row "random mask redrawn" shows a numerical value of about 25045 where the derivative is 42: the two losses differ by a whole term, and dividing by `2h = 2·10⁻⁴` magnifies that. With the same mask on both sides the value is 42.0.

**Common mistake.** Leaving dropout or another random operation active during the check. What it produces: huge, irreproducible numerical derivatives, as in the row above. How to notice: repeating the check gives different numbers. The repair: evaluation mode, or the same seed before each evaluation. The second mistake of this section is leaving a parameter perturbed after an error; Problem 3 at the end produces it and repairs it with `try`/`finally`.

**Why a researcher cares.** The main tutorial's debugging gallery contains this family: [Chapter 44, section 44.2, case (g)](../../../tutorial/44_debugging_training_runs.md) is a forgotten `train()`/`eval()` switch with dropout, case (h) a missing `zero_grad` in which the gradient norm doubles, case (n) a seed mismatch. Each is a statement that two computations believed to be the same were not. The discipline of this section (one objective, one state) is what makes an experiment comparable with its baseline.

## The accompanying audit has a fixed acceptance rule

The standard-library [auditor](from_scratch/gradient_audit.py) has separate [tests](from_scratch/test_gradient_audit.py). From the course root, run `uv run --offline python -B research/neural_networks/from_scratch/gradient_audit.py`; `-B` prevents writing Python bytecode-cache files. The auditor prints a JSON record. Its declared sweep is 10⁻² through 10⁻⁸, using powers of ten. The primary acceptance step is fixed in advance at 10⁻⁵, with atol=10⁻⁸ and rtol=10⁻⁵. Passing requires every coordinate's normalized discrepancy to be at most one at that primary step; selecting a different step after seeing the sweep would change the protocol.

The fixed architectures `(input width, hidden width, seed)` are `(1,2,2)`, `(2,3,7)`, and `(3,2,19)`, with nonsymmetric finite examples. The first two batches contain three examples and the third contains four. Each case must have maximum absolute analytic gradient at least 10⁻³, ensuring the wrong-gradient controls have a meaningful signal to challenge. The exact observations, measured errors, and runtime are recorded in the [raw results](results/gradient_audit.json) and interpreted in the [audit report](GRADIENT_AUDIT_REPORT.md); compare a new run with that record without treating identical printed decimals across environments as a universal guarantee.

A **negative control** deliberately supplies a known wrong result and checks that the measuring procedure notices. This audit tests reversed gradient signs and a second division by the batch size, both at the predeclared primary step. It should reject these controls, not merely accept its expected implementation. A stationary all-zero fixture would be weak: reversing zero or dividing it again still produces zero. Signal selection here is stated in advance rather than hidden by dropping an inconvenient run.

The numerical route evaluates the loss using forward evaluation and the loss function, without asking the analytic-gradient routine for its loss result. That separates the backward code path, but it still shares the model's forward calculation and objective. A bug in both routes' shared forward formula can therefore survive. Retain hand-forward examples, objective checks, reduction checks, and the domain contract from earlier chapters. This audit is a deeper local diagnostic, not a generalization experiment, proof of every derivative, or completed calculus or autodiff curriculum.

### Step by step: the audit, run and read

**Say it aloud.** "The audit passes when, at the primary step ten to the minus five, every coordinate's scaled error is at most one, the gradient is not negligibly small, and both deliberately wrong gradients are rejected."

- The **scaled error** is `|g − n| / (atol + rtol·max(|g|, |n|))`: the ratio from the tolerance section. At most 1 passes.
- A **negative control** is a deliberately wrong input that the check must reject. A check that accepts everything is of no use, and only a negative control shows that.
- The **primary step** is the one step, chosen before the run, whose result decides. The other steps are a diagnostic sweep.

**How to think about it.**

1. What was fixed before the run? Cases, seeds, steps, the primary step, `atol`, `rtol`, the signal floor `10⁻³`, the two negative controls.
2. What decides? Only the primary row. Choosing the best-looking step afterwards would be fitting the check to the answer.
3. Why a signal floor? With an all-zero gradient, the sign-flipped control is the same list and cannot be rejected.
4. What should the sweep look like? The V of the rounding section, in units of the tolerance: failing at large steps (truncation), far below 1 in the middle.
5. What does a pass show? That the backward code matches the forward code at these points. It does not show that the model is right, or that training works.

**By hand, every step.** The scaled error for the first negative control, reversed sign, at a coordinate with `g = 0.4136`.

1. Claimed `−0.4136`, numerical `0.4136`. Error `0.8272`.
2. Allowed: `10⁻⁸ + 10⁻⁵·0.4136 = 4.146·10⁻⁶`.
3. Ratio: `0.8272/4.146·10⁻⁶ ≈ 199500`. In general a sign flip gives about `2/rtol = 200000`.
4. Second control, divided by `n = 3`: claimed `0.13787`, error `0.27573`, same allowance, ratio `≈ 66500`. In general `(1 − 1/n)/rtol`.
5. The truncation row: at step `10⁻²` the sweep fails with a worst scaled error near 2.1. Dividing the step by 10 should reduce the leading truncation contribution by approximately 100 while that contribution dominates: `0.021` at `10⁻³` and `0.00021` at `10⁻⁴`. The snippet shows these values.

**In Python, line by line.** A mirror of `from_scratch/gradient_audit.py` on its first case (one input, two hidden tanh units, seed 2). The network functions are re-typed from `from_scratch/network.py`.

Recall the flat layout from [chapter 03, "Read the implementation in mathematical order"](03_building_testing_and_training.md#read-the-implementation-in-mathematical-order). Here d is the input width and h is the hidden width; this h is a count, not the finite-difference step (called `epsilon` in the code).

| Zero-based positions in `p` | Contents | Why this block starts here |
|---|---|---|
| `0` through `d*h−1` | Hidden weights, `W[j,k]` at `j*d+k` | Each of h rows holds d weights |
| `d*h` through `d*h+h−1` | Hidden biases, `b[j]` at `d*h+j` | Skip the `d*h` weights |
| `d*h+h` through `d*h+2*h−1` | Output weights, `v[j]` at `d*h+h+j` | Skip the weights and h hidden biases |
| `d*h+2*h` | Output bias c, also `p[-1]` | Skip all three preceding blocks |

For `d = 1`, `h = 2`, the seven entries are `[W[0,0], W[1,0], b[0], b[1], v[0], v[1], c]`: hidden biases start at 2 and output weights at 4. `LABELS` names these same coordinates in this same order.

<!-- run:NN04-09 -->
```python
import math
import random



def sigmoid(z):
    if z >= 0:
        return 1.0 / (1.0 + math.exp(-z))
    e = math.exp(z)
    return e / (1.0 + e)


def binary_loss(z, y):
    return max(z, 0.0) - z * y + math.log1p(math.exp(-abs(z)))


def initialize(d, h, seed):
    rng = random.Random(seed)
    weights = [rng.uniform(-1, 1) / math.sqrt(d) for _ in range(d * h)]
    output = [rng.uniform(-1, 1) / math.sqrt(h) for _ in range(h)]
    return weights + [0.0] * h + output + [0.0]


def forward(p, d, h, x):
    hidden = []
    for j in range(h):
        a = p[d * h + j]
        for k in range(d):
            a += p[j * d + k] * x[k]
        hidden.append(math.tanh(a))
    z = p[-1]
    for j in range(h):
        z += p[d * h + h + j] * hidden[j]
    return hidden, z


def loss_and_gradients(p, d, h, examples):
    gradient = [0.0] * len(p)
    loss = 0.0
    for x, y in examples:
        hidden, z = forward(p, d, h, x)
        loss += binary_loss(z, y)
        delta = sigmoid(z) - y
        gradient[-1] += delta
        for j in range(h):
            out = d * h + h + j
            gradient[out] += delta * hidden[j]
            hidden_delta = delta * p[out] * (1 - hidden[j] ** 2)
            gradient[d * h + j] += hidden_delta
            for k in range(d):
                gradient[j * d + k] += hidden_delta * x[k]
    n = len(examples)
    return loss / n, [g / n for g in gradient]


EXAMPLES = (((-0.8,), 0.0), ((0.4,), 1.0), ((1.3,), 1.0))        # case d1_h2_seed2 of the audit
ATOL, RTOL, PRIMARY = 1e-8, 1e-5, 1e-5
LABELS = ["W[0,0]", "W[1,0]", "hidden_bias[0]", "hidden_bias[1]", "output_weight[0]", "output_weight[1]",
          "output_bias"]


def mean_loss(p):
    return sum(binary_loss(forward(p, 1, 2, x)[1], y) for x, y in EXAMPLES) / len(EXAMPLES)


def central_difference(p, epsilon):
    result = []
    for index, value in enumerate(p):
        plus, minus = list(p), list(p)                       # fresh copies: the caller's list is never changed
        plus[index], minus[index] = value + epsilon, value - epsilon
        if plus[index] == value or minus[index] == value:
            raise ValueError(f"epsilon is not representable at coordinate {index}")
        result.append((mean_loss(plus) - mean_loss(minus)) / (plus[index] - minus[index]))
    return result


def worst_scaled_error(claimed, numerical):
    if len(claimed) != len(LABELS) or len(numerical) != len(LABELS):
        raise ValueError("one derivative per labelled coordinate is required")
    if any(not math.isfinite(x) for x in (*claimed, *numerical)):
        raise ValueError("derivatives must be finite")
    scaled = [abs(g - n) / (ATOL + RTOL * max(abs(g), abs(n))) for g, n in zip(claimed, numerical)]
    if any(not math.isfinite(value) for value in scaled):
        raise ValueError("scaled discrepancies must be finite")
    worst = max(range(len(scaled)), key=lambda i: scaled[i])
    return scaled[worst], LABELS[worst], sum(value > 1 for value in scaled)


parameters = initialize(1, 2, 2)
loss, analytical = loss_and_gradients(parameters, 1, 2, EXAMPLES)
print("starting mean loss:", round(loss, 6), " largest |derivative|:", round(max(abs(g) for g in analytical), 6),
      " smallest:", round(min(abs(g) for g in analytical), 6))
print("signal floor 1e-3 met:", max(abs(g) for g in analytical) >= 1e-3)

print("epsilon   worst scaled error   failed coordinates   passes")
for epsilon in (1e-2, 1e-3, 1e-4, 1e-5, 1e-6, 1e-7, 1e-8):
    worst, label, failed = worst_scaled_error(analytical, central_difference(parameters, epsilon))
    shown = f"{worst:18.6g}" if epsilon >= 1e-4 else f"{'below 0.1' if worst < 0.1 else 'above 0.1':>18}"
    mark = "  <- primary step: this row decides" if epsilon == PRIMARY else ""
    print(f"{epsilon:<8g} {shown}   {failed:>18d}   {failed == 0}{mark}")

primary = central_difference(parameters, PRIMARY)
for name, wrong in (("reversed sign", [-g for g in analytical]),
                    ("double averaging", [g / len(EXAMPLES) for g in analytical])):
    worst, label, failed = worst_scaled_error(wrong, primary)
    print(f"negative control {name:<17} worst scaled error {worst:10.0f} at {label}; rejected coordinates {failed} of 7")

zero_gradient = [0.0] * 7
print("a sign flip of an all-zero gradient is the same list:", [-g for g in zero_gradient] == zero_gradient)
try:
    central_difference(parameters, 1e-20)
except ValueError as error:
    print("epsilon 1e-20:", type(error).__name__ + ":", error)
print("the source parameters are unchanged:", parameters == initialize(1, 2, 2))
for name, claimed, numeric in (("nan", [math.nan] * 7, primary),
                               ("inf", [math.inf] * 7, primary),
                               ("ratio overflow", [1e308] * 7, [-1e308] * 7)):
    try:
        worst_scaled_error(claimed, numeric)
    except ValueError as error:
        print(f"invalid control {name}: {type(error).__name__}: {error}")
```

<!-- out:NN04-09 -->
```text
starting mean loss: 1.12629  largest |derivative|: 0.413632  smallest: 0.067792
signal floor 1e-3 met: True
epsilon   worst scaled error   failed coordinates   passes
0.01                2.11246                    4   False
0.001             0.0211265                    0   True
0.0001          0.000210205                    0   True
1e-05             below 0.1                    0   True  <- primary step: this row decides
1e-06             below 0.1                    0   True
1e-07             below 0.1                    0   True
1e-08             below 0.1                    0   True
negative control reversed sign     worst scaled error     199518 at output_weight[0]; rejected coordinates 7 of 7
negative control double averaging  worst scaled error      66506 at output_weight[0]; rejected coordinates 7 of 7
a sign flip of an all-zero gradient is the same list: True
epsilon 1e-20: ValueError: epsilon is not representable at coordinate 0
the source parameters are unchanged: True
invalid control nan: ValueError: derivatives must be finite
invalid control inf: ValueError: derivatives must be finite
invalid control ratio overflow: ValueError: scaled discrepancies must be finite

```

- The first five functions are the network: a stable sigmoid, the stable binary loss on the logit, the initializer, the forward pass and the hand-written backward pass.
- `central_difference` perturbs copies, refuses a step that does not change the stored value, and divides by the actual span `plus[index] - minus[index]`.
- `worst_scaled_error` first requires one finite derivative per labelled coordinate and finite ratios. It then returns the largest ratio, its label and the number of coordinates above 1. Without the finite checks, `nan > 1` is `False`, so counting failures could falsely report a pass. The invalid controls exercise nonfinite inputs and overflow from subtracting finite inputs.
- In the sweep, rows with a step below `10⁻⁴` print "below 0.1" in place of digits: those values are rounding noise and differ between machines.

What to notice: the sweep fails at `0.01` (4 coordinates, worst 2.11246), then falls by approximately a factor 100 per row (0.0211265, 0.000210205): truncation. The primary row passes. Both controls are rejected at all 7 coordinates with ratios 199518 and 66506, the sizes computed by hand. The step `1e-20` raises an error and is not reported as agreement, and the parameters are unchanged. These numbers agree with the recorded [audit report](GRADIENT_AUDIT_REPORT.md).

**Common mistake.** Reporting "gradient check passed" without negative controls. What it produces: no evidence. A checker with `rtol = 1` passes too. How to notice: ask what the check rejected. The repair: at least one wrong gradient of each plausible kind (sign, scale), required to fail.

**Why a researcher cares.** This is the pattern of every trustworthy test in research code, and the main tutorial asks for the same in [Chapter 60, section 60.2](../../../tutorial/60_testing_ml_code.md): an independent computation, a tolerance fixed in advance, and a demonstration that the test can fail.

### Step by step: numerical failures, each produced and repaired

A gradient that is correct in exact arithmetic can still be destroyed by the floats that carry it. This part produces five failures for real and repairs each. Words used: **overflow** is a result too large for the format (it becomes `inf`, "infinity", or raises an error); **`nan`** ("not a number") is the result of an undefined operation such as `inf − inf` or `inf/inf`; **nonfinite** means `inf` or `nan`; a **logit** is the number that enters a sigmoid or softmax.

#### Failure 1: overflow in `exp`

**Say it aloud.** "e to the z leaves the range of a 64-bit float when z is above about 709.78, and of a 32-bit float above about 88.72."

**How to think about it.** The largest float64 is about `1.8·10³⁰⁸`, and `ln(1.8·10³⁰⁸) ≈ 709.78`. The sigmoid `1/(1 + e^(−z))` computes `e^(−z)`, which overflows for sufficiently negative z. At `z = −710`, this intermediate overflows although the sigmoid still has a nonzero float64 approximation, about `4.476·10⁻³⁰⁹`. Rewriting the formula avoids that overflow. It cannot make every tiny positive answer representable: at `z = −1000`, the mathematical sigmoid is about `5.076·10⁻⁴³⁵`, far below the smallest positive float64, `2⁻¹⁰⁷⁴ ≈ 4.941·10⁻³²⁴`. The stable formula returns zero there because the exponential rounds to zero. This is **underflow**: a nonzero result is too small for the format to retain its full precision, and can round to zero. For these sigmoid and softmax formulas, the repair avoids exponentiating a positive number.

**By hand, every step.**

1. For `z < 0` multiply numerator and denominator of `1/(1 + e^(−z))` by `e^z`: `e^z/(e^z + 1)`. Now only `e^z` with `z < 0` is computed, a number between 0 and 1.
2. For `z ≥ 0` the original form computes `e^(−z)`, also between 0 and 1.
3. Softmax of scores `s`: `e^(s_k)/Σ e^(s_j)`. Subtract the largest score m from every score: `e^(s_k − m)/Σ e^(s_j − m)`. The value is unchanged, because numerator and denominator were both multiplied by `e^(−m)`. Now every exponent is at most 0 and the largest term is `e⁰ = 1`.
4. Scores `[1000, 1001, 999]`: shifted `[−1, 0, −2]`; exponentials `0.367879, 1, 0.135335`; sum `1.503214`; probabilities `0.244728, 0.665241, 0.090031`.

**In Python, line by line.**

<!-- run:NN04-10 -->
```python
import math
import sys
import warnings

import numpy as np

print("largest float64:", sys.float_info.max, "  ln of it:", round(math.log(sys.float_info.max), 3))
print("largest float32:", float(np.finfo(np.float32).max), "  ln of it:", round(math.log(float(np.finfo(np.float32).max)), 3))
print("math.exp(709) =", math.exp(709))
try:
    math.exp(710)
except OverflowError as error:
    print("math.exp(710) raises", type(error).__name__ + ":", error)
with warnings.catch_warnings(record=True) as caught:
    warnings.simplefilter("always")
    print("np.exp(710.0) =", np.exp(710.0), "  np.exp(np.float32(89)) =", np.exp(np.float32(89)))
    print("NumPy warnings:", sorted({str(w.message) for w in caught}))


def naive_sigmoid(z):
    return 1.0 / (1.0 + math.exp(-z))


def stable_sigmoid(z):
    if z >= 0:
        return 1.0 / (1.0 + math.exp(-z))
    e = math.exp(z)
    return e / (1.0 + e)


for z in (-1000.0, -710.0, 0.0, 1000.0):
    try:
        naive = repr(naive_sigmoid(z))
    except OverflowError as error:
        naive = "OverflowError"
    print(f"z = {z:7.1f}   naive sigmoid: {naive:<22} stable sigmoid: {stable_sigmoid(z)!r}")


def naive_softmax(scores):
    exps = np.exp(scores)
    return exps / exps.sum()


def stable_softmax(scores):
    shifted = scores - scores.max()          # the largest shifted score is 0, so no exponential exceeds 1
    exps = np.exp(shifted)
    return exps / exps.sum()


scores = np.array([1000.0, 1001.0, 999.0])
with np.errstate(over="ignore", invalid="ignore"):
    print("naive softmax :", naive_softmax(scores))
print("stable softmax:", np.round(stable_softmax(scores), 6))
print("same scores minus 1000, naive:", np.round(naive_softmax(scores - 1000.0), 6))
```

<!-- out:NN04-10 -->
```text
largest float64: 1.7976931348623157e+308   ln of it: 709.783
largest float32: 3.4028234663852886e+38   ln of it: 88.723
math.exp(709) = 8.218407461554972e+307
math.exp(710) raises OverflowError: math range error
np.exp(710.0) = inf   np.exp(np.float32(89)) = inf
NumPy warnings: ['overflow encountered in exp']
z = -1000.0   naive sigmoid: OverflowError          stable sigmoid: 0.0
z =  -710.0   naive sigmoid: OverflowError          stable sigmoid: 4.47628622567513e-309
z =     0.0   naive sigmoid: 0.5                    stable sigmoid: 0.5
z =  1000.0   naive sigmoid: 1.0                    stable sigmoid: 1.0
naive softmax : [nan nan nan]
stable softmax: [0.244728 0.665241 0.090031]
same scores minus 1000, naive: [0.244728 0.665241 0.090031]
```

What to notice: `math.exp(710)` raises `OverflowError`; NumPy returns `inf` with a warning; the naive sigmoid fails at `z = −1000` and `−710`, where the stable one returns `0.0` and `4.476e-309`. The zero at −1000 is underflow, not an exactly represented positive sigmoid. The naive softmax of `[1000, 1001, 999]` is `nan nan nan` (`inf/inf`); the stable one gives the values of step 4. Python's `math` raises an error where NumPy and PyTorch continue with `inf`: in array code the failure is silent until a `nan` appears later.

#### Failure 2: `log(0)`

**Say it aloud.** "The sigmoid of 37 is stored as exactly one, so one minus it is exactly zero, and the logarithm of zero is minus infinity."

**How to think about it.** The loss `−log(1 − p)` for a confidently wrong prediction should be large and finite (about z). Computing p first throws the information away: p rounds to 1.0. A common patch clips p to `[10⁻¹², 1 − 10⁻¹²]`; it removes the error and silently replaces the loss by a wrong, capped value with zero gradient. The repair computes the loss from the logit.

**By hand, every step.** Target `y = 0`, logit z.

1. `ℓ = −log(1 − σ(z))` and `1 − σ(z) = 1/(1 + e^z)`. So `ℓ = log(1 + e^z)`.
2. For `z > 0` factor out `e^z`: `log(e^z(1 + e^(−z))) = z + log(1 + e^(−z))`.
3. Both signs in one formula, with target y: `ℓ = max(z, 0) − z·y + log(1 + e^(−|z|))`. (Check `y = 0`, `z = 40`: `40 − 0 + log(1 + e⁻⁴⁰) ≈ 40`.)
4. `log1p(x)` computes `log(1 + x)` accurately for tiny x, where `1 + x` would round to 1.
5. The clipped version at `z = 40`: `−log(10⁻¹²) = 12·ln 10 ≈ 27.631` (three decimal places). The true loss is `40 + log(1+e⁻⁴⁰) ≈ 40`; the float result rounds to 40.

**In Python, line by line.**

<!-- run:NN04-11 -->
```python
import math

import numpy as np
import torch


def naive_loss(z, y):
    p = 1.0 / (1.0 + math.exp(-z))
    return -y * math.log(p) - (1.0 - y) * math.log(1.0 - p)


def clipped_loss(z, y, tiny=1e-12):
    p = min(max(1.0 / (1.0 + math.exp(-z)), tiny), 1.0 - tiny)
    return -y * math.log(p) - (1.0 - y) * math.log(1.0 - p)


def stable_loss(z, y):
    return max(z, 0.0) - z * y + math.log1p(math.exp(-abs(z)))


print("sigmoid(36) == 1.0:", 1.0 / (1.0 + math.exp(-36.0)) == 1.0, "  sigmoid(37) == 1.0:", 1.0 / (1.0 + math.exp(-37.0)) == 1.0)
try:
    math.log(0.0)
except ValueError as error:
    print("math.log(0.0) raises", type(error).__name__)
with np.errstate(divide="ignore"):
    print("np.log(0.0) =", np.log(0.0))

print("    z  y   naive               clipped at 1e-12    stable              true loss is about")
for z, y in ((2.0, 0.0), (20.0, 0.0), (30.0, 0.0), (40.0, 0.0), (700.0, 0.0), (-40.0, 1.0)):
    try:
        naive = f"{naive_loss(z, y):.12g}"
    except ValueError:
        naive = "ValueError (log of 0)"
    print(f"{z:5.0f}  {y:.0f}   {naive:<19} {clipped_loss(z, y):<19.12g} {stable_loss(z, y):<19.12g} {abs(z) if abs(z) > 10 else stable_loss(z, y):.6g}")

z = torch.tensor(40.0, dtype=torch.float64, requires_grad=True)
torch.nn.functional.binary_cross_entropy_with_logits(z, torch.tensor(0.0, dtype=torch.float64)).backward()
print("torch, loss from the logit at z = 40, y = 0: derivative", z.grad.item())
z = torch.tensor(40.0, dtype=torch.float64, requires_grad=True)
p = torch.sigmoid(z).clamp(1e-12, 1 - 1e-12)
(-torch.log(1 - p)).backward()
print("torch, sigmoid then clamp then log at z = 40, y = 0: derivative", z.grad.item())
```

<!-- out:NN04-11 -->
```text
sigmoid(36) == 1.0: False   sigmoid(37) == 1.0: True
math.log(0.0) raises ValueError
np.log(0.0) = -inf
    z  y   naive               clipped at 1e-12    stable              true loss is about
    2  0   2.12692801104       2.12692801104       2.12692801104       2.12693
   20  0   19.9999999662       19.9999999662       20.0000000021       20
   30  0   30.0010205554       27.6310432379       30                  30
   40  0   ValueError (log of 0) 27.6310432379       40                  40
  700  0   ValueError (log of 0) 27.6310432379       700                 700
  -40  1   40                  27.6310211159       40                  40
torch, loss from the logit at z = 40, y = 0: derivative 1.0
torch, sigmoid then clamp then log at z = 40, y = 0: derivative 0.0
```

What to notice: `sigmoid(37) == 1.0` is `True`. At `z = 30`, `y = 0`, the naive loss is about `30.0010205554`; the mathematical loss is about `30.000000000000094`. They first differ in the third digit after the decimal point. The naive route raises at `z = 40`. The clipped loss is stuck at 27.631 for every large logit. The stable loss returns 30, 40, 700. The last lines show the consequence for learning: PyTorch's `binary_cross_entropy_with_logits` gives the derivative 1.0 at `z = 40`, and the route sigmoid, clamp, log gives 0.0: the clipped loss cannot correct the very predictions that are most wrong.

#### Failure 3: a saturated sigmoid and a vanishing gradient

**Say it aloud.** "The slope of the sigmoid is p times one minus p. It is at most one quarter, and for a large logit it is nearly zero: the unit is saturated."

**How to think about it.** Any derivative that passes backward through a sigmoid is multiplied by `p(1−p)`. With squared error on the probability, the derivative with respect to the logit is `2(p − y)·p(1−p)`: when the prediction is confidently wrong, `p − y` is large and `p(1−p)` is tiny, and the product is tiny. With cross-entropy on the logit the factor cancels exactly in real arithmetic: the derivative is `p − y`. For finite z, `0 < p = σ(z) < 1`. Start with `ℓ = −y log p − (1−y)log(1−p)`. Differentiate with respect to p: `dℓ/dp = −y/p + (1−y)/(1−p)`. Multiply by `dp/dz = p(1−p)`: `dℓ/dz = −y(1−p) + (1−y)p = −y+yp+p−yp = p−y`. The denominators are nonzero under `0 < p < 1`; code uses the combined logit loss to avoid division by a rounded zero.

**By hand, every step.**

1. `σ′(z) = σ(z)(1 − σ(z))`. At `z = 0`: `0.5·0.5 = 0.25`, the maximum.
2. At `z = 10`: `p ≈ 0.9999546`, `1 − p ≈ 4.54·10⁻⁵`, slope `≈ 4.54·10⁻⁵` (rounded to seven decimal places for p and three significant digits for the other values).
3. Squared error, `y = 0`, `z = 10`: `2·p·p(1−p) ≈ 2·1·4.54·10⁻⁵ = 9.08·10⁻⁵`. With rate 1 the logit moves by `9·10⁻⁵` per step.
4. Cross-entropy, same point: `p − y ≈ 1`. The logit moves by 1 per step: about 11000 times faster.
5. The product of ten sigmoid activation derivatives is at most `(1/4)¹⁰ ≈ 9.54·10⁻⁷` (three significant digits). A full layer derivative also contains its weights. For example, start at `a₀ = 0.5` and repeat `a_k = σ(4a_(k−1)−2)`. Each preactivation is zero, each activation is 0.5, and each layer derivative is `4·0.25 = 1`. The full ten-layer derivative is `1¹⁰ = 1`. The small bound applies to the activation factors alone.

**In Python, line by line.**

<!-- run:NN04-12 -->
```python
import math


def sigmoid(z):
    return 1.0 / (1.0 + math.exp(-z))


print("    z   sigmoid(z)            slope p(1-p)")
for z in (0.0, 2.0, 5.0, 10.0, 20.0, 40.0):
    p = sigmoid(z)
    print(f"{z:5.0f}   {p:<20.15g}  {p * (1 - p):.3e}")
print("slope by the stable formula e^(-z)/(1+e^(-z))^2 at z = 40:", f"{math.exp(-40) / (1 + math.exp(-40)) ** 2:.3e}")

# One neuron, one example: input x = 1, target y = 0, logit z = w. It starts confidently wrong at w = 10.
for name in ("squared error on the probability", "cross-entropy on the logit"):
    w, rate = 10.0, 1.0
    print(name)
    for step in range(0, 20001):
        p = sigmoid(w)
        if name.startswith("squared"):
            loss, derivative = (p - 0.0) ** 2, 2 * (p - 0.0) * p * (1 - p)
        else:
            loss, derivative = math.log1p(math.exp(-abs(w))) + max(w, 0.0), p - 0.0
        if step in (0, 1, 10, 100, 1000, 20000):
            print(f"   step {step:5d}  w = {w:9.4f}  p = {p:.6f}  derivative = {derivative:.3e}")
        w = w - rate * derivative

print("ten sigmoid activation derivatives, each at most 1/4: product at most", 0.25 ** 10)
```

<!-- out:NN04-12 -->
```text
    z   sigmoid(z)            slope p(1-p)
    0   0.5                   2.500e-01
    2   0.880797077977882     1.050e-01
    5   0.993307149075715     6.648e-03
   10   0.999954602131298     4.540e-05
   20   0.999999997938846     2.061e-09
   40   1                     0.000e+00
slope by the stable formula e^(-z)/(1+e^(-z))^2 at z = 40: 4.248e-18
squared error on the probability
   step     0  w =   10.0000  p = 0.999955  derivative = 9.079e-05
   step     1  w =    9.9999  p = 0.999955  derivative = 9.080e-05
   step    10  w =    9.9991  p = 0.999955  derivative = 9.087e-05
   step   100  w =    9.9909  p = 0.999954  derivative = 9.162e-05
   step  1000  w =    9.9048  p = 0.999950  derivative = 9.985e-05
   step 20000  w =   -5.2278  p = 0.005337  derivative = 5.666e-05
cross-entropy on the logit
   step     0  w =   10.0000  p = 0.999955  derivative = 1.000e+00
   step     1  w =    9.0000  p = 0.999877  derivative = 9.999e-01
   step    10  w =    0.4201  p = 0.603499  derivative = 6.035e-01
   step   100  w =   -4.4752  p = 0.011260  derivative = 1.126e-02
   step  1000  w =   -6.8943  p = 0.001013  derivative = 1.013e-03
   step 20000  w =   -9.9027  p = 0.000050  derivative = 5.003e-05
ten sigmoid activation derivatives, each at most 1/4: product at most 9.5367431640625e-07

```

What to notice: the slope column falls from 0.25 to `2·10⁻⁹` at `z = 20`, and at `z = 40` the float computation `p*(1-p)` gives exactly 0 although the true slope is `4.2·10⁻¹⁸`: saturation followed by rounding. The squared-error run is still at `w = 9.90` after 1000 steps. The cross-entropy run is still positive at step 10 (`w ≈ 0.4201`). The next update gives `w₁₁ = w₁₀ − σ(w₁₀) ≈ 0.4200668967 − 0.6034992576 ≈ −0.1834323608` (ten decimal places), so it first crosses zero after 11 updates.

**Picture.**

![Two panels. Left: the sigmoid curve (solid) and its slope p(1-p) (dashed) against the logit z from -12 to 12, with the maximum slope 0.25 at z = 0 marked and the regions |z| > 6 shaded and labelled saturated. Right: the parameter w against the update number on a logarithmic horizontal axis for two runs that start confidently wrong at w = 10: squared error on the probability (dashed, squares) stays near 10 for thousands of updates, and cross-entropy on the logit (solid, circles) first falls below zero after 11 updates.](../../figures/NN04_sigmoid_saturation.png)

Left: the solid curve is the sigmoid, the dashed curve its slope; in the shaded regions the slope is below 0.0025. Right: the horizontal axis is the update number on a logarithmic scale, the vertical axis the parameter. The dashed run (squared error) is flat for thousands of updates; the solid run (cross-entropy) descends at once. Conclude: the same model and data, with a loss whose derivative passes through the saturated slope, learns thousands of times more slowly.

#### Failure 4: dead ReLU units

**Say it aloud.** "With fixed inputs and plain gradient descent using only the current data-loss gradient, a ReLU unit that is negative on every example stays off: its weights and bias receive zero gradient."

**How to think about it.** The gradient into a unit's weights is multiplied by the ReLU slope, which is 0 where the preactivation is negative. One oversized update can push a unit's weights so far that it is off on the whole dataset. With the fixed inputs and update rule just stated, its weights keep receiving zero gradient. In a deeper network, another path can change its inputs and reactivate it. For example, `L(p) = ReLU(p−2) + (p−3)²` at `p = 1` has the ReLU off, but the other path gives `L′ = 2(1−3) = −4`. A step of size 0.5 gives `p_new = 3`, so the ReLU input becomes 1. Momentum or other update terms can also change a unit despite a zero current loss gradient. A leaky ReLU, with slope 0.1 on the negative side here, does not itself block the incoming signal; that signal may still be zero.

**By hand, every step.** One unit `a = w·x + b` with inputs x between −1 and 1, `w = 0.5`, `b = 0.1`.

1. The unit is on where `0.5x + 0.1 > 0`, that is for `x > −0.2`.
2. A large update changes b to `−2`. Now `a = 0.5x − 2 ≤ 0.5 − 2 = −1.5 < 0` for every x in the range.
3. ReLU output: 0 for every example. ReLU slope: 0 for every example.
4. Gradient of the loss with respect to w: a sum over examples of (signal)·(slope)·x = 0. The same for b. The update is `w − rate·0 = w`. The unit is dead.
5. Leaky ReLU with slope 0.1: each example contributes `(signal)·0.1·x` to the weight gradient and `(signal)·0.1` to the bias gradient. These can still vanish if the signal is zero or examples cancel. For `ŷ = v·leaky_relu(wx+b)`, `L = (ŷ−1)²`, `v = 0`, and `wx+b < 0`, the signal through v is `2(ŷ−1)v = 0`. Both weight and bias gradients are zero despite the nonzero activation slope.

**In Python, line by line.**

<!-- run:NN04-13 -->
```python
import numpy as np


def run(first_rate, leak, steps=300, report=(0, 1, 2, 50, 300)):
    rng = np.random.default_rng(0)
    X = rng.normal(size=(64, 2))
    y = np.abs(X[:, 0]) + 0.5 * X[:, 1]
    W = rng.normal(size=(8, 2)) * 0.5
    b = np.zeros(8)
    v = rng.normal(size=8) * 0.5
    for step in range(steps + 1):
        pre = X @ W.T + b
        slope = np.where(pre > 0, 1.0, leak)
        hidden = pre * slope
        error = hidden @ v - y
        if step in report:
            dead = int((pre <= 0).all(axis=0).sum())
            signal = np.abs(np.outer(2 * error / len(y), v) * slope).sum(axis=0)     # per unit, summed over examples
            off = (pre <= 0).all(axis=0)
            into_dead = f"{float(signal[off].max()):.4f}" if off.any() else "(no unit is off)"
            print(f"   step {step:3d}  loss {np.mean(error ** 2):7.4f}   units off for all 64 examples: {dead} of 8"
                  f"   largest gradient into an off unit: {into_dead}")
        rate = first_rate if step == 0 else 0.05
        back = 2 * error / len(y)
        hidden_back = np.outer(back, v) * slope
        v = v - rate * hidden.T @ back
        W = W - rate * hidden_back.T @ X
        b = b - rate * hidden_back.sum(axis=0)


print("A. ReLU, rate 0.05 at every step")
run(0.05, 0.0)
print("B. ReLU, one first step at rate 4, then rate 0.05")
run(4.0, 0.0)
print("C. leaky ReLU (slope 0.1 below zero), one first step at rate 4, then rate 0.05")
run(4.0, 0.1)
```

<!-- out:NN04-13 -->
```text
A. ReLU, rate 0.05 at every step
   step   0  loss  2.7064   units off for all 64 examples: 0 of 8   largest gradient into an off unit: (no unit is off)
   step   1  loss  1.7628   units off for all 64 examples: 0 of 8   largest gradient into an off unit: (no unit is off)
   step   2  loss  1.2773   units off for all 64 examples: 0 of 8   largest gradient into an off unit: (no unit is off)
   step  50  loss  0.0522   units off for all 64 examples: 0 of 8   largest gradient into an off unit: (no unit is off)
   step 300  loss  0.0053   units off for all 64 examples: 0 of 8   largest gradient into an off unit: (no unit is off)
B. ReLU, one first step at rate 4, then rate 0.05
   step   0  loss  2.7064   units off for all 64 examples: 0 of 8   largest gradient into an off unit: (no unit is off)
   step   1  loss 613.4782   units off for all 64 examples: 0 of 8   largest gradient into an off unit: (no unit is off)
   step   2  loss 67.0190   units off for all 64 examples: 3 of 8   largest gradient into an off unit: 0.0000
   step  50  loss  1.2798   units off for all 64 examples: 6 of 8   largest gradient into an off unit: 0.0000
   step 300  loss  1.2261   units off for all 64 examples: 6 of 8   largest gradient into an off unit: 0.0000
C. leaky ReLU (slope 0.1 below zero), one first step at rate 4, then rate 0.05
   step   0  loss  2.7756   units off for all 64 examples: 0 of 8   largest gradient into an off unit: (no unit is off)
   step   1  loss 392.8787   units off for all 64 examples: 0 of 8   largest gradient into an off unit: (no unit is off)
   step   2  loss 292.9540   units off for all 64 examples: 2 of 8   largest gradient into an off unit: 6.0362
   step  50  loss  0.2414   units off for all 64 examples: 5 of 8   largest gradient into an off unit: 0.2707
   step 300  loss  0.1999   units off for all 64 examples: 5 of 8   largest gradient into an off unit: 0.2499
```

- `run` trains a network with 8 hidden units on 64 examples. `slope` is 1 where the preactivation is positive and `leak` elsewhere (0 for ReLU).
- `dead` counts the units whose preactivation is at most 0 for all 64 examples (`.all(axis=0)` asks "for every example?").
- `signal` is the size of the gradient that reaches each unit, summed over the examples.
- The first update uses `first_rate`; all later ones use 0.05.

What to notice: run A never has a unit off for all examples and reaches a loss of 0.0053. Run B, after one step at rate 4, has 3 units off at step 2 and 6 of 8 at the end; the largest gradient into an off unit is 0.0000, and the loss stays at 1.2261. Run C makes the same oversized step with a leaky ReLU: its off units still receive gradient (0.2499 at the end), and it reaches a loss of 0.1999, six times lower than B, though not as low as the run without the bad step.

#### Failure 5: exploding and vanishing gradients in a deep product of matrices

**Say it aloud.** "The gradient at layer k is the gradient at the output multiplied by one matrix per layer in between. If each multiplication scales the norm by about c, fifty layers scale it by c to the fiftieth power."

**How to think about it.** Backpropagation through a chain of linear layers multiplies by the transpose of each weight matrix in turn. A per-layer factor slightly above 1 compounds to an enormous number, slightly below 1 to nothing: `1.5⁵⁰ ≈ 6.4·10⁸` and `0.5⁵⁰ ≈ 8.9·10⁻¹⁶`. Repairs act on the factor (initialization scale, orthogonal matrices, normalization, residual connections) or on the result (gradient clipping).

**By hand, every step.** The matrix `D = diag(2, 0.5)` applied k times to the vector `(1, 1)`.

1. `D(1,1) = (2, 0.5)`. `D²(1,1) = (4, 0.25)`. `Dᵏ(1,1) = (2ᵏ, 0.5ᵏ)`.
2. At `k = 10`: `(1024, 1/1024) ≈ (1024, 0.000977)` (six decimal places in the second coordinate). One direction has exploded and the other has vanished, in the same product.
3. Norm at `k = 10`: `√(1024² + 0.000977²) ≈ 1024`.
4. Clipping to norm 1: multiply by `1/√(1024² + (1/1024)²)`, approximately `1/1024`. The result is approximately `(1, 9.54·10⁻⁷)` (three significant digits in the second coordinate). The exact rule keeps the direction and gives length 1; the displayed components are rounded. This is the rule `g′ = g·min(1, c/‖g‖)`.
5. In float32 the largest value is `3.4·10³⁸`; `2ᵏ` passes it at `k = 128`, since `2¹²⁸ ≈ 3.4·10³⁸`.

**Read the three operations before running them.**

- A **geometric mean** of m positive factors is their product raised to `1/m`. Let `gₖ` denote the vector after k backward multiplications, so k counts multiplications, not the network's layer labels. If all norms are positive, the successive factors are `rₖ = ‖gₖ‖/‖gₖ₋₁‖`. Their product cancels: `(‖g₁‖/‖g₀‖)(‖g₂‖/‖g₁‖)⋯(‖g₅₀‖/‖g₄₉‖) = ‖g₅₀‖/‖g₀‖`. Thus the geometric mean is `(‖g₅₀‖/‖g₀‖)^(1/50)`. For the intended `‖g₀‖ = 1`, this is the fiftieth root printed by the code, up to normalization rounding. Say: "the constant factor that would give the same total change if repeated at every layer." For two factors 3 and `4/3`, the product is 4 and the geometric mean is 2: repeating 2 twice also gives 4. The arithmetic mean does not preserve this product.
- A real square matrix Q is **orthogonal** when `QᵀQ = I`, read "Q transpose times Q equals the identity", where I is the identity matrix. This says its columns have length 1 and are pairwise perpendicular. It also gives `QQᵀ = I`, because `Qᵀ` is its inverse. **QR factorization** writes `W = QR`, with Q orthogonal and R upper triangular (all entries below the diagonal are zero). `np.linalg.qr(W)` returns numerical approximations to these factors (source 13). `Q, _ = ...` keeps Q and discards R; it replaces each weight matrix by a norm-preserving factor rather than reproducing W.
- In exact arithmetic, `‖Qᵀg‖² = (Qᵀg)ᵀ(Qᵀg) = gᵀQQᵀg = gᵀg = ‖g‖²`. Taking nonnegative square roots proves norm preservation through each layer, and hence through every layer. The computed QR factors and matrix products round, so this is approximate in the snippet. Printing six decimal places cannot establish exact equality.
- The clipping line is the rule of step 4 with `c = 1`. For nonzero vectors a and b, their **cosine** is `a·b/(‖a‖‖b‖)`: "the dot product divided by the product of the lengths." Define the unit vectors `a_hat = a/‖a‖` and `b_hat = b/‖b‖`. Expanding their squared distance gives `‖a_hat − b_hat‖² = ‖a_hat‖² + ‖b_hat‖² − 2a_hat·b_hat = 2 − 2·cosine`. A cosine of 1 makes that squared distance zero, so the normalized vectors are equal and the originals point in the same direction. Clipping multiplies this nonzero g by a positive scalar, so its exact cosine with g is 1; the computed value has rounding error. The formula is undefined for a zero vector.

**In Python, line by line.**

<!-- run:NN04-14 -->
```python
import numpy as np

n, depth = 64, 50
rng = np.random.default_rng(0)
base = [rng.normal(size=(n, n)) / np.sqrt(n) for _ in range(depth)]     # entries with variance 1/n
start = rng.normal(size=n)
start = start / np.linalg.norm(start)                                    # the gradient at the output, norm 1

print("gain   " + "".join(f"layer {k:<10d}" for k in (50, 40, 30, 20, 10, 0)))
for gain in (0.5, 1.0, 1.5):
    g = start.copy()
    norms = [1.0]
    for W in reversed(base):                 # backward pass: from the last layer to the first
        g = (gain * W).T @ g
        norms.append(float(np.linalg.norm(g)))
    print(f"{gain:<6} " + "".join(f"{norms[k]:<16.3e}" for k in (0, 10, 20, 30, 40, 50)))
    print("       per-layer factor, geometric mean:", round(norms[-1] ** (1 / depth), 3))

# The same product in 32-bit floats with more layers: the norm leaves the range of the format.
g32 = start.astype(np.float32)
reached = None
with np.errstate(over="ignore", invalid="ignore"):
    for k in range(400):
        g32 = (np.float32(1.5) * base[k % depth].astype(np.float32)).T @ g32
        if not np.isfinite(g32).all():
            reached = k + 1
            break
print("float32, gain 1.5: first nonfinite entry after", reached, "layers; largest float32 is about 3.4e38")

# Repair 1: exact orthogonal matrices preserve norms; QR factors and products have rounding error.
g = start.copy()
for W in reversed(base):
    Q, _ = np.linalg.qr(W)
    g = Q.T @ g
print("orthogonal matrices, 50 layers: norm", round(float(np.linalg.norm(g)), 6))

# Repair 2: clip the gradient norm before the update (the direction is kept).
g = start.copy()
for W in reversed(base):
    g = (1.5 * W).T @ g
norm = float(np.linalg.norm(g))
clipped = g * min(1.0, 1.0 / norm)
cosine = float(clipped @ g / (np.linalg.norm(clipped) * norm))
print(f"gain 1.5: norm before clipping {norm:.3e}, after clipping to 1: {np.linalg.norm(clipped):.6f}, "
      f"cosine with the unclipped gradient {cosine:.6f}")
```

<!-- out:NN04-14 -->
```text
gain   layer 50        layer 40        layer 30        layer 20        layer 10        layer 0         
0.5    1.000e+00       7.980e-04       6.239e-07       4.047e-10       4.349e-13       3.855e-16       
       per-layer factor, geometric mean: 0.492
1.0    1.000e+00       8.171e-01       6.542e-01       4.345e-01       4.781e-01       4.340e-01       
       per-layer factor, geometric mean: 0.983
1.5    1.000e+00       4.712e+01       2.175e+03       8.332e+04       5.287e+06       2.768e+08       
       per-layer factor, geometric mean: 1.475
float32, gain 1.5: first nonfinite entry after 220 layers; largest float32 is about 3.4e38
orthogonal matrices, 50 layers: norm 1.0
gain 1.5: norm before clipping 2.768e+08, after clipping to 1: 1.000000, cosine with the unclipped gradient 1.000000

```

- `base` holds 50 random 64-by-64 matrices with entries of variance `1/64`; such a matrix keeps the norm of a typical vector about the same.
- `gain` multiplies every matrix. The loop `for W in reversed(base)` is the backward pass: `g = (gain * W).T @ g` multiplies by the transpose (`.T`) of one layer's matrix.
- `norms` records the norm after each layer. "Layer 50" is the output end and "layer 0" the input end. Its first entry is the intended unit norm; the computed normalization is approximate.
- The geometric mean, QR and cosine operations are derived just before this snippet.

What to notice: gain 0.5 leaves `3.9·10⁻¹⁶` of the gradient at the first layer; gain 1.0 leaves 0.43; gain 1.5 gives `2.8·10⁸`. The measured per-layer factors 0.492, 0.983, 1.475 are close to the gains. In float32 the gain-1.5 product becomes nonfinite after 220 layers. The QR run ends with a norm that rounds to 1.0 at six decimal places; a replay without that display rounding gives an initial norm of `0.9999999999999999` and a final norm of `1.0000000000000004` in this runtime. Clipping prints norm 1 and cosine 1 to six decimal places, consistent with the exact direction-preserving rule.

**Picture.**

![A plot with a logarithmic vertical axis of the gradient norm at each layer during the backward pass through 50 random linear layers, read from the output (layer 50, at the left) to the input (layer 0, at the right). Three lines: gain 1.5 (solid, triangles) rises steadily to about 3e8; gain 1.0 (dashed, circles) stays near 1; gain 0.5 (dotted, squares) falls steadily to about 4e-16. A horizontal line marks norm 1.](../../figures/NN04_layer_norms.png)

The horizontal axis is the layer, in the order the backward pass visits it: the output end is on the left. The vertical axis is the gradient norm on a logarithmic scale, so a constant factor per layer would be a straight line. These measured factors vary: triangles (gain 1.5) trend upward, squares (gain 0.5) trend downward, and circles (gain 1.0) stay near the horizontal line at 1. The gain-1.0 run avoids the large growth or decay of the other runs. For positive norms, the average log change per multiplication is the logarithm of the geometric mean factor. This profile alone does not establish that a network learns well.

**Common mistake.** Treating clipping as the cure for an exploding gradient. Clipping limits the size of one update; it does not change the per-layer factor, and it does nothing for a vanishing gradient. How to notice: the clip is active at almost every step. The repair: measure the norms layer by layer, as above, and fix the scale at its source.

**Why a researcher cares.** These five failures are the content of a large part of the main tutorial's debugging chapter: [Chapter 44, section 44.2](../../../tutorial/44_debugging_training_runs.md), cases (c) fp16 overflow, (d) bf16 attention logits and (i) exploding gradient norm and clipping, with the rule `g′ = g·min(1, c/‖g‖)`; and [Chapter 40](../../../tutorial/40_numerics_and_mixed_precision.md), section 40.2 ("Catastrophic cancellation and stable reformulations"), section 40.3 on overflow and underflow, and section 40.9, "Troubleshooting: stop at the first nonfinite value". The repository's own training scripts clip the gradient norm at `code/03_train_tiny_gpt.py` lines 141 to 144 and `code/01_first_taste.py` lines 235 to 238 (opened 2026-12-08). The exploding and vanishing gradient problem and the clipping repair are analysed by Pascanu, Mikolov and Bengio (2013); dying ReLU units and saturating sigmoids are described in the CS231n notes (see Sources).

## Mental model

View a gradient audit as comparing two measuring procedures applied to the same local question. One follows algebraic dependencies; the other probes nearby values. Each has assumptions and error sources. Agreement is meaningful only when coordinates, state, units, and the objective match. A passing instrument comparison cannot certify a scientific quantity that both instruments were configured to measure incorrectly.

## Speaking the language

Read `∂L/∂θ_r` as “the partial derivative of L with respect to parameter coordinate r, holding other coordinates fixed.” Read `|R(s)|≤M|s|³` as a local remainder bound under stated assumptions. Distinguish analytic derivative, numerical estimate, truncation error, roundoff, tolerance, negative control, and parameter update.

## Translation practice

“Perturb only parameter r and restore it afterward” becomes plus/minus coordinate loss evaluations inside a try/finally. “Every required coordinate passes” is a universal claim over the finite parameter list; testing only its mean error is a different condition. Repair “smaller epsilon is always more accurate”: truncation may decrease while evaluation error is amplified. Repair “gradient checks passed, so the model is correct”: the specified local derivative comparisons passed under their fixtures and shared-code assumptions.

## Exercises

1. Expand `(t+h)³−(t−h)³` and derive the central difference for a cubic. At t=1,h=1/2, find the error.
2. Under `|R(s)|≤M|s|³`, reproduce the bound for the central difference. Which terms cancel, and which hypothesis controls the remaining terms?
3. If each loss evaluation has absolute error at most 10⁻¹² and h=10⁻⁶, bound its contribution to derivative error. What if h=10⁻⁸?
4. With atol=0.01 and rtol=0.02, compare a=10 with n=10.1. Compute the allowance and decide the result. Then compare a=0 with n=0.02.
5. Why does central-difference agreement at zero fail to prove that |t| is differentiable there?
6. Three examples contribute gradients one, two, and six. Give the sum gradient, mean gradient, and incorrectly twice-averaged gradient.
7. Add `(λ/2)t²` with λ=0.4 at t=−2 to an objective whose original derivative is three. What derivative should the complete audit compare?
8. At t=2, compare the derivative of `t²+t²` with the derivative obtained by forgetting one use. Why must a shared parameter be perturbed at all its uses?
9. A sweep passes at 10⁻⁴ but fails at the declared primary 10⁻⁵. Has the protocol passed? State the next evidence-based action.
10. A sign-flip control passes on an all-zero gradient fixture. Does that validate the detector? Explain the role of the declared signal floor.

## Worked solutions

1. The numerator is `6t²h+2h³`; dividing by 2h gives `3t²+h²`. The true derivative is 3t², so the error is 1/4 at the stated point.
2. Constant and quadratic terms cancel; linear terms give the derivative. The triangle inequality and the assumed remainder bound give at most `(Mh³+Mh³)/(2h)=Mh²`. Without that local bound, the conclusion is unsupported.
3. The difference's error is at most `2×10⁻¹²`; division by 2h gives 10⁻⁶ for the first h and 10⁻⁴ for the second. These are bounds on evaluation-error contribution, not complete errors.
4. Allowance is `0.01+0.02(10.1)=0.212`; discrepancy 0.1 passes. Near zero the allowance is `0.01+0.02(0.02)=0.0104`; discrepancy 0.02 fails.
5. Opposite slopes remain −1 and one. Symmetric differences cancel their effects and equal zero despite the absence of one ordinary derivative.
6. Sum nine, mean three, twice-averaged value one. Only the middle value matches the specified mean objective.
7. The added derivative is λt=−0.8, so the complete derivative is 2.2. Comparing that objective numerically with an unregularized gradient of three would test mismatched questions.
8. The correct derivative is eight; omitting one path gives four. The one stored parameter influences both terms, so its actual coordinate perturbation changes both.
9. No. Preserve the failed primary result, inspect scales, smoothness, implementation, and the complete sweep. A revised protocol can be justified and rerun explicitly; it cannot retroactively turn the original failure into a pass.
10. No. Both correct and sign-flipped values are zero, so the fixture cannot distinguish them. A predeclared nonzero-signal requirement prevents that particular trivial success without proving sensitivity to every possible defect.

## Checkpoint

Specify an audit before execution: objective and reduction, parameter order, deterministic state, fixtures, primary h, tolerance formula, required coordinates, and known-wrong controls. Predict how changing a mean into a sum would affect both loss and gradient. After running, distinguish acceptance at the primary step from exploratory sweep behavior, identify shared code that could hide a defect, and report what remains untested. Continue using the [research program](README.md) and [course map](../../COURSE_MAP.md) to separate this delivered diagnostic from later calculus, arrays, autodiff, and broader experimental work.

## Thinking like a researcher

### Questions to ask every time

1. Which scalar objective do both routes differentiate, and is every piece (reduction, regularizer, mode, random state) the same in both?
2. Which precision is the check in, and is the step near `ε^(1/3)` times the parameter scale for that precision?
3. Did `θ + h` change the stored value, and what were the actual half-steps?
4. Is the comparison absolute, relative or combined, with which `atol` and `rtol`, fixed when?
5. What is the worst coordinate, and what is its label?
6. Did any evaluation cross a kink or a branch? What is the smallest distance to one?
7. What did the check reject? Which wrong gradients were tried?
8. If a loss or gradient is `inf` or `nan`: what is the first operation whose output is nonfinite?
9. If learning is slow: what are the gradient norms layer by layer, and how many units are saturated or off for every example?
10. Are the parameters bit-for-bit unchanged after the check, also after an error?

### Where this lives in real systems

- `torch.autograd.gradcheck` is this chapter's audit as a library function: finite differences against analytic gradients, defaults `eps=1e-06`, `atol=1e-05`, `rtol=0.001`, designed for double precision (PyTorch documentation, see Sources). The repository uses it in `code/nn/test_nn_nn2.py` (lines 71 and 93) and `code/nn/test_nn_nn3.py` (lines 20 and 26).
- The main tutorial applies the finite-difference check to an attention layer in [Chapter 60, section 60.2](../../../tutorial/60_testing_ml_code.md), with step `10⁻⁶`, `atol = 10⁻⁸`, `rtol = 10⁻⁵` in float64, and treats tolerance choices in section 60.5.
- The numerical failures are the subject of [Chapter 40](../../../tutorial/40_numerics_and_mixed_precision.md) (formats, rounding, overflow, the rule "stop at the first nonfinite value" in section 40.9) and of the debugging gallery in [Chapter 44, section 44.2](../../../tutorial/44_debugging_training_runs.md), cases (c), (d) and (i).
- Gradient-norm clipping in the repository's training scripts: `torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)` at `code/03_train_tiny_gpt.py` line 143 and `code/01_first_taste.py` line 236.
- The stable losses are library functions: `torch.nn.functional.binary_cross_entropy_with_logits` and `cross_entropy` take logits, not probabilities, for the reasons of failures 1 and 2.

### A small investigation

**Question.** For a small tanh network, which step gives the smallest worst-coordinate relative error in float64 and in float32, and does the rule `h ≈ ε^(1/3)` predict it?

**Prediction, written before the run.** float64: best step `10⁻⁵` (the rule gives `6·10⁻⁶`), best error near `ε^(2/3) ≈ 4·10⁻¹¹`. float32: best step `10⁻²` or `10⁻³` (the rule gives `5·10⁻³`), best error near `2·10⁻⁵` or somewhat above. The float32 backward pass itself agrees with the float64 backward pass to about `10⁻⁶`.

**Method.** A network with 3 inputs, 4 tanh units, 6 examples and a stable binary loss; a hand-written backward pass for the first-layer weights; central differences at seven steps; every array of the float32 run stored in float32. Errors are printed as decade bands, because their digits are rounding noise.

**Criterion, fixed before the run.** The rule is supported if the best step in each precision is within a factor 10 of `ε^(1/3)`. It is refuted if float32 does best at `10⁻⁵` or smaller.

<!-- run:NN04-15 -->
```python
import math

import numpy as np


def make(dtype):
    rng = np.random.default_rng(0)
    W = (rng.uniform(-1, 1, (4, 3)) / math.sqrt(3)).astype(dtype)
    v = (rng.uniform(-1, 1, 4) / 2).astype(dtype)
    X = rng.normal(size=(6, 3)).astype(dtype)
    y = (np.arange(6) % 2).astype(dtype)
    return W, v, X, y


def loss(W, v, X, y):
    z = np.tanh(X @ W.T) @ v
    return (np.maximum(z, 0) - z * y + np.log1p(np.exp(-np.abs(z)))).mean()


def gradient_W(W, v, X, y):
    H = np.tanh(X @ W.T)
    delta = (1 / (1 + np.exp(-(H @ v))) - y) / len(y)
    return (np.outer(delta, v) * (1 - H**2)).T @ X


def worst_relative_error(dtype, step):
    W, v, X, y = make(dtype)
    analytic = gradient_W(W, v, X, y)
    worst = 0.0
    for j in range(W.shape[0]):
        for k in range(W.shape[1]):
            old = W[j, k]
            W[j, k] = old + dtype(step)
            plus = loss(W, v, X, y)
            W[j, k] = old - dtype(step)
            minus = loss(W, v, X, y)
            W[j, k] = old
            numeric = (plus - minus) / dtype(2 * step)
            if not np.isfinite([numeric, analytic[j, k]]).all():
                raise ValueError("derivatives must be finite")
            scale = max(abs(numeric), abs(analytic[j, k]))
            ratio = float(abs(numeric - analytic[j, k]) / scale) if scale else 0.0
            if not math.isfinite(ratio):
                raise ValueError("relative discrepancy must be finite")
            worst = max(worst, ratio)
    return worst


def band(value):
    if value >= 0.5:
        return "0.5 or more"
    exponent = math.floor(math.log10(value))
    return f"between 1e{exponent} and 1e{exponent + 1}"


steps = (1e-1, 1e-2, 1e-3, 1e-4, 1e-5, 1e-6, 1e-7)
print("step     float64 worst relative error   float32 worst relative error")
best = {}
for step in steps:
    e64, e32 = worst_relative_error(np.float64, step), worst_relative_error(np.float32, step)
    best[step] = (e64, e32)
    print(f"{step:<8g} {band(e64):<30} {band(e32)}")
print("best step, float64:", min(steps, key=lambda s: best[s][0]), "  best step, float32:", min(steps, key=lambda s: best[s][1]))
print("eps^(1/3): float64", f"{float(np.finfo(np.float64).eps) ** (1 / 3):.1e}", "  float32", f"{float(np.finfo(np.float32).eps) ** (1 / 3):.1e}")
g64 = gradient_W(*make(np.float64))
g32 = gradient_W(*make(np.float32))
print("the float32 backward pass against the float64 backward pass, worst relative difference below 1e-5:",
      bool(np.max(np.abs(g32 - g64) / np.abs(g64)) < 1e-5))
print("type of the float32 loss:", type(loss(*make(np.float32))).__name__)
```

<!-- out:NN04-15 -->
```text
step     float64 worst relative error   float32 worst relative error
0.1      between 1e-3 and 1e-2          between 1e-3 and 1e-2
0.01     between 1e-5 and 1e-4          between 1e-4 and 1e-3
0.001    between 1e-7 and 1e-6          between 1e-3 and 1e-2
0.0001   between 1e-9 and 1e-8          between 1e-2 and 1e-1
1e-05    between 1e-10 and 1e-9         between 1e-1 and 1e0
1e-06    between 1e-9 and 1e-8          0.5 or more
1e-07    between 1e-8 and 1e-7          0.5 or more
best step, float64: 1e-05   best step, float32: 0.01
eps^(1/3): float64 6.1e-06   float32 4.9e-03
the float32 backward pass against the float64 backward pass, worst relative difference below 1e-5: True
type of the float32 loss: float32

```

**Result.** float64 does best at `10⁻⁵`, with an error between `10⁻¹⁰` and `10⁻⁹`; float32 does best at `10⁻²`, with an error between `10⁻⁴` and `10⁻³`. Both best steps are within a factor 10 of `ε^(1/3)`. The prediction of the best float32 error was too optimistic by about a decade: a network loss accumulates more rounding than one function evaluation. At the float64 step `10⁻⁵`, the float32 check has an error above 0.1; at `10⁻⁶` it is 0.5 or more: the difference of the two losses is rounding noise. The float32 backward pass agrees with float64 to better than `10⁻⁵`. So the float32 analytic gradient is fine; it is the float32 finite difference that fails.

**What would change my mind.** A best step outside the predeclared range would count against the step-size heuristic for this fixture. An error of `10⁻⁶` would beat the prediction, not violate a lower bound: `ε^(2/3)` is a model scale, not a universal floor. A fixture with much larger third derivatives or much larger parameters would move the best step, and the rule would have to carry the scale factors of the rounding section. The result is for one small network and one seed.

### Say it in one minute

"A gradient audit compares the derivative my code computes with a central difference: nudge one parameter up and down by h and divide the change in loss by 2h. Taylor's theorem says the central difference is wrong by about one sixth of the third derivative times h squared, so smaller h helps, until rounding takes over: the two losses agree in almost all digits, their difference keeps only noise of size epsilon, and dividing by h magnifies it. The total error is a V on log axes with its minimum near the cube root of epsilon, about ten to the minus five in float64. In this network sweep the smallest float32 error was between ten to the minus four and ten to the minus three, so I use float64 for this audit; other functions can give smaller errors. I compare with a rule that has an absolute floor and a relative part, report the worst coordinate, stay away from kinks, hold the objective and all state fixed, and require that deliberately wrong gradients fail. Separately, correct mathematics can still fail in floats: exp overflows, log of zero appears when a probability rounds to one, sigmoids saturate, ReLU units die, and products of many matrices explode or vanish. Each has a standard repair, and I find the cause by locating the first nonfinite value or measuring norms layer by layer."

## More practice, fully worked

**Problem 1 (by hand).** For `f(t) = t²` at `t = 3` with `h = 0.5`, compute the forward and the central difference and their errors, and explain the central result.

1. `f(3.5) = 12.25`, `f(3) = 9`, `f(2.5) = 6.25`. True derivative `2t = 6`.
2. Forward: `(12.25 − 9)/0.5 = 6.5`. Error `0.5 = (1/2)f″h = (1/2)·2·0.5`.
3. Central: `(12.25 − 6.25)/1 = 6`. Error 0.
4. Explanation: `(t+h)² − (t−h)² = 4th` exactly, so the quotient is `2t` for every h. The central error term needs `f‴`, which is zero for a quadratic.

**Problem 2 (by hand).** The forward difference has error about `(1/2)|f″|h + 2ε|f|/h`. Find the best step and the best error, and compare with the central difference.

1. `E(h) = A h + B/h` with `A = |f″|/2`, `B = 2ε|f|`.
2. `E′(h) = A − B/h² = 0` gives `h² = B/A`, so `h* = √(B/A) = 2√(ε|f|/|f″|)`: of the size of `√ε`.
3. `E(h*) = A h* + B/h* = 2√(AB) = 2√(ε|f||f″|)`: also of the size of `√ε`.
4. When the scale factors are comparable and the leading truncation coefficient is nonzero, the model gives, in float64, `√ε ≈ 1.5·10⁻⁸`: best step near `10⁻⁸`, best error near `10⁻⁸`. The central difference reaches about `ε^(2/3) ≈ 4·10⁻¹¹` at `h ≈ 6·10⁻⁶`: two to three more correct digits for one extra evaluation per parameter.

**Problem 3 (find and repair).** A checker perturbs a parameter in place and restores it after the two evaluations. The loss raises an error for some parameter values. Find what goes wrong and repair it.

<!-- run:NN04-16 -->
```python
def loss(theta):
    if theta[1] > 0.5:
        raise ValueError("loss is not defined for theta[1] > 0.5")
    return theta[0] ** 2 + 3 * theta[1]


def careless_check(theta, h):
    for r in range(len(theta)):
        old = theta[r]
        theta[r] = old + h
        plus = loss(theta)
        theta[r] = old - h
        minus = loss(theta)
        theta[r] = old                      # never reached when loss() raises


def careful_check(theta, h):
    for r in range(len(theta)):
        old = theta[r]
        try:
            theta[r] = old + h
            plus = loss(theta)
            theta[r] = old - h
            minus = loss(theta)
        finally:
            theta[r] = old                  # runs whether or not loss() raised


for check in (careless_check, careful_check):
    theta = [1.0, 0.45]
    try:
        check(theta, 0.1)
    except ValueError as error:
        print(f"{check.__name__}: {type(error).__name__}: {error}")
    print(f"   theta after the failed check: {theta}")
```

<!-- out:NN04-16 -->
```text
careless_check: ValueError: loss is not defined for theta[1] > 0.5
   theta after the failed check: [1.0, 0.55]
careful_check: ValueError: loss is not defined for theta[1] > 0.5
   theta after the failed check: [1.0, 0.45]
```

The careless version leaves `theta[1]` at `0.55` after the error: the caller's parameters are corrupted, and a later training step would start from a perturbed model. The careful version restores in a `finally` block, which Python runs whether or not an error was raised; `theta` is `[1.0, 0.45]` again. The companion auditor avoids the problem in another way: it perturbs copies.

**Problem 4 (explain aloud).** A colleague says: "The largest absolute difference between my analytic and numerical gradients is 3e-7, so the backward pass is right." Say what is missing, in four sentences.

A worked answer: "An absolute difference has no meaning without the size of the derivatives. If the gradients are of size one, 3e-7 is fine; if they are of size 1e-7, the two disagree completely, perhaps in sign. Give me the worst coordinate's error relative to the larger of the two values, with an absolute floor for coordinates near zero, and the size of the largest derivative. And tell me which wrong gradient your check rejected."

**Problem 5 (code).** Write a cross-entropy for a vector of scores that does not overflow, and compare it with a naive version and with PyTorch.

<!-- run:NN04-17 -->
```python
import math

import numpy as np
import torch


def naive_cross_entropy(scores, target):
    probabilities = np.exp(scores) / np.exp(scores).sum()
    return -np.log(probabilities[target])


def stable_cross_entropy(scores, target):
    shifted = scores - scores.max()
    return math.log(np.exp(shifted).sum()) - shifted[target]


for scores, target in ((np.array([2.0, 1.0, 0.0]), 0), (np.array([1000.0, 1001.0, 999.0]), 0),
                       (np.array([0.0, -800.0, -900.0]), 1), (np.array([1e16, 1e16]), 0)):
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        naive = float(naive_cross_entropy(scores, target))
    stable = float(stable_cross_entropy(scores, target))
    library = torch.nn.functional.cross_entropy(torch.tensor(scores).unsqueeze(0), torch.tensor([target])).item()
    print(f"scores {scores.tolist()}, target {target}: naive {naive:.6f}  stable {stable:.6f}  torch {library:.6f}")
```

<!-- out:NN04-17 -->
```text
scores [2.0, 1.0, 0.0], target 0: naive 0.407606  stable 0.407606  torch 0.407606
scores [1000.0, 1001.0, 999.0], target 0: naive nan  stable 1.407606  torch 1.407606
scores [0.0, -800.0, -900.0], target 1: naive inf  stable 800.000000  torch 800.000000
scores [1e+16, 1e+16], target 0: naive nan  stable 0.693147  torch 0.693147

```

The stable version sets `q_j = s_j − m`, with m the largest score, then computes `log Σ e^(q_j) − q_target`. Keeping both terms shifted avoids adding m back and then subtracting a nearly equal target score. For moderate scores all three agree (0.407606). For scores near 1000 the naive version returns `nan` (`inf/inf`), and for a target with score −800 it returns `inf` (the probability underflowed to 0, then `log(0)`). The stable version and PyTorch return 1.407606 and 800. For equal scores `[10¹⁶, 10¹⁶]`, both shifted scores are zero and the loss is `log(2) ≈ 0.693147` (six decimal places). Adding `log(2)` to `10¹⁶` first would round back to `10¹⁶` (float spacing 2), then subtracting the target score would give the wrong loss 0.

**Problem 6 (ML connection).** Training in 16-bit floats: at which logit does `exp` overflow, and what does that do to a softmax?

<!-- run:NN04-18 -->
```python
import math
import warnings

import numpy as np

for dtype in (np.float16, np.float32, np.float64):
    info = np.finfo(dtype)
    print(f"{dtype.__name__}: largest value {float(info.max):.6g}, ln of it {math.log(float(info.max)):.3f}, "
          f"machine epsilon {float(info.eps):.3g}")
with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    for z in (11.0, 12.0):
        print(f"exp({z:g}) in float16:", np.exp(np.float16(z)), "  in float32:", np.exp(np.float32(z)))
    scores = np.array([12.0, 11.0, 0.0], dtype=np.float16)
    naive = np.exp(scores) / np.exp(scores).sum()
    shifted = np.exp(scores - scores.max())
    print("float16 softmax of [12, 11, 0], naive: ", naive)
    print("float16 softmax of [12, 11, 0], stable:", shifted / shifted.sum())
```

<!-- out:NN04-18 -->
```text
float16: largest value 65504, ln of it 11.090, machine epsilon 0.000977
float32: largest value 3.40282e+38, ln of it 88.723, machine epsilon 1.19e-07
float64: largest value 1.79769e+308, ln of it 709.783, machine epsilon 2.22e-16
exp(11) in float16: 5.987e+04   in float32: 59874.14
exp(12) in float16: inf   in float32: 162754.78
float16 softmax of [12, 11, 0], naive:  [nan  0.  0.]
float16 softmax of [12, 11, 0], stable: [7.310e-01 2.688e-01 4.470e-06]
```

The largest float16 is 65504 and `ln 65504 ≈ 11.09`. So `exp(11)` is representable and `exp(12)` is `inf`: a softmax computed naively in float16 fails for a logit of 12, an everyday value for attention scores. The naive result is `[nan, 0, 0]`; the shifted version gives `[0.731, 0.269, 0.0000045]`. This is the mechanism behind cases (c) and (d) of [Chapter 44, section 44.2](../../../tutorial/44_debugging_training_runs.md) and the reason frameworks keep losses and softmax in wider formats under mixed precision ([Chapter 40, section 40.3](../../../tutorial/40_numerics_and_mixed_precision.md)).

**Problem 7 (by hand, then code).** The stored half-steps of a stencil are unequal: plus step u, minus step v. Find the leading error of `[f(t+u) − f(t−v)]/(u+v)`.

1. `f(t+u) = f + f′u + (1/2)f″u² + …` and `f(t−v) = f − f′v + (1/2)f″v² + …`.
2. Difference: `f′(u+v) + (1/2)f″(u² − v²) + …`.
3. `u² − v² = (u−v)(u+v)`. Divide by `u+v`: `f′ + (1/2)f″(u−v) + …`.
4. The leading error is `(u−v)/2 · f″`: first order in the asymmetry. With `u = v` it vanishes and the `h²` term leads. This is the "midpoint offset" that the audit records.

<!-- run:NN04-19 -->
```python
from fractions import Fraction


def f(t):
    return t ** 3                    # f' = 3t^2, f'' = 6t; at t = 1: 3 and 6


t = Fraction(1)
print("  u       v       slope                     error                first-order model (u-v)/2 * f''")
for u, v in ((Fraction(1, 100), Fraction(1, 100)), (Fraction(1, 100), Fraction(1, 200)),
             (Fraction(1, 1000), Fraction(1, 2000)), (Fraction(1, 100), Fraction(99, 10000))):
    slope = (f(t + u) - f(t - v)) / (u + v)
    print(f"  {str(u):<7} {str(v):<7} {float(slope):<25.12f} {float(slope - 3):<20.3e} {float((u - v) / 2 * 6):.3e}")
```

<!-- out:NN04-19 -->
```text
  u       v       slope                     error                first-order model (u-v)/2 * f''
  1/100   1/100   3.000100000000            1.000e-04            0.000e+00
  1/100   1/200   3.015075000000            1.507e-02            1.500e-02
  1/1000  1/2000  3.001500750000            1.501e-03            1.500e-03
  1/100   99/10000 3.000399010000            3.990e-04            3.000e-04
```

For `t³` at 1 (`f″ = 6`): equal steps give the error `10⁻⁴ = h²`; with `v = u/2` the error is `1.5·10⁻²`, as the model `(u−v)/2·f″` predicts, 150 times larger; a one percent asymmetry (last row) already contributes `3·10⁻⁴`, three times the symmetric error.

## Notebook

The companion notebook is [pqNN04_gradient_audits_and_numerical_failures.ipynb](../../../notebooks/prereq_steps/pqNN04_gradient_audits_and_numerical_failures.ipynb), with its source `pqNN04_gradient_audits_and_numerical_failures.py` beside it. It follows this chapter's order: the two routes, forward against central differences in exact arithmetic, the V-curve with a function and a precision you can change, the tolerance rule, the kink, holding the state fixed, and four of the numerical failures with their repairs (overflow, `log(0)`, the saturated sigmoid, the deep product of matrices; the dead-unit experiment is snippet NN04-13 of this chapter). Before each code cell a text cell says what the cell does, how to say it aloud and what to predict; after it, what to notice. It draws this chapter's figures live from `code/prereq_steps/figures/fNN04.py`, has lines marked `# <- edit me`, and ends with five "Try it" tasks with worked answers. It uses the standard library, NumPy and Matplotlib only. Open it from the repository root with `.venv/bin/jupyter lab notebooks/prereq_steps/pqNN04_gradient_audits_and_numerical_failures.ipynb`.

## Sources

The original source check is recorded in `runs/prereq_steps_20261208/NN04_sources_checked.md`. The first repair pass checked source 11 and Python’s `math.isfinite` documentation on 2026-12-08; its evidence is in `runs/prereq_steps_20261208/neon_review/NN04_disposition.md`. The second repair pass checked sources 12–14 and reopened source 6 on 2026-12-08; its calculations and source quotations are in `runs/prereq_steps_20261208/second_pass/NN04_disposition.md`.

**Primary sources**

1. Stanford CS231n course notes, "Neural Networks Part 3: Learning and Evaluation". <https://cs231n.github.io/neural-networks-3/>. Accessed 2026-12-08. States the centered difference formula and its `O(h²)` error against `O(h)` for the one-sided formula, the relative error `|f'a − f'n| / max(|f'a|, |f'n|)`, the advice to use double precision, kinks in the objective as a source of inaccuracy, and a step near `1e-5`. Used in: the Taylor, rounding, tolerance and kink sections.
2. PyTorch documentation 2.15, `torch.autograd.gradcheck`. PyTorch Foundation. <https://docs.pytorch.org/docs/2.15/generated/torch.autograd.gradcheck.gradcheck.html>. Accessed 2026-12-08. States the defaults `eps=1e-06`, `atol=1e-05`, `rtol=0.001`, that they are designed for double precision, and that the check will likely fail with lower precision. Used in: "Where this lives in real systems".
3. PyTorch documentation 2.15, `torch.nn.BCEWithLogitsLoss`. <https://docs.pytorch.org/docs/2.15/generated/torch.nn.BCEWithLogitsLoss.html>. Accessed 2026-12-08. States that combining the sigmoid and the loss in one class is more numerically stable than a sigmoid followed by `BCELoss`, by the log-sum-exp trick. Used in: failure 2.
4. PyTorch documentation 2.15, `torch.nn.utils.clip_grad_norm_`. <https://docs.pytorch.org/docs/2.15/generated/torch.nn.utils.clip_grad_norm_.html>. Accessed 2026-12-08. States that the norm is computed over all gradients together, that gradients are modified in place, and that the total norm is returned. Used in: failure 5.
5. Python 3.13 documentation, `math`. Python Software Foundation. <https://docs.python.org/3.13/library/math.html>. Accessed 2026-12-08. States that `log1p` is accurate for x near zero, the rule of `math.isclose`, what `math.ulp` returns, and that the module raises `ValueError` for `log(0.0)` and `OverflowError` for results that overflow such as `exp(1000.0)`. Used in: the rounding and tolerance sections, failures 1 and 2.
6. Python 3.13 documentation, "Floating-Point Arithmetic: Issues and Limitations". <https://docs.python.org/3.13/tutorial/floatingpoint.html>. Accessed 2026-12-08. States that Python floats are IEEE 754 binary64 values with 53 bits of precision. Used in: the rounding section.
7. NumPy documentation, `numpy.finfo` and `numpy.isclose`. NumPy Developers. <https://numpy.org/doc/stable/reference/generated/numpy.finfo.html>, <https://numpy.org/doc/stable/reference/generated/numpy.isclose.html>. Accessed 2026-12-08. State that `eps` is the difference between 1.0 and the next larger representable float (`2**-52` for 64-bit floats), and that `isclose` uses `absolute(a - b) <= (atol + rtol * absolute(b))` with defaults `rtol=1e-05`, `atol=1e-08` and is not symmetric in a and b. Used in: the rounding and tolerance sections.
8. Razvan Pascanu, Tomas Mikolov and Yoshua Bengio, "On the difficulty of training recurrent neural networks", Proceedings of the 30th International Conference on Machine Learning, PMLR 28(3):1310–1318, 2013. <https://proceedings.mlr.press/v28/pascanu13.html>. Accessed 2026-12-08. Treats the vanishing and exploding gradient problems and proposes gradient norm clipping for exploding gradients. Used in: failure 5.
9. Stanford CS231n course notes, "Neural Networks Part 1: Setting up the Architecture". <https://cs231n.github.io/neural-networks-1/>. Accessed 2026-12-08. States that sigmoids saturate and kill gradients, that ReLU units can "die" during training, for example when the learning rate is set too high, and that leaky ReLUs are one attempt to fix this. Used in: failures 3 and 4.
10. Xavier Glorot and Yoshua Bengio, "Understanding the difficulty of training deep feedforward neural networks", PMLR 9:249–256, 2010. <https://proceedings.mlr.press/v9/glorot10a.html>. Accessed 2026-12-08. On saturation of the logistic sigmoid in deep networks and an initialization scale chosen to keep signals from growing or shrinking. Used in: failures 3 and 5.

11. NumPy 2.5 Manual, "Data type promotion in NumPy", "Detailed behavior of Python scalars". <https://numpy.org/doc/stable/reference/arrays.promotion.html>. Opened 2026-12-08. The page says NumPy "ignores their precision when determining the result dtype". Used in the float32 explanation: Python floats alone do not force promotion to float64.

12. Oracle, *Numerical Computation Guide*, chapter 2, "IEEE Arithmetic". <https://docs.oracle.com/cd/E19957-01/806-3568/ncg_math.html>. Opened 2026-12-08. Lists "Four rounding directions" and "Rounding precision", and explains correctly rounded basic operations. Used in the rounding section to state the conditions for reproducing floating-point results.
13. NumPy 2.5 Manual, `numpy.linalg.qr`. <https://numpy.org/doc/2.5/reference/generated/numpy.linalg.qr.html>. Opened 2026-12-08. "Factor the matrix a as qr, where q is orthonormal and r is upper-triangular." Used in failure 5 to explain the two factors.
14. NumPy 2.5 Manual, `numpy.outer`. <https://numpy.org/doc/stable/reference/generated/numpy.outer.html>. Opened 2026-12-08. Defines the entries by `out[i, j] = a[i] * b[j]`. Used in the component derivation of NN04-07.

**Secondary sources to expand with**

- Wikipedia, "Numerical differentiation". <https://en.wikipedia.org/wiki/Numerical_differentiation>. Opened 2026-12-08. Gives the error `−f‴(c)h²/6` of the symmetric difference and the step `sqrt(eps)·x` for the one-sided formula (Problem 2). An encyclopedia page: use it as a map to the textbooks it cites.
- Mathematics course, lesson 042, [Mean value and Taylor theorems](../../lessons/05_calculus/042_mean_value_and_taylor_theorems.md): the Taylor polynomial, the Lagrange remainder and an explicit error budget, which are the proofs behind the Taylor section.
- Mathematics course, lesson 063, [Floating point, rounding and error](../../lessons/07_scientific_python/063_floating_point_rounding_and_error.md): spacing of floats, the nearest-rounding bound and cancellation.
- Main tutorial, [Chapter 40](../../../tutorial/40_numerics_and_mixed_precision.md), [Chapter 44](../../../tutorial/44_debugging_training_runs.md) and [Chapter 60](../../../tutorial/60_testing_ml_code.md): the same ideas on a GPT, with measured logs.
- The companion files: [gradient_audit.py](from_scratch/gradient_audit.py), [test_gradient_audit.py](from_scratch/test_gradient_audit.py) and the [audit report](GRADIENT_AUDIT_REPORT.md).

**Unverified**

- Reproduction across other arithmetic configurations remains unverified. Source 12 documents rounding modes and precision choices; it does not establish that every runtime chooses the same ones. The outputs in this chapter were produced on one machine (Python 3.13.5, NumPy 2.5.4, PyTorch 2.15.0, CPU).
- The rounding model `ε|f|/h` is a rule of thumb for the size of the rounding error, checked here by measurement on one function and one small network, not proved.
