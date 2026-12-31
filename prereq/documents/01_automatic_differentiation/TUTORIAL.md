# Automatic differentiation through values, directions, and sensitivities

<!-- steps-layer: 2026-12-08 -->

This walkthrough has a step-by-step layer added on 2026-12-08. The original text is unchanged. After each section there is a "Step by step" part that slows the section down: the source's own words or equation (with its table, section or equation number), how to say each formula aloud, the questions to ask about it, the arithmetic by hand with one operation per step, the same calculation in Python explained line by line, and a picture. One function runs through the whole layer: `f(x₁,x₂)=ln(x₁)+x₁x₂−sin(x₂)` at the point (2,5), the survey's own example. You will differentiate it three ways (by hand, by finite differences, automatically), then fill the forward table and the reverse table by hand, write dual numbers as a small Python class, build a tape, and compare every digit with `torch.autograd`. Run every snippet yourself and predict its output before you run it. Each snippet is a complete program: it runs alone in an empty folder, and it re-types the small pieces of [recreate.py](recreate.py) that it needs.

## Prerequisites

Complete calculus through [046: the multivariable chain rule and reverse mode](../../lessons/05_calculus/046_multivariable_chain_rule_and_reverse_mode.md), Python lessons 031–036, and [neural-network chapter 05](../../research/neural_networks/05_building_a_scalar_autodiff_engine.md). You need derivatives of logarithm and sine, total derivatives, Jacobian shapes, tuples, functions, lists, and the scalar tape representation. Sine arguments are in radians. No classes, operator overloading, or object-oriented programming are assumed.

The accompanying [recreation guide](README.md) connects the mathematics to executable functions. The [source record](SOURCE.md), [protocol](PROTOCOL.md), and report (not included in public edition) distinguish what was selected, what was planned, and what was observed.

## Learning goals

Derive forward propagation using pairs and explain its dual-number algebra. Trace one function in both directions, distinguishing an input direction from an output sensitivity. Predict Jacobian-vector and transposed-Jacobian products without constructing a whole Jacobian. State the assumptions behind operation and storage counts. Finally, diagnose domain, accumulation, branch, and numerical-oracle failures without treating a passing example as a universal proof.

## Mental model

A differentiable primitive is a small machine with a known local linear response. Forward mode passes a chosen input change through successive machines. Reverse mode asks how strongly one selected output depends on each earlier value and sends those sensitivities backward. Both organize the chain rule around values from the forward computation.

The picture has limits. A dependency arrow is not an inverse operation, and a derivative is not an instruction to update a parameter. An executed program may encounter a domain error, a branch boundary, or a nondifferentiable primitive. A graph cannot supply missing mathematical assumptions merely by being traversable.

## Speaking the language

The **primal** is an ordinary function value. A **tangent** is its first-order response to a seeded input direction. An **adjoint** is an output sensitivity associated with an intermediate value. These are related but different numbers.

Write a tangent as dot_v, read “v dot”; the dot here does not imply physical time. Write an adjoint as bar_v, read “v bar”; the bar does not mean an average. A **seed** specifies the derivative question: a direction at the inputs for forward mode, or a sensitivity at the outputs for reverse mode.

For F:ℝⁿ→ℝᵐ, J_F has m output rows and n input columns. Read `J_F v` as “the Jacobian applied to input direction v.” With column gradients, read `J_Fᵀ w` as “the transposed Jacobian applied to output sensitivity w.” The row expression `wᵀJ_F` is the equivalent vector-Jacobian product, or VJP. The former expression is its transpose, not a different derivative.

## The selected source example

Baydin, Pearlmutter, Radul, and Siskind's survey presents a forward trace in Table 2, printed page 10, and a reverse trace in Table 3, printed page 13. Both use `f(x₁,x₂)=ln(x₁)+x₁x₂−sin(x₂)` at (2,5); Table 2 seeds direction (1,0). Our recreation targets those traces. It does not recreate the survey's broader applications or performance experiments. [Primary PDF](https://jmlr.org/papers/volume18/17-468/17-468.pdf)

The published example and trace are adapted with attribution under the source's [CC BY 4.0 license](https://creativecommons.org/licenses/by/4.0/). Node labels are retained for comparison; explanations, arithmetic derivations, displays, and exercises have been reorganized and extended. Full bibliographic attribution appears in the [guide](README.md) and [source record](SOURCE.md).

The explanations, additional problems, proofs, and testing arguments below are original course material built from the preceding calculus lessons. Start by checking the real domain: x₁>0, with x₂ any real number. The logarithm restriction remains present even if another term happens to have a finite value outside it.

### Step by step: reading the source, and three ways to get one derivative

This part does four things. It shows how to open the survey and find the example. It reads the function aloud and checks its domain. It then computes the same two partial derivatives of the same function in three different ways, with every number: by hand (symbolic differentiation), by finite differences (numerical differentiation, with its error measured against the step size), and automatically (PyTorch's `torch.autograd`). The survey's Section 2 is titled "What AD Is Not": it separates automatic differentiation (AD) from the other two ways. You can only see that difference after doing all three on one function.

**How to open the source.** Open the [publisher PDF](https://jmlr.org/papers/volume18/17-468/17-468.pdf). The page numbers printed at the bottom of each page are the ones this tutorial cites. Three places matter for this walkthrough:

1. Section 2, "What AD Is Not", printed pages 3 to 8, with Figure 2 on page 5 (the three ways side by side) and Figure 3 on page 6 (the error of finite differences against the step size).
2. Section 3, "AD and Its Main Modes", printed page 8, which introduces the example function and the trace. Table 2 on page 10 is the forward trace; Section 3.1.1 on page 11 is dual numbers.
3. Section 3.2, "Reverse Mode", printed pages 12 and 13, with Table 3 on page 13 (the reverse trace).

Read each table in this order: the caption first (it states the function, the point and the seed), then the left column (the ordinary computation), then the right column (the derivative computation), one row at a time.

**Say it aloud.** The survey writes the example (Section 3, printed page 8) as `y = f(x₁, x₂) = ln(x₁) + x₁x₂ − sin(x₂)`.

- Symbol by symbol: "y equals f of x one, x two, which equals the natural logarithm of x one, plus x one times x two, minus the sine of x two."
- By meaning: "a rule that takes two real numbers and returns one real number: the log of the first, plus the product of the two, minus the sine of the second."
- Each symbol: `x₁` and `x₂` are the two inputs (real numbers); `ln` is the natural logarithm, the logarithm with base e (lesson 041); `x₁x₂` is the product, with the multiplication sign left out; `sin` is the sine, with its argument in radians; `y` is the name of the output.
- How not to say it: do not say "log of x one plus x one x two", because that sounds like `ln(x₁+x₁x₂)`. The logarithm applies to `x₁` alone. Pause after "log of x one". Do not read `sin(x₂)` with x₂ in degrees: 5 means 5 radians, about 286 degrees.

**How to think about it.**

1. *What kind of object is f?* A function from pairs of real numbers to real numbers: `f: ℝ²→ℝ` on its domain. Two numbers in, one number out.
2. *Where is it defined?* `ln(x₁)` needs `x₁>0`. The product and the sine accept every real number. So the domain is every pair with `x₁>0` and any `x₂`. The point (2,5) is inside.
3. *What is fixed and what varies?* The function is fixed. The point (2,5) is fixed for the whole walkthrough. What changes from section to section is the question we ask about f at that point: one partial derivative, a direction, or the full gradient.
4. *What answer are we after?* The gradient `∇f(2,5)=(∂f/∂x₁, ∂f/∂x₂)` at (2,5), read "the gradient of f at two, five". It has two numbers, one per input. Each says how fast the output changes per unit change of that one input while the other input is held fixed.
5. *What is the smallest example of each method?* One partial derivative, `∂f/∂x₁`, at one point.
6. *What is the example NOT?* It is not a neural network. It is the smallest function that still has the two features that make AD interesting: an input used twice (x₁ feeds the logarithm and the product; x₂ feeds the product and the sine), and nonlinear primitives (log, product, sine).

**Say it aloud.** The three ways, in the survey's own words (Figure 2 caption, printed page 5): symbolic differentiation "gives exact results but requires closed-form input and suffers from expression swell"; numerical differentiation "has problems of accuracy due to round-off and truncation errors". Say the three ways as follows.

- **Symbolic differentiation**: "apply the derivative rules to the formula and get a new formula; then put in the numbers." A closed-form input is a formula written out in full, with no loops or branches.
- **Numerical differentiation**: "evaluate the function at two nearby points and divide the change in output by the change in input." Also called finite differences.
- **Automatic differentiation**: "run the program, and beside every elementary operation also compute that operation's derivative number; combine those numbers with the chain rule." An **elementary operation** (or primitive) is one step whose derivative rule is known: `+`, `−`, `×`, `ln`, `sin`.

**By hand, every step.** Way 1: symbolic differentiation by hand. The rules come from lessons 040 and 041.

Task A: `∂f/∂x₁`. Hold x₂ fixed and treat it as a constant.

1. Split f into its three terms: `ln(x₁)`, `x₁x₂`, `−sin(x₂)`. (Sum rule: the derivative of a sum is the sum of the derivatives.)
2. `∂/∂x₁ ln(x₁) = 1/x₁`. (Derivative of the natural logarithm, valid for x₁>0.)
3. `∂/∂x₁ (x₁x₂) = x₂`. (x₂ is a constant here; the derivative of c·x₁ is c.)
4. `∂/∂x₁ (−sin(x₂)) = 0`. (The term does not contain x₁; the derivative of a constant is 0.)
5. Add: `∂f/∂x₁ = 1/x₁ + x₂ + 0 = 1/x₁ + x₂`.
6. Put in (2,5): `1/2 + 5`.
7. Write 5 as `10/2`: `1/2 + 10/2 = 11/2 = 5.5`.

Task B: `∂f/∂x₂`. Hold x₁ fixed.

1. `∂/∂x₂ ln(x₁) = 0`. (No x₂ in the term.)
2. `∂/∂x₂ (x₁x₂) = x₁`. (x₁ is a constant here.)
3. `∂/∂x₂ (−sin(x₂)) = −cos(x₂)`. (Derivative of sine is cosine; the minus sign stays: constant multiple rule with constant −1.)
4. Add: `∂f/∂x₂ = 0 + x₁ − cos(x₂) = x₁ − cos(x₂)`.
5. Put in (2,5): `2 − cos 5`.
6. `cos 5 ≈ 0.28366218546322625` (radians; from Python below).
7. `2 − 0.28366218546322625 = 1.71633781453677375`, which prints as `1.7163378145367738` in a float.

So `∇f(2,5) = (11/2, 2−cos 5) ≈ (5.5, 1.7163378145367738)`. The exact form `2−cos 5` is the target; the decimal is only its float approximation.

Check by a different route: a computer-algebra system (a program that manipulates formulas as data, here SymPy) applies the same rules mechanically and must return the same two formulas.

**In Python, line by line.** First the hand formulas as plain Python (exact `Fraction` where the answer is rational), then SymPy's symbolic derivative as the second route.

<!-- run:DOC01-01 -->
```python
import math
from fractions import Fraction

import sympy as sp

# Way 1, by hand, typed as plain Python: the two formulas derived above.
x1, x2 = 2, 5
d1_exact = Fraction(1, x1) + x2              # 1/x1 + x2, exact
d2 = x1 - math.cos(x2)                       # x1 - cos(x2), a float
print("df/dx1 = 1/x1 + x2      =", d1_exact, "=", float(d1_exact))
print("df/dx2 = x1 - cos(x2)   =", repr(d2))
print("cos(5) =", repr(math.cos(5)))

# The same derivation done by a computer-algebra system (SymPy).
s1, s2 = sp.symbols("x1 x2", positive=True)
f = sp.log(s1) + s1 * s2 - sp.sin(s2)
g1 = sp.diff(f, s1)
g2 = sp.diff(f, s2)
print("SymPy d/dx1:", g1)
print("SymPy d/dx2:", g2)
print("SymPy at (2,5):", g1.subs({s1: 2, s2: 5}), ",", g2.subs({s1: 2, s2: 5}))
print("as floats:", float(g1.subs({s1: 2, s2: 5})), float(g2.subs({s1: 2, s2: 5})))
print("hand formula equals SymPy's float:", d2 == float(g2.subs({s1: 2, s2: 5})))
```

<!-- out:DOC01-01 -->
```text
df/dx1 = 1/x1 + x2      = 11/2 = 5.5
df/dx2 = x1 - cos(x2)   = 1.7163378145367738
cos(5) = 0.28366218546322625
SymPy d/dx1: x2 + 1/x1
SymPy d/dx2: x1 - cos(x2)
SymPy at (2,5): 11/2 , 2 - cos(5)
as floats: 5.5 1.7163378145367738
hand formula equals SymPy's float: True
```

- Line 7, `x1, x2 = 2, 5`: two names bound to the integers 2 and 5 in one statement (tuple unpacking). Say: "x one, x two are assigned two, five."
- Line 8: `Fraction(1, x1)` is the exact rational number 1/2; adding the integer 5 gives the exact `Fraction(11, 2)`. No rounding happens.
- Line 9: `math.cos(x2)` is the cosine of 5 radians, a float. `d2` holds `2 − cos 5` as a float. Python's `math` functions always take radians.
- Lines 10 to 12: print the results. `repr(...)` prints the shortest decimal string that identifies the float exactly, so you see all its digits: `1.7163378145367738`.
- Line 15: `sp.symbols("x1 x2", positive=True)` makes two SymPy symbols, names that stand for unknown numbers. `positive=True` tells SymPy that both are positive, which keeps `log` real.
- Line 16: `f` is now a formula held as data, not a number.
- Lines 17 and 18: `sp.diff(f, s1)` applies the derivative rules to the formula with respect to x₁. Say: "g one is the derivative of f with respect to x one." SymPy prints `x2 + 1/x1`, the same formula as Task A step 5 with the terms in another order.
- Line 21: `.subs({...})` puts in the numbers. SymPy keeps `11/2` and `2 - cos(5)` exact: it does not convert to decimals until asked.
- Lines 22 and 23: `float(...)` converts to floats; the last line confirms that the hand formula and SymPy's formula give the identical float.

**By hand, every step.** Way 2: numerical differentiation by a central difference. The survey's Eq. (2) (Section 2.1, printed page 6) is

`∂f(x)/∂xᵢ = (f(x + h eᵢ) − f(x − h eᵢ)) / (2h) + O(h²)`.

Say it aloud: "the partial derivative of f at x with respect to x i equals f at x plus h e i, minus f at x minus h e i, all over two h, plus a term of order h squared." Each symbol: `x` is the point (here (2,5)); `eᵢ` is the i-th unit vector, all zeros except a 1 in position i, so `x + h e₁ = (2+h, 5)`; `h>0` is the step; `O(h²)` ("order h squared") names an error term that shrinks at least as fast as a constant times h² as h goes to 0. By meaning: "step a little forward and a little backward along one input, and divide the change in output by the distance between the two points." Lesson 039 met this quotient as the central difference.

Task C: the central difference for `∂f/∂x₁` with the large step h=0.1, so that every number fits on paper.

1. Forward point: `x + h e₁ = (2.1, 5)`. Backward point: `(1.9, 5)`.
2. `f(2.1,5) = ln 2.1 + 2.1·5 − sin 5 = ln 2.1 + 10.5 − sin 5`. (Definition of f.)
3. `f(1.9,5) = ln 1.9 + 1.9·5 − sin 5 = ln 1.9 + 9.5 − sin 5`.
4. Subtract step 3 from step 2. The `−sin 5` terms cancel because x₂ did not move: `f(2.1,5) − f(1.9,5) = (ln 2.1 − ln 1.9) + (10.5 − 9.5) = (ln 2.1 − ln 1.9) + 1`.
5. `ln 2.1 − ln 1.9 ≈ 0.7419373 − 0.6418539 = 0.1000834` (each logarithm rounded to seven decimal places; Python below prints their difference using unrounded floats).
6. So the difference is `≈ 1.1000834`.
7. Divide by `2h = 0.2`: `1.1000834 / 0.2 ≈ 5.500417`.
8. Error: `5.500417 − 5.5 ≈ 0.000417`. The step h=0.1 gives about three correct decimals.

Task D: predict that error before measuring it. This needs the series of the logarithm from lesson 042 (Taylor's theorem): for small u, `ln(1+u) = u − u²/2 + u³/3 − …`.

1. `ln(2+h) − ln(2−h) = ln(2(1+h/2)) − ln(2(1−h/2))`. (Factor out 2.)
2. `= ln 2 + ln(1+h/2) − ln 2 − ln(1−h/2) = ln(1+h/2) − ln(1−h/2)`. (Log of a product is the sum of the logs; the ln 2 terms cancel.)
3. Put `u = h/2`. `ln(1+u) = u − u²/2 + u³/3 − …` and `ln(1−u) = −u − u²/2 − u³/3 − …`. (Series, with u replaced by −u in the second.)
4. Subtract: `ln(1+u) − ln(1−u) = 2u + 2u³/3 + …`. (The even powers cancel; the odd powers double.)
5. With u=h/2: `2u = h` and `2u³/3 = 2(h³/8)/3 = h³/12`. So `ln(2+h) − ln(2−h) = h + h³/12 + …`.
6. The product term contributes `(2+h)·5 − (2−h)·5 = 10h`. The sine terms cancel.
7. Central quotient: `(h + h³/12 + … + 10h)/(2h) = 1/2 + h²/24 + … + 5 = 5.5 + h²/24 + …`.
8. At h=0.1: `h²/24 = 0.01/24 ≈ 0.00041667`. The measured error in Task C was 0.000417. The next odd term in the log difference is `2u⁵/5`. Substituting `u = h/2` gives `2(h⁵/32)/5 = h⁵/80`; dividing by `2h` gives `h⁴/160`. At h=0.1 this adds `0.0001/160 = 0.000000625`. The two-term prediction is approximately 0.0004172917, rounded to ten decimal places.

This is the meaning of `O(h²)` in Eq. (2): the error is about `h²/24` here, so dividing h by 10 divides the error by 100. The even powers cancel in the numerator because the two points are placed symmetrically. Only odd powers of h remain there; division by `2h` leaves even powers in the quotient, so its error starts at h² rather than h. That cancellation is why the central difference beats the one-sided quotient `(f(x+h)−f(x))/h` of the survey's Eq. (1), whose error is of order h.

**In Python, line by line.** Task C and Task D, with every intermediate value printed.

<!-- run:DOC01-02 -->
```python
import math


def f(x1, x2):
    return math.log(x1) + x1 * x2 - math.sin(x2)


x1, x2, h = 2.0, 5.0, 0.1
up = f(x1 + h, x2)
down = f(x1 - h, x2)
print("f(2.1, 5) =", up)
print("f(1.9, 5) =", down)
print("difference =", up - down)
print("ln(2.1) - ln(1.9) =", math.log(2.1) - math.log(1.9), " plus 2h*x2 =", 2 * h * x2)
estimate = (up - down) / (2 * h)
print("central estimate =", estimate)
print("error            =", estimate - 5.5)
print("predicted h^2/24 =", h * h / 24, " with the h^4/160 term:", h * h / 24 + h ** 4 / 160)
```

<!-- out:DOC01-02 -->
```text
f(2.1, 5) = 12.200861619392516
f(1.9, 5) = 11.100778160835533
difference = 1.1000834585569823
ln(2.1) - ln(1.9) = 0.10008345855698264  plus 2h*x2 = 1.0
central estimate = 5.5004172927849115
error            = 0.0004172927849115382
predicted h^2/24 = 0.00041666666666666675  with the h^4/160 term: 0.0004172916666666667
```

- Lines 4 and 5: `f` is the survey's function as one plain Python expression. This is the "direct scalar expression" that [recreate.py](recreate.py) calls `scalar_value`.
- Lines 9 and 10: `up` holds `f(2.1, 5)` and `down` holds `f(1.9, 5)`: Task C steps 2 and 3.
- Line 13: the difference 1.10008… (step 6).
- Line 14: splits the difference into its log part 0.10008… and its product part `2·0.1·5 = 1.0` (step 4).
- Lines 15 to 17: the quotient 5.500417… and the error 0.000417… (steps 7 and 8).
- Line 18: the series prediction of Task D. With two terms it agrees with the measured error to five significant digits (both round to 0.00041729); at six they round to 0.000417293 and 0.000417292.

Now the experiment of the survey's Figure 3: the error of the forward difference (Eq. 1) and of the central difference (Eq. 2) as h goes from 10⁻¹ to 10⁻¹².

<!-- run:DOC01-03 -->
```python
import math


def f(x1, x2):
    return math.log(x1) + x1 * x2 - math.sin(x2)


exact = 5.5                      # df/dx1 at (2, 5), from the formula 1/x1 + x2
print("   h       forward error   central error")
for k in range(1, 13):
    h = 10.0 ** (-k)
    forward = (f(2.0 + h, 5.0) - f(2.0, 5.0)) / h
    central = (f(2.0 + h, 5.0) - f(2.0 - h, 5.0)) / (2 * h)
    print(f"1e-{k:02d}   {abs(forward - exact):.3e}       {abs(central - exact):.3e}")
print("spacing of floats next to f(2,5):", math.ulp(f(2.0, 5.0)))
```

<!-- out:DOC01-03 -->
```text
   h       forward error   central error
1e-01   1.210e-02       4.173e-04
1e-02   1.246e-03       4.167e-06
1e-03   1.250e-04       4.167e-08
1e-04   1.250e-05       4.224e-10
1e-05   1.250e-06       3.058e-11
1e-06   1.240e-07       3.247e-10
1e-07   2.454e-08       6.781e-09
1e-08   9.980e-08       9.980e-08
1e-09   4.551e-07       4.551e-07
1e-10   8.427e-06       4.551e-07
1e-11   1.337e-04       1.337e-04
1e-12   3.992e-04       4.890e-04
spacing of floats next to f(2,5): 1.7763568394002505e-15
```

- Line 8: the exact answer from Way 1. Without an exact answer you cannot measure an error, only a disagreement.
- Line 10: k runs 1, 2, …, 12, so `h = 10.0 ** (-k)` is 0.1, 0.01, …, 10⁻¹².
- Line 12: the forward (one-sided) difference, Eq. (1) of the survey.
- Line 13: the central difference, Eq. (2).
- Line 14: `abs(...)` is the size of the error; `:.3e` prints it in scientific notation with three decimals.
- Line 15: `math.ulp(y)` is the gap between the float y and the next larger float ("unit in the last place"). Near 11.65 the gap is about 1.8×10⁻¹⁵. No float can store `f` more finely than that.

Read the central column from the top. From h=10⁻¹ to 10⁻⁴ the error falls by a factor of 100 per row: 4.173e−04, 4.167e−06, 4.167e−08, 4.224e−10. That is the `h²/24` truncation error of Task D. (**Truncation error** is the error from h not being zero; the survey's footnote 6 says it "is proportional to a power of h".) The best row is h=10⁻⁵, error 3.058e−11. Below that the error grows again. The reason is **round-off error**: each operation can add rounding error. A single correctly rounded result has an error at most half its local float spacing, but evaluating f combines several operations; its total error need not fit that bound. For example, at the exact binary float stored as `1.99`, evaluating `ln(x₁)+5x₁−sin(5)` gives an error of approximately −1.576×10⁻¹⁵ against a high-precision evaluation, about 0.8871 output spacings. These are rounded to four significant digits. The subtraction `f(2+h) − f(2−h)` combines the evaluation errors while the true difference shrinks with h, and division by 2h magnifies their effect (Sources 11). A round-off error of about 10⁻¹⁵ divided by 2h=2×10⁻¹² is about 5×10⁻⁴: the last row. The forward column falls only by a factor of 10 per row (error of order h, about h/8 here), and its best row, h=10⁻⁷ with error 2.454e−08, is about a thousand times worse than the central one's best.

**Picture.**

![Log-log plot of the error of the forward difference and the central difference for df/dx1 at (2,5) against the step h from 1e-1 down to 1e-12. The central error falls along a slope-2 line to about 3e-11 at h = 1e-5, then rises; the forward error falls along a slope-1 line to about 2e-8 near h = 1e-7, then rises; both join a rising round-off line on the left.](../../figures/DOC01_fd_error.png)

Look first at the horizontal axis: it is the step h, on a logarithmic scale, with small steps on the left. The vertical axis is the absolute error, also logarithmic, so a power law appears as a straight line. The orange circles (central difference) come down the right side along a steep line of slope 2; the blue squares (forward difference) come down along a line of slope 1. Both reach a lowest point and then climb on the left, roughly along the dashed guide line proportional to 1/h (slope −1): the round-off part, about (float spacing)/h. On the left the points jump up and down because round-off depends on exactly which floats `2+h` and `2−h` land on. The grey dotted horizontal line at the bottom marks AD's error at this point: the AD result equals the exact formula's float, so there is nothing for this axis to show except a floor at the float spacing. Conclude: on this float64 example, central differences keep about 10 to 11 significant digits near their best step; the forward differences keep about eight. These counts depend on the function, method, step and floating-point precision. This is the survey's Figure 3 redrawn for our function.

**By hand, every step.** Way 3: automatic differentiation. The full mechanics fill the next four sections; here is the shape of the calculation, so that you can see how it differs from Ways 1 and 2.

1. Run f on the numbers 2 and 5, one elementary operation at a time: `ln 2`, `2·5`, `sin 5`, a sum, a difference. (The trace of the next section.)
2. Beside each operation, compute one derivative number from that operation's own rule and the numbers at hand: `1/2` for `ln` at 2, `5` and `2` for the product, `cos 5` for `sin` at 5, and `+1`, `−1` for the sum and difference.
3. Combine the local numbers with the chain rule. In reverse mode: `∂f/∂x₁ = 1·(1/2) + 1·5 = 5.5` and `∂f/∂x₂ = 1·2 + (−1)·cos 5 = 2 − cos 5`.
4. No formula for the derivative is ever written down (unlike Way 1). No step h is ever chosen (unlike Way 2).

**In Python, line by line.** PyTorch's `torch.autograd` does Way 3 for us. We compare its result with Way 1 digit by digit, using float64 (`dtype=torch.float64`) so that both sides use the same 64-bit floats as Python's `math`.

<!-- run:DOC01-04 -->
```python
import math

import torch

# Way 3: automatic differentiation by PyTorch's reverse mode (torch.autograd).
x = torch.tensor([2.0, 5.0], dtype=torch.float64, requires_grad=True)
y = torch.log(x[0]) + x[0] * x[1] - torch.sin(x[1])
y.backward()                              # one reverse pass
g_torch = x.grad.tolist()

g_hand = [1 / 2.0 + 5.0, 2.0 - math.cos(5.0)]   # Way 1, the formulas
print("value      torch:", repr(y.item()))
print("value      math :", repr(math.log(2.0) + 2.0 * 5.0 - math.sin(5.0)))
for i in range(2):
    print(f"df/dx{i + 1}    torch: {g_torch[i]!r}")
    print(f"df/dx{i + 1}    hand : {g_hand[i]!r}   equal: {g_torch[i] == g_hand[i]}")
```

<!-- out:DOC01-04 -->
```text
value      torch: 11.652071455223084
value      math : 11.652071455223084
df/dx1    torch: 5.5
df/dx1    hand : 5.5   equal: True
df/dx2    torch: 1.7163378145367738
df/dx2    hand : 1.7163378145367738   equal: True
```

- Line 6: `torch.tensor([2.0, 5.0], ...)` makes a one-axis array (a **tensor**, PyTorch's name for an array) holding the point. `requires_grad=True` tells PyTorch to record every operation done with `x`, so that it can differentiate later.
- Line 7: the same formula as before, with `torch.log` and `torch.sin` in place of `math.log` and `math.sin`. `x[0]` is x₁ and `x[1]` is x₂. While computing `y`, PyTorch writes each operation to a record (the tape of the reverse-mode section).
- Line 8: `y.backward()` runs the reverse pass from `y` and stores `∂y/∂x` in `x.grad`. Say: "y dot backward: send the sensitivity of y back to every recorded input."
- Line 9: `.tolist()` converts the gradient tensor into a plain Python list of floats.
- Line 11: Way 1's two formulas as floats.
- Lines 12 to 16: print both, with `!r` (the same as `repr`) to show every digit, and compare with `==`. Both partial derivatives are bit-for-bit equal to the formula's float at this point.

Bit-for-bit equality here is a fact about this point and these operations, observed by running; it is not a general law. In general an AD result and a hand formula can differ in the last digit because they group the same arithmetic differently (the report (not included in public edition) records one such difference of 8.9×10⁻¹⁶ in the mixed tangent).

**Common mistake.** Making h "as small as possible" because the definition of the derivative takes a limit as h goes to zero.

<!-- run:DOC01-05 -->
```python
import math


def f(x1, x2):
    return math.log(x1) + x1 * x2 - math.sin(x2)


for h in (1e-1, 1e-5, 1e-12, 1e-17):
    try:
        estimate = (f(2.0 + h, 5.0) - f(2.0 - h, 5.0)) / (2 * h)
        print(f"h = {h:.0e}: estimate {estimate!r}, error {abs(estimate - 5.5):.1e}")
    except ZeroDivisionError as e:
        print(f"h = {h:.0e}: {type(e).__name__}: {e}")
print("2.0 + 1e-17 == 2.0 :", 2.0 + 1e-17 == 2.0)
```

<!-- out:DOC01-05 -->
```text
h = 1e-01: estimate 5.5004172927849115, error 4.2e-04
h = 1e-05: estimate 5.499999999969417, error 3.1e-11
h = 1e-12: estimate 5.500488953202876, error 4.9e-04
h = 1e-17: estimate 0.0, error 5.5e+00
2.0 + 1e-17 == 2.0 : True
```

Why those float spacings? A normal binary64 number has the form `2ᵉ(1 + k·2⁻⁵²)`: an implicit leading 1 and 52 fractional bits. Increasing the integer k by one changes the value by `2ᵉ·2⁻⁵² = 2^(e−52)`. In [2,4), e=1, so the gap is 2⁻⁵¹; in [1,2), e=0, so it is 2⁻⁵². That explains the unequal gaps on either side of 2.0. Python’s floating-point tutorial describes the “first 53 bits starting with the most significant bit” (Sources 11).

With h=10⁻¹² the estimate is worse than with h=0.1. With h=10⁻¹⁷ the estimate is 0.0: the float spacing immediately above 2.0 is 2⁻⁵¹≈4.4×10⁻¹⁶ and immediately below it 2⁻⁵²≈2.2×10⁻¹⁶; the step is smaller than half of either, so `2.0 + 1e-17` rounds back to exactly 2.0, both function values are equal, and the quotient is 0 divided by a nonzero number. No error message warns you. How to notice: compute the represented step `(2.0 + h) − 2.0` and check that it is not zero and is close to h (the [recreation](recreate.py) does this and divides by the actual separation `upper − lower`); and look at the error-versus-h curve, not at one h. The repair: for this function at (2,5), the measured float64 curve supports starting near h=10⁻⁵ to 10⁻⁶. For another function, sweep h and account for how rapidly the function changes, as well as input scale and precision. For example, `g(x)=sin(10⁶(x−1))` has `g′(1)=10⁶`, but its central quotient in exact arithmetic is `sin(10⁶h)/h`. At h=10⁻⁵ it is approximately −54402.1111; at h=10⁻⁶ it is approximately 841470.9848 (four decimal places). Even at an input of 1, these steps miss the derivative. Compare against AD or a formula and inspect several steps.

**Why a researcher cares.** Every training step of every model in this program uses Way 3, reverse-mode AD: `loss.backward()` in `code/01_first_taste.py` line 235 and `code/03_train_tiny_gpt.py` line 142. Way 2 is how you check it: [Chapter 15, section 15.10](../../../tutorial/15_backprop_by_hand.md) checks a hand-written backward pass against central differences in float64 with ε=10⁻⁵, and states the same two error sources measured above (truncation `O(ε²)` and round-off). Way 1 is how you understand it: the formula tells you what number the other two should produce. The research failure this section prevents: a gradient check that "fails" because h was set to 10⁻¹⁰ or the check ran in float32, followed by days spent hunting a bug that is not there; or the reverse, a real bug hidden by a loose tolerance chosen to make a bad finite difference pass.

## A program can store a calculation without expanding it

Name each primitive result once. The labels below correspond to the recreation's trace labels; `v-1` is a label for the first input, not an instruction to subtract one from a variable named v.

| Node | Definition | Exact value at (2,5) |
|---|---|---|
| v-1 | x₁ | 2 |
| v0 | x₂ | 5 |
| v1 | ln(v-1) | ln 2 |
| v2 | v-1 × v0 | 10 |
| v3 | sin(v0) | sin 5 |
| v4 | v1 + v2 | ln 2 + 10 |
| v5 | v4 − v3 | ln 2 + 10 − sin 5 |

The output is v5. Each input has two uses: x₁ reaches the output through the logarithm and multiplication; x₂ reaches it through multiplication and sine. Those routes will matter during reverse accumulation.

The following graph displays dependencies. The arrows indicate the forward use of a stored value.

```mermaid
flowchart LR
    X1["x₁"] --> LOG["ln x₁"]
    X1 --> MUL["x₁ × x₂"]
    X2["x₂"] --> MUL
    X2 --> SIN["sin x₂"]
    LOG --> ADD["sum"]
    MUL --> ADD
    ADD --> OUT["sum − sine"]
    SIN --> OUT
```

An analytical check, derived directly from the function, is

`∂f/∂x₁=1/x₁+x₂`, `∂f/∂x₂=x₁−cos(x₂)`.

At the selected point, the gradient is `(11/2, 2−cos 5)`. Retain this expression before printing decimals: it identifies exactly which quantity a floating-point result approximates.

### Step by step: the evaluation trace, and why AD stores values instead of formulas

This part reads the survey's definition of an evaluation trace, fills the left column of Tables 2 and 3 by hand with every decimal, builds the trace as a Python list, looks at the trace that PyTorch records for the same function, and measures the "expression swell" of the survey's Table 1 that the trace avoids.

**Say it aloud.** The survey (Section 3, printed page 8) calls the left side of Table 2 "an evaluation trace of elementary operations—also called a Wengert list". It names the variables with the three-part notation of Griewank and Walther: `vᵢ₋ₙ = xᵢ, i = 1, …, n` are the inputs, `vᵢ, i = 1, …, l` are the working (intermediate) variables, and the last ones are the outputs.

- Read `vᵢ₋ₙ = xᵢ` as "v sub i minus n equals x sub i". With n=2 inputs: i=1 gives `v₁₋₂ = v₋₁ = x₁`, and i=2 gives `v₂₋₂ = v₀ = x₂`.
- Read `v₋₁` as "v sub minus one"; avoid "v minus one", which sounds like subtraction. It is a label, the name of a box. It is not v minus 1. The negative index is a trick: inputs get indices up to 0, so the working variables start at 1.
- By meaning: "write the program as a list of single steps; give each result its own name; each step may read only names defined above it."
- A **Wengert list** is the same thing as an evaluation trace; the name honours R. E. Wengert, whose 1964 paper the survey cites.

**How to think about it.**

1. *What kind of object is a trace?* A finite list of assignments, in order. Each row has a name (`v2`), one elementary operation (`×`), and the names it reads (`v-1`, `v0`).
2. *What is fixed?* The order and the operations, once the inputs are known. With different inputs a program with branches could produce a different trace; this function has no branches, so its trace has the same seven rows at every point.
3. *What is the key rule?* A row reads only rows above it. So you can compute the rows from top to bottom, and you can later walk them from bottom to top. That rule makes both AD modes possible.
4. *What does a trace keep that one long expression hides?* Sharing. `x₁` appears once as the box `v-1` and is read by two rows. In the formula `ln(x₁)+x₁x₂−sin(x₂)`, `x₁` is written twice and the sharing is invisible.
5. *What is the smallest example?* `y = x·x` has a trace of two rows: `v0 = x`, `v1 = v0 × v0`. One box is read twice by the same row.
6. *What is it NOT?* It is not a formula for the derivative, and it is not the program text: a loop that runs three times appears in the trace as three copies of its body.

**By hand, every step.** The left column of Tables 2 and 3 at (2,5), with the decimals that the survey rounds to three places. Each row names the rule used.

1. `v-1 = x₁ = 2`. (Input.)
2. `v0 = x₂ = 5`. (Input.)
3. `v1 = ln(v-1) = ln 2 ≈ 0.693147180559945`. (Read v-1; natural logarithm.)
4. `v2 = v-1 × v0 = 2 × 5 = 10`. (Read v-1 and v0; multiply.)
5. `v3 = sin(v0) = sin 5 ≈ −0.958924274663138`. (Read v0; sine in radians. 5 radians is in the fourth quarter of the circle, between 3π/2≈4.71 and 2π≈6.28, where the sine is negative.)
6. `v4 = v1 + v2 ≈ 0.693147180559945 + 10 = 10.693147180559945`. (Read v1 and v2; add.)
7. `v5 = v4 − v3 ≈ 10.693147180559945 − (−0.958924274663138)`. (Read v4 and v3; subtract.)
8. Subtracting a negative number adds its size: `= 10.693147180559945 + 0.958924274663138 = 11.652071455223083`, which the float calculation stores as `11.652071455223084` (the last digit differs because the hand sum used the 15-decimal roundings). (Rule: a − (−b) = a + b.)
9. `y = v5`. The survey prints row 7 as "v5 = v4 − v3 = 10.693 + 0.959", which is step 8.

Check by a different route: evaluate the formula in one expression, `ln 2 + 10 − sin 5`. The snippet below prints both.

**In Python, line by line.** The trace as a list of records, evaluated from top to bottom.

<!-- run:DOC01-06 -->
```python
import math

# The evaluation trace (Wengert list) of f(x1, x2) = ln(x1) + x1*x2 - sin(x2) at (2, 5).
# Each record: (label, operation, labels of the inputs it reads).
TRACE = [
    ("v-1", "input x1", ()),
    ("v0", "input x2", ()),
    ("v1", "ln", ("v-1",)),
    ("v2", "mul", ("v-1", "v0")),
    ("v3", "sin", ("v0",)),
    ("v4", "add", ("v1", "v2")),
    ("v5", "sub", ("v4", "v3")),
]
OPS = {"ln": math.log, "sin": math.sin,
       "mul": lambda a, b: a * b, "add": lambda a, b: a + b, "sub": lambda a, b: a - b}

value = {}
inputs = {"input x1": 2.0, "input x2": 5.0}
for label, op, reads in TRACE:
    if op in inputs:
        value[label] = inputs[op]
    else:
        args = [value[r] for r in reads]          # every input was computed on an earlier row
        value[label] = OPSop (not included in public edition)
    shown = ", ".join(f"{r}={value[r]:.6f}" for r in reads)
    print(f"{label:>3} = {op:<8} ({shown:<28}) -> {value[label]:.15f}")

print("one expression gives  :", math.log(2.0) + 2.0 * 5.0 - math.sin(5.0))
print("rows read by later rows:", {r: sum(r in reads for _, _, reads in TRACE) for r, _, _ in TRACE})
```

<!-- out:DOC01-06 -->
```text
v-1 = input x1 (                            ) -> 2.000000000000000
 v0 = input x2 (                            ) -> 5.000000000000000
 v1 = ln       (v-1=2.000000                ) -> 0.693147180559945
 v2 = mul      (v-1=2.000000, v0=5.000000   ) -> 10.000000000000000
 v3 = sin      (v0=5.000000                 ) -> -0.958924274663138
 v4 = add      (v1=0.693147, v2=10.000000   ) -> 10.693147180559945
 v5 = sub      (v4=10.693147, v3=-0.958924  ) -> 11.652071455223084
one expression gives  : 11.652071455223084
rows read by later rows: {'v-1': 2, 'v0': 2, 'v1': 1, 'v2': 1, 'v3': 1, 'v4': 1, 'v5': 0}
```

- Lines 5 to 13: `TRACE` is a list of seven tuples. Each tuple is one row of the survey's table: the label, the operation, and a tuple of the labels it reads. `("v-1",)` with the trailing comma is a tuple of one item; `()` is the empty tuple (inputs read nothing).
- Lines 14 and 15: `OPS` is a dictionary from an operation name to a function. `lambda a, b: a * b` is a function without a name that returns `a * b`. Say: "lambda a, b, returning a times b."
- Line 17: `value` will map each label to its number. It starts empty.
- Line 19: the loop visits the rows in order, top to bottom, and unpacks each tuple into `label`, `op`, `reads`.
- Lines 20 and 21: an input row takes its number from `inputs`.
- Lines 23 and 24: any other row looks up the numbers of the rows it reads (they exist already, because those rows are above) and applies its operation. `OPSop (not included in public edition)` calls the function with the list unpacked into arguments: for `mul`, `OPS["mul"](2.0, 5.0)`.
- Lines 25 and 26: print the row: what it read and what it produced, to 15 decimals.
- Line 28: the one-expression check gives the same float as row v5.
- Line 29: counts how many later rows read each label. `v-1` and `v0` are read twice each: the two shared inputs. `v5` is read by nobody: it is the output.

**In Python, line by line.** PyTorch records the same trace while it computes. Each tensor produced by an operation carries `grad_fn`, a link to the record of the operation that made it, and each record links to the records of its inputs (`next_functions`). Walking those links from the output prints the graph.

<!-- run:DOC01-07 -->
```python
import torch

x1 = torch.tensor(2.0, dtype=torch.float64, requires_grad=True)
x2 = torch.tensor(5.0, dtype=torch.float64, requires_grad=True)
y = torch.log(x1) + x1 * x2 - torch.sin(x2)


def show(node, depth=0):
    name = type(node).__name__
    print("    " * depth + name)
    for parent, _ in node.next_functions:
        if parent is not None:
            show(parent, depth + 1)


show(y.grad_fn)
```

<!-- out:DOC01-07 -->
```text
SubBackward0
    AddBackward0
        LogBackward0
            AccumulateGrad
        MulBackward0
            AccumulateGrad
            AccumulateGrad
    SinBackward0
        AccumulateGrad
```

- Lines 3 and 4: two separate input tensors, both recorded (`requires_grad=True`).
- Line 5: computing `y` builds the records as a side effect.
- Lines 8 to 13: a recursive function: it prints the name of a record, then calls itself on each parent record, indented one level deeper. `node.next_functions` is a tuple of `(record, index)` pairs; we use only the record.
- Line 16: start from `y.grad_fn`, the record of the last operation.
- Output: `SubBackward0` is row v5 (the subtraction). Below it, `AddBackward0` is v4 and `SinBackward0` is v3. Below the addition, `LogBackward0` is v1 and `MulBackward0` is v2. `AccumulateGrad` is the record attached to an input leaf: it is where the gradient for x₁ or x₂ will be added up. `AccumulateGrad` appears four times because four edges reach the inputs: x₁ through the log and the product, x₂ through the product and the sine. This printout is the survey's Figure 4 drawn upside down, from the output to the inputs.

**By hand, every step.** Why not differentiate the formula instead? The survey's Table 1 (printed page 8) shows "expression swell" on the logistic map `lₙ₊₁ = 4lₙ(1 − lₙ)`, `l₁ = x`. Read it aloud: "l sub n plus one equals four times l sub n, times the quantity one minus l sub n; l sub one equals x." Each l is a function of x.

1. `l₂ = 4x(1−x)`. (One update.)
2. Differentiate with the product rule: `d/dx [4x · (1−x)] = 4·(1−x) + 4x·(−1)`. (Product rule: derivative of the first times the second, plus the first times the derivative of the second.)
3. `= 4(1−x) − 4x`. This is the survey's unsimplified entry for n=2.
4. Simplify: `= 4 − 4x − 4x = 4 − 8x`. (Distributive law, then collect like terms.) This is the survey's "simplified form" for n=2.
5. For n=3, `l₃ = 4l₂(1−l₂)`. The product rule must now be applied to a product whose factors themselves contain `l₂` and its derivative: the expression for `dl₃/dx` contains `l₂` and `dl₂/dx`, each written out in full. Each further update multiplies the size again.
6. The trace does something different: it keeps the number `l₂` and the number `dl₂/dx` and reuses them. The survey's Figure 2 (lower left) writes this in two lines: start with `(v, dv) = (x, 1)` and repeat `(v, dv) = (4v(1−v), 4dv − 8v dv)`.
7. Check the update rule for dv: `d/dx [4v(1−v)] = d/dx [4v − 4v²] = 4 dv − 8v dv`. (Derivative of 4v is 4 dv; of 4v² is 8v dv by the chain rule.)

**In Python, line by line.** Count the size of the symbolic derivative and compare it with the trace.

<!-- run:DOC01-08 -->
```python
import sympy as sp

x = sp.Symbol("x")

# Symbolic route: SymPy simplifies automatically; count before and after an explicit expand call.
l = x
print("n  ops in l_n  ops in d(l_n)/dx  ops after expand")
for n in range(1, 6):
    d = sp.diff(l, x)
    print(f"{n}  {sp.count_ops(l):9d}  {sp.count_ops(d):16d}  {sp.count_ops(sp.expand(d)):16d}")
    l = 4 * l * (1 - l)

# AD route: the survey's Figure 2 code, (v, dv) = (4v(1-v), 4dv - 8v dv), three updates.
x0 = sp.Rational(1, 5)
v, dv = x0, 1
for i in range(3):
    v, dv = 4 * v * (1 - v), 4 * dv - 8 * v * dv
    print(f"after update {i + 1}: v = {v}, dv = {dv}   (3 operations for v, 4 for dv)")

l4 = 64 * x * (1 - x) * (1 - 2 * x) ** 2 * (1 - 8 * x + 8 * x ** 2) ** 2
print("symbolic derivative of l4 at x = 1/5:", sp.diff(l4, x).subs(x, x0))
```

<!-- out:DOC01-08 -->
```text
n  ops in l_n  ops in d(l_n)/dx  ops after expand
1          0                 0                 0
2          3                 2                 2
3          8                21                 8
4         18                82                20
5         38               264                44
after update 1: v = 16/25, dv = 12/5   (3 operations for v, 4 for dv)
after update 2: v = 576/625, dv = -336/125   (3 operations for v, 4 for dv)
after update 3: v = 112896/390625, dv = 708288/78125   (3 operations for v, 4 for dv)
symbolic derivative of l4 at x = 1/5: 708288/78125
```

- Line 6: `l` starts as the symbol x, so `l` is `l₁`.
- Lines 8 to 11: for n = 1 to 5, differentiate the current formula (`sp.diff`), print three sizes, then build the next formula `4l(1−l)`. `sp.count_ops` counts the operations (additions, multiplications, powers, …) in a formula. `sp.expand` multiplies everything out into a sum of powers of x.
- Lines 14 to 18: the AD route with exact fractions. `sp.Rational(1, 5)` is the exact number 1/5 (the survey's Figure 3 uses x₀ = 0.2). The tuple assignment on line 17 computes both right-hand sides with the old `v` before rebinding either name; that matters, because `dv` must use the old `v`.
- Lines 20 and 21: the closed form of `l₄` from the survey's Figure 2, differentiated symbolically and evaluated at 1/5. It equals the `dv` after three updates exactly: 708288/78125.

Read the table. The derivative before an explicit `expand` call has 0, 2, 21, 82, 264 operations for n = 1 to 5: the first nonzero jump, from 2 to 21, is a factor of 10.5. The next two factors are `82/21 ≈ 3.9` and `264/82 ≈ 3.2`, rounded to one decimal place. Only those last two updates have factors between three and four. The trace grows by a fixed 3 operations for v and 4 for dv per update: for n=5 (four updates) that is 28 operations in total. SymPy already simplifies during expression construction and differentiation: for n=2, `sp.diff(4*x*(1-x), x)` returns `4 - 8*x`, which has two operations, instead of the hand form `4(1−x)−4x`, which has four. The last column counts after the explicit `sp.expand(d)` call. Expansion multiplies out products and powers; it shrinks this derivative to 44 operations, but need not make other expressions smaller (Sources 16). The survey's sentence for the remedy (Section 2.2, printed page 7): store "only the values of intermediate sub-expressions in memory". That sentence is AD.

**Picture.**

![The computational graph of f(x1,x2)=ln(x1)+x1x2−sin(x2) at (2,5). Seven boxes from left to right: inputs v−1 = x1 = 2 and v0 = x2 = 5; v1 = ln v−1 ≈ 0.693147; v2 = v−1 × v0 = 10; v3 = sin v0 ≈ −0.958924; v4 = v1 + v2 ≈ 10.693147; v5 = v4 − v3 ≈ 11.652071. Arrows go from each box to the boxes that read it; v−1 and v0 each have two outgoing arrows, drawn thicker.](../../figures/DOC01_graph.png)

Read the picture from left to right. Each box is one row of the trace: its label, its operation, and its value at (2,5). An arrow from box A to box B means "B reads A". The two input boxes on the left each send out two arrows (drawn thicker): those are the shared uses that reverse mode must add up later. The output box on the right sends out none. Conclude: the graph is the trace with the "reads" column drawn as arrows; it is the survey's Figure 4 with the values written in.

**Common mistake.** Typing the survey's labels into Python. `v-1` in Python is the expression "v minus 1", not a name.

<!-- run:DOC01-09 -->
```python
v = 7
print("v-1 evaluates to", v-1)
try:
    compile("v-1 = 2", "<lesson>", "exec")
except SyntaxError as e:
    print(type(e).__name__ + ":", e.msg)
v_minus1 = 2
print("a legal name for the survey's v-1:", "v_minus1 =", v_minus1)
```

<!-- out:DOC01-09 -->
```text
v-1 evaluates to 6
SyntaxError: cannot assign to expression here. Maybe you meant '==' instead of '='?
a legal name for the survey's v-1: v_minus1 = 2
```

The first print shows that `v-1` silently computes 6 when a variable `v` exists. Assigning to it is refused with a `SyntaxError`. (`compile(...)` turns text into code without running it, so the snippet can catch the error and keep going.) How to notice: a label with a minus sign is never a Python name. The repair: use strings as labels (as `TRACE` above does with `"v-1"`) or legal names such as `v_minus1`; [recreate.py](recreate.py) keeps the strings in `LABELS` and uses list positions 0 to 6 for the arithmetic.

**Why a researcher cares.** PyTorch builds this trace every time a model runs forward: the printout of DOC01-07 is the same kind of record that `loss.backward()` walks for a Transformer, only with millions of rows. [Chapter 15, section 15.2](../../../tutorial/15_backprop_by_hand.md) builds the same structure by hand for every Transformer module: each module's forward saves what its backward will need. Two research consequences follow from the trace view. Memory: the trace must be kept until the backward pass, so a longer sequence or a deeper model costs memory in proportion to the trace ([Chapter 15, section 15.13](../../../tutorial/15_backprop_by_hand.md) counts that cache per token). Control flow: a Python `if` or loop is not in the trace, only the operations it ran, which is why the branch traps of the section "AD differentiates modeled operations along an execution" exist.

## Forward mode carries one value and one response

Represent each intermediate as a pair `(a, α)`. The first slot is the primal a. The second is the derivative of that intermediate along one chosen input path. If the original input point is x and its direction is d, consider the real path x+td and differentiate at t=0. Seed input j with `(x_j,d_j)`.

Suppose two intermediates carry `(a,α)` and `(b,β)`. Ordinary derivative rules give

```text
addition:       (a+b, α+β)
subtraction:    (a−b, α−β)
multiplication: (ab, αb+aβ)
logarithm:      (ln a, α/a),        a>0
sine:           (sin a, α cos a).
```

For the product rule, both slots matter: one term changes a while holding b fixed, and the other changes b while holding a fixed. Constants receive tangent zero because they do not vary along the selected path. A zero tangent does not mean that the corresponding primal is zero.

The correctness argument is an induction over the executed operations. The input tangents agree with the chosen path by construction. If each parent's tangent is correct, applying the local chain rule produces the correct child's tangent. Thus the final tangent is the output's directional derivative, provided each primitive is differentiable at its input and the same mathematical computation applies locally.

Python tuples can hold these pairs, but ordinary tuple addition concatenates tuples. It does not implement the rule above. The recreation uses explicit functions such as `d_add` and `d_mul`; a function unpacks the two slots, performs the scalar calculations, and returns a new pair. This keeps the new arithmetic visible without requiring overloaded operators or classes.

Two compact Python forms in the implementation deserve translation. In `dual(*pair)`, the star unpacks the tuple into positional arguments, so a two-item pair supplies the primal and tangent separately. In `{**update, "child": name}`, the double star copies the existing dictionary's entries into a new dictionary, then the later entry sets its child field; it does not mutate the original record. A leading underscore in a helper name such as `_pair` is a convention marking an internal helper, not a different kind of function. Read these forms as data handling, separate from the derivative equations they support.

### Step by step: forward mode, one row at a time

This part reads the survey's definition of a tangent, derives each of the five pair rules from a moving point, fills the forward table (Table 2's right column) by hand with one row per elementary operation, slows down the correctness argument, and then runs the same table in Python.

**Say it aloud.** The survey (Section 3.1, printed page 9) writes: for computing the derivative with respect to x₁, "we start by associating with each intermediate variable vᵢ a derivative"

`v̇ᵢ = ∂vᵢ/∂x₁`.

- Symbol by symbol: "v i dot equals the partial derivative of v i with respect to x one."
- Each symbol: `vᵢ` is the number in row i of the trace; the dot over it marks a **tangent**, the derivative of that row's number; `∂/∂x₁` means "rate of change when x₁ moves and x₂ is held fixed".
- By meaning: "beside every number in the trace, keep a second number: how fast this number changes when the input x₁ changes."
- How not to say it: the dot is not a time derivative here, even though physics uses the same mark for "rate of change in time"; and `v̇ᵢ` is not "v i times something". It is a separate number with its own name.
- The original text writes the pair as `(a, α)`, read "a, alpha": the first slot is the primal (the ordinary value), the second is the tangent.

**How to think about it.**

1. *What kind of object is a tangent?* One real number per row of the trace. A forward pass carries a pair of numbers per row.
2. *Which derivative does it hold?* The one selected by the **seed**: the tangents put on the inputs before the pass starts. Seed `(ẋ₁, ẋ₂) = (1, 0)` asks for `∂/∂x₁`; seed `(0, 1)` asks for `∂/∂x₂`; a seed `(d₁, d₂)` asks for the derivative along the direction d.
3. *Where does each row's tangent come from?* From the row's own derivative rule, applied to the pairs of the rows it reads. A row never needs to know what happens later in the trace.
4. *What does the moving-point picture say?* Let the input move along the line `x(t) = x + t d` as a number t moves through 0. Then every row's number becomes a function of t, `vᵢ(t)`, and the tangent is its ordinary one-variable derivative at t=0: `v̇ᵢ = vᵢ′(0)`. At t=0 the point is the original point, so the primal does not change.
5. *What would break it?* A primitive that is not differentiable at the value it receives (for example `|a|` at a=0), or a value outside the primitive's domain (`ln` of a nonpositive number).
6. *What is it NOT?* It is not an update of the input. A tangent of 5.5 does not mean "move x₁ by 5.5". It is a rate.

**By hand, every step.** Derive each pair rule from the moving point. Let two rows carry `a(t)` and `b(t)` with `a(0)=a`, `a′(0)=α`, `b(0)=b`, `b′(0)=β`.

1. Addition: `(a+b)′(0) = a′(0) + b′(0) = α + β`. (Sum rule.) Pair: `(a+b, α+β)`.
2. Subtraction: `(a−b)′(0) = α − β`. (Sum rule with the constant multiple −1.) Pair: `(a−b, α−β)`.
3. Multiplication: `(a·b)′(0) = a′(0)·b(0) + a(0)·b′(0) = αb + aβ`. (Product rule, lesson 040.) Pair: `(ab, αb+aβ)`.
4. Logarithm, for a>0: `(ln a(t))′ at 0 = a′(0)/a(0) = α/a`. (Chain rule with `ln′(u)=1/u`.) Pair: `(ln a, α/a)`.
5. Sine: `(sin a(t))′ at 0 = cos(a(0))·a′(0) = α cos a`. (Chain rule with `sin′=cos`.) Pair: `(sin a, α cos a)`.
6. A constant c does not move with t, so its tangent is 0. Pair: `(c, 0)`.

Each rule uses only the four numbers a, α, b, β at hand. That is the property that lets a program apply them one row at a time.

**By hand, every step.** The forward table at (2,5) with seed `(ẋ₁, ẋ₂) = (1, 0)`: one row per elementary operation, primal and tangent side by side, computed top to bottom. This is the survey's Table 2.

| Row | Primal rule | Primal | Tangent rule (from steps 1 to 5) | Tangent |
|---|---|---|---|---|
| v-1 | x₁ | 2 | seed ẋ₁ | 1 |
| v0 | x₂ | 5 | seed ẋ₂ | 0 |
| v1 | ln v-1 | ln 2 ≈ 0.693147 | v̇-1 / v-1 = 1/2 | 0.5 |
| v2 | v-1 × v0 | 10 | v̇-1·v0 + v-1·v̇0 = 1·5 + 2·0 | 5 |
| v3 | sin v0 | sin 5 ≈ −0.958924 | v̇0 · cos v0 = 0 · cos 5 | 0 |
| v4 | v1 + v2 | 10.693147 | v̇1 + v̇2 = 0.5 + 5 | 5.5 |
| v5 | v4 − v3 | 11.652071 | v̇4 − v̇3 = 5.5 − 0 | 5.5 |

The same table, written as single steps with the rule named:

1. `v̇-1 = 1`, `v̇0 = 0`. (The seed: we ask for ∂/∂x₁, so x₁ moves at rate 1 and x₂ does not move.)
2. `v̇1 = v̇-1 / v-1 = 1/2`. (Rule 4 with α=1, a=2.)
3. `v̇2 = v̇-1·v0 + v-1·v̇0 = 1·5 + 2·0`. (Rule 3 with α=1, b=5, a=2, β=0.)
4. `= 5 + 0 = 5`.
5. `v̇3 = v̇0 · cos v0 = 0 · cos 5 = 0`. (Rule 5 with α=0. The value `cos 5` is never needed, because it is multiplied by zero.)
6. `v̇4 = v̇1 + v̇2 = 1/2 + 5 = 11/2`. (Rule 1.)
7. `v̇5 = v̇4 − v̇3 = 11/2 − 0 = 11/2`. (Rule 2.)
8. Result: `∂f/∂x₁ (2,5) = 11/2 = 5.5`, the same as Way 1 of the first step-by-step part.

Check by a different route: the seed `(0,1)` must give `2 − cos 5`. Rows: `v̇1 = 0/2 = 0`; `v̇2 = 0·5 + 2·1 = 2`; `v̇3 = 1·cos 5 = cos 5`; `v̇4 = 0 + 2 = 2`; `v̇5 = 2 − cos 5 ≈ 1.716338`. It matches Way 1's `x₁ − cos x₂` at (2,5).

**By hand, every step.** The correctness argument of the original text, slowed down.

- *What is to be shown:* after the forward pass, the tangent of the output row equals the derivative of `f(x + t d)` with respect to t at t=0 (the directional derivative of f at x along d).
- *What may be assumed:* (A) the seed tangents are the components of d; (B) each primitive is differentiable at the value it receives, and the value is inside its domain; (C) the trace is the same sequence of operations for all t near 0 (no branch flips).
- *The claim for every row i:* `v̇ᵢ = vᵢ′(0)`, where `vᵢ(t)` is row i's number when the input is `x + t d`.

1. Input rows: `v₋₁(t) = x₁ + t d₁`, so `v₋₁′(0) = d₁`, which is the seed. The same for `v₀`. (Assumption A.) The claim holds for the input rows.
2. Take a working row i and suppose the claim holds for every row above it. (Induction hypothesis: it is allowed because a row reads only earlier rows.)
3. Row i computes `vᵢ(t) = φ(vⱼ(t), vₖ(t))` for one primitive φ and earlier rows j, k. (Definition of the trace, using assumption C: the same φ is used for every t near 0.)
4. By the chain rule, `vᵢ′(0) = ∂φ/∂a · vⱼ′(0) + ∂φ/∂b · vₖ′(0)`, with the partials of φ taken at the primal values. (Chain rule; needs assumption B, differentiability of φ there.)
5. By the hypothesis of step 2, `vⱼ′(0) = v̇ⱼ` and `vₖ′(0) = v̇ₖ`. Substitute.
6. The right side is now exactly the pair rule of φ applied to the tangents `v̇ⱼ`, `v̇ₖ` (the rules derived above are this formula for each φ). So `vᵢ′(0) = v̇ᵢ`.
7. By induction over the rows in order, the claim holds for every row, including the output.

For a unary primitive, row i is `vᵢ(t) = φ(vⱼ(t))`. Step 4 becomes `vᵢ′(0) = φ′(vⱼ(0))·vⱼ′(0)`; substituting the induction hypothesis gives `φ′(vⱼ(0))·v̇ⱼ`, its pair rule. For ln this is `v̇ⱼ/vⱼ` (with vⱼ>0); for sin it is `cos(vⱼ)·v̇ⱼ`. A constant row has derivative and tangent zero. Thus the induction covers unary and constant rows as well as binary rows.

Where each assumption is used: A in step 1; C in step 3 (with a branch that flips near t=0, the function of t is not the same composition and step 4 does not apply); B in step 4. The section "AD differentiates modeled operations along an execution" shows what happens when B or C fails.

**In Python, line by line.** The pair rules as five small functions, re-typed from [recreate.py](recreate.py) without its input validation, and the full forward table for both basis seeds.

<!-- run:DOC01-10 -->
```python
import math


# Pair arithmetic, re-typed from recreate.py (d_add, d_sub, d_mul, d_log, d_sin) without validation.
def d_add(p, q):
    (a, da), (b, db) = p, q
    return (a + b, da + db)


def d_sub(p, q):
    (a, da), (b, db) = p, q
    return (a - b, da - db)


def d_mul(p, q):
    (a, da), (b, db) = p, q
    return (a * b, da * b + a * db)          # product rule


def d_log(p):
    a, da = p
    if a <= 0:
        raise ValueError("real logarithm requires a positive primal")
    return (math.log(a), da / a)


def d_sin(p):
    a, da = p
    return (math.sin(a), math.cos(a) * da)


def forward_table(point, direction):
    rows = {"v-1": (point[0], direction[0]), "v0": (point[1], direction[1])}
    rows["v1"] = d_log(rows["v-1"])
    rows["v2"] = d_mul(rows["v-1"], rows["v0"])
    rows["v3"] = d_sin(rows["v0"])
    rows["v4"] = d_add(rows["v1"], rows["v2"])
    rows["v5"] = d_sub(rows["v4"], rows["v3"])
    return rows


for direction in [(1.0, 0.0), (0.0, 1.0)]:
    print("seed (x1dot, x2dot) =", direction)
    for label, (primal, tangent) in forward_table((2.0, 5.0), direction).items():
        print(f"   {label:>3}: primal {primal:20.15f}   tangent {tangent:19.15f}")
```

<!-- out:DOC01-10 -->
```text
seed (x1dot, x2dot) = (1.0, 0.0)
   v-1: primal    2.000000000000000   tangent   1.000000000000000
    v0: primal    5.000000000000000   tangent   0.000000000000000
    v1: primal    0.693147180559945   tangent   0.500000000000000
    v2: primal   10.000000000000000   tangent   5.000000000000000
    v3: primal   -0.958924274663138   tangent   0.000000000000000
    v4: primal   10.693147180559945   tangent   5.500000000000000
    v5: primal   11.652071455223084   tangent   5.500000000000000
seed (x1dot, x2dot) = (0.0, 1.0)
   v-1: primal    2.000000000000000   tangent   0.000000000000000
    v0: primal    5.000000000000000   tangent   1.000000000000000
    v1: primal    0.693147180559945   tangent   0.000000000000000
    v2: primal   10.000000000000000   tangent   2.000000000000000
    v3: primal   -0.958924274663138   tangent   0.283662185463226
    v4: primal   10.693147180559945   tangent   2.000000000000000
    v5: primal   11.652071455223084   tangent   1.716337814536774
```

- Lines 5 to 7, `d_add`: the parameters `p` and `q` are pairs. Line 6 unpacks both at once: `a, da` from p and `b, db` from q. Say: "a, d a and b, d b are unpacked from p and q." Line 7 returns a new pair; nothing is modified.
- Lines 15 to 17, `d_mul`: the second slot is `da * b + a * db`, the product rule, rule 3. Say: "d a times b plus a times d b."
- Lines 20 to 24, `d_log`: refuses a nonpositive primal with `ValueError`, because the real logarithm is not defined there; otherwise returns `(ln a, da / a)`, rule 4.
- Lines 27 to 29, `d_sin`: `(sin a, cos(a) * da)`, rule 5.
- Lines 32 to 39, `forward_table`: a dictionary `rows` from label to pair. Line 33 seeds the inputs: x₁'s pair is `(2.0, direction[0])`. Each later line is one row of Table 2, in order, reading only rows already in the dictionary.
- Lines 42 to 45: run both basis seeds and print each row.
- Output, first block: the tangent column reads 1, 0, 0.5, 5, 0, 5.5, 5.5: the table above. Second block: 0, 1, 0, 2, 0.283662…, 2, 1.716337…: the check by a different route. The primal column is identical in both blocks: the seed changes the question, not the point.

**In Python, line by line.** The five pair rules derived by a second route: SymPy differentiates each primitive along the moving point `a + αt`, `b + βt` and sets t=0.

<!-- run:DOC01-11 -->
```python
import sympy as sp

t, a, b, alpha, beta = sp.symbols("t a b alpha beta", real=True)
A = a + alpha * t          # a path through a with velocity alpha
B = b + beta * t           # a path through b with velocity beta

rules = {
    "add": A + B,
    "sub": A - B,
    "mul": A * B,
    "ln":  sp.log(A),
    "sin": sp.sin(A),
}
for name, expr in rules.items():
    value = expr.subs(t, 0)
    tangent = sp.simplify(sp.diff(expr, t).subs(t, 0))
    print(f"{name:>3}: value {str(value):<10} tangent {tangent}")
```

<!-- out:DOC01-11 -->
```text
add: value a + b      tangent alpha + beta
sub: value a - b      tangent alpha - beta
mul: value a*b        tangent a*beta + alpha*b
 ln: value log(a)     tangent alpha/a
sin: value sin(a)     tangent alpha*cos(a)
```

- Line 3: five symbols. `real=True` tells SymPy they are real numbers.
- Lines 4 and 5: the moving points. At t=0 they are a and b; their rates of change are α and β.
- Lines 7 to 13: each primitive applied to the moving points.
- Line 15: the primal is the expression at t=0.
- Line 16: the tangent is the derivative with respect to t, at t=0, simplified.
- Output: the five tangent formulas are exactly the second slots of the original text's table: `alpha + beta`, `alpha - beta`, `a*beta + alpha*b`, `alpha/a`, `alpha*cos(a)`.

**Picture.**

![The forward table at (2,5) with seed (1,0), drawn as a grid: seven rows v−1 to v5; columns for the primal rule, the primal value, the tangent rule and the tangent value. A thick downward arrow on the left says computed top to bottom, primal and tangent in lockstep. The tangent cells read 1, 0, 0.5, 5, 0, 5.5, 5.5; the final cell 5.5 = ∂f/∂x1 is outlined.](../../figures/DOC01_forward_table.png)

**Moving picture.** [A derivative travels with the values](../../viz/pages/DOC01_dual_numbers_forward_mode.html) Follow the seven-row trace at (2,5) with seed (1,0), then compare its derivative 5.5 with a secant on the slice that holds the second input at 5. Each box receives its value before its derivative part. Open the file in a browser (double-click it; it needs no server and no internet). It has 8 steps with a line to say aloud at each, a trace slider, a secant-distance slider and a switch to subtract the tangent, 2 questions to answer before you look, and a Python program that prints the same numbers. Compute the product row’s value and tangent by hand first.

Read the picture row by row from the top. In each row, the left half (primal rule and value) is the ordinary computation; the right half (tangent rule and value) is computed in the same step, from the same row's inputs. Look at the row v3: its tangent is 0 because the seed gave x₂ the tangent 0, so the sine row does not move when only x₁ moves. Look at the last row: its outlined tangent, 5.5, is the answer. Conclude: forward mode is the ordinary program with one extra number carried beside every value, and one pass answers one directional question.

**Common mistake.** Writing the tangent of a product as the product of the tangents.

<!-- run:DOC01-12 -->
```python
import math


def d_mul_wrong(p, q):
    (a, da), (b, db) = p, q
    return (a * b, da * db)                  # BUG: "derivative of a product = product of derivatives"


def d_mul(p, q):
    (a, da), (b, db) = p, q
    return (a * b, da * b + a * db)


x1, x2 = (2.0, 1.0), (5.0, 0.0)              # seed (1, 0)
for name, mul in [("wrong", d_mul_wrong), ("right", d_mul)]:
    v1 = (math.log(x1[0]), x1[1] / x1[0])
    v2 = mul(x1, x2)
    v3 = (math.sin(x2[0]), math.cos(x2[0]) * x2[1])
    v5_tangent = v1[1] + v2[1] - v3[1]
    print(f"{name}: v2 = {v2}, final tangent = {v5_tangent}")
print("tuple + tuple is concatenation:", (2.0, 1.0) + (3.0, 0.0))
```

<!-- out:DOC01-12 -->
```text
wrong: v2 = (10.0, 0.0), final tangent = 0.5
right: v2 = (10.0, 5.0), final tangent = 5.5
tuple + tuple is concatenation: (2.0, 1.0, 3.0, 0.0)
```

If classes are new to you, first read [page 000, “A class of your own, as far as the layer uses one”](../../references/000_python_for_the_step_by_step_layer.md#step-by-step-a-class-of-your-own-as-far-as-the-layer-uses-one).

The wrong rule gives the product row the tangent `1·0 = 0`, so the final tangent is 0.5 (only the logarithm's contribution) instead of 5.5. The primal column is still right, so a test that checks only values passes. How to notice: check one row by hand (row v2 should have tangent `1·5 + 2·0 = 5`), or compare the final tangent with a central difference. The repair: the product rule has two terms, one per factor, `da * b + a * db`. The last line of the output shows the other trap the original text warns about: `+` on two Python tuples joins them into a four-item tuple; it does not add pairs. Pair addition needs a function such as `d_add`, or a class with its own `+` (next section).

**Why a researcher cares.** One forward pass gives a Jacobian-vector product: the response of every output to one chosen input direction. PyTorch exposes it as `torch.func.jvp`, used in the section "JVPs and VJPs answer different questions" below. [Lesson 046, section "Forward products propagate a chosen input change"](../../lessons/05_calculus/046_multivariable_chain_rule_and_reverse_mode.md) is the matrix view of the same table. The research trap: forward mode gives one direction per pass, so using it for the gradient of a loss with a million parameters needs a million passes; the section "Count work and storage under an explicit model" counts this.

## Dual numbers explain the pair algebra

Introduce a formal symbol ε satisfying ε²=0 while ε itself is not zero. Write the pair `(a,α)` as `a+αε`. Equality means equality of both coefficients. Define addition componentwise and multiply by ordinary expansion followed by the rule ε²=0:

`(a+αε)(b+βε)=ab+(aβ+αb)ε+αβε²=ab+(aβ+αb)ε`.

The coefficient of ε is exactly the product's forward tangent. These objects are **dual numbers**. ε is a nonzero element whose square vanishes, called a nilpotent element. It is not a tiny real number: no nonzero real number squares to zero. You do not choose ε=10⁻⁵, compare it with zero using the real-number order, or decrease it until an answer stabilizes.

For a≠0, direct multiplication verifies

`(a+αε)⁻¹=1/a−(α/a²)ε`.

The constant coefficient becomes one and the ε coefficient cancels. In contrast, ε has no reciprocal: multiplying ε by any dual number produces zero constant coefficient and therefore cannot produce one. Dual arithmetic is not a field like the real numbers.

For a differentiable real primitive φ, define its lift by

`φ_dual(a+αε)=φ(a)+φ′(a)αε`.

This is a definition extending φ to pairs using its first derivative. It is not a claim that a finite real Taylor remainder has literally disappeared, and it does not require an infinite Taylor series. Composition preserves the rule: applying a lifted inner function and then a lifted outer function multiplies their first derivatives, exactly as the chain rule requires.

One ε coefficient stores one direction. With input `(x₁+d₁ε,x₂+d₂ε)`, the output coefficient is `∂f/∂x₁ d₁+∂f/∂x₂ d₂`. To obtain separate partial derivatives with scalar pairs, seed separate basis directions. Packing many tangent coordinates into larger structures is possible, but increases arithmetic and storage; it is additional work, not a free consequence of the one-direction representation.

### Step by step: dual numbers, by hand and as a small Python class

**A definition for the text above.** A field is a number system with the usual addition and multiplication laws in which every nonzero element has a multiplicative inverse. The real numbers form a field. Dual numbers do not: ε is nonzero, but `ε(c + dε) = cε` has constant coefficient zero for every c and d, so it cannot equal 1. Task C below checks each step.

This part reads the survey's Section 3.1.1, multiplies dual numbers by hand, checks an inverse, applies the lift rule (the survey's Eq. 5) to the whole example function, writes dual numbers as a Python class of about thirty lines, and finds the same object inside PyTorch.

**Say it aloud.** The survey (Section 3.1.1, printed page 11) defines dual numbers as "truncated Taylor series of the form v + v̇ε", where "ε is a nilpotent number such that ε² = 0 and ε ≠ 0".

- Read `v + v̇ε` as "v plus v dot epsilon". `v` is the primal, `v̇` the tangent, and `ε` (the Greek letter epsilon) a new symbol.
- Read `ε² = 0 and ε ≠ 0` as "epsilon squared is zero, and epsilon is not zero". **Nilpotent** means "some power of it is zero"; here the second power already is.
- Read "truncated Taylor series" as "the first two terms of a Taylor expansion, with everything from the square onward cut off". Lesson 042 wrote `φ(a+h) = φ(a) + φ′(a)h + (terms with h², h³, …)`. Put ε in place of h: every term with ε² or a higher power is zero by definition.
- The survey's Eq. (5): `f(v + v̇ε) = f(v) + f′(v)v̇ε`. Symbol by symbol: "f of the quantity v plus v dot epsilon equals f of v, plus f prime of v times v dot epsilon." By meaning: "to apply a function to a dual number, apply it to the primal, and multiply the tangent by the function's derivative at the primal."
- How not to say it: "epsilon is a very small number". It is not a number on the real line at all. The original text explains why: no nonzero real number squares to zero.

**How to think about it.**

1. *What kind of object is a dual number?* A pair of real numbers `(a, b)`, written `a + bε` to make the arithmetic look familiar. The survey's footnote 11 makes the same comparison with complex numbers: `x + yi` is stored "as a pair in memory (x, y)".
2. *What are the operations?* Addition slot by slot; multiplication by expanding and deleting `ε²`. Everything else (division, functions) follows from these and Eq. (5).
3. *Why does it carry a derivative?* Multiplication of dual numbers reproduces the product rule in the ε slot, and Eq. (5) reproduces the chain rule. So the ε slot of any composition of supported operations is the derivative of that composition.
4. *What is fixed?* The rule `ε² = 0`. There is nothing to choose: no step size, no tolerance.
5. *What would break it?* A primitive whose derivative is not supplied (the lift needs `φ′`), a primal outside the primitive's domain, or a branch that compares dual numbers (which slot should `<` compare?).
6. *What is it NOT?* It is not a field: ε has no reciprocal (the original text's argument, slowed down below). And one ε slot is one direction: it is forward mode, not a gradient in one pass.

**By hand, every step.** Task A: products from our trace.

1. `(2 + 1ε)(5 + 0ε) = 2·5 + 2·0ε + 1ε·5 + 1ε·0ε`. (Expand: distributive law, four products.)
2. `= 10 + 0ε + 5ε + 0·ε²`. (Multiply the numbers.)
3. `= 10 + 5ε`. (ε² = 0; collect the ε terms.) This is row v2 of the forward table with seed (1,0): primal 10, tangent 5.
4. `(2 + ε)(2 + ε) = 4 + 2ε + 2ε + ε² = 4 + 4ε`. The ε coefficient 4 is the derivative of `x²` at 2, which is `2·2 = 4`.

Task B: an inverse. Show that `(2 + ε)⁻¹ = 1/2 − (1/4)ε`, using the original text's formula `(a + αε)⁻¹ = 1/a − (α/a²)ε` with a=2, α=1.

1. Multiply: `(2 + ε)(1/2 − ε/4) = 2·(1/2) − 2·(ε/4) + ε·(1/2) − ε·(ε/4)`. (Distributive law.)
2. `= 1 − ε/2 + ε/2 − ε²/4`. (Multiply.)
3. `= 1 + 0ε − 0 = 1`. (The ε terms cancel; ε² = 0.)
4. The product is 1, so `1/2 − ε/4` is the reciprocal of `2 + ε`. Its ε coefficient, −1/4, is the derivative of `1/x` at 2: `−1/x² = −1/4`.

Task C: ε has no reciprocal. What is to be shown: no dual number `c + dε` satisfies `ε(c + dε) = 1`.

1. `ε(c + dε) = cε + dε²`. (Distributive law.)
2. `= 0 + cε`. (ε² = 0.)
3. The primal slot of the product is 0 for every choice of c and d.
4. The number 1 is `1 + 0ε`, whose primal slot is 1. Two dual numbers are equal only when both slots are equal, and 0 ≠ 1.
5. So no reciprocal exists. In the real numbers every nonzero number has a reciprocal; the dual numbers lose that property, which is what "not a field" means.

Task D: the whole example function in dual arithmetic, seed (1,0): put `x₁ = 2 + 1ε`, `x₂ = 5 + 0ε`.

1. `ln(2 + 1ε) = ln 2 + (1/2)·1ε`. (Eq. 5 with `f = ln`, `f′(2) = 1/2`, `v̇ = 1`.)
2. `(2 + ε)(5 + 0ε) = 10 + 5ε`. (Task A.)
3. `sin(5 + 0ε) = sin 5 + cos 5 · 0ε = sin 5`. (Eq. 5 with `f = sin`, `v̇ = 0`.)
4. Add and subtract slot by slot: primal `ln 2 + 10 − sin 5 ≈ 11.652071`; ε slot `1/2 + 5 − 0 = 11/2`.
5. So `f(2 + ε, 5) = 11.652071… + 5.5ε`. The survey's recipe (Section 3.1.1): the derivative is the "epsilon-coefficient" of the dual version of f applied to `v + 1ε`.

Task E: the chain rule through two lifts. Compute `sin(ln(2 + ε))`.

1. Inner: `ln(2 + ε) = ln 2 + (1/2)ε`. (Eq. 5.)
2. Outer, applied to the dual number `ln 2 + (1/2)ε`: `sin(ln 2 + (1/2)ε) = sin(ln 2) + cos(ln 2)·(1/2)ε`. (Eq. 5 with v = ln 2 and v̇ = 1/2.)
3. The ε coefficient is `cos(ln 2)/2`. The chain rule by hand gives `d/dx sin(ln x) = cos(ln x)·(1/x)`, which at x=2 is `cos(ln 2)/2`. The same. This is the survey's composition line `f(g(v + v̇ε)) = f(g(v)) + f′(g(v))g′(v)v̇ε`.

**In Python, line by line.** A **class** is a user-defined type: it says what data each object of the type holds and what the operators do to it. Lesson 046's step-by-step layer built a `Value` class the same way; here is a `Dual` class. Python calls special methods for operators: `a + b` runs `a.__add__(b)`, `a * b` runs `a.__mul__(b)`, and `print(a)` uses `a.__repr__()`. Writing those methods for our class is called **operator overloading**: giving `+` and `*` a new meaning for a new type, which the survey's Section 5.3 names as "the most straightforward way of implementing AD".

<!-- run:DOC01-13 -->
```python
import math
from fractions import Fraction


class Dual:
    """A dual number a + b*eps with eps*eps = 0. 'a' is the primal, 'b' the tangent."""

    def __init__(self, a, b=0):
        self.a = a
        self.b = b

    def __repr__(self):
        return f"{self.a} + {self.b}ε"

    def __add__(self, other):
        other = other if isinstance(other, Dual) else Dual(other)
        return Dual(self.a + other.a, self.b + other.b)

    def __sub__(self, other):
        other = other if isinstance(other, Dual) else Dual(other)
        return Dual(self.a - other.a, self.b - other.b)

    def __mul__(self, other):
        other = other if isinstance(other, Dual) else Dual(other)
        # (a + b eps)(c + d eps) = ac + (ad + bc) eps + bd eps^2, and eps^2 = 0
        return Dual(self.a * other.a, self.a * other.b + self.b * other.a)

    __radd__ = __add__
    __rmul__ = __mul__

    def __rsub__(self, other):
        return Dual(other) - self


def log(x):
    return Dual(math.log(x.a), x.b / x.a)          # phi(a) + phi'(a) b eps with phi = ln


def sin(x):
    return Dual(math.sin(x.a), math.cos(x.a) * x.b)


eps = Dual(0, 1)
print("eps * eps          =", eps * eps)
print("(2+eps)(5+0eps)    =", Dual(2, 1) * Dual(5, 0))
print("(2+eps)(2+eps)     =", Dual(2, 1) * Dual(2, 1))
inv = Dual(Fraction(1, 2), Fraction(-1, 4))
print("(2+eps)(1/2-eps/4) =", Dual(Fraction(2), Fraction(1)) * inv)


def f(x1, x2):
    return log(x1) + x1 * x2 - sin(x2)


print("f(2+1eps, 5+0eps)  =", f(Dual(2.0, 1.0), Dual(5.0, 0.0)))
print("f(2+0eps, 5+1eps)  =", f(Dual(2.0, 0.0), Dual(5.0, 1.0)))
print("sin(ln(2+eps))     =", sin(log(Dual(2.0, 1.0))))
print("cos(ln 2)/2        =", math.cos(math.log(2.0)) / 2)
```

<!-- out:DOC01-13 -->
```text
eps * eps          = 0 + 0ε
(2+eps)(5+0eps)    = 10 + 5ε
(2+eps)(2+eps)     = 4 + 4ε
(2+eps)(1/2-eps/4) = 1 + 0ε
f(2+1eps, 5+0eps)  = 11.652071455223084 + 5.5ε
f(2+0eps, 5+1eps)  = 11.652071455223084 + 1.7163378145367738ε
sin(ln(2+eps))     = 0.6389612763136348 + 0.38461945068198605ε
cos(ln 2)/2        = 0.38461945068198605
```

- Line 5, `class Dual:`: starts the definition of a new type named `Dual`. Everything indented below belongs to it.
- Line 6: a docstring, a description for readers.
- Lines 8 to 10, `__init__`: runs when you write `Dual(2, 1)`. `self` is the new object being built; `self.a = a` stores the primal on it and `self.b = b` the tangent. `b=0` is a default: `Dual(5)` means `5 + 0ε`, a constant. Say: "init stores a as the primal and b as the tangent."
- Lines 12 and 13, `__repr__`: the text Python prints for a Dual, such as `10 + 5ε`.
- Lines 15 to 17, `__add__`: runs for `self + other`. `isinstance(other, Dual)` on line 16 tests whether `other` is already a Dual object (including a subclass). The conditional expression keeps it if true; otherwise `Dual(other)` wraps the plain number as `other + 0ε`, so that `x + 1` works. Line 17 adds slot by slot and returns a new Dual.
- Lines 23 to 26, `__mul__`: the dual product. Line 26 is Task A's rule: primal `a·c`, tangent `a·d + b·c`. The `b·d ε²` term is never computed, because it is zero.
- Lines 28 and 29: `__radd__` and `__rmul__` run when the plain number is on the left, as in `1 + x` or `3 * x`. Python first tries `int.__add__`, which does not know `Dual`, and then asks the right operand. Addition and multiplication do not depend on order here, so the same methods serve.
- Lines 31 and 32, `__rsub__`: `5 - x` must be `Dual(5) - x`, not `x - 5`; subtraction depends on order.
- Lines 35 to 40: `log` and `sin` for dual numbers, each one line of Eq. (5): primal `φ(a)`, tangent `φ′(a)·b`.
- Line 43: `eps` is the dual number `0 + 1ε`. The first output line shows `eps * eps = 0 + 0ε`: the defining rule, computed.
- Lines 45 to 48: Task A and Task B. With `Fraction` inputs, the inverse check prints exactly `1 + 0ε`.
- Lines 51 and 52: `f` is written exactly like the math. Nothing in it mentions derivatives. Because its arguments are Dual objects, every `+`, `*`, `-`, `log` and `sin` inside runs the dual version.
- Lines 55 and 56: seed (1,0) gives `11.652071455223084 + 5.5ε`; seed (0,1) gives `… + 1.7163378145367738ε`. These are the two partial derivatives, one per run.
- Lines 57 and 58: Task E. The ε slot of `sin(ln(2+ε))` equals `cos(ln 2)/2` to every printed digit.

**In Python, line by line.** PyTorch has the same object. Its forward-mode API (`torch.autograd.forward_ad`) attaches a tangent to a tensor; the PyTorch documentation calls the result a "dual tensor".

<!-- run:DOC01-14 -->
```python
import warnings

warnings.filterwarnings("ignore", category=FutureWarning)

import torch
import torch.autograd.forward_ad as fwAD

primal = torch.tensor([2.0, 5.0], dtype=torch.float64)
tangent = torch.tensor([1.0, 0.0], dtype=torch.float64)
with fwAD.dual_level():
    x = fwAD.make_dual(primal, tangent)
    y = torch.log(x[0]) + x[0] * x[1] - torch.sin(x[1])
    value, dot = fwAD.unpack_dual(y)
print("value  :", repr(value.item()))
print("tangent:", repr(dot.item()))
```

<!-- out:DOC01-14 -->
```text
value  : 11.652071455223084
tangent: 5.5
```

- Lines 1 to 3: silence a deprecation notice that this PyTorch build prints on standard error when the forward-mode module loads. It is unrelated to the calculation.
- Line 6: import the forward-mode module under the short name `fwAD`.
- Lines 8 and 9: the primal (2,5) and the seed (1,0).
- Line 10: `with fwAD.dual_level():` opens a block inside which dual tensors exist. Say: "with a dual level open".
- Line 11: `make_dual` pairs the primal with its tangent: the tensor version of `Dual(2.0, 1.0)` and `Dual(5.0, 0.0)` together.
- Line 12: the same formula; PyTorch's operations carry the tangent along, as our class did.
- Line 13: `unpack_dual` splits the result into its two slots.
- Output: `11.652071455223084` and `5.5`, the same as our class's `f(2+1eps, 5+0eps)`.

**Picture.**

![Two panels. Left: the curve g(x1) = f(x1, 5) for x1 from 1 to 3.2 with the point (2, 11.652) marked, the tangent line of slope 5.5 and a dashed secant through x1 = 2 and 2.8 of slope 5.421; at this scale the three almost coincide. Right: the same three after subtracting the tangent line: the tangent becomes the horizontal line 0, the curve becomes a hump that touches 0 at x1 = 2 with zero slope, and the secant becomes a line of slope −0.079 that crosses 0 at x1 = 2.](../../figures/DOC01_dual_tangent.png)

**By hand, every step.** The secant joins x₁=2 to x₁=2.8 with x₂ fixed at 5.

1. Its horizontal separation is `2.8−2 = 0.8`.
2. Subtract the function values: `f(2.8,5)−f(2,5) = ln(2.8)−ln(2)+5(2.8−2)`; the sine terms cancel.
3. Use the logarithm quotient rule and divide by 0.8: `s = 5 + ln(2.8/2)/0.8 ≈ 5.420590295776516` (15 decimal places).
4. Subtract the tangent slope: `s−5.5 ≈ −0.079409704223484` (15 decimal places). To three decimal places the two slopes are 5.421 and −0.079, as labelled in the figure.

Left panel first: the marked point is the primal slot, `f(2,5) = 11.652…`, and the solid line through it has the slope stored in the ε slot, 5.5. At this scale the curve, the tangent and the secant look the same, because the term `5x₁` dominates. The right panel subtracts the tangent line from everything, which magnifies the differences: the curve now touches zero at x₁ = 2 and is flat there (it agrees with the tangent to first order), while the secant crosses zero with slope `s−5.5 ≈ −0.079` (three decimal places), calculated above before rounding. The square marks the secant's second point, 0.8 to the right. Conclude: the dual number gives the slope of the tangent itself, with no second point and no distance in the calculation; a finite difference gives the slope of a secant, whose error depends on how far away the second point is.

**Common mistake.** Forgetting the reflected methods `__radd__` and `__rmul__`. Then `x * 3 + 1` works and `1 + 3 * x` fails, although they are the same number.

<!-- run:DOC01-15 -->
```python
class Dual:
    def __init__(self, a, b=0):
        self.a, self.b = a, b

    def __repr__(self):
        return f"{self.a} + {self.b}ε"

    def __add__(self, other):
        other = other if isinstance(other, Dual) else Dual(other)
        return Dual(self.a + other.a, self.b + other.b)

    def __mul__(self, other):
        other = other if isinstance(other, Dual) else Dual(other)
        return Dual(self.a * other.a, self.a * other.b + self.b * other.a)


x = Dual(2.0, 1.0)
print("x * 3 + 1 =", x * 3 + 1)
try:
    print(1 + 3 * x)
except TypeError as e:
    print(type(e).__name__ + ":", e)

Dual.__radd__ = Dual.__add__
Dual.__rmul__ = Dual.__mul__
print("after adding __radd__ and __rmul__: 1 + 3 * x =", 1 + 3 * x)
```

<!-- out:DOC01-15 -->
```text
x * 3 + 1 = 7.0 + 3.0ε
TypeError: unsupported operand type(s) for *: 'int' and 'Dual'
after adding __radd__ and __rmul__: 1 + 3 * x = 7.0 + 3.0ε
```

The error names the operator and the two types: `*` between an `int` on the left and a `Dual` on the right. Python tried `int.__mul__(3, x)`, which returned "not implemented" because integers do not know dual numbers, then looked for `Dual.__rmul__`, found none, and raised `TypeError`. How to notice: the message `unsupported operand type(s)` with your class on the right. The repair: define `__radd__`, `__rmul__` and `__rsub__` (the last one must reverse the order, as in DOC01-13). This trap is common in real code because formulas such as `1 + x` and `2 * x` put the constant first.

**Why a researcher cares.** Dual numbers are how forward mode is implemented: `torch.autograd.forward_ad` above, and `torch.func.jvp`, whose name, its documentation says, stands "for the Jacobian-vector product". Writing your own `Dual` class is the fastest way to test a derivative rule you are unsure of (for a new activation function, say) against PyTorch: if the two ε slots disagree, first compare the point, seed, precision and arithmetic grouping, then check the gap against a numerical allowance justified before running. Correct rules can round differently: for the reciprocal at 10 with seed 1, `−1/(10.0**2)` gives `−0.01`, while PyTorch’s `jvp` gives `−0.010000000000000002`. Both approximate −1/100; their gap is approximately 1.735×10⁻¹⁸ (four significant digits). The research trap is the one the original text names: treating ε as a small step. A dual number has no step-size error to tune, so if a dual result disagrees with a finite difference, the first suspect is the finite difference or a wrong primitive rule, not ε.

## Trace a direction before running the code

Seed `(dot_x₁,dot_x₂)=(1,0)` at (2,5). The tangent sequence is

```text
dot_v1 = 1/2
dot_v2 = 1×5 + 2×0 = 5
dot_v3 = cos(5)×0 = 0
dot_v4 = 1/2 + 5 = 11/2
dot_v5 = 11/2 − 0 = 11/2.
```

This obtains one partial derivative. Seeding (0,1) instead gives intermediate tangents zero, two, cos 5, two, and finally 2−cos 5. The primals remain the same: the direction changes the derivative request, not the point at which the function is evaluated.

For the recreation's mixed direction (2,−3), the output tangent is

`(11/2)2+(2−cos 5)(−3)=5+3cos 5`.

It is approximately 5.850986556389679. Its direction has length √13. Therefore this is response per unit of the path parameter t, not per unit Euclidean distance. A unit-distance derivative in the same orientation would divide both the direction and its response by √13.

### Step by step: one seed, one direction, one number

This part reads the survey's statement about directional derivatives, fills the forward table for the mixed direction (2,−3) by hand, shows that a tangent depends linearly on the seed, separates "per unit of t" from "per unit of distance", and compares every digit with `torch.func.jvp`.

**Say it aloud.** The survey (Section 3.1, printed page 10) says that for `f: ℝⁿ→ℝ` we "can obtain the directional derivative along a given vector r as a linear combination of the partial derivatives"

`∇f · r`

"by starting the AD computation with the values ẋ = r".

- Symbol by symbol: "nabla f dot r", or "the gradient of f dot r". `∇` is read "nabla" or "del"; `∇f` is the gradient, the vector of partial derivatives; `·` is the dot product of lesson 022; `r` is the direction (this tutorial calls it d); `ẋ = r` means "set the input tangents to the components of r".
- By meaning: "the rate of change of f per unit of t along the path x(t) = x + t r is the sum of each partial derivative times the corresponding component of r. The input moves at speed norm r: one copy of r per unit of t. For two inputs, the sum has two terms."
- How not to say it: "the slope of f in the direction r" without saying "per unit of t". If r is not a unit vector, the number is not a slope per unit distance.

**How to think about it.**

1. *What kind of object is the result?* One number per output. For our scalar f, one number.
2. *What does the seed choose?* The path `x(t) = (2,5) + t·(2,−3)`. At t=1 the input has moved to (4,2); the tangent says how fast f changes at t=0 along that path.
3. *Is the answer linear in the seed?* Yes. Every pair rule is linear in the tangents (rules 1 to 5 multiply tangents by numbers that depend only on primals, and add them). So the tangent for `2·e₁ − 3·e₂` equals 2 times the tangent for e₁ minus 3 times the tangent for e₂, in every row, not only the last.
4. *What is fixed?* The point and every primal. Only the tangent column changes with the seed.
5. *What is the smallest example?* The basis seeds e₁=(1,0) and e₂=(0,1), which give the two partial derivatives.
6. *What is it NOT?* One mixed tangent does not give both partials: one equation `2a − 3b = 5.851` has many solutions (a, b).

**By hand, every step.** Seed `(ẋ₁, ẋ₂) = (2, −3)` at (2,5). Primals as before.

1. `v̇-1 = 2`, `v̇0 = −3`. (Seed.)
2. `v̇1 = v̇-1 / v-1 = 2/2 = 1`. (Logarithm rule.)
3. `v̇2 = v̇-1·v0 + v-1·v̇0 = 2·5 + 2·(−3)`. (Product rule.)
4. `= 10 − 6 = 4`.
5. `v̇3 = v̇0 · cos v0 = −3 cos 5 ≈ −0.850986556`. (Sine rule; the result is rounded to nine decimal places after multiplying the unrounded cosine.)
6. `v̇4 = v̇1 + v̇2 = 1 + 4 = 5`. (Sum rule.)
7. `v̇5 = v̇4 − v̇3 = 5 − (−3 cos 5) = 5 + 3 cos 5`. (Difference rule; minus a negative is plus.)
8. `≈ 5 + 0.850986556 = 5.850986556`.

Check by a different route: `∇f · d = (11/2)·2 + (2 − cos 5)·(−3)`.

1. `(11/2)·2 = 11`.
2. `(2 − cos 5)·(−3) = −6 + 3 cos 5`. (Distributive law.)
3. Sum: `11 − 6 + 3 cos 5 = 5 + 3 cos 5`. The same expression as step 7.

Per unit distance: the direction (2,−3) has length `√(2² + (−3)²) = √(4+9) = √13 ≈ 3.6056`. Moving one unit of t moves the input √13 units of distance. So the change per unit distance is `(5 + 3 cos 5)/√13 ≈ 5.850987/3.605551 ≈ 1.622772`.

**In Python, line by line.** The forward table for the mixed seed, row by row, next to 2×(e₁ table) − 3×(e₂ table).

<!-- run:DOC01-16 -->
```python
import math


class Dual:
    def __init__(self, a, b=0.0):
        self.a, self.b = a, b

    def __add__(self, o):
        return Dual(self.a + o.a, self.b + o.b)

    def __sub__(self, o):
        return Dual(self.a - o.a, self.b - o.b)

    def __mul__(self, o):
        return Dual(self.a * o.a, self.a * o.b + self.b * o.a)


def log(x):
    return Dual(math.log(x.a), x.b / x.a)


def sin(x):
    return Dual(math.sin(x.a), math.cos(x.a) * x.b)


def trace(d1, d2):
    """Every row of the forward trace at (2, 5) for the seed (d1, d2): (label, primal, tangent)."""
    vm1, v0 = Dual(2.0, d1), Dual(5.0, d2)
    v1 = log(vm1)
    v2 = vm1 * v0
    v3 = sin(v0)
    v4 = v1 + v2
    v5 = v4 - v3
    return [("v-1", vm1), ("v0", v0), ("v1", v1), ("v2", v2), ("v3", v3), ("v4", v4), ("v5", v5)]


e1, e2, mixed = trace(1.0, 0.0), trace(0.0, 1.0), trace(2.0, -3.0)
print("row   tangent (2,-3)        2*(seed e1) - 3*(seed e2)")
for (label, m), (_, a), (_, b) in zip(mixed, e1, e2):
    print(f"{label:>3}  {m.b:20.15f}  {2 * a.b - 3 * b.b:20.15f}")
print("5 + 3 cos 5          =", 5 + 3 * math.cos(5))
print("per unit distance    =", mixed[-1][1].b / math.sqrt(13), " (divide by sqrt(13) =", math.sqrt(13), ")")
```

<!-- out:DOC01-16 -->
```text
row   tangent (2,-3)        2*(seed e1) - 3*(seed e2)
v-1     2.000000000000000     2.000000000000000
 v0    -3.000000000000000    -3.000000000000000
 v1     1.000000000000000     1.000000000000000
 v2     4.000000000000000     4.000000000000000
 v3    -0.850986556389679    -0.850986556389679
 v4     5.000000000000000     5.000000000000000
 v5     5.850986556389679     5.850986556389678
5 + 3 cos 5          = 5.850986556389679
per unit distance    = 1.6227716954702665  (divide by sqrt(13) = 3.605551275463989 )
```

- Lines 4 to 23: a shorter `Dual` class and the two lifted functions (only what this snippet needs: both operands are always Dual here, so no conversion of plain numbers).
- Lines 26 to 34, `trace`: one line per row of Table 2, returning every row so that we can print the whole tangent column, not only the answer. `vm1` is the legal Python name for the survey's v-1.
- Line 37: three forward passes: the two basis seeds and the mixed seed.
- Lines 39 and 40: `zip` walks the three tables in step. For each row it prints the mixed tangent and `2·(e₁ tangent) − 3·(e₂ tangent)`.
- Output: the two columns agree in every row: 2, −3, 1, 4, −0.850986…, 5, 5.850986…: the hand table. In the last row they differ in the 15th decimal (…679 against …678). The two columns are the same number in exact arithmetic, computed with the operations grouped differently, and floats round each grouping differently. The report (not included in public edition) records the same kind of difference, 8.9×10⁻¹⁶, in its duality checks.
- Lines 41 and 42: `5 + 3 cos 5` written directly, and the per-unit-distance value 1.6227717.

**In Python, line by line.** PyTorch's forward mode, `torch.func.jvp`, digit by digit against `∇f · d`.

<!-- run:DOC01-17 -->
```python
import math
import warnings

warnings.filterwarnings("ignore", category=FutureWarning)

import torch
from torch.func import jvp


def f(v):
    return torch.log(v[0]) + v[0] * v[1] - torch.sin(v[1])


point = torch.tensor([2.0, 5.0], dtype=torch.float64)
for d in ([1.0, 0.0], [0.0, 1.0], [2.0, -3.0]):
    value, tangent = jvp(f, (point,), (torch.tensor(d, dtype=torch.float64),))
    by_hand = d[0] * (1 / 2 + 5) + d[1] * (2 - math.cos(5))
    print(f"direction {d}: torch.func.jvp {tangent.item()!r:<20}  gradient . d {by_hand!r}")
```

<!-- out:DOC01-17 -->
```text
direction [1.0, 0.0]: torch.func.jvp 5.5                   gradient . d 5.5
direction [0.0, 1.0]: torch.func.jvp 1.7163378145367738    gradient . d 1.7163378145367738
direction [2.0, -3.0]: torch.func.jvp 5.850986556389679     gradient . d 5.850986556389678
```

- Line 4: silences the same PyTorch deprecation notice as in DOC01-14.
- Line 7: `jvp` takes a function, a tuple of primal inputs and a tuple of tangents, and returns the output and its tangent.
- Lines 10 and 11: f written with torch operations, taking one tensor `v` of two numbers.
- Line 16: one forward-mode pass per direction. Say: "value, tangent are the jvp of f at the point, along d."
- Line 17: the same quantity from the two partial-derivative formulas: `d₁·(1/x₁ + x₂) + d₂·(x₁ − cos x₂)` at (2,5).
- Output: PyTorch's forward mode agrees with our row-by-row table: 5.5, 1.7163378145367738 and 5.850986556389679. The formula route groups the mixed case differently and lands one float lower in the last digit (…678), as in DOC01-16.

**Picture.**

![Two panels. Left: contour lines of f near (2,5) over x1 from 1.2 to 2.8 and x2 from 4.2 to 5.8, with the point (2,5) marked, a solid arrow for the gradient (5.5, 1.716) scaled down, and a dashed arrow for the direction d = (2,−3) scaled down; labels give their lengths. Right: f along the path (2+2t, 5−3t) for t from −0.15 to 0.15, with the tangent line of slope 5.851 at t = 0 and the per-unit-distance slope 1.623 noted.](../../figures/DOC01_direction.png)

Left panel first: the curves are contour lines (all points with the same value of f), labelled with their values. The solid arrow is the gradient; it crosses the contour lines at a right angle, pointing toward higher values. The dashed arrow is the direction (2,−3). Right panel: the horizontal axis is t, the vertical axis is f at the point `(2+2t, 5−3t)`. The curve passes through 11.652 at t=0, and the straight line touching it there has slope 5.851, the seeded tangent. Conclude: the seed picks a straight path through the point, and the tangent is the slope of f along that path per unit of t; divide by the length of the direction to get the slope per unit distance.

**Common mistake.** Comparing a tangent seeded with an unnormalized direction against a finite difference taken along the unit vector (or the reverse), and concluding that one of them is wrong.

<!-- run:DOC01-18 -->
```python
import math


def f(x1, x2):
    return math.log(x1) + x1 * x2 - math.sin(x2)


d = (2.0, -3.0)
length = math.hypot(*d)
u = (d[0] / length, d[1] / length)                  # unit vector, same orientation
h = 1e-5
along_d = (f(2 + h * d[0], 5 + h * d[1]) - f(2 - h * d[0], 5 - h * d[1])) / (2 * h)
along_u = (f(2 + h * u[0], 5 + h * u[1]) - f(2 - h * u[0], 5 - h * u[1])) / (2 * h)
print("seeded tangent for d = (2,-3):     ", 5 + 3 * math.cos(5))
print("central difference along d:        ", along_d)
print("central difference along unit u:   ", along_u)
print("ratio of the two differences:      ", along_d / along_u, " sqrt(13) =", math.sqrt(13))
```

<!-- out:DOC01-18 -->
```text
seeded tangent for d = (2,-3):      5.850986556389679
central difference along d:         5.850986556410475
central difference along unit u:    1.6227716954198
ratio of the two differences:       3.6055512755889327  sqrt(13) = 3.605551275463989
```

`math.hypot(*d)` computes the Euclidean length `√(d₀² + d₁²)`. The star unpacks the tuple into separate arguments: here `math.hypot(2.0, -3.0)`, which approximates √13. The two numerical estimates differ by approximately this factor, 3.6056 to four decimal places. Neither is wrong; they answer different questions. How to notice: a disagreement by a constant factor that equals the length of the direction. The repair: say which one you mean every time, "per unit of t along d" or "per unit distance", and normalize the direction (divide it by its length) before seeding if you want the second.

**Why a researcher cares.** Loss-landscape plots and step-size checks evaluate a loss along one direction: the slope at the start of such a plot is a JVP. With the direction `d = −∇f` (the gradient-descent direction of [lesson 048](../../lessons/05_calculus/048_convexity_smoothness_and_gradient_descent.md)), the seeded tangent is `∇f · (−∇f) = −‖∇f‖²`, negative whenever the gradient is not zero; per unit distance it is `−‖∇f‖`, the steepest possible descent by the Cauchy–Schwarz inequality of [lesson 022](../../lessons/03_linear_algebra/022_dot_products_norms_and_projections.md). Mixing up "per unit of t" and "per unit distance" is how a learning-rate argument goes wrong by a factor equal to the size of the gradient.

## Reverse mode accumulates every downstream use

Start with the completed primal trace. Set every adjoint to zero and seed bar_v5=1. This asks for the derivative of the scalar output with respect to every earlier value. Process operations in reverse dependency order:

1. From v5=v4−v3, add one to bar_v4 and minus one to bar_v3.
2. From v4=v1+v2, add bar_v4=1 to both bar_v1 and bar_v2.
3. From v3=sin(v0), add `bar_v3 cos(v0)=−cos 5` to bar_v0.
4. From v2=v-1×v0, add five to bar_v-1 and two to bar_v0.
5. From v1=ln(v-1), add one half to bar_v-1.

The final input adjoints are 5+1/2=11/2 and −cos 5+2. Each is a sum over paths. The local logarithm derivative one half is not the complete x₁ gradient because x₁ also influences the product.

In code, the update is conceptually `adjoints[parent] += adjoints[child] * local_partial`. If it is changed to assignment, the later contribution destroys the earlier one. For this traversal, the incorrect final values become `(1/2,2)`. The forward output can remain correct despite both derivative components being wrong. The recreation deliberately checks this faulty version as a negative control.

Seed −1/2 instead of one to request the gradient of −f/2: every adjoint scales by −1/2, while the stored primal output remains unchanged. Seed zero requests zero sensitivity. Every backward call must begin with fresh zero accumulators, or earlier requests can contaminate the current one.

### Step by step: the adjoint table, filled from the output backwards, and what a tape is

**A correction to the text above.** “Every backward call must begin with fresh zero accumulators” describes our tape’s independent derivative requests, but is too broad for persistent leaf gradients. Each reverse sweep needs fresh internal adjoints. A leaf’s `.grad` can instead store the sum of several sweeps. Reset it at the start of an independent request or an accumulation window (the group of micro-batches contributing to one update), then retain it across that window. For two identical micro-batches, dividing each loss by 2 gives contributions `(2.75, 0.8581689072683869)` each. Their sum is `(5.5, 1.7163378145367738)`; resetting before the second call would discard the first contribution (Sources 2).

This part reads the survey's definition of an adjoint and its two-step update for `v̄0`, fills the reverse table (Table 3's right column) by hand from the bottom row up with every update shown before and after, counts the paths, says what a tape is and draws one, runs the tape in Python, and compares every adjoint, including the intermediate ones, with `torch.autograd`.

**Say it aloud.** The survey (Section 3.2, printed page 12) complements each intermediate variable with "an adjoint"

`v̄ᵢ = ∂yⱼ/∂vᵢ`,

"which represents the sensitivity of a considered output yⱼ with respect to changes in vᵢ".

- Symbol by symbol: "v i bar equals the partial derivative of y j with respect to v i."
- Each symbol: the bar over `v` marks an **adjoint**; `yⱼ` is the one output we chose (here the only output, y); `vᵢ` is row i of the trace.
- By meaning: "if the number in row i were nudged, how strongly would the output respond?" One number per row, all for the same output.
- How not to say it: the bar is not an average (statistics uses the same mark for a mean), and an adjoint is not the derivative of row i with respect to the inputs. That would be a tangent. A tangent looks backward to the inputs ("how does this row depend on x₁?"); an adjoint looks forward to the output ("how does the output depend on this row?").

The survey's key equation for the shared input x₂ (row v0), on the same page:

`∂y/∂v0 = (∂y/∂v2)(∂v2/∂v0) + (∂y/∂v3)(∂v3/∂v0)`, or `v̄0 = v̄2 ∂v2/∂v0 + v̄3 ∂v3/∂v0`.

- Say it: "v zero bar equals v two bar times the partial of v two with respect to v zero, plus v three bar times the partial of v three with respect to v zero."
- By meaning: "v0 reaches the output by two routes, through v2 and through v3; its total sensitivity is the sum of the two routes' sensitivities." This is the multivariable chain rule of lesson 046.
- The survey then says this "is computed in two incremental steps": `v̄0 = v̄3 ∂v3/∂v0` and later `v̄0 = v̄0 + v̄2 ∂v2/∂v0`. The second step adds to what the first stored. That addition is the "accumulates" in this section's title.

**How to think about it.**

1. *What kind of object is an adjoint?* One real number per row, for one chosen output. A reverse pass fills one adjoint per row.
2. *What is the seed?* The output's own adjoint, `v̄5 = ȳ = ∂y/∂y = 1` (the survey's Table 3 caption). It says "we ask about y itself, with weight 1".
3. *In which order?* Bottom row first. A row's adjoint is complete only after every row that reads it has sent its contribution; those rows are all below it, so walking from the bottom up guarantees it.
4. *What does a row send?* For a row `vᵢ = φ(vⱼ, vₖ)`: it adds `v̄ᵢ · ∂φ/∂vⱼ` to `v̄ⱼ` and `v̄ᵢ · ∂φ/∂vₖ` to `v̄ₖ`. The local partials `∂φ/∂vⱼ` are numbers that depend on the primal values, so the forward pass must have run first and its values must still be available.
5. *What does one pass deliver?* The adjoint of every row, in particular `x̄₁` and `x̄₂`: the whole gradient of one output in one pass (the survey: "in just one reverse pass").
6. *What would break it?* Assigning where you should add (a shared row keeps only its last contribution); reusing internal adjoints left over from an earlier sweep; visiting a row before all its readers are done. Deliberately accumulating completed leaf gradients across sweeps is a separate operation.
7. *What is it NOT?* It does not invert anything: no row is "run backwards" to recover its inputs. The values come from the forward pass; only sensitivities travel backward.

**By hand, every step.** The reverse table at (2,5), seed `v̄5 = 1`. All other adjoints start at 0. Each update is written as before + contribution = after, with the rule named.

Row v5 = v4 − v3. Local partials: `∂v5/∂v4 = 1`, `∂v5/∂v3 = −1`. (Derivative of a difference.)

1. `v̄4 = 0 + v̄5·1 = 0 + 1·1 = 1`.
2. `v̄3 = 0 + v̄5·(−1) = 0 + 1·(−1) = −1`.

Row v4 = v1 + v2. Local partials: `∂v4/∂v1 = 1`, `∂v4/∂v2 = 1`. (Derivative of a sum.)

3. `v̄1 = 0 + v̄4·1 = 1`.
4. `v̄2 = 0 + v̄4·1 = 1`.

Row v3 = sin v0. Local partial: `∂v3/∂v0 = cos v0 = cos 5 ≈ 0.283662`. (Derivative of sine, at the stored primal v0 = 5.)

5. `v̄0 = 0 + v̄3·cos 5 = −cos 5 ≈ −0.283662` (rounded to six decimal places). This is the first of the survey's "two incremental steps" for v̄0.

Row v2 = v-1 × v0. Local partials: `∂v2/∂v-1 = v0 = 5`, `∂v2/∂v0 = v-1 = 2`. (Product rule: each factor's partial is the other factor, at the stored primals.)

6. `v̄-1 = 0 + v̄2·5 = 0 + 1·5 = 5`.
7. `v̄0 = −cos 5 + v̄2·2 = 2 − cos 5 ≈ 1.716338` (rounded to six decimal places). The second incremental step: it adds to the −0.283662 already stored.

Row v1 = ln v-1. Local partial: `∂v1/∂v-1 = 1/v-1 = 1/2`. (Derivative of ln, at the stored primal 2.)

8. `v̄-1 = 5 + v̄1·(1/2) = 5 + 0.5 = 5.5`.

Rows v0 and v-1 are inputs: they read nothing, so they send nothing. Result: `x̄₁ = v̄-1 = 5.5` and `x̄₂ = v̄0 = 2 − cos 5 ≈ 1.716338`. These are the survey's Table 3 values 5.5 and 1.716, and Way 1's gradient.

The final reverse table, one row per node:

| Row | Primal | Local partials sent to its inputs | Final adjoint |
|---|---|---|---|
| v5 | 11.652071 | to v4: 1; to v3: −1 | 1 (seed) |
| v4 | 10.693147 | to v1: 1; to v2: 1 | 1 |
| v3 | −0.958924 | to v0: cos 5 | −1 |
| v2 | 10 | to v-1: 5; to v0: 2 | 1 |
| v1 | 0.693147 | to v-1: 1/2 | 1 |
| v0 = x₂ | 5 | (input) | 2 − cos 5 ≈ 1.716338 |
| v-1 = x₁ | 2 | (input) | 11/2 = 5.5 |

Check by a different route: sum over paths. Each path from an input to the output contributes the product of the local partials along it.

1. x₁ → v1 → v4 → v5: `(1/2)·1·1 = 1/2`.
2. x₁ → v2 → v4 → v5: `5·1·1 = 5`.
3. Sum for x₁: `1/2 + 5 = 11/2`. The same as step 8.
4. x₂ → v2 → v4 → v5: `2·1·1 = 2`.
5. x₂ → v3 → v5: `cos 5·(−1) = −cos 5`.
6. Sum for x₂: `2 − cos 5`. The same as step 7.

Reverse mode computes these path sums without listing the paths: each edge is visited once, and shared path segments (here v4 → v5) are multiplied once and reused.

**Say it aloud.** What a tape is. A **tape** is the record that reverse mode writes during the forward pass and reads backward afterwards: one entry per elementary operation, holding the operation's result and, for each input, the input's position in the record and the local partial derivative at the current values. The survey (Section 5.3, printed page 26) describes the C++ tool ADOL-C, which "records arithmetic operations on variables in tape data structures, which can subsequently be 'played back' during reverse mode". Say: "the forward pass writes the tape from left to right; the backward pass plays it from right to left, adding into an array of adjoints."

**In Python, line by line.** The tape as a Python list, re-typed from `paper_tape` and `backward` in [recreate.py](recreate.py) without validation, printing every update.

<!-- run:DOC01-19 -->
```python
import math

# A tape: one record per row, written during the forward pass.
# Record = (value, ((parent index, local partial), ...)). Re-typed from recreate.py's paper_tape.
x1, x2 = 2.0, 5.0
tape = [(x1, ()), (x2, ())]                                       # 0: v-1, 1: v0
tape.append((math.log(x1), ((0, 1.0 / x1),)))                     # 2: v1 = ln v-1
tape.append((x1 * x2, ((0, x2), (1, x1))))                        # 3: v2 = v-1 * v0
tape.append((math.sin(x2), ((1, math.cos(x2)),)))                 # 4: v3 = sin v0
tape.append((tape[2][0] + tape[3][0], ((2, 1.0), (3, 1.0))))      # 5: v4 = v1 + v2
tape.append((tape[5][0] - tape[4][0], ((5, 1.0), (4, -1.0))))     # 6: v5 = v4 - v3
LABELS = ["v-1", "v0", "v1", "v2", "v3", "v4", "v5"]


def backward(tape, output, seed=1.0, show=False):
    adjoint = [0.0] * len(tape)                                    # fresh accumulators
    adjoint[output] = seed
    for child in range(len(tape) - 1, -1, -1):                     # bottom row first
        for parent, partial in tape[child][1]:
            before = adjoint[parent]
            adjoint[parent] += adjoint[child] * partial            # accumulate, never assign
            if show:
                print(f"  from {LABELS[child]:>3}: bar_{LABELS[parent]:<3} {before:+.6f} "
                      f"+ ({adjoint[child]:+.6f})*({partial:+.6f}) = {adjoint[parent]:+.6f}")
    return adjoint


print("updates for seed 1:")
adj = backward(tape, 6, 1.0, show=True)
print("final adjoints:", {label: round(a, 12) for label, a in zip(LABELS, adj)})
print("gradient (x1bar, x2bar) =", (adj[0], adj[1]))
for seed in (-0.5, 0.0):
    print(f"seed {seed:+}: gradient =", tuple(backward(tape, 6, seed)[:2]), " output still", tape[6][0])
```

<!-- out:DOC01-19 -->
```text
updates for seed 1:
  from  v5: bar_v4  +0.000000 + (+1.000000)*(+1.000000) = +1.000000
  from  v5: bar_v3  +0.000000 + (+1.000000)*(-1.000000) = -1.000000
  from  v4: bar_v1  +0.000000 + (+1.000000)*(+1.000000) = +1.000000
  from  v4: bar_v2  +0.000000 + (+1.000000)*(+1.000000) = +1.000000
  from  v3: bar_v0  +0.000000 + (-1.000000)*(+0.283662) = -0.283662
  from  v2: bar_v-1 +0.000000 + (+1.000000)*(+5.000000) = +5.000000
  from  v2: bar_v0  -0.283662 + (+1.000000)*(+2.000000) = +1.716338
  from  v1: bar_v-1 +5.000000 + (+1.000000)*(+0.500000) = +5.500000
final adjoints: {'v-1': 5.5, 'v0': 1.716337814537, 'v1': 1.0, 'v2': 1.0, 'v3': -1.0, 'v4': 1.0, 'v5': 1.0}
gradient (x1bar, x2bar) = (5.5, 1.7163378145367738)
seed -0.5: gradient = (-2.75, -0.8581689072683869)  output still 11.652071455223084
seed +0.0: gradient = (0.0, 0.0)  output still 11.652071455223084
```

- Line 6: the tape starts with the two input records. An input reads nothing, so its tuple of parents is empty.
- Line 7: the record for v1. Its value is `ln 2`; its one parent is record 0 (x₁) with local partial `1/x₁ = 0.5`. The partial is computed now, during the forward pass, from the current value.
- Line 8: v2 has two parents: record 0 with partial `x2 = 5` and record 1 with partial `x1 = 2`.
- Line 9: v3, parent record 1 with partial `cos 5`.
- Lines 10 and 11: v4 and v5. Their values are read from earlier records with `tape[2][0]` ("the value of record 2"). v5's partial toward v3 is −1.
- Line 16: `adjoint` is a fresh list of seven zeros: one accumulator per record. Starting from zeros is what makes each pass answer only the current question.
- Line 17: the seed goes into the output's slot.
- Line 18: `range(len(tape) - 1, -1, -1)` counts 6, 5, …, 0: the records from last to first. Say: "for child from six down to zero".
- Lines 19 to 21: for each parent of the current record, add `adjoint[child] * partial` into the parent's slot. `+=` reads the old value and adds to it. Say: "adjoint of parent plus-equals adjoint of child times partial."
- Lines 22 to 24: print each update as before, contribution, after.
- Output, the eight update lines: steps 1 to 8 of the hand table, in the same order and with the same numbers. The seventh update line shows the second incremental step for v0: −0.283662 + 2 = 1.716338.
- Lines 32 and 33: the seeds −0.5 and 0. Every adjoint is multiplied by the seed: the gradient becomes `(−2.75, −0.858…)` for −0.5 and `(0, 0)` for 0, while the stored output `tape[6][0]` is unchanged. A reverse seed changes which output combination we differentiate (here −y/2 or 0·y), not the point.

**In Python, line by line.** `torch.autograd` against the hand table, every adjoint, digit by digit. Normally PyTorch keeps gradients only for leaves (inputs created by the user); `retain_grad()` asks it to keep an intermediate row's adjoint too.

<!-- run:DOC01-20 -->
```python
import torch

x1 = torch.tensor(2.0, dtype=torch.float64, requires_grad=True)
x2 = torch.tensor(5.0, dtype=torch.float64, requires_grad=True)
v1 = torch.log(x1)
v2 = x1 * x2
v3 = torch.sin(x2)
v4 = v1 + v2
v5 = v4 - v3
for v in (v1, v2, v3, v4, v5):
    v.retain_grad()                         # keep the adjoint of an intermediate, not only of leaves
v5.backward()

ours = {"v-1": 5.5, "v0": 2.0 - torch.cos(torch.tensor(5.0, dtype=torch.float64)).item(),
        "v1": 1.0, "v2": 1.0, "v3": -1.0, "v4": 1.0, "v5": 1.0}
torch_adj = {"v-1": x1.grad, "v0": x2.grad, "v1": v1.grad, "v2": v2.grad,
             "v3": v3.grad, "v4": v4.grad, "v5": v5.grad}
for label in ours:
    t = torch_adj[label].item()
    print(f"bar_{label:<3} torch {t!r:<20} by hand {ours[label]!r:<20} equal {t == ours[label]}")
```

<!-- out:DOC01-20 -->
```text
bar_v-1 torch 5.5                  by hand 5.5                  equal True
bar_v0  torch 1.7163378145367738   by hand 1.7163378145367738   equal True
bar_v1  torch 1.0                  by hand 1.0                  equal True
bar_v2  torch 1.0                  by hand 1.0                  equal True
bar_v3  torch -1.0                 by hand -1.0                 equal True
bar_v4  torch 1.0                  by hand 1.0                  equal True
bar_v5  torch 1.0                  by hand 1.0                  equal True
```

- Lines 3 to 9: the trace written row by row with PyTorch tensors, one name per row, so each row can be inspected.
- Lines 10 and 11: ask PyTorch to keep `.grad` for every intermediate row.
- Line 12: one reverse pass from v5, seed 1 (PyTorch's default seed for a scalar output).
- Lines 14 and 15: the hand table's final adjoints.
- Lines 16 to 20: print each PyTorch adjoint next to the hand value and compare with `==`.
- Output: all seven adjoints agree exactly, including `v̄3 = −1` and the shared-input sum `v̄0 = 1.7163378145367738`.

**Picture.**

![A drawing of the tape as a horizontal strip of seven cells, records 0 to 6 (v−1 to v5). Each cell shows the value and its parent links with local partials, for example record 3: value 10, parents 0 with partial 5 and 1 with partial 2. A long arrow above the strip points right, labelled forward pass writes the tape. A long arrow below points left, labelled backward pass reads it. Under the strip an array of seven adjoint boxes shows the final adjoints 5.5, 1.716, 1, 1, −1, 1, 1, with curved arrows from each record to the adjoints of its parents.](../../figures/DOC01_tape.png)

Read the top arrow first: during the forward pass the program appends one cell per operation, left to right, and each cell stores its value and, for each input, where that input is and the local partial at the current values. Then read the bottom arrow: the backward pass visits the cells from right to left and, for each link, adds `adjoint[child] × partial` into the parent's adjoint box. The two adjoint boxes on the left receive two arrows each: those are the accumulations. Conclude: a tape is a list written once forward and read once backward; its length, and so its memory, grows with the number of operations executed.

**Picture.**

![The computational graph with all arrows reversed, carrying adjoints from the output v5 back to the inputs. Each node shows its final adjoint: v5 = 1, v4 = 1, v3 = −1, v2 = 1, v1 = 1, v0 ≈ 1.716, v−1 = 5.5. Each reversed edge is labelled with its local partial and a circled step number 1 to 8 giving the order of the updates; the two edges into v0 are labelled cos 5 (step 5) and 2 (step 7), and into v−1 are 5 (step 6) and 1/2 (step 8).](../../figures/DOC01_reverse_table.png)

Follow the circled numbers 1 to 8: that is the order of the updates in the hand table and in the snippet's printout. Each arrow points from a row to one of its inputs (the opposite of the forward graph) and carries the local partial that multiplies the adjoint as it travels. At v0 two arrows arrive, at steps 5 and 7, and their contributions add: −0.284 + 2 = 1.716. Conclude: reverse mode is the forward graph walked backward, with a multiplication on every edge and an addition at every node that has more than one reader.

**Common mistake.** Two forms of the same error: losing or keeping the wrong contributions in the accumulators.

<!-- run:DOC01-21 -->
```python
import math

import torch

# (a) Assignment instead of accumulation, on the tape of DOC01-19.
x1, x2 = 2.0, 5.0
tape = [(x1, ()), (x2, ()), (math.log(x1), ((0, 1 / x1),)), (x1 * x2, ((0, x2), (1, x1))),
        (math.sin(x2), ((1, math.cos(x2)),))]
tape.append((tape[2][0] + tape[3][0], ((2, 1.0), (3, 1.0))))
tape.append((tape[5][0] - tape[4][0], ((5, 1.0), (4, -1.0))))
wrong = [0.0] * 7
wrong[6] = 1.0
for child in range(6, -1, -1):
    for parent, partial in tape[child][1]:
        wrong[parent] = wrong[child] * partial        # BUG: '=' where '+=' belongs
print("(a) overwrite bug: gradient =", (wrong[0], wrong[1]), "  correct: (5.5, 1.716...)")

# (b) PyTorch adds into .grad on every backward call.
x = torch.tensor([2.0, 5.0], dtype=torch.float64, requires_grad=True)
for call in (1, 2):
    y = torch.log(x[0]) + x[0] * x[1] - torch.sin(x[1])
    y.backward()
    print(f"(b) after backward call {call}: x.grad = {x.grad.tolist()}")
x.grad = None                                         # what optimizer.zero_grad() does by default
y = torch.log(x[0]) + x[0] * x[1] - torch.sin(x[1])
y.backward()
print("(b) after x.grad = None and one more call:", x.grad.tolist())
```

<!-- out:DOC01-21 -->
```text
(a) overwrite bug: gradient = (0.5, 2.0)   correct: (5.5, 1.716...)
(b) after backward call 1: x.grad = [5.5, 1.7163378145367738]
(b) after backward call 2: x.grad = [11.0, 3.4326756290735476]
(b) after x.grad = None and one more call: [5.5, 1.7163378145367738]
```

Form (a) is the original text's negative control. With `=` the later contribution replaces the earlier one: x₁ keeps only the logarithm route's 1/2 (step 8 overwrote step 6's 5) and x₂ keeps only the product route's 2 (step 7 overwrote step 5's −cos 5). The result `(0.5, 2.0)` matches the [protocol](PROTOCOL.md)'s expected wrong gradient. Form (b) is the opposite error: PyTorch's `.grad` is an accumulator that is never reset automatically, so a second `backward()` adds a second copy, giving `(11.0, 3.43…)`, exactly twice the gradient. How to notice either: a gradient off by a whole route (compare with the path sums), or a gradient that is an integer multiple of the right one. The repair for (a): `+=`. The repair for (b), when the second call is an independent request: reset the leaf gradients with `x.grad = None` here or `optimizer.zero_grad()` in a training loop. For deliberate micro-batch accumulation, reset once at the start of the accumulation window and keep the contributions until the update. Internal adjoints still start fresh for each sweep, as the correction note explains.

**Why a researcher cares.** Every training loop in this program resets and then refills these accumulators once per step: `opt.zero_grad()` then `loss.backward()` in `code/03_train_tiny_gpt.py` lines 141 and 142, and `loss.backward()` followed by `opt.zero_grad(set_to_none=True)` after the step in `code/01_first_taste.py` lines 235 and 238. Form (b) is also used on purpose: [Chapter 10](../../../tutorial/10_training_and_inference.md) (the "Big batches" item) emulates a large batch by calling `loss.backward()` on several small batches before one `optimizer.step()`, because the gradients add up; `code/15_systems_memory_and_flops.py` section F checks that k micro-batches with loss divided by k give the same gradient as one big batch. Accumulation over shared uses is what makes residual connections work: [Chapter 15, section 15.8 (i)](../../../tutorial/15_backprop_by_hand.md) shows the gradient of `y = x + f(x)` summing over both branches, the same addition as at v0 here. A missing `zero_grad` or an `=` in a hand-written backward produces a model that still trains, slowly and wrongly, which is why the gradient checks of Chapter 15 exist.

## JVPs and VJPs answer different questions

For a general F:ℝⁿ→ℝᵐ, a forward seed d∈ℝⁿ produces `J_F d∈ℝᵐ`, a **Jacobian-vector product**, or JVP. For example, it can predict how several measurements respond to one chosen coordinated input perturbation.

A reverse seed w∈ℝᵐ produces `J_Fᵀw∈ℝⁿ`. It is the input gradient of the scalar combination `wᵀF`, with w held fixed. It answers which inputs influence that combination. The identity

`wᵀ(J_F d)=(J_Fᵀw)ᵀd`

states that both routes predict the same first-order scalar change. The transpose does not invert J_F. No square or invertible Jacobian is required.

Basis seeds recover individual columns in forward mode and individual rows in reverse mode. A single arbitrary seed generally does not reveal the full matrix. For the scalar source function, the Jacobian has shape 1-by-2; one reverse seed one returns its two entries as a column gradient.

### Step by step: a Jacobian-vector product and a vector-Jacobian product on one small map

The survey's example has one output, so its Jacobian is a single row and the difference between the two products is hard to see. This part uses a two-output map whose Jacobian has small whole-number entries, `F(x₁,x₂) = (x₁x₂, x₁² + x₂)` at (2,5), computes `J d` by forward mode and `Jᵀw` by reverse mode by hand, recovers columns and rows with basis seeds, checks the transpose identity, and compares with `torch.func`.

**Say it aloud.** The survey (Section 3.1, printed page 10, its Eq. 4) says forward mode computes the Jacobian-vector product `J_f r` "simply by initializing with ẋ = r", and (Section 3.2, printed page 13) that reverse mode computes the transposed Jacobian-vector product `J_fᵀ r` "by initializing the reverse phase with ȳ = r".

- `J_f r`: "J sub f times r", or "the Jacobian of f applied to r". `J_f` is the Jacobian matrix: row j holds the partial derivatives of output j, column i holds the partial derivatives with respect to input i. By meaning: "how every output responds to the input direction r."
- `J_fᵀ r`: "J sub f transpose times r". `ᵀ` swaps rows and columns. Here r has one entry per output. By meaning: "how strongly each input influences the weighted sum of outputs `r₁y₁ + r₂y₂ + …`."
- The identity in the original text, `wᵀ(J_F d) = (J_Fᵀw)ᵀd`: "w transpose times J d equals J transpose w, transposed, times d". By meaning: "the first-order change of the weighted output sum `wᵀF` along d is the same number whichever product you compute first."

**How to think about it.**

1. *What are the shapes?* F maps ℝ² to ℝ², so J is 2-by-2. A JVP takes d with n=2 entries (one per input) and returns m=2 entries (one per output). A VJP takes w with m=2 entries and returns n=2 entries. With m ≠ n the shapes differ and the code will tell you if you mix them up; with m = n (as here) it will not.
2. *Which mode gives which?* Forward mode, one pass: `J d`. Reverse mode, one pass: `Jᵀw`. Neither pass builds the matrix J.
3. *What do basis seeds give?* Forward with d = e₁ gives `J e₁`, the first column of J. Reverse with w = e₁ gives `Jᵀe₁`, the first row of J (written as a column).
4. *What is fixed?* The point (2,5) and hence J. The seeds d and w are the questions.
5. *What is it NOT?* `Jᵀ` is not the inverse of J. It answers a different question and exists for any shape.

**By hand, every step.** First the Jacobian, so that we can check the passes against it.

1. `y₁ = x₁x₂`. `∂y₁/∂x₁ = x₂ = 5`, `∂y₁/∂x₂ = x₁ = 2`. (Each factor's partial is the other factor.)
2. `y₂ = x₁² + x₂`. `∂y₂/∂x₁ = 2x₁ = 4`, `∂y₂/∂x₂ = 1`. (Power rule; derivative of x₂ is 1.)
3. So `J = [[5, 2], [4, 1]]`: row 1 is (5, 2), row 2 is (4, 1).

Task A: forward mode with d = (1, −1). Trace: `y₁ = x₁ × x₂`, `s = x₁ × x₁`, `y₂ = s + x₂`.

1. Seed: `ẋ₁ = 1`, `ẋ₂ = −1`.
2. `ẏ₁ = ẋ₁·x₂ + x₁·ẋ₂ = 1·5 + 2·(−1) = 5 − 2 = 3`. (Product rule.)
3. `ṡ = ẋ₁·x₁ + x₁·ẋ₁ = 1·2 + 2·1 = 4`. (Product rule; both factors are x₁.)
4. `ẏ₂ = ṡ + ẋ₂ = 4 + (−1) = 3`. (Sum rule.)
5. `J d = (3, 3)`. Check with the matrix: row 1 dotted with d is `5·1 + 2·(−1) = 3`; row 2 is `4·1 + 1·(−1) = 3`.

Task B: reverse mode with w = (1, 2). Seed `ȳ₁ = 1`, `ȳ₂ = 2`; all other adjoints 0.

1. Row `y₂ = s + x₂`: `s̄ = 0 + ȳ₂·1 = 2`; `x̄₂ = 0 + ȳ₂·1 = 2`. (Sum: local partials 1 and 1.)
2. Row `s = x₁ × x₁`: two edges to the same input. `x̄₁ = 0 + s̄·x₁ = 0 + 2·2 = 4`, then `x̄₁ = 4 + s̄·x₁ = 4 + 2·2 = 8`. (Product rule; the input is read twice, so it receives two contributions, which add to `2x₁·s̄`.)
3. Row `y₁ = x₁ × x₂`: `x̄₁ = 8 + ȳ₁·x₂ = 8 + 1·5 = 13`; `x̄₂ = 2 + ȳ₁·x₁ = 2 + 1·2 = 4`.
4. `Jᵀw = (13, 4)`. Check with the matrix: column 1 dotted with w is `5·1 + 4·2 = 13`; column 2 is `2·1 + 1·2 = 4`.

Task C: the identity.

1. `wᵀ(J d) = 1·3 + 2·3 = 3 + 6 = 9`.
2. `(Jᵀw)ᵀ d = 13·1 + 4·(−1) = 13 − 4 = 9`.
3. Equal. Why it must hold: both are the double sum `Σⱼ Σᵢ wⱼ Jⱼᵢ dᵢ`, added in a different order (rows first or columns first).

**In Python, line by line.** Both modes written out with exact fractions: columns and rows from basis seeds, then Tasks A, B and C.

<!-- run:DOC01-22 -->
```python
from fractions import Fraction as Fr


# F(x1, x2) = (x1*x2, x1*x1 + x2) on pairs (forward) and on a tape (reverse), exact fractions.
def forward(x, d):
    (a, da), (b, db) = (x[0], d[0]), (x[1], d[1])
    y1 = (a * b, da * b + a * db)                 # product rule
    sq = (a * a, da * a + a * da)                 # x1*x1, product rule with both factors x1
    y2 = (sq[0] + b, sq[1] + db)                  # sum rule
    return (y1[1], y2[1])                         # output tangents = J d


def reverse(x, w):
    a, b = x
    # tape records: (index, parents with local partials); 0:x1 1:x2 2:y1=x1*x2 3:sq=x1*x1 4:y2=sq+x2
    tape = {2: [(0, b), (1, a)], 3: [(0, a), (0, a)], 4: [(3, 1), (1, 1)]}
    bar = [Fr(0)] * 5
    bar[2], bar[4] = w                            # seed: one sensitivity per output
    for child in (4, 3, 2):
        for parent, partial in tape[child]:
            bar[parent] += bar[child] * partial
    return (bar[0], bar[1])                       # input adjoints = J^T w


def show(pair):
    return "(" + ", ".join(str(v) for v in pair) + ")"


x = (Fr(2), Fr(5))
print("forward, seed e1 -> column 1 of J:", show(forward(x, (1, 0))))
print("forward, seed e2 -> column 2 of J:", show(forward(x, (0, 1))))
print("reverse, seed e1 -> row 1 of J:   ", show(reverse(x, (1, 0))))
print("reverse, seed e2 -> row 2 of J:   ", show(reverse(x, (0, 1))))
d, w = (Fr(1), Fr(-1)), (Fr(1), Fr(2))
Jd, JTw = forward(x, d), reverse(x, w)
print("J d   =", show(Jd), "   J^T w =", show(JTw))
print("w . (J d) =", w[0] * Jd[0] + w[1] * Jd[1], "   (J^T w) . d =", JTw[0] * d[0] + JTw[1] * d[1])
```

<!-- out:DOC01-22 -->
```text
forward, seed e1 -> column 1 of J: (5, 4)
forward, seed e2 -> column 2 of J: (2, 1)
reverse, seed e1 -> row 1 of J:    (5, 2)
reverse, seed e2 -> row 2 of J:    (4, 1)
J d   = (3, 3)    J^T w = (13, 4)
w . (J d) = 9    (J^T w) . d = 9
```

- Lines 5 to 10, `forward`: one forward pass on pairs. Line 6 builds the input pairs `(x₁, d₁)` and `(x₂, d₂)`. Lines 7 to 9 are Task A steps 2 to 4. Line 10 returns only the output tangents.
- Lines 13 to 22, `reverse`: one reverse pass. Line 16 is the tape: record 3 (`s = x₁·x₁`) lists parent 0 twice, once per use, each with partial `x₁`. Line 18 seeds both outputs at once from w. Lines 19 to 21 walk records 4, 3, 2 and accumulate. Line 22 returns the input adjoints.
- Lines 25 and 26: `show` prints a pair of fractions as `(5, 4)`.
- Lines 30 to 33: basis seeds. Forward gives the columns `(5, 4)` and `(2, 1)`; reverse gives the rows `(5, 2)` and `(4, 1)`. Together they rebuild `J = [[5, 2], [4, 1]]` twice, by two different routes.
- Lines 34 to 37: Tasks A, B and C: `J d = (3, 3)`, `Jᵀw = (13, 4)`, and both dot products are 9.

**In Python, line by line.** The same three objects from `torch.func`: `jvp` (forward), `vjp` (reverse) and `jacrev` (the full Jacobian built from reverse-mode output basis seeds, batched by default).

<!-- run:DOC01-23 -->
```python
import warnings

warnings.filterwarnings("ignore", category=FutureWarning)

import torch
from torch.func import jacrev, jvp, vjp


def F(v):
    return torch.stack([v[0] * v[1], v[0] * v[0] + v[1]])


x = torch.tensor([2.0, 5.0], dtype=torch.float64)
d = torch.tensor([1.0, -1.0], dtype=torch.float64)
w = torch.tensor([1.0, 2.0], dtype=torch.float64)

_, Jd = jvp(F, (x,), (d,))
_, pullback = vjp(F, x)
(JTw,) = pullback(w)
J = jacrev(F)(x)
print("J      =", J.tolist())
print("J d    =", Jd.tolist(), "  (torch.func.jvp)")
print("J^T w  =", JTw.tolist(), "  (torch.func.vjp)")
print("check  :", (J @ d).tolist(), (J.T @ w).tolist())
```

<!-- out:DOC01-23 -->
```text
J      = [[5.0, 2.0], [4.0, 1.0]]
J d    = [3.0, 3.0]   (torch.func.jvp)
J^T w  = [13.0, 4.0]   (torch.func.vjp)
check  : [3.0, 3.0] [13.0, 4.0]
```

- Lines 9 and 10: F with `torch.stack`, which joins the two outputs into one tensor of shape `(2,)`.
- Line 17: one forward-mode pass along d. The underscore `_` receives F(x), which we do not need.
- Lines 18 and 19: `vjp(F, x)` runs F forward, records it, and returns a function (here named `pullback`) that runs the reverse pass for any output seed. Calling it with w returns a tuple with one entry per input of F; `(JTw,) = ...` unpacks that one entry.
- Line 20: `jacrev(F)(x)` builds the whole Jacobian from output basis seeds, batched by default (`chunk_size=None`). Here the seeds (1,0) and (0,1) select rows (5,2) and (4,1). `jacrev(F, chunk_size=1)(x)` computes those rows separately with a loop; both give the same matrix (Sources 5).
- Line 24: the matrix products with the full J, as a check. Every number agrees with the hand Tasks.

**Picture.**

![Two panels side by side, each showing the 2-by-2 Jacobian [[5, 2], [4, 1]]. Left panel, J d: the vector d = (1, −1) is written above the columns; the result (3, 3) is shown as 1 × column 1 + (−1) × column 2, with the columns highlighted; label forward mode, one pass, seed on the inputs. Right panel, Jᵀ w: the vector w = (1, 2) is written beside the rows; the result (13, 4) is shown as 1 × row 1 + 2 × row 2, with the rows highlighted; label reverse mode, one pass, seed on the outputs.](../../figures/DOC01_jvp_vjp.png)

Read the left panel first: the JVP mixes the columns of J (one column per input) with the weights in d, so `J d = 1·(5,4) + (−1)·(2,1) = (3,3)`. Then the right panel: the VJP mixes the rows of J (one row per output) with the weights in w, so `Jᵀw = 1·(5,2) + 2·(4,1) = (13,4)`. Neither pass ever writes the four numbers of J down; the picture shows J only so that you can see which combination each pass produces. Conclude: forward mode answers "what happens to all outputs if I move the inputs this way?", reverse mode answers "which inputs matter for this combination of outputs?".

**Common mistake.** Computing `J w` where `Jᵀw` is meant. With a square Jacobian the shapes still fit and the error is silent.

<!-- run:DOC01-24 -->
```python
import numpy as np

J = np.array([[5.0, 2.0], [4.0, 1.0]])
w = np.array([1.0, 2.0])
print("J.T @ w (correct VJP):", J.T @ w)
print("J @ w   (wrong):      ", J @ w, " same shape, different numbers")

K = np.array([[5.0, 2.0], [4.0, 1.0], [0.0, 3.0]])     # 3 outputs, 2 inputs
w3 = np.array([1.0, 2.0, -1.0])
print("K.T @ w3 (correct):", K.T @ w3)
try:
    K @ w3
except ValueError as e:
    print(type(e).__name__ + ":", e)
```

<!-- out:DOC01-24 -->
```text
J.T @ w (correct VJP): [13.  4.]
J @ w   (wrong):       [9. 6.]  same shape, different numbers
K.T @ w3 (correct): [13.  1.]
ValueError: matmul: Input operand 1 has a mismatch in its core dimension 0, with gufunc signature (n?,k),(k,m?)->(n?,m?) (size 3 is different from 2)
```

With the square J, `J @ w` returns `[9. 6.]`, a vector of the right shape and the wrong numbers. With a 3-output, 2-input Jacobian K, the same mistake raises a `ValueError`: NumPy's matrix product needs the inner sizes to agree, and 2 ≠ 3. How to notice: write the shapes beside every product (`(n, m) @ (m,) → (n,)` for `Jᵀw`); test with a non-square case, where a mix-up cannot hide. The repair: a VJP takes one number per output and returns one number per input, so it multiplies by the transpose.

**Why a researcher cares.** Every backward pass of a layer is a VJP: it receives the adjoint of the layer's output (one number per output entry) and returns the adjoint of its input, without forming the layer's Jacobian. [Chapter 15, section 15.6](../../../tutorial/15_backprop_by_hand.md) is titled "Softmax: the row-wise vector–Jacobian product" for exactly this reason, and [lesson 046, section "Reverse products propagate a chosen output sensitivity"](../../lessons/05_calculus/046_multivariable_chain_rule_and_reverse_mode.md) gives the matrix view. Forming the Jacobian of a layer with a million inputs and outputs would need 10¹² numbers; the VJP never needs them. When a scalar loss sits at the end, the seed w is the single number 1, which is why `loss.backward()` takes no argument while `y.backward(w)` for a non-scalar `y` must be given one.

## Count work and storage under an explicit model

Assume a finite trace of V scalar nodes and E dependency occurrences, with bounded-cost primitive value and derivative evaluations. A forward directional pass processes these operations once. A recorded reverse pass processes the graph and its occurrences once. Their work is O(V+E) per seed under ordinary constant-time indexing. This is an asymptotic accounting model, not a measured speed ratio.

To obtain an m-by-n dense Jacobian through independent scalar seeds, the straightforward forward strategy uses n directional passes; the reverse strategy uses m output-seeded passes after obtaining the necessary primal data. Storing the completed dense answer itself requires mn numbers. For one scalar loss and many parameters, reverse mode avoids separately propagating every input basis direction. For one input and many outputs, forward mode can supply the full derivative column at once.

Forward arithmetic need only retain pairs for live intermediates when the program permits values to be discarded. It does not inherently require saving the whole historical trace. Our educational `forward_trace` retains every record so the learner can inspect it, making its storage grow with the trace. The reverse implementation also saves values, dependency records, local partials, and adjoints. That explicit tape uses O(V+E) storage. Recomputing selected states can trade additional work for less saved history, but this recreation does not implement that strategy.

A matrix multiplication counted as one node is not constant-cost scalar arithmetic. Its numerical kernel and arrays must be counted separately. Likewise batching many directions changes the cost per node. Neither a seven-node trace nor a single wall-clock reading establishes performance for a large model.

For comparison, coordinate central differences require two nearby evaluations for each of n input coordinates. If one evaluation returns all m outputs, that means 2n vector-function evaluations, followed by forming mn entries. Calling each output separately would use a different evaluation interface and a different count. State what one function call returns before comparing costs.

### Step by step: how many passes, how many operations, how much tape

This part reads the survey's cost statements, counts passes by hand for several shapes of n inputs and m outputs, then counts every elementary operation of forward and reverse mode on a family of functions that grows the survey's example to n inputs, and measures the tape. It ends with the reason training uses reverse mode.

**Say it aloud.** The survey (Section 3.2, printed page 13): "if we denote the operation count to evaluate the original function by ops(f), the time it takes to calculate the m × n Jacobian by the forward mode is n c ops(f), whereas the same computation can be done via reverse mode in m c ops(f), where c is a constant guaranteed to be c < 6 and typically c ∼ [2, 3]", citing the book of Griewank and Walther (2008).

- Read `n c ops(f)` as "n times c times ops of f": n passes, each costing a constant c times one evaluation of f.
- Read `m c ops(f)` as "m times c times ops of f": m reverse passes.
- Read `c ∼ [2, 3]` as "c is typically between two and three".
- By meaning: "forward mode pays once per input, reverse mode once per output; each payment is a few evaluations of the function."
- On storage (same page): reverse mode comes "with the cost of increased storage requirements growing (in the worst case) in proportion to the number of operations in the evaluated function". Say: "the tape is as long as the computation."
- The bound c < 6 is the survey's statement of a result from Griewank and Walther's book; this walkthrough did not open that book, so treat the number as the survey's claim. The snippet below measures c for one counting model.

**How to think about it.**

1. *What is counted?* Elementary operations: one `+`, `−`, `×`, `/`, `ln`, `sin` or `cos` counts as one. This is a model, not a stopwatch. It ignores memory traffic, which dominates on real hardware.
2. *What does one forward pass deliver?* One JVP, a combination of columns of J. A basis seed selects one column. Full Jacobian with separate basis seeds: n passes.
3. *What does one reverse pass deliver?* One VJP, a combination of rows of J, after one recorded forward evaluation. A basis seed selects one row. Full Jacobian with separate basis seeds: m passes; `jacrev` can batch these seeds, as above.
4. *Which is cheaper?* Compare n with m. For a training loss, m = 1 and n is the number of parameters, millions or billions: reverse wins by a factor of about n.
5. *What does reverse mode cost in memory?* The tape: one record per operation and one stored partial per edge, kept from the forward evaluation until the backward sweep has used it.
6. *What is it NOT saying?* Not that reverse mode is always better: for `f: ℝ→ℝᵐ` (one input, many outputs) forward mode needs one pass and reverse mode m.

**By hand, every step.** Passes for a full Jacobian with straightforward basis seeds.

1. Our f: n = 2, m = 1. Forward: 2 passes (seeds e₁, e₂). Reverse: 1 pass (seed 1). Central differences: 2n = 4 evaluations.
2. The map F of the previous section: n = 2, m = 2. Forward 2, reverse 2: equal pass counts, though work per pass can differ.
3. A curve `r: ℝ→ℝ³` (one input, three outputs): forward 1 pass, reverse 3.
4. A training loss with n = 10⁶ parameters and m = 1: forward 10⁶ passes, reverse 1. Central differences: 2×10⁶ evaluations of the whole loss.
5. The modes need not have the same cost per pass. Call their factors c_fwd and c_rev. In item 4 forward mode costs about 10⁶·c_fwd evaluations and reverse mode about c_rev evaluations, so the work ratio is about `10⁶·c_fwd/c_rev`. The pass ratio is 10⁶; the work ratio also depends on the two factors.

Count the survey's example. The trace has V = 7 nodes. Its edges (one per input read): v1 reads 1, v2 reads 2, v3 reads 1, v4 reads 2, v5 reads 2, so E = 1 + 2 + 1 + 2 + 2 = 8. The reverse sweep does one multiply and one add per edge: 16 operations, the eight updates of the reverse table.

**Say it aloud.** `O(V+E)` is “big O of V plus E”: work is bounded by a fixed constant times the number of nodes plus dependency occurrences as the trace grows.

**By hand, every step.** Why that bound holds under the stated model:

1. Visiting each node a bounded number of times costs at most `aV`, for a fixed constant a covering node work. The primitive costs and indexing must stay bounded as V grows.
2. Processing each dependency occurrence a bounded number of times costs at most `bE`, for a fixed constant b. Reading the same parent twice counts as two occurrences.
3. Add a fixed setup cost c: `work ≤ aV+bE+c`. For `V+E ≥ 1`, this is at most `(a+b+c)(V+E)`, so a fixed constant bounds `work/(V+E)`. That is the meaning of the big-O claim.
4. Check the concrete sweep: zeroing its V adjoints and sending two arithmetic operations along each of E edges fits this form. A matrix multiplication treated as one node would break the bounded scalar-cost assumption.

**In Python, line by line.** A family of functions that grows the survey's example: `g(x) = Σᵢ [ln xᵢ + xᵢxᵢ₊₁ − sin xᵢ₊₁]` for i from 1 to n−1. For n = 2 it is exactly f. Every primitive below increases a counter; we count one evaluation, the full gradient by forward mode (n passes), and the full gradient by reverse mode (one recorded evaluation plus one sweep).

<!-- run:DOC01-25 -->
```python
import math

COUNT = [0]                      # elementary operations performed, counted by every primitive below


def op(value):
    COUNT[0] += 1
    return value


# --- forward mode: pairs (value, tangent); each primitive counts its value op and its tangent ops
def f_log(p): return (op(math.log(p[0])), op(p[1] / p[0]))
def f_sin(p): return (op(math.sin(p[0])), op(op(math.cos(p[0])) * p[1]))
def f_mul(p, q): return (op(p[0] * q[0]), op(op(p[1] * q[0]) + op(p[0] * q[1])))
def f_add(p, q): return (op(p[0] + q[0]), op(p[1] + q[1]))
def f_sub(p, q): return (op(p[0] - q[0]), op(p[1] - q[1]))


def g_forward(x, d):
    """g(x) = sum over i of [ln x_i + x_i x_(i+1) - sin x_(i+1)], i = 0 .. n-2, on pairs."""
    pairs = list(zip(x, d))
    total = (0.0, 0.0)
    for i in range(len(x) - 1):
        a, b = pairs[i], pairs[i + 1]
        total = f_add(total, f_sub(f_add(f_log(a), f_mul(a, b)), f_sin(b)))
    return total


def g_value(x):
    total = 0.0
    for i in range(len(x) - 1):
        total = op(total + op(op(op(math.log(x[i])) + op(x[i] * x[i + 1])) - op(math.sin(x[i + 1]))))
    return total


def g_reverse(x):
    """Record a tape (value, parents with local partials), then one backward sweep."""
    tape = [(xi, ()) for xi in x]
    total = None
    for i in range(len(x) - 1):
        a, b = i, i + 1
        tape.append((op(math.log(x[a])), ((a, op(1.0 / x[a])),)))
        tape.append((op(x[a] * x[b]), ((a, x[b]), (b, x[a]))))
        tape.append((op(math.sin(x[b])), ((b, op(math.cos(x[b]))),)))
        k = len(tape)
        tape.append((op(tape[k - 3][0] + tape[k - 2][0]), ((k - 3, 1.0), (k - 2, 1.0))))
        tape.append((op(tape[k][0] - tape[k - 1][0]), ((k, 1.0), (k - 1, -1.0))))
        if total is None:
            total = len(tape) - 1
        else:
            tape.append((op(tape[total][0] + tape[-1][0]), ((total, 1.0), (len(tape) - 1, 1.0))))
            total = len(tape) - 1
    bar = [0.0] * len(tape)
    bar[total] = 1.0
    for child in range(len(tape) - 1, -1, -1):
        for parent, partial in tape[child][1]:
            bar[parent] = op(bar[parent] + op(bar[child] * partial))
    edges = sum(len(r[1]) for r in tape)
    return bar[:len(x)], len(tape), edges


print("    n   ops(g)   forward: passes  ops   ratio   reverse: passes  ops  ratio  tape rows  edges")
for n in (2, 4, 16, 64, 256):
    x = [2.0 + 0.01 * i for i in range(n)]
    COUNT[0] = 0
    g_value(x)
    base = COUNT[0]
    COUNT[0] = 0
    grad_f = [g_forward(x, [1.0 if j == i else 0.0 for j in range(n)])[1] for i in range(n)]
    fwd = COUNT[0]
    COUNT[0] = 0
    grad_r, rows, edges = g_reverse(x)
    rev = COUNT[0]
    assert max(abs(a - b) for a, b in zip(grad_f, grad_r)) < 1e-12
    print(f"{n:5d} {base:7d}   {n:14d} {fwd:7d} {fwd / base:6.1f}   {1:14d} {rev:5d} {rev / base:5.2f} {rows:9d} {edges:6d}")
```

<!-- out:DOC01-25 -->
```text
    n   ops(g)   forward: passes  ops   ratio   reverse: passes  ops  ratio  tape rows  edges
    2       6                2      30    5.0                1    23  3.83         7      8
    4      18                4     180   10.0                1    79  4.39        21     28
   16      90               16    3600   40.0                1   415  4.61       105    148
   64     378               64   60480  160.0                1  1759  4.65       441    628
  256    1530              256  979200  640.0                1  7135  4.66      1785   2548
```

- Lines 3 to 8: `COUNT` is a one-item list used as a counter that functions can change. `op(value)` adds one to it and returns the value unchanged, so wrapping any arithmetic in `op(...)` counts it.
- Lines 12 to 16: the forward-mode primitives on pairs. `f_mul` counts four operations: the value product and, for the tangent, two products and one sum (the product rule). `f_sin` counts the sine, the cosine and one product.
- Lines 19 to 26, `g_forward`: g on pairs, for one seed d. The running total starts as the constant pair `(0.0, 0.0)`.
- Lines 29 to 33, `g_value`: the plain evaluation, which defines `ops(g)`: six operations per term.
- Lines 36 to 59, `g_reverse`: lines 38 to 52 record the tape exactly as in DOC01-19, one block of five records per term, plus a running-total record for each term after the first. There are `n + 5(n−1) + (n−2) = 7(n−1)` records for n≥2, including the n inputs. The local partials `1/xᵢ` and `cos xᵢ₊₁` cost one counted operation each to compute; storing a number is not counted. Lines 53 to 57 are the backward sweep: one multiply and one add per edge. Line 58 counts the edges.
- At `k = len(tape)` in `g_reverse`, indices `k−3`, `k−2`, `k−1` hold the current term’s log, product and sine. The next append puts log plus product at index k; the following append subtracts the sine at k−1 from that new sum. Each `[0]` reads a record’s value; the parent tuples retain these same indices for the backward pass.
- Lines 63 to 75: for each n, count one evaluation (`base`), the n forward passes (`fwd`), and one reverse pass (`rev`). The list on line 69 builds the basis seed eᵢ for each i. Line 74 checks that both modes give the same gradient before printing anything.
- Output, the forward columns: the number of passes equals n and the ratio to one evaluation grows like n (5.0, 10.0, 40.0, 160.0, 640.0). Each forward pass costs about 2.5 evaluations: at n = 256, 979200/256 = 3825 operations per pass against 1530 for an evaluation. Every pass also carries zero tangents through all the terms that do not depend on the seeded input: forward mode cannot skip them without extra analysis.
- Output, the reverse columns: always one pass, and the ratio to an evaluation levels off near 4.66, whatever n is. For this counting model that is the constant c of the survey's statement, and it is below the survey's bound of 6. The tape grows in proportion to n: 1785 records and 2548 stored partials at n = 256. At n = 2 the tape has the 7 rows and 8 edges counted by hand above.

**Picture.**

![Two log-log panels. Left: passes needed for a full Jacobian of a map with n inputs and one output, for n from 1 to one million: forward mode rises along the line n, central differences along 2n, reverse mode stays flat at 1. A vertical dotted line marks n = 10^6, labelled a small language model's parameter count. Right: the same for one input and m outputs: reverse mode rises along m, forward mode stays flat at 1.](../../figures/DOC01_pass_count.png)

Left panel first: the horizontal axis is the number of inputs n, the vertical axis the number of passes, both logarithmic. With one output, forward mode (squares) needs n passes and central differences (triangles) 2n evaluations, while reverse mode (circles) needs one pass for every n. At a million parameters the gap is six powers of ten. The right panel swaps the roles: with one input and m outputs, forward mode needs one pass and reverse mode m. Conclude: the cheaper mode is the one whose seeds live on the smaller side of the map; a training loss has one output, so reverse mode wins.

**Common mistake.** Comparing costs without saying what one function call returns. The survey (Section 2.1, printed page 6) writes that central differences for the Jacobian of `f: ℝⁿ→ℝᵐ` require "2mn evaluations"; the original text counts 2n. Both are right, for different kinds of call.

<!-- run:DOC01-26 -->
```python
import math

CALLS = {"vector": 0, "scalar": 0}


def F(x):
    """A map from R^3 to R^4; one call returns all four outputs."""
    CALLS["vector"] += 1
    a, b, c = x
    return [a * b, b + c, math.sin(a), a * c]


def F_component(x, j):
    """The same map, asked for one output at a time."""
    CALLS["scalar"] += 1
    a, b, c = x
    return [a * b, b + c, math.sin(a), a * c][j]


x, h = [1.0, 2.0, 3.0], 1e-5
J_vec = [[0.0] * 3 for _ in range(4)]
for i in range(3):                                    # one pair of calls per input
    up, down = list(x), list(x)
    up[i] += h
    down[i] -= h
    hi, lo = F(up), F(down)
    for j in range(4):
        J_vec[j][i] = (hi[j] - lo[j]) / (2 * h)
J_sca = [[0.0] * 3 for _ in range(4)]
for j in range(4):                                    # one pair of calls per input AND per output
    for i in range(3):
        up, down = list(x), list(x)
        up[i] += h
        down[i] -= h
        J_sca[j][i] = (F_component(up, j) - F_component(down, j)) / (2 * h)
print("calls returning all outputs:", CALLS["vector"], " = 2n with n = 3")
print("calls returning one output: ", CALLS["scalar"], " = 2mn with m = 4, n = 3")
print("same Jacobian:", all(abs(J_vec[j][i] - J_sca[j][i]) < 1e-12 for j in range(4) for i in range(3)))
print("row 1 (d(ab)):", [round(v, 6) for v in J_vec[0]])
```

<!-- out:DOC01-26 -->
```text
calls returning all outputs: 6  = 2n with n = 3
calls returning one output:  24  = 2mn with m = 4, n = 3
same Jacobian: True
row 1 (d(ab)): [2.0, 1.0, 0.0]
```

The same Jacobian costs 6 calls of a function that returns all four outputs and 24 calls of a function that returns one output. How to notice: two cost claims that differ by a factor equal to the number of outputs. The repair: state the interface before the count, as the original text does ("If one evaluation returns all m outputs, that means 2n vector-function evaluations"). The same care applies to AD: "one reverse pass" means one pass per output seed.

**Why a researcher cares.** The survey states the conclusion this section counted (Section 3.2, printed page 12): "machine learning practice principally involves the gradient of a scalar-valued objective with respect to a large number of parameters", which "establishes the reverse mode … as the mainstay technique in the form of the backpropagation algorithm". [Chapter 15, section 15.13](../../../tutorial/15_backprop_by_hand.md) counts the same ratio for a Transformer block in matrix multiplications (8 forward, 16 backward: "backward ≈ 2× forward", so forward plus backward is about three evaluations, inside the survey's "typically c ∼ [2, 3]") and counts the tape's memory per token. The tape is the memory problem of training: activations saved for the backward pass. Activation checkpointing trades work for memory by not storing parts of the tape; the survey describes it (Section 5, printed page 23) as "not storing the full tape of intermediate variables in memory and reconstructing these as needed", and `code/15_systems_memory_and_flops.py` section E (line 373, `checkpoint(block, ...)`) measures it on this program's model.

## AD differentiates modeled operations along an execution

Finite differences estimate a derivative from displaced function values and therefore depend on a step. Symbolic differentiation transforms an expression representation into a derivative expression. This recreation evaluates local derivative rules numerically and composes them; it does not create a global symbolic formula and does not use a displacement step in either AD mode.

Those distinctions do not imply exact real arithmetic. Floating-point primitives can round, overflow, underflow, and lose small differences. The usual AD derivative interprets the registered primitives as real differentiable operations evaluated at stored numerical arguments. It is not obtained by differentiating the bit-level staircase of a rounded machine function. Avoid saying “AD is exact” without specifying this mathematical and numerical distinction.

The logarithm also has a mathematical boundary. At x₁≤0 our real function is undefined, so rejecting the input is the appropriate result. At a positive representable x₁, the real derivative 1/x₁ may nevertheless be too large for a finite float. That is a representation limit distinct from an invalid real domain.

Branches need separate scrutiny. For a program returning t² when t≥0 and −t otherwise, the selected nonnegative branch has derivative zero at zero, but the whole function has right derivative zero and left derivative −1. Returning the selected branch's derivative does not establish differentiability.

An even subtler program returns zero when t equals zero and sin(t) otherwise. It computes the smooth mathematical function sin(t), yet blindly differentiating the constant branch at zero yields zero instead of one. The branch is not stable in a neighborhood of that input. Thus even a smooth overall function can require reasoning beyond the isolated executed branch. For a locally unchanged branch and differentiable primitives, the ordinary composition argument does apply.

A fixed number of loop iterations similarly gives a finite composition that can be differentiated. A stopping test that changes the iteration count as inputs vary needs additional analysis. Integer indices, comparisons, randomness, side effects, and unsupported operations do not acquire useful derivatives merely because they occur inside a function containing floats.

### Step by step: what AD differentiates, and where it gives a wrong or meaningless number

This part reads the survey's sentence on control flow, slows down the two branch programs of the original text with every limit computed, separates an invalid domain from a float overflow, and shows what PyTorch returns in each of these cases. The three ways of the first step-by-step part reappear here as three different objects: a formula (symbolic), an estimate with a step (numerical), and derivative numbers composed along one execution (AD).

**Say it aloud.** The survey (Section 3, printed page 9) explains why AD handles programs with branches and loops: any numeric code produces "a numeric evaluation trace with particular values of the input, intermediate, and output variables", and so "AD is blind with respect to any operation, including control flow statements, which do not directly alter numeric values".

- By meaning: "AD sees only the arithmetic that actually ran. An `if` decides which arithmetic runs, and then disappears from the trace."
- Consequence, said plainly: if the same branch runs throughout a neighborhood and its primitives are differentiable there, the chain rule gives the program function’s derivative. This is sufficient, not necessary. When branches change arbitrarily near the point, check the whole function’s difference quotient; the selected branch can still give the right answer.
- The original text's two programs. Read `P(t) = t² if t ≥ 0, −t otherwise` as "P of t is t squared when t is at least zero, and minus t otherwise". Read `Q(t) = 0 if t = 0, sin t otherwise` as "Q of t is zero when t equals zero, and sine of t otherwise".

**How to think about it.**

1. *What object does AD differentiate?* The composition of primitives on the executed trace, at the stored values. Not the source code, and not the mathematical function the programmer had in mind.
2. *What guarantees agreement?* Differentiable primitives and locally unchanged branch decisions suffice (assumptions B and C of the forward-mode proof). A changing branch needs its own analysis; it does not force disagreement.
3. *What is the smallest example where they differ?* Q at t=0: the trace is the single constant 0, whose derivative is 0, while the function Q is sin everywhere, with derivative 1 at 0.
4. *What about domains?* A real primitive has a domain. Outside it (`ln` of a nonpositive number) there is no real value and no derivative; the right result is an error, not a number.
5. *What about floats?* Inside the domain the true derivative can still be too large for a float: `1/x₁` at `x₁=10⁻³²⁰`. That is a limit of the representation, not of the mathematics.
6. *What is it NOT saying?* Not that AD is approximate. On a valid trace AD's derivative numbers are the derivative rules evaluated in floating point, with no step-size error. The failures above are failures of the assumptions, not rounding.

**By hand, every step.** Program P at t=0. What is to be shown: P is not differentiable at 0, although the branch that runs at 0 has derivative 0 there.

1. At t=0 the test `t ≥ 0` is true, so the branch `t²` runs. Its derivative `2t` at 0 is 0. This is what AD returns.
2. Right-hand difference quotient, h>0: `(P(h) − P(0))/h = (h² − 0)/h = h`. (h>0 uses the first branch; P(0)=0.)
3. As h decreases to 0, `h → 0`. The right derivative is 0.
4. Left-hand difference quotient, h>0: `(P(−h) − P(0))/(−h)`. Since −h<0, the second branch runs: `P(−h) = −(−h) = h`.
5. So the quotient is `(h − 0)/(−h) = −1` for every h>0. The left derivative is −1.
6. The two one-sided derivatives differ (0 ≠ −1), so the limit that defines `P′(0)` does not exist. (Definition of the derivative: both one-sided limits must exist and agree.)
7. AD's 0 is therefore the derivative of one branch, not of P. Nothing in the trace reveals the kink.

**By hand, every step.** Program Q at t=0. What is to be shown: Q is the function sin, its derivative at 0 is 1, and AD returns 0.

1. For t ≠ 0, `Q(t) = sin t`. At t=0, `Q(0) = 0 = sin 0`. So `Q(t) = sin t` for every t. (Compare the two cases.)
2. So `Q′(0) = cos 0 = 1`. (Derivative of sine.)
3. At t=0 the test `t == 0` is true, so the program returns the constant 0. The trace has one constant and no dependence on t.
4. AD gives a constant the tangent 0. Result: 0, wrong by 1.
5. Which assumption failed? The branch is not stable near 0: for every t ≠ 0, however close, the other branch runs. Assumption C of the induction (the same trace for all inputs near the current one) is false. The primitives themselves are fine.
6. For t ≠ 0, the branch is stable (all t near a nonzero t are also nonzero), and AD returns `cos t`, which is correct.

**By hand, every step.** A changing branch can also be harmless. Let `R(t)=t²` for t≥0 and `R(t)=−t²` for t<0.

1. `R(0)=0`. The selected branch has derivative `2·0=0`.
2. For h>0, `(R(h)−R(0))/h = h²/h = h`.
3. For h<0, the quotient is `−h²/h = −h`.
4. Both quotients are `|h|` and tend to 0. Thus `R′(0)=0`, matching AD even though the branch changes arbitrarily near 0. The stable-branch proof does not cover this point; the limit calculation does.

**In Python, line by line.** Programs P and Q with the `Dual` class of the dual-numbers part (only multiplication, negation and sine are needed), at three points, and P's one-sided difference quotients.

<!-- run:DOC01-27 -->
```python
import math


class Dual:
    def __init__(self, a, b=0.0):
        self.a, self.b = a, b

    def __mul__(self, o):
        return Dual(self.a * o.a, self.a * o.b + self.b * o.a)

    def __neg__(self):
        return Dual(-self.a, -self.b)


def sin(x):
    return Dual(math.sin(x.a), math.cos(x.a) * x.b)


def P(t):                        # t^2 if t >= 0 else -t
    return t * t if t.a >= 0 else -t


def Q(t):                        # 0 if t == 0 else sin(t): the function sin(t), written with a branch
    return Dual(0.0, 0.0) if t.a == 0 else sin(t)


for t0 in (-0.1, 0.0, 0.1):
    p, q = P(Dual(t0, 1.0)), Q(Dual(t0, 1.0))
    print(f"t = {t0:+.1f}:  P' by AD = {p.b:+.3f}   Q' by AD = {q.b:+.6f}   true Q' = cos t = {math.cos(t0):+.6f}")

for h in (1e-1, 1e-3, 1e-6):
    right = ((h * h) - 0.0) / h                  # (P(h) - P(0)) / h for h > 0
    left = ((-(-h)) - 0.0) / (-h)                # (P(-h) - P(0)) / (-h)
    print(f"h = {h:.0e}: right quotient of P = {right:+.6f}   left quotient of P = {left:+.6f}")
```

<!-- out:DOC01-27 -->
```text
t = -0.1:  P' by AD = -1.000   Q' by AD = +0.995004   true Q' = cos t = +0.995004
t = +0.0:  P' by AD = +0.000   Q' by AD = +0.000000   true Q' = cos t = +1.000000
t = +0.1:  P' by AD = +0.200   Q' by AD = +0.995004   true Q' = cos t = +0.995004
h = 1e-01: right quotient of P = +0.100000   left quotient of P = -1.000000
h = 1e-03: right quotient of P = +0.001000   left quotient of P = -1.000000
h = 1e-06: right quotient of P = +0.000001   left quotient of P = -1.000000
```

- Lines 11 and 12, `__neg__`: Python calls it for `-t`. It negates both slots: the derivative of −t is −1 times the tangent.
- Lines 19 and 20, `P`: the branch tests the primal `t.a`. Comparisons must look at one slot; testing the primal is what every AD system does, and it is exactly why the branch is invisible to the tangent.
- Lines 23 and 24, `Q`: returns a constant dual number (tangent 0) when the primal is exactly 0.
- Lines 27 to 29: AD at t = −0.1, 0, 0.1 with seed 1. Output: P′ is −1, 0, 0.2 (the derivatives of the branches that ran: −1 for `−t`, `2t` for `t²`). Q′ matches `cos t` at ±0.1 and is 0 instead of 1 at 0.
- Lines 31 to 34: P's one-sided quotients. The right one shrinks with h toward 0; the left one is −1 for every h. Steps 2 to 5 of the hand proof, computed.

**By hand, every step.** Domain against representation for `ln`.

1. `x₁ = −2`: `ln(−2)` has no real value. The real function f is not defined there, so neither is its derivative. The correct behaviour is to refuse. (Domain of ln: positive reals.)
2. `x₁ = 0`: the same; `ln 0` is not a real number.
3. `x₁ = 10⁻³²⁰`: positive, so `ln x₁` exists: `ln(10⁻³²⁰) = −320 ln 10 ≈ −736.83`. This value is rounded to two decimal places. A float holds that easily.
4. Its derivative `1/x₁ = 10³²⁰`. The largest finite float is about `1.8 × 10³⁰⁸`. So the true derivative exists mathematically but cannot be stored: the float result is infinity.
5. Items 1 and 2 are invalid inputs; item 4 is a valid input whose derivative overflows. The original text keeps the two apart; so must error messages.

**In Python, line by line.** The pair rule for `ln` with the recreation's domain check, at the three inputs.

<!-- run:DOC01-28 -->
```python
import math


def d_log(p):                                    # re-typed from recreate.py, with its domain check
    a, da = p
    if a <= 0:
        raise ValueError("real logarithm requires a positive primal")
    return (math.log(a), da / a)


for x1 in (2.0, 0.0, -2.0):
    try:
        print(f"x1 = {x1:+.1f}: pair", d_log((x1, 1.0)))
    except ValueError as e:
        print(f"x1 = {x1:+.1f}: {type(e).__name__}: {e}")

tiny = 1e-320                                    # positive, representable (a subnormal float)
value, tangent = d_log((tiny, 1.0))
print("x1 = 1e-320: ln x1 =", value, "  tangent 1/x1 =", tangent)
print("largest finite float:", 1.7976931348623157e308, "  isfinite(tangent):", math.isfinite(tangent))
```

<!-- out:DOC01-28 -->
```text
x1 = +2.0: pair (0.6931471805599453, 0.5)
x1 = +0.0: ValueError: real logarithm requires a positive primal
x1 = -2.0: ValueError: real logarithm requires a positive primal
x1 = 1e-320: ln x1 = -736.8272408909739   tangent 1/x1 = inf
largest finite float: 1.7976931348623157e+308   isfinite(tangent): False
```

- Lines 4 to 8: `d_log` refuses a nonpositive primal before computing anything.
- Lines 11 to 15: 2.0 passes; 0.0 and −2.0 raise `ValueError` with the domain message (items 1 and 2).
- Line 17: `1e-320` is smaller than the smallest normal float (about 2.2×10⁻³⁰⁸) but still representable as a **subnormal** float, a float with reduced precision near zero.
- Lines 18 to 20: its logarithm is −736.827…, a normal number, while `1/x1` evaluates to `inf` (Python float division overflows to infinity here instead of raising). `math.isfinite` reports `False`. The recreation's `d_log` passes the reciprocal through its `number(...)` check, which raises `ValueError("nonfinite number")` at this point: it refuses the overflow with its own message, separate from the domain message.

**Picture.**

![Two panels. Left: the program P(t) for t from −1 to 1, a straight line −t on the left joining a parabola t² on the right at the origin; at t = 0 two short slope segments are drawn: slope −1 from the left and slope 0 from the right, labelled left derivative −1 and right derivative 0, AD returns 0. Right: the function sin(t), with the point (0, 0) marked by an open circle labelled branch t == 0 returns the constant 0; an orange dash-dot horizontal segment of slope 0 (what AD returns), a blue dashed tangent line of slope 1 (the true derivative), and the solid black sine curve.](../../figures/DOC01_branch.png)

Left panel first: the curve P has a corner at the origin. The slope coming from the left is −1, the slope leaving to the right is 0; AD, which sees only the `t²` branch at t=0, reports 0 and hides the corner. Right panel: the curve is the smooth sine; only the single point t=0 is computed by the constant branch. The orange dash-dot horizontal segment shows the selected branch’s AD slope 0; the blue dashed line is the true tangent of slope 1, and the solid black curve is Q(t)=sin(t). Conclude: AD's answer at a branch point is the derivative of the branch, and it can be wrong both when the function has a corner (P) and when the function is smooth but the branch is unstable (Q).

**Common mistake.** Trusting a number because PyTorch returned one. PyTorch does not check real domains and returns conventional values at corners.

<!-- run:DOC01-29 -->
```python
import torch

# (1) Outside the real domain: torch does not stop, and the gradient looks harmless.
t = torch.tensor(-2.0, dtype=torch.float64, requires_grad=True)
y = torch.log(t) + 3 * t
y.backward()
print("log(-2) + 3t: value", y.item(), "  gradient", t.grad.item())

# (2) At a kink: torch returns a number chosen by convention.
for name, fn in [("abs", torch.abs), ("relu", torch.relu)]:
    s = torch.tensor(0.0, dtype=torch.float64, requires_grad=True)
    fn(s).backward()
    print(f"{name} at 0: gradient {s.grad.item()}")

# (3) The program Q(t) = 0 if t == 0 else sin(t), written with torch.where.
q = torch.tensor(0.0, dtype=torch.float64, requires_grad=True)
torch.where(q == 0, 0 * q, torch.sin(q)).backward()
print("Q at 0: gradient", q.grad.item(), "  true derivative of sin at 0: 1.0")
```

<!-- out:DOC01-29 -->
```text
log(-2) + 3t: value nan   gradient 2.5
abs at 0: gradient 0.0
relu at 0: gradient 0.0
Q at 0: gradient 0.0   true derivative of sin at 0: 1.0
```

Case (1) is the dangerous one: the value is `nan` ("not a number", the float result of an invalid operation), but the gradient is the finite number 2.5, the formula `1/t + 3` evaluated at t = −2. A training loop that looks only at gradients would take a step. Case (2): `|t|` and `max(0, t)` have no derivative at 0; PyTorch returns 0 for both by convention. Its autograd notes state the rule: for a function that is convex near the point, "use a subgradient of minimum norm" (a **subgradient** is the slope of any line that touches the graph at the point and stays below it; at the corner of `|t|` every slope from −1 to 1 qualifies, and the one closest to zero is 0). Case (3) is program Q again: `torch.where` picks the constant branch at 0 and the gradient is 0, not 1. How to notice: check values for `nan` and `inf` (`torch.isfinite`), know which primitives have corners, and test branch points separately. The repair: validate inputs against the real domain before differentiating (as `d_log` does), write branch-free formulas where the function is smooth (here `torch.sin(q)` alone), and treat a gradient at a corner as a convention, not a derivative.

**Why a researcher cares.** ReLU is the corner of case (2), and it appears in the feed-forward layers of the original Transformer and this course’s Chapter 15 model. It is not universal: BERT uses GELU instead (Sources 14–15). [Chapter 15, section 15.4 (d)](../../../tutorial/15_backprop_by_hand.md) states the convention used there: "At x=0 exactly we use slope 0; the gradient check never lands on that point with random inputs." That sentence is the right attitude: a convention, plus a reason why it rarely matters. Case (1) is the start of many `nan` training runs: one `log` of a zero or negative probability, or one division by a vanishing norm, produces a `nan` that the next optimizer step spreads to every parameter. Case (3) appears whenever a program special-cases an input (for example `0 if x == 0 else …`) to avoid a division by zero: the special case can silently zero the gradient.

## Read numerical evidence at the right precision

The source displays output 11.652 and reverse x₂ sensitivity 1.716. These are rounded teaching values. Locally, the exact expressions evaluate in the recorded float calculation to approximately 11.652071455223084 and 1.716337814536774. Testing those against three-decimal displays at tolerance 10⁻¹² would misinterpret the display precision. [Source tables](https://jmlr.org/papers/volume18/17-468/17-468.pdf)

The recreation compares AD with independently written analytical formulas and with coordinate finite differences of a direct scalar expression. Its declared numerical step is 10⁻⁵. The finite-difference calculation divides by the actual represented separation between its two points and rejects a collapsed or invalid perturbation. Both displaced x₁ values must remain positive. A finite-difference result is an additional numerical diagnostic, not the definition of an AD derivative.

Comparison uses an absolute-plus-relative allowance: `|a−b|≤atol+rtol max(|a|,|b|)`. The absolute term supplies a meaningful allowance near zero; the relative term scales with larger signals. The [protocol](PROTOCOL.md) declares different allowances for analytical/AD comparison and numerical differences before observing outcomes. It also fixes directions, reverse seeds, and the deliberately incorrect accumulation control. Do not tune them until an unwanted disagreement disappears.

Agreement between forward and reverse implementations checks two organizations of the derivative calculation. Agreement with a separate formula checks a different representation. Finite differences test consistency with displaced forward values. They still share the intended mathematical specification and elementary floating-point functions. A common omitted term or wrong objective can survive several comparisons if all routes inherit it. Hand traces and a clearly stated target are therefore part of the evidence.

### Step by step: comparing numbers with a stated allowance

This part reads the survey's rounded displays, slows down the comparison rule of the [protocol](PROTOCOL.md), applies it by hand to the recreation's own numbers, reproduces the finite-difference audit with its stored step, and shows two library comparison functions that use different rules from the protocol's.

**Say it aloud.** The survey's tables print `y = v5 = 11.652` (Table 2, printed page 10) and `x̄2 = v̄0 = 1.716` (Table 3, printed page 13). Those are values rounded to three decimals for the reader. The protocol's comparison rule is

`|a − b| ≤ atol + rtol · max(|a|, |b|)`.

- Symbol by symbol: "the absolute value of a minus b is at most a-tol plus r-tol times the larger of the absolute values of a and b."
- Each symbol: a and b are the two numbers compared; `atol` ("absolute tolerance") is a fixed allowance in the units of a and b; `rtol` ("relative tolerance") is a fraction of their size; `max(|a|, |b|)` makes the rule symmetric: swapping a and b changes nothing.
- By meaning: "the two numbers agree if their gap is smaller than a small fixed amount plus a small fraction of their size."
- A rounded display carries its own allowance: a value printed to three decimals is within half a unit of the third decimal, `0.0005`, of the value it rounds.

**How to think about it.**

1. *What is being compared with what?* Always name the two routes: AD against a formula, AD against a finite difference, a full float against a rounded display. Each pair has a different expected gap.
2. *Where does the expected gap come from?* AD against a formula: only float rounding, a few units of 10⁻¹⁶ times the size. Finite difference against a formula: truncation plus round-off, about 10⁻¹¹ here (the first step-by-step part). Display against float: up to 5×10⁻⁴.
3. *Why both terms?* Near zero, `rtol · max(|a|,|b|)` shrinks to nothing and any tiny gap would fail; `atol` provides a floor. For large numbers, a fixed `atol` would be too strict; `rtol` scales with size.
4. *When is the allowance chosen?* Before the run (the protocol fixes `atol = rtol = 10⁻¹²` for AD checks and `atol = 10⁻⁸`, `rtol = 10⁻⁷` for finite-difference checks). Choosing it after seeing the gap turns a test into a description.
5. *What does a pass show?* That these two routes agree at this point within this allowance. Not that both are right: two routes that share a mistake agree perfectly.

**By hand, every step.** Apply the rule to the recreation's numbers (the report (not included in public edition)'s finite-difference table and the survey's display).

Comparison 1: finite difference against the formula for `∂f/∂x₁`, with `a = 5.5`, `b = 5.499999999933387`, `atol = 10⁻⁸`, `rtol = 10⁻⁷`.

1. Gap: `|5.5 − 5.499999999933387| = 0.000000000066613 ≈ 6.661×10⁻¹¹`.
2. Larger size: `max(5.5, 5.4999…) = 5.5`.
3. Relative part: `10⁻⁷ × 5.5 = 5.5×10⁻⁷`.
4. Allowance: `10⁻⁸ + 5.5×10⁻⁷ = 0.1×10⁻⁷ + 5.5×10⁻⁷ = 5.6×10⁻⁷`.
5. `6.661×10⁻¹¹ ≤ 5.6×10⁻⁷`: pass. The **scaled error** gap/allowance is `6.661×10⁻¹¹ / 5.6×10⁻⁷ ≈ 1.19×10⁻⁴`, far below 1; the report records the largest scaled error among its finite-difference checks as about 0.000119.

Comparison 2: the survey's display 1.716 against the float `2 − cos 5 ≈ 1.7163378145367738` (the displayed float approximation).

1. Gap: `1.7163378… − 1.716 = 0.0003378…`.
2. With the AD allowance (`atol = rtol = 10⁻¹²`): allowance `10⁻¹² + 10⁻¹² × 1.716… ≈ 2.716×10⁻¹²`. The gap is about 10⁸ times larger: fail.
3. With the display allowance (`atol = 0.0005`, `rtol = 0`): `0.0003378 ≤ 0.0005`: pass.
4. Conclusion: the display is consistent with our value at its own precision, and useless as a high-precision reference. That is the original text's point about "three-decimal displays at tolerance 10⁻¹²".

**In Python, line by line.** The finite-difference audit as the recreation does it (dividing by the stored separation), then the four comparisons.

<!-- run:DOC01-30 -->
```python
import math


def f(x1, x2):
    return math.log(x1) + x1 * x2 - math.sin(x2)


def passes(a, b, atol, rtol):
    """The protocol's rule: |a - b| <= atol + rtol * max(|a|, |b|)."""
    allowance = atol + rtol * max(abs(a), abs(b))
    return abs(a - b), allowance, abs(a - b) <= allowance


exact = [5.5, 2.0 - math.cos(5.0)]
h = 1e-5
fd = []
for i, center in enumerate((2.0, 5.0)):
    lower, upper = center - h, center + h
    span = upper - lower                              # the separation actually stored
    lo_pt, hi_pt = [2.0, 5.0], [2.0, 5.0]
    lo_pt[i], hi_pt[i] = lower, upper
    fd.append((f(*hi_pt) - f(*lo_pt)) / span)
    print(f"x{i + 1}: 2h = {2 * h!r}, stored span = {span!r}, relative gap {abs(span - 2 * h) / (2 * h):.1e}")
print("finite differences:", fd)
for name, a, b, atol, rtol in [
        ("FD vs formula, x1  ", fd[0], exact[0], 1e-8, 1e-7),
        ("FD vs formula, x2  ", fd[1], exact[1], 1e-8, 1e-7),
        ("display 1.716 vs x2", 1.716, exact[1], 1e-12, 1e-12),
        ("display 1.716 vs x2", 1.716, exact[1], 5e-4, 0.0)]:
    err, allow, ok = passes(a, b, atol, rtol)
    print(f"{name}: |a-b| = {err:.3e}  allowance = {allow:.3e}  pass = {ok}  scaled = {err / allow:.2e}")
```

<!-- out:DOC01-30 -->
```text
x1: 2h = 2e-05, stored span = 2.0000000000131024e-05, relative gap 6.6e-12
x2: 2h = 2e-05, stored span = 1.9999999999242846e-05, relative gap 3.8e-11
finite differences: [5.499999999933387, 1.7163378145152184]
FD vs formula, x1  : |a-b| = 6.661e-11  allowance = 5.600e-07  pass = True  scaled = 1.19e-04
FD vs formula, x2  : |a-b| = 2.156e-11  allowance = 1.816e-07  pass = True  scaled = 1.19e-04
display 1.716 vs x2: |a-b| = 3.378e-04  allowance = 2.716e-12  pass = False  scaled = 1.24e+08
display 1.716 vs x2: |a-b| = 3.378e-04  allowance = 5.000e-04  pass = True  scaled = 6.76e-01
```

- Lines 8 to 11, `passes`: the protocol's rule. It returns the gap, the allowance and the verdict, so that the size of a pass is visible, not only its truth value.
- Lines 17 and 18: for each input, the two displaced coordinates `center ± h`.
- Line 19: `span = upper − lower`, the distance between the two stored floats. It is not exactly `2h`: `2.0 + 1e-5` and `2.0 − 1e-5` are rounded to the nearest floats, so their difference is `2.0000000000131024e-05`. Dividing by `2h` instead would add a relative error of 6.6×10⁻¹² for x₁ and 3.8×10⁻¹¹ for x₂, comparable to the finite-difference error we are trying to measure. This is why [recreate.py](recreate.py) divides by the actual separation.
- Lines 20 to 22: build the two displaced points and form the quotient.
- Output: the finite differences are `5.499999999933387` and `1.7163378145152184`, the same floats as the report's table. Comparisons 1 and 2 of the hand work: both finite-difference checks pass with scaled error 1.19×10⁻⁴; the display fails at 10⁻¹² (scaled error 1.24×10⁸) and passes with its own allowance (scaled error 0.68).

**Picture.**

![Log-log chart. Horizontal axis: size of the compared numbers, from 0.1 to 100. Vertical axis: gap or allowance, from 1e-17 to 1e-2. Two rising lines are the protocol's allowances: atol=1e-8, rtol=1e-7 for finite-difference checks, and atol=rtol=1e-12 for AD checks; a horizontal line at 5e-4 is the three-decimal display allowance. Points mark observed gaps: the AD-against-formula gap 8.9e-16 at size 5.85 below the AD line; the two finite-difference gaps 6.7e-11 and 2.2e-11 below the finite-difference line but above the AD line; the two display gaps 7.1e-5 and 3.4e-4 below the display line and far above both other lines.](../../figures/DOC01_tolerance.png)

Read the three lines first: each is an allowance as a function of the size of the numbers compared. Then read the points: each is a gap observed in this walkthrough or recorded in the report. A point below a line passes that line's test. The AD point sits below every line; the finite-difference points pass their own line and would fail the AD line; the display points pass only the display line. Conclude: an allowance belongs to a pair of routes. Using the wrong one either fails a correct result (the display at 10⁻¹²) or passes a wrong one (an AD bug of size 10⁻⁸ would pass the finite-difference line).

**Common mistake.** Assuming that library "close" functions use the protocol's rule. They do not, and they do not agree with each other.

<!-- run:DOC01-31 -->
```python
import math

import numpy as np

a, b = 1.0, 0.9
print("np.isclose(a, b, rtol=0.1, atol=0):", bool(np.isclose(a, b, rtol=0.1, atol=0)))
print("np.isclose(b, a, rtol=0.1, atol=0):", bool(np.isclose(b, a, rtol=0.1, atol=0)))
print("math.isclose(a, b, rel_tol=0.1):   ", math.isclose(a, b, rel_tol=0.1))
print("math.isclose(b, a, rel_tol=0.1):   ", math.isclose(b, a, rel_tol=0.1))

x, y = 1e-9, 0.0
print("np.isclose(1e-9, 0) with defaults:  ", bool(np.isclose(x, y)))
print("math.isclose(1e-9, 0) with defaults:", math.isclose(x, y))
```

<!-- out:DOC01-31 -->
```text
np.isclose(a, b, rtol=0.1, atol=0): False
np.isclose(b, a, rtol=0.1, atol=0): True
math.isclose(a, b, rel_tol=0.1):    True
math.isclose(b, a, rel_tol=0.1):    True
np.isclose(1e-9, 0) with defaults:   True
math.isclose(1e-9, 0) with defaults: False
```

NumPy's `isclose(a, b)` scales the relative part by `|b|` only (its documentation gives the rule `absolute(a - b) <= (atol + rtol * absolute(b))` and notes that it "is not symmetric in a and b"), so swapping the arguments flips the verdict for 1.0 and 0.9. Python's `math.isclose` uses the larger of the two sizes and combines the two tolerances with `max` instead of `+`; its default absolute tolerance is 0, so `1e-9` is "not close" to 0, while NumPy's default `atol = 1e-08` calls it close. How to notice: a test whose result changes when you swap the arguments, or a comparison with zero that fails for every tiny number. The repair: write the rule you mean (as `passes` above, or the recreation's `comparison`), state `atol` and `rtol`, and put the reference value where the library expects it.

**Why a researcher cares.** Every gradient check is one of these comparisons. [Chapter 15, section 15.10](../../../tutorial/15_backprop_by_hand.md) uses a relative error `|a−n|/(|a|+|n|)` with a noise floor of 10⁻¹⁰ below which entries count as exact, for the reason item 3 above gives: an entry whose true gradient is zero would otherwise look 100 % wrong. When you report a reproduction, the same discipline applies to the paper's numbers: a BLEU score or a loss printed to one decimal is a display. Check whether the reproduced value rounds to that display under the stated rule. The position of a differing digit is not enough: 1.26 rounds to 1.3 under nearest rounding, so it is inconsistent with a reported 1.2; its gap 0.06 exceeds the half-tenth allowance 0.05.

## Translation practice

Translate “change both inputs along (2,−3)” into input pairs `(2,2)` and `(5,−3)`: first slot value, second slot direction component. Translate “differentiate minus one half of the output” into reverse seed −1/2, not a changed input point. Translate “this input is used twice” into two accumulated dependency contributions.

Repair these statements aloud. “The tangent is the next parameter value” confuses a local response with an update policy. “ε must be very small” confuses a formal dual symbol with a finite-difference step. “The graph ran successfully, so its gradient is valid” ignores primitive rules, domains, branches, and accumulation. “The source's three decimals are a high-precision reference” ignores the purpose of rounded presentation.

Before executing the recreation, predict the final tangents for its three directions and the input adjoints for its three seeds. Then inspect an intermediate node where two routes combine. A discrepancy should lead to a specific local calculation or assumption, not an unexplained adjustment of tolerance.

## Exercises

Work through the [eighteen exercises](EXERCISES.md). They include a new dual-number composition, a vector-output map, an overwrite bug, a branch whose global function is smooth, domain rejection, and a numerical audit. Several problems change the mathematical request while preserving the same primal point.

## Worked solutions

The [worked solutions](SOLUTIONS.md) show each propagation step and explain rejected claims. Attempt each problem before reading its solution, then reconstruct the argument with the source closed. The exercises' additional fixtures are teaching examples; the recreation's declared experimental fixtures remain those in its protocol.

## Checkpoint

Explain why pairs implement the chain rule and why ε²=0 is an algebraic definition. Recover both partials of the selected function, one mixed JVP, and one scaled reverse result. Diagnose a lost shared contribution and a branch-boundary failure. Finally, run the documented checks and distinguish analytical identities, rounded source agreement, observed machine results, and untested claims.

This completes a scoped recreation of two instructional traces. It does not complete higher-order AD, array primitives, checkpointing, compiler transformations, framework benchmarking, or the broader survey. Use the [course map](../../COURSE_MAP.md) to retain those dependencies and remaining goals.

## Thinking like a researcher

### Questions to ask every time

Use this list, in this order, whenever a paper, a library or your own code produces a derivative.

1. **Object.** What is being differentiated: a formula, a finite-difference estimate, or a program's executed trace? Which output, with respect to which inputs?
2. **Shape.** How many inputs n and outputs m? Is the result a combination of columns `Jd` (JVP), a combination of rows `wᵀJ` (VJP, or its transpose `Jᵀw`), or the whole matrix? Basis seeds select individual columns or rows.
3. **Seed.** What seed was used: a direction at the inputs (forward) or a sensitivity at the outputs (reverse)? Is a direction normalized ("per unit of t" or "per unit distance")?
4. **Accumulation.** Is any value used more than once? Are its contributions added? Are internal adjoints fresh for this sweep, and do leaf gradients contain only the contributions intended for this accumulation window?
5. **Assumptions.** Is every primitive differentiable at its stored input, and inside its real domain? Could a branch flip for inputs near this one?
6. **Floats.** Can a value or a derivative overflow, underflow or become `nan`? Did a step sweep support the finite-difference estimate for this function and point? Its useful range depends on the function’s variation scale as well as precision; 10⁻⁵ to 10⁻⁶ was a starting range for our measured example.
7. **Cost.** Which mode suits n and m? What will the tape cost in memory?
8. **Evidence.** Against which independent route was it checked, with which allowance chosen before the run? What mistake would both routes share?

### Where this lives in real systems

Every pointer below was opened and checked on 2026-12-08.

- Reverse mode on every training step: `loss.backward()` in `code/01_first_taste.py` line 235 and `code/03_train_tiny_gpt.py` line 142, with the accumulators reset by `opt.zero_grad()` (line 141 of the second file).
- The recorded trace: DOC01-07 printed PyTorch's `grad_fn` records for the survey's function; [Chapter 15](../../../tutorial/15_backprop_by_hand.md) builds the same records by hand for every Transformer module (section 15.2) and checks them against central differences (section 15.10) and against PyTorch (section 15.12).
- Accumulation over two routes: the residual connection in [Chapter 15, section 15.8 (i)](../../../tutorial/15_backprop_by_hand.md); deliberate accumulation over micro-batches in [Chapter 10](../../../tutorial/10_training_and_inference.md) ("Big batches") and `code/15_systems_memory_and_flops.py` section F.
- The tape's memory and its reduction by recomputation: [Chapter 15, section 15.13](../../../tutorial/15_backprop_by_hand.md) and `code/15_systems_memory_and_flops.py` section E (line 373).
- The matrix form of both modes: [lesson 046](../../lessons/05_calculus/046_multivariable_chain_rule_and_reverse_mode.md), and the next document walkthrough, [Adam](../02_adam/TUTORIAL.md), which consumes the gradients produced here.

### A small investigation

The survey quotes a bound: reverse mode computes a gradient for a constant c times the cost of one evaluation, with "c < 6 and typically c ∼ [2, 3]". DOC01-25 measured c ≈ 4.66 on a chain of the survey's own terms. Does the ratio stay bounded for a different kind of function, a one-hidden-layer network `y = Σⱼ vⱼ tanh(Σᵢ Wⱼᵢ xᵢ)`, as the number of parameters grows from 6 to 8320?

Here `tanh` ("hyperbolic tangent") is `T(s) = (eˢ − e⁻ˢ)/(eˢ + e⁻ˢ)`. For example, `T(0) = (1−1)/(1+1) = 0`. To derive its local partial, name the numerator A and denominator B. Differentiating the exponentials gives `A′ = B` and `B′ = A`. The quotient rule then gives `T′ = (B²−A²)/B² = 1−(A/B)² = 1−T²`. Since B>0, division is valid for every real s. Once the value T is stored, computing this partial needs one multiplication and one subtraction.

- **Prediction, written before running.** The ratio (operations for one reverse-mode gradient with respect to all parameters) / (operations for one evaluation) stays between 2 and 6 and does not grow with the number of parameters.
- **Method.** Count every scalar operation, as in DOC01-25: one evaluation, and one recorded evaluation plus one backward sweep (two operations per edge; the partial `1 − tanh²` costs two operations). Widths H and input sizes d of (2,2), (8,8), (32,32), (128,64); random weights with seed 0. Check one weight's gradient against a central difference before printing.
- **Criterion, decided before running.** The prediction passes if every ratio lies in [2, 6] and the largest ratio minus the smallest is below 0.5.

<!-- run:DOC01-32 -->
```python
import math
import random

OPS = [0]


def count(k=1):
    OPS[0] += k


def evaluate(W, v, x):
    """y = sum_j v_j * tanh(sum_i W[j][i] * x_i), counting each scalar operation once."""
    y = 0.0
    for j in range(len(v)):
        s = 0.0
        for i in range(len(x)):
            s += W[j][i] * x[i]
            count(2)                                   # one multiply, one add
        y += v[j] * math.tanh(s)
        count(3)                                       # tanh, multiply, add
    return y


def gradient_by_tape(W, v, x):
    """Record a tape of the same operations, then one reverse sweep. Returns dy/dW, dy/dv."""
    tape = []                                          # records: (value, ((parent, partial), ...))

    def leaf(value):
        tape.append((value, ()))
        return len(tape) - 1

    def mul(a, b):
        count(1)
        tape.append((tape[a][0] * tape[b][0], ((a, tape[b][0]), (b, tape[a][0]))))
        return len(tape) - 1

    def add(a, b):
        count(1)
        tape.append((tape[a][0] + tape[b][0], ((a, 1.0), (b, 1.0))))
        return len(tape) - 1

    def tanh(a):
        t = math.tanh(tape[a][0])
        count(3)                                       # tanh, then the partial 1 - t*t: two ops
        tape.append((t, ((a, 1.0 - t * t),)))
        return len(tape) - 1

    Wi = [[leaf(w) for w in row] for row in W]
    vi = [leaf(c) for c in v]
    xi = [leaf(c) for c in x]
    y = leaf(0.0)
    for j in range(len(v)):
        s = leaf(0.0)
        for i in range(len(x)):
            s = add(s, mul(Wi[j][i], xi[i]))
        y = add(y, mul(vi[j], tanh(s)))
    bar = [0.0] * len(tape)
    bar[y] = 1.0
    for child in range(len(tape) - 1, -1, -1):
        for parent, partial in tape[child][1]:
            bar[parent] += bar[child] * partial
            count(2)                                   # one multiply, one add per edge
    return [[bar[k] for k in row] for row in Wi], [bar[k] for k in vi]


random.seed(0)
print(" width  inputs  parameters  ops(eval)  ops(reverse)  ratio")
for H, d in [(2, 2), (8, 8), (32, 32), (128, 64)]:
    W = [[random.uniform(-1, 1) for _ in range(d)] for _ in range(H)]
    v = [random.uniform(-1, 1) for _ in range(H)]
    x = [random.uniform(-1, 1) for _ in range(d)]
    OPS[0] = 0
    evaluate(W, v, x)
    base = OPS[0]
    OPS[0] = 0
    gW, gv = gradient_by_tape(W, v, x)
    rev = OPS[0]
    h = 1e-6                                           # spot-check one weight by a central difference
    W[0][0] += h
    up = evaluate(W, v, x)
    W[0][0] -= 2 * h
    down = evaluate(W, v, x)
    W[0][0] += h
    assert abs((up - down) / (2 * h) - gW[0][0]) < 1e-7
    print(f"{H:6d} {d:7d} {H * d + H:11d} {base:10d} {rev:13d} {rev / base:6.2f}")
```

<!-- out:DOC01-32 -->
```text
 width  inputs  parameters  ops(eval)  ops(reverse)  ratio
     2       2           6         14            70   5.00
     8       8          72        152           760   5.00
    32      32        1056       2144         10720   5.00
   128      64        8320      16768         83840   5.00
```

How the snippet works: `evaluate` is the plain network with a counter. `gradient_by_tape` builds the same computation from three recorded primitives (`mul`, `add`, `tanh`), each appending a record with its local partials, then runs the backward sweep of DOC01-19. The `assert` requires an absolute discrepancy below 10⁻⁷ for the single entry `gW[0][0]` against a central difference. At the largest fixture, that checks one of `128·64+128 = 8320` parameter derivatives, leaving 8319 unchecked. It checks neither those entries nor the operation counter; the counts need the separate arithmetic argument below.

- **Result.** The ratio is 5.00 at every size, from 6 to 8320 parameters: inside [2, 6], with zero spread. The prediction passes. The ratio is exact here because every primitive has the same 5-to-1 cost ratio: each binary operation costs 1 in the evaluation, and `1 + 2·2 = 5` in the reverse route (its value, then one multiply and one add for each of its two edges). The unary tanh costs 1 in the evaluation and `1 + 2 + 2·1 = 5` in the reverse route: its value, two operations for its partial, and two for its one edge. Per hidden unit, the counts are `2d+3` and `10d+15 = 5(2d+3)`.
- **What would have changed my mind.** A ratio that grew with the width (for example, if the backward sweep visited every parameter once per hidden unit) would have contradicted the claim that one reverse pass gives the whole gradient for a constant factor.
- **What this shows and does not show.** It shows the constant-factor property in an operation-count model for one more function class. It does not measure time: on a GPU, memory traffic and kernel launches dominate, and the measured ratio can differ. Our c (5.0 here, 4.66 before) is above the survey's "typically 2 to 3", because this model counts computing nontrivial local partials (`1/x`, `cos`, `1−tanh²`) and both a multiply and an add on every backward edge, even for a partial of 1 or an accumulator still at 0; a different counting model gives a different constant. The bound c < 6 itself is the survey's citation of Griewank and Walther, not something this experiment proves.

### Say it in one minute

Practise this aloud until you can say it without reading.

"There are three ways to get a derivative. Symbolic differentiation applies the rules to a formula and returns a formula; it can blow up in size. Finite differences evaluate the function at two nearby points; they have truncation error that shrinks with the step and round-off error that grows as the step shrinks, so the useful step depends on the function’s variation scale, the method and precision. In this float64 example, central differences keep about ten to eleven significant digits near their best step, and forward differences about eight. Automatic differentiation runs the program and, beside every elementary operation, computes that operation's local derivative from the stored values, then combines them with the chain rule. Forward mode carries a tangent beside each value; one pass gives the derivative along one input direction, a Jacobian-vector product; dual numbers with epsilon squared equal to zero are the algebra behind it. Reverse mode first records the operations on a tape, then walks the tape backwards from a seed on the output, adding each row's adjoint times the local partial into its inputs' adjoints; one pass gives the gradient of one output with respect to every input, a vector-Jacobian product. Shared values receive one contribution per use, added into fresh internal adjoints for each sweep; completed leaf gradients may then accumulate across micro-batches for one update. Forward mode needs one pass per input, reverse mode one per output, so training a model with millions of parameters and one loss uses reverse mode, at the price of storing the tape. AD differentiates the trace that ran: at branch points, corners, or outside a function's domain it can return a number that is not a derivative."

## More practice, fully worked

Work each problem on paper before you read its solution. The problems go from routine to hard.

**Problem 1 (by hand: a new point with exact values).** Fill the forward table of the survey's f at (1, π) with seed (0, 1). Then give the full gradient at (1, π) exactly and check it with Way 1.

*Solution.* Primals: `v-1 = 1`, `v0 = π`, `v1 = ln 1 = 0`, `v2 = 1·π = π`, `v3 = sin π = 0`, `v4 = 0 + π = π`, `v5 = π − 0 = π`.

1. Seed: `v̇-1 = 0`, `v̇0 = 1`.
2. `v̇1 = v̇-1 / v-1 = 0/1 = 0`. (Logarithm rule.)
3. `v̇2 = v̇-1·v0 + v-1·v̇0 = 0·π + 1·1 = 1`. (Product rule.)
4. `v̇3 = v̇0·cos v0 = 1·cos π = −1`. (Sine rule; cos π = −1.)
5. `v̇4 = 0 + 1 = 1`. (Sum.)
6. `v̇5 = v̇4 − v̇3 = 1 − (−1) = 2`. (Difference.) So `∂f/∂x₂(1, π) = 2`.
7. The seed (1, 0) gives `v̇1 = 1/1 = 1`, `v̇2 = 1·π + 1·0 = π`, `v̇3 = 0`, `v̇4 = 1 + π`, `v̇5 = 1 + π`.
8. Gradient: `(1 + π, 2)`.
9. Way 1: `1/x₁ + x₂ = 1 + π` and `x₁ − cos x₂ = 1 − (−1) = 2`. The same.

**Problem 2 (by hand: reverse mode with a shared intermediate).** Let `u = x + y`, `s = u × u`, `L = s + 3u`, at (x, y) = (1, 2). Fill the reverse table with seed `L̄ = 1`, showing every update before and after. Check with a formula.

*Solution.* Primals: `u = 3`, `s = 9`, `L = 9 + 9 = 18`. Records: `L` reads `s` (partial 1) and `u` (partial 3); `s` reads `u` twice (partial `u = 3` each time); `u` reads x and y (partials 1 and 1).

1. Row L: `s̄ = 0 + 1·1 = 1`; `ū = 0 + 1·3 = 3`.
2. Row s, first edge: `ū = 3 + s̄·3 = 3 + 3 = 6`.
3. Row s, second edge: `ū = 6 + s̄·3 = 6 + 3 = 9`. (u is used three times in total: twice by s, once by L. Each use adds.)
4. Row u: `x̄ = 0 + ū·1 = 9`; `ȳ = 0 + ū·1 = 9`.
5. Formula: `L = u² + 3u`, so `dL/du = 2u + 3 = 2·3 + 3 = 9`, and `∂u/∂x = ∂u/∂y = 1`, giving `(9, 9)`. The same.

**Problem 3 (find and repair the error).** A student writes the backward sweep below and gets a zero gradient. Find the error, explain why the output is exactly zero, and repair it.

<!-- run:DOC01-33 -->
```python
import math

x1, x2 = 2.0, 5.0
tape = [(x1, ()), (x2, ()), (math.log(x1), ((0, 1 / x1),)), (x1 * x2, ((0, x2), (1, x1))),
        (math.sin(x2), ((1, math.cos(x2)),))]
tape.append((tape[2][0] + tape[3][0], ((2, 1.0), (3, 1.0))))
tape.append((tape[5][0] - tape[4][0], ((5, 1.0), (4, -1.0))))


def backward(order):
    bar = [0.0] * len(tape)
    bar[6] = 1.0
    for child in order:
        for parent, partial in tape[child][1]:
            bar[parent] += bar[child] * partial
    return bar[0], bar[1]


print("top to bottom (buggy):", backward(range(7)))
print("bottom to top (fixed):", backward(range(6, -1, -1)))
```

<!-- out:DOC01-33 -->
```text
top to bottom (buggy): (0.0, 0.0)
bottom to top (fixed): (5.5, 1.7163378145367738)
```

*Solution.*

1. The error: the student's loop visits the records in forward order, `range(7)` = 0, 1, …, 6.
2. Trace it: records 0 and 1 have no parents. Record 2 (v1) sends `bar[2]·(1/2)` to x₁, but `bar[2]` is still 0, because v1's adjoint arrives only from record 5 (v4), which has not been processed yet. So it sends 0.
3. The same happens for records 3, 4 and 5: each sends its adjoint before receiving it, so each sends 0.
4. Record 6 (v5) is processed last. It correctly sets `bar[5] = 1` and `bar[4] = −1`, but nobody reads them afterwards.
5. So the inputs receive nothing: the gradient is `(0.0, 0.0)`, as printed.
6. The rule broken: a row's adjoint is complete only after all rows that read it have been processed; those rows are later in the tape, so the sweep must run from the last record to the first.
7. Repair: `range(len(tape) - 1, -1, -1)`. The second line of the output gives `(5.5, 1.7163378145367738)`.

**Problem 4 (explain aloud).** A colleague asks: "Why does PyTorch train networks with reverse mode? Isn't forward mode simpler?" Give a model answer of about one minute.

*Model answer.* "Forward mode is simpler: it carries one extra number beside every value and needs no stored record. But one forward pass answers one question: how every output changes along one input direction. A training loss has one output and millions of parameters, so forward mode would need one pass per parameter, millions of passes, to get the gradient. Reverse mode answers the opposite question: how one output depends on every input. After one forward evaluation that records a tape, a single backward sweep gives the derivative of the loss with respect to every parameter, for a few times the cost of one evaluation. The price is memory: the tape, which holds the activations, must be kept until the backward sweep. For a function with one input and many outputs, forward mode would be the better choice, and PyTorch offers it as `torch.func.jvp`."

**Problem 5 (coding).** Add division to the `Dual` class and differentiate `g(x) = x/(1 + x²)` at x = 2 with exact fractions. Compare with the formula `g′(x) = (1 − x²)/(1 + x²)²`.

<!-- run:DOC01-34 -->
```python
from fractions import Fraction


class Dual:
    def __init__(self, a, b=0):
        self.a, self.b = a, b

    def __repr__(self):
        return f"{self.a} + {self.b}ε"

    @staticmethod
    def lift(o):
        return o if isinstance(o, Dual) else Dual(o)

    def __add__(self, o):
        o = Dual.lift(o)
        return Dual(self.a + o.a, self.b + o.b)

    def __mul__(self, o):
        o = Dual.lift(o)
        return Dual(self.a * o.a, self.a * o.b + self.b * o.a)

    def __truediv__(self, o):
        o = Dual.lift(o)
        # (a + b eps) / (c + d eps) = (a + b eps) * (1/c - (d/c^2) eps)
        return Dual(self.a / o.a, (self.b * o.a - self.a * o.b) / (o.a * o.a))

    __radd__ = __add__
    __rmul__ = __mul__


def g(x):
    return x / (1 + x * x)


x = Dual(Fraction(2), Fraction(1))
print("g(2 + eps)        =", g(x))
print("formula (1-x^2)/(1+x^2)^2 at 2 =", Fraction(1 - 4, (1 + 4) ** 2))
```

<!-- out:DOC01-34 -->
```text
g(2 + eps)        = 2/5 + -3/25ε
formula (1-x^2)/(1+x^2)^2 at 2 = -3/25
```

*Solution.*

1. Derive the division rule from the inverse of the dual-numbers part: `1/(c + dε) = 1/c − (d/c²)ε`, valid for c ≠ 0.
2. Multiply: `(a + bε)(1/c − (d/c²)ε) = a/c + (b/c − ad/c²)ε` (the ε² term is dropped).
3. Put the ε coefficient over `c²`: `b/c − ad/c² = (bc − ad)/c²`. This is the quotient rule. Python calls `__truediv__` for `/`; lines 23 to 26 implement this rule for two Dual objects.
4. `@staticmethod` (line 11) marks `lift` as a function stored in the class that does not receive `self`; it converts a plain number to a constant dual number.
5. By hand at x = 2 + ε: `x·x = 4 + 4ε`; `1 + x·x = 5 + 4ε`; `x/(1 + x·x)`: primal `2/5`, tangent `(1·5 − 2·4)/25 = (5 − 8)/25 = −3/25`.
6. The output `2/5 + -3/25ε` agrees with the formula `(1 − 4)/25 = −3/25` exactly.

**Problem 6 (connects to machine learning).** One logistic-regression example: input x = 2, label y = 1, parameters w = 0.5, b = −1. The loss is `L = −ln σ(wx + b)` with `σ(z) = 1/(1 + e⁻ᶻ)`. Compute `∂L/∂w` and `∂L/∂b` by reverse mode by hand and check with PyTorch.

The binary cross-entropy loss is `−y ln p − (1−y) ln(1−p)`, with `p = σ(z)`. Here y=1, so it reduces to `−ln p`; the snippet records y but has already substituted 1 into both loss expressions. Changing only y in that snippet does not implement the other label’s loss.

Derive the sigmoid rule before using it: `σ(z) = (1+e⁻ᶻ)⁻¹`, so the chain rule gives `σ′(z) = −(1+e⁻ᶻ)⁻²·(−e⁻ᶻ) = e⁻ᶻ/(1+e⁻ᶻ)²`. Also `1−p = e⁻ᶻ/(1+e⁻ᶻ)`. Multiplying p by this expression yields `σ′(z) = p(1−p)`.

<!-- run:DOC01-35 -->
```python
import math

import torch

x, y = 2.0, 1.0                     # one example: input 2, label 1
w, b = 0.5, -1.0                    # current parameters

# By hand, as a trace: z = w*x + b, p = sigmoid(z), L = -ln(p)
z = w * x + b
p = 1 / (1 + math.exp(-z))
L = -math.log(p)
L_bar = 1.0
p_bar = L_bar * (-1 / p)            # dL/dp
z_bar = p_bar * p * (1 - p)         # sigmoid'(z) = p(1-p)
w_bar, b_bar = z_bar * x, z_bar * 1.0
print(f"z = {z}, p = {p}, L = {L!r}")
print(f"by hand: p_bar = {p_bar}, z_bar = {z_bar}, dL/dw = {w_bar}, dL/db = {b_bar}")

wt = torch.tensor(w, dtype=torch.float64, requires_grad=True)
bt = torch.tensor(b, dtype=torch.float64, requires_grad=True)
Lt = -torch.log(torch.sigmoid(wt * x + bt))
Lt.backward()
print(f"torch:   L = {Lt.item()!r}, dL/dw = {wt.grad.item()}, dL/db = {bt.grad.item()}")
```

<!-- out:DOC01-35 -->
```text
z = 0.0, p = 0.5, L = 0.6931471805599453
by hand: p_bar = -2.0, z_bar = -0.5, dL/dw = -1.0, dL/db = -0.5
torch:   L = 0.6931471805599453, dL/dw = -1.0, dL/db = -0.5
```

*Solution.* Forward trace:

1. `z = wx + b = 0.5·2 + (−1) = 1 − 1 = 0`.
2. `p = σ(0) = 1/(1 + e⁰) = 1/2`.
3. `L = −ln(1/2) = ln 2 ≈ 0.693147`.

Reverse sweep, seed `L̄ = 1`:

4. `L = −ln p`, local partial `−1/p = −2`: `p̄ = 1·(−2) = −2`.
5. `p = σ(z)`, local partial `σ′(z) = p(1 − p) = (1/2)(1/2) = 1/4`: `z̄ = −2·(1/4) = −1/2`.
6. `z = wx + b`, local partials x = 2 (toward w) and 1 (toward b): `w̄ = −1/2·2 = −1`, `b̄ = −1/2·1 = −1/2`.
7. Check by simplifying the product: `∂L/∂z = (−1/p)·p(1−p) = −(1−p) = p−1 = 1/2−1 = −1/2`. This is p−y for this example’s label y=1. The same as step 5.
8. PyTorch prints `dL/dw = -1.0`, `dL/db = -0.5`. With a learning rate η>0 (the positive step-size multiplier), a gradient-descent step `w ← w − η w̄ = w + η` therefore increases w, which increases z and the predicted probability of the correct label 1.

**Problem 7 (hard: a proof).** Prove that in forward mode every tangent is a linear function of the seed: if the seeds d and d′ give tangents `v̇ᵢ` and `v̇ᵢ′` in row i, then the seed `αd + βd′` gives `αv̇ᵢ + βv̇ᵢ′` in every row. Conclude that forward mode with seed d computes `J d`.

*Solution.*

- *What is to be shown:* for every row i, tangent(αd + βd′) = α·tangent(d) + β·tangent(d′). The primals are the same for all three seeds (the point does not change).
- *What may be assumed:* the pair rules; every rule computes the new tangent as a sum of the input tangents multiplied by numbers that depend only on primals (rules 1 to 5 of the forward-mode part).

1. Input rows: the tangent is the seed component itself, so the claim holds: `αdⱼ + βdⱼ′`.
2. Take a working row i and suppose the claim holds for all earlier rows (induction hypothesis).
3. Row i's tangent is `cⱼ v̇ⱼ + cₖ v̇ₖ`, where `cⱼ`, `cₖ` are the local partials (for example `cⱼ = vₖ`, `cₖ = vⱼ` for a product). They depend on primals only, so they are the same for all three seeds.
4. For the seed `αd + βd′`, the hypothesis gives the input tangents `αv̇ⱼ + βv̇ⱼ′` and `αv̇ₖ + βv̇ₖ′`.
5. So row i's tangent is `cⱼ(αv̇ⱼ + βv̇ⱼ′) + cₖ(αv̇ₖ + βv̇ₖ′) = α(cⱼv̇ⱼ + cₖv̇ₖ) + β(cⱼv̇ⱼ′ + cₖv̇ₖ′)`. (Distributive law, then regroup.)
6. The brackets are row i's tangents for d and for d′. The claim holds for row i; by induction, for every row.
For a unary row the same argument has one term: `cⱼ(αv̇ⱼ + βv̇ⱼ′) = αcⱼv̇ⱼ + βcⱼv̇ⱼ′`. A constant row has tangent zero for every seed. These cases complete the induction for all the primitives used here.

7. Conclusion: the output tangent is a linear function of the seed, so it equals `M d` for some matrix M. With `d = eᵢ` the forward-mode correctness argument gives column i of J, so M has the same columns as J: `M = J`, and the output tangent for seed d is `J d`. DOC01-16 checked the linearity numerically for d = (2, −3), row by row.

## Notebook

The companion notebook is [pqDOC01_automatic_differentiation.ipynb](../../../notebooks/prereq_steps/pqDOC01_automatic_differentiation.ipynb) (source of truth: `pqDOC01_automatic_differentiation.py` in the same folder, in Jupytext percent format). It follows this walkthrough's order: the three ways to get a derivative, the trace, forward mode with pairs and with a `Dual` class, directions, the reverse table and the tape, JVPs and VJPs, the operation counts, the branch traps and the comparison rule. Each code cell is preceded by what it does, a "Say it aloud" line and a "Predict first" prompt, and is followed by "What to notice". Values you can change are marked `# <- edit me`: the point, the seed, the direction, the finite-difference steps, the reverse seed and the sizes of the cost experiment. The notebook draws this walkthrough's figures live from `code/prereq_steps/figures/fDOC01.py`, adds an error-versus-step plot and a directional-slice plot that redraw for your own point and direction, checks the derivative formulas with SymPy, and ends with five "Try it" exercises, each with a worked answer cell that runs. It uses only the standard library, NumPy, Matplotlib and SymPy (no PyTorch), so it runs anywhere. Open it with `.venv/bin/jupyter lab notebooks/prereq_steps/pqDOC01_automatic_differentiation.ipynb` from the repository root.

## Sources

Every URL below was opened on 2026-12-08 and the cited statement was found on the page.

**Primary sources**

1. A. G. Baydin, B. A. Pearlmutter, A. A. Radul, J. M. Siskind, "Automatic Differentiation in Machine Learning: a Survey", *Journal of Machine Learning Research* 18(153):1–43, 2018. Landing page <https://jmlr.org/papers/v18/17-468.html>; publisher PDF <https://jmlr.org/papers/volume18/17-468/17-468.pdf> (read in full for the cited parts). Accessed 2026-12-08. Section 2.1 and Eqs. (1) and (2), Figure 2 (the three ways) and Figure 3 (error against step size), footnotes 5 to 7; Section 2.2 and Table 1 (expression swell, "only the values of intermediate sub-expressions"); Section 3 (evaluation trace, "Wengert list", the three-part notation, "AD is blind with respect to any operation, including control flow statements"); Section 3.1, Table 2 and Eq. (4) (tangents, JVP, directional derivative `∇f · r`); Section 3.1.1 and Eq. (5) (dual numbers, footnote 11 on pairs); Section 3.2 and Table 3 (adjoints, the two incremental steps for v̄0, `n c ops(f)` against `m c ops(f)` with "c < 6 and typically c ∼ [2, 3]", storage, the reason ML uses reverse mode); Section 5 (checkpointing, "not storing the full tape"); Section 5.3 (operator overloading, ADOL-C's "tape data structures"). Used in: every step-by-step part.
2. PyTorch Contributors, *PyTorch documentation*, version 2.15, `torch.Tensor.backward`. <https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.backward.html>. Accessed 2026-12-08. "This function accumulates gradients in the leaves - you might need to zero .grad attributes or set them to None before calling it"; a non-scalar tensor "additionally requires specifying a gradient". Used in: the reverse-mode part (DOC01-20, DOC01-21) and the JVP/VJP part.
3. PyTorch Contributors, *PyTorch documentation*, version 2.15, "Automatic differentiation package - torch.autograd". <https://docs.pytorch.org/docs/2.15/autograd.html>. Accessed 2026-12-08. Forward-mode AD: `make_dual` creates a "dual tensor" for forward AD; `unpack_dual` unpacks one; `dual_level` is the context manager inside which "all forward AD computation must occur"; `Tensor.retain_grad` "Enables this Tensor to have their grad populated during backward()". Used in: DOC01-14 and DOC01-20.
4. PyTorch Contributors, *PyTorch documentation*, version 2.15, "Autograd mechanics". <https://docs.pytorch.org/docs/2.15/notes/autograd.html>. Accessed 2026-12-08. The recorded graph is "a directed acyclic graph whose leaves are the input tensors and roots are the output tensors"; gradients by "tracing this graph from roots to leaves"; at non-differentiable points of a locally convex function, "use a subgradient of minimum norm". Used in: DOC01-07 and the Common mistake of the section on what AD differentiates.
5. PyTorch Contributors, *PyTorch documentation*, version 2.15, `torch.func.jvp`, `torch.func.vjp`, `torch.func.jacrev`. <https://docs.pytorch.org/docs/2.15/generated/torch.func.jvp.html>, <https://docs.pytorch.org/docs/2.15/generated/torch.func.vjp.html>, <https://docs.pytorch.org/docs/2.15/generated/torch.func.jacrev.html>. Accessed 2026-12-08. `jvp`: "Standing for the Jacobian-vector product", returns "(output, jvp_out)"; `vjp`: "Standing for the vector-Jacobian product", returns a function that "will return a tuple of each VJP"; `jacrev`: "Computes the Jacobian of func … using reverse mode autodiff". Used in: DOC01-17 and DOC01-23. Reopened 2026-12-08: default `chunk_size=None` is “equivalent to doing a single vmap over vjp”; `chunk_size=1` computes rows in a loop.
6. PyTorch Contributors, *PyTorch documentation*, version 2.15, `torch.optim.Optimizer.zero_grad`. <https://docs.pytorch.org/docs/2.15/generated/torch.optim.Optimizer.zero_grad.html>. Accessed 2026-12-08. Signature `Optimizer.zero_grad(set_to_none=True)`: "Reset the gradients of all optimized torch.Tensor s"; "Instead of setting to zero, set the grads to None. Default: True". Used in: DOC01-21.
7. Python Software Foundation, *The Python Language Reference*, version 3.13, "Data model", section "Emulating numeric types". <https://docs.python.org/3.13/reference/datamodel.html>. Accessed 2026-12-08. Reflected methods such as `__radd__` and `__rsub__` "are only called if the left operand does not support the corresponding operation and the operands are of different types"; the `x - y` example with `__rsub__`; `__init__` is "Called after the instance has been created"; `__repr__` computes the "official" string representation. Used in: the dual-numbers part (DOC01-13, DOC01-15).
8. Python Software Foundation, *The Python Standard Library*, version 3.13, "math". <https://docs.python.org/3.13/library/math.html>. Accessed 2026-12-08. `math.sin`/`math.cos`: "Return the sine of x radians"; `math.ulp`: the first float bigger than x is `x + ulp(x)`; `math.isclose`: `abs(a-b) <= max(rel_tol * max(abs(a), abs(b)), abs_tol)` with `abs_tol` defaulting to `0.0`, so `isclose(x, 0)` is "False for any nonzero x"; the implementation raises `ValueError` "for invalid operations like sqrt(-1.0) or log(0.0)". Used in: DOC01-03, DOC01-28, DOC01-31.
9. NumPy Developers, *NumPy v2.5 Manual*, `numpy.isclose`. <https://numpy.org/doc/2.5/reference/generated/numpy.isclose.html>. Accessed 2026-12-08. Rule `absolute(a - b) <= (atol + rtol * absolute(b))`, defaults `rtol=1e-05`, `atol=1e-08`; "the above equation is not symmetric in a and b". Used in: DOC01-31.
10. SymPy Development Team, *SymPy 1.14.0 documentation*, "Core" (`count_ops`). <https://docs.sympy.org/latest/modules/core.html>. Accessed 2026-12-08. `Basic.count_ops`: "Wrapper for count_ops that returns the operation count". Used in: DOC01-08.

11. Python Software Foundation, Python 3.13, “Floating-Point Arithmetic: Issues and Limitations”. <https://docs.python.org/3.13/tutorial/floatingpoint.html>. Opened 2026-12-08: “first 53 bits starting with the most significant bit”. Used for the float-spacing derivation after DOC01-05. Reopened 2026-12-08: “every float operation can suffer a new rounding error”; used for accumulated evaluation error after DOC01-03.
12. Python Software Foundation, Python 3.13, `isinstance`. <https://docs.python.org/3.13/library/functions.html#isinstance>. Opened 2026-12-08: “Return `True` if the object argument is an instance of the classinfo argument”. Used for DOC01-13’s type check.
13. Python Software Foundation, Python 3.13, “Unpacking Argument Lists”. <https://docs.python.org/3.13/tutorial/controlflow.html#unpacking-argument-lists>. Opened 2026-12-08: “unpack the arguments out of a list or tuple”. Used with `math.hypot` (Sources 8) in DOC01-18.
14. Vaswani et al., *Attention Is All You Need*, §3.3. <https://arxiv.org/html/1706.03762v7#S3.SS3>. Opened 2026-12-08: “two linear transformations with a ReLU activation in between”. Used to scope the ReLU example.
15. Devlin et al., *BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding*, Appendix A.2. <https://arxiv.org/html/1810.04805v2>. Opened 2026-12-08: “We use a gelu activation” and “rather than the standard relu”. A concrete counterexample to universal ReLU use.

16. SymPy Development Team, *SymPy 1.14.0 documentation*, “Advanced Expression Manipulation”. <https://docs.sympy.org/latest/tutorials/intro-tutorial/manipulation.html>. Opened 2026-12-08: `x + x` “was automatically converted” into `2*x`. Used for the distinction between automatic simplification and an explicit expansion in DOC01-08.

**Secondary sources to expand with**

- A. Karpathy, *micrograd*. <https://github.com/karpathy/micrograd>. Accessed 2026-12-08. "A tiny scalar-valued autograd engine and a neural net library on top of it with PyTorch-like API": the reverse-mode `Value` class of lesson 046 grown into a small neural-network library; read it after DOC01-19.
- M. Blondel and V. Roulet, *The Elements of Differentiable Programming*, arXiv:2403.14606 (first version 21 March 2024). <https://arxiv.org/abs/2403.14606>. Accessed 2026-12-08. A book-length treatment of forward and reverse mode, JVPs and VJPs, and differentiating through control flow and optimization, with the same vocabulary as this walkthrough.
- [Lesson 046](../../lessons/05_calculus/046_multivariable_chain_rule_and_reverse_mode.md) and [neural-network chapter 05](../../research/neural_networks/05_building_a_scalar_autodiff_engine.md) of this course: the matrix form of both modes and a validated scalar reverse-mode engine.

**Unverified**

- The bound "c < 6 and typically c ∼ [2, 3]" is quoted from the survey, which attributes it to A. Griewank and A. Walther, *Evaluating Derivatives* (2nd edition, SIAM, 2008). The publisher's page refused automated access (HTTP 403), so the book itself was not opened; DOC01-25 and DOC01-32 measured c only in their own operation-count models.
- The history in the survey (Wengert 1964, Linnainmaa, Speelpenning) is mentioned only through the survey's own text; the original papers were not opened.

[Tutorial index](../README.md) · [Next walkthrough: Adam](../02_adam/TUTORIAL.md) · [Course map](../../COURSE_MAP.md)
