# 050 Differential equations and Euler error

<!-- steps-layer: 2026-12-08 -->

This lesson has a step-by-step layer added on 2026-12-08. The original text is unchanged. Each section is followed by a "Step by step" part that slows it down: how to say each formula, how to think about it, the algebra by hand with no step skipped, the same thing in Python line by line, and a picture. Run every snippet yourself. Each snippet is a complete program: paste it into a new file, run it, and compare your output with the output printed under it. The layer works Euler's method by hand beside the exact solution, measures how the error falls when the step is halved, shows what happens when the step is too large, and reads gradient descent as Euler's method on a differential equation.

## Prerequisites

Complete functions and sequences, linear algebra 021–023, and calculus 037–047. We use continuous functions, completeness, geometric sums, the fundamental theorem of calculus, Taylor bounds, and the chain rule. The Python example uses loops and `Fraction` from the earlier programming lessons. Lessons 048–049 connect this material to optimization but are not needed for the proofs here.

## Learning goals

Distinguish an equation for an unknown number from an equation for an unknown function. Solve and verify simple initial-value problems, identify what makes a solution unique, prove a local existence and uniqueness theorem under explicit hypotheses, and derive Euler's method with a finite-time error bound. Separate the behavior of a differential equation from the behavior of its numerical approximation.

## A law of change needs an initial condition

An **ordinary differential equation**, or ODE, relates an unknown function of one independent variable to its derivatives. Here time t is real and the state y(t) is a real number. A first-order explicit equation has the form

```text
y′(t) = F(t,y(t)).
```

“First-order” means that only the first derivative appears; “explicit” means it is isolated on the left. An **initial-value problem** also specifies y(t₀)=y₀. A solution on an interval is a differentiable function satisfying the equation at every point and the initial value. A finite table of numbers, or a curve drawn through it, is not by itself such a solution.

For y′=a y, the function y(t)=y₀ exp(a(t−t₀)) is a solution: differentiating and substituting verifies both requirements. It is the only solution on an interval containing t₀. Indeed, for any solution, the product rule makes the derivative of exp(−a(t−t₀))y(t) zero. The mean value theorem makes that product constant, with value y₀. This proof handles y₀=0 without dividing by y.

The coefficient a has units inverse time if y carries fixed state units. Positive a gives growth, negative a gives decay, and a=0 gives a constant. The initial condition selects one member of a family of solutions. Describing y′=a y alone as “the exponential starting at one” silently inserts missing data.

### Step by step: a law of change needs an initial condition

This part explains what kind of equation a differential equation is, what counts as a solution, why an initial condition is needed, and how the uniqueness proof for `y′=ay` works, one line at a time.

#### Idea 1: the unknown is a function

**Say it aloud.** Read `y′(t)=F(t,y(t))` symbol by symbol as "y prime of t equals F of t and y of t". By meaning, as the original text says: "the time derivative of y equals F evaluated at the current time and state." In plain words: "at every instant, the rate at which y changes is given by a rule that looks at the time and at the present value of y." Read `y(t₀)=y₀` as "y of t zero equals y zero"; by meaning: "the state at the starting time is the given number y zero." Do not read `y′=ay` as "y prime equals a times y, so y is some number": y is not a number to solve for. It is a whole function of t.

**How to think about it.** Ask these questions in order.

1. *What kind of object is the unknown?* A function `y` that takes a time and returns a state. An ordinary equation such as `2x+1=7` asks for a number. A differential equation asks for a function.
2. *What kind of object is F?* A function of two numbers, a time and a state, that returns a rate. It is given. It is called the **rate law** or the right-hand side.
3. *What are the units?* If t is in seconds and y in metres, then `y′` is in metres per second, so F must return metres per second.
4. *What is a solution?* A differentiable function on an interval that makes the equation true at every t of that interval and has the right starting value. Two things must be checked: the equation, and the initial value.
5. *What is the smallest example?* `y′=ay`: the rate is proportional to the present state. Here `F(t,y)=ay` does not look at t at all.
6. *What is it not saying?* It does not give y directly. It gives the slope that y must have at each point. A table of numbers is not a solution either, as the original text says; a solution is a function that satisfies the law at every time, not only at the tabulated ones.

"Ordinary" means one independent variable (here t). "First-order" means the highest derivative that appears is the first. "Explicit" means the equation is already solved for `y′`.

**By hand, every step.** Check that `y(t)=5·exp(−3(t−2))` solves `y′=−3y` with `y(2)=5`. Here `a=−3`, `t₀=2`, `y₀=5`.

1. Initial value: `y(2)=5·exp(−3·0)=5·exp(0)=5·1=5`. (Substitution; `exp(0)=1`.)
2. Differentiate. The function is 5 times `exp(u)` with `u=−3(t−2)`. The derivative of `exp(u)` in u is `exp(u)`, and `du/dt=−3`. (Chain rule, lesson 040; derivative of the exponential, lesson 041.)
3. So `y′(t)=5·exp(−3(t−2))·(−3)`.
4. Regroup: `y′(t)=−3·[5·exp(−3(t−2))]=−3·y(t)`. (Commutativity of multiplication; the bracket is y itself.)
5. Both requirements hold: the equation at every t, and the initial value.

Check by a different route: numbers. At `t=2.5`, `y=5·exp(−1.5)≈1.115651` and `−3y≈−3.346952`. The snippet below estimates the derivative from two nearby values of y and gets the same number.

#### Idea 2: why there is only one solution

**What is to be shown.** If y is any solution of `y′=ay`, `y(t₀)=y₀` on an interval that contains `t₀`, then `y(t)=y₀·exp(a(t−t₀))` on that interval.

**What may be assumed.** Only that y is differentiable on the interval, satisfies `y′(t)=ay(t)` there, and has `y(t₀)=y₀`. Nothing about the form of y.

**How to think about it.** The candidate solution is an exponential. If y really is that exponential, then multiplying y by the opposite exponential, `exp(−a(t−t₀))`, should give a constant. So define that product and prove it is constant. This avoids dividing by y, which would be illegal where y is zero.

**By hand, every step.**

1. Define `w(t)=exp(−a(t−t₀))·y(t)`. (A definition. It is a product of two differentiable functions.)
2. Differentiate with the product rule: `w′(t)=[exp(−a(t−t₀))]′·y(t)+exp(−a(t−t₀))·y′(t)`. (Lesson 040.)
3. The derivative of the first factor is `−a·exp(−a(t−t₀))`. (Chain rule.)
4. So `w′(t)=−a·exp(−a(t−t₀))·y(t)+exp(−a(t−t₀))·y′(t)`.
5. Use the differential equation to replace `y′(t)` by `a·y(t)`: `w′(t)=−a·exp(−a(t−t₀))·y(t)+a·exp(−a(t−t₀))·y(t)`. (This is the only place the hypothesis "y is a solution" is used.)
6. The two terms cancel: `w′(t)=0` for every t in the interval.
7. A function whose derivative is zero on an interval is constant there. (Mean value theorem, lesson 042: `w(t)−w(t₀)=w′(ξ)(t−t₀)=0`.)
8. Its constant value is `w(t₀)=exp(0)·y(t₀)=y₀`. (This is where the initial condition is used.)
9. So `exp(−a(t−t₀))·y(t)=y₀`. Multiply both sides by `exp(a(t−t₀))`, which is never zero: `y(t)=y₀·exp(a(t−t₀))`.

The proof never divided by y, so it covers `y₀=0`: the only solution that starts at zero is the function that is zero for all time.

**In Python, line by line.** Plain Python with the `math` module. The snippet checks the initial value, compares a measured derivative with `a·y`, evaluates the product from the uniqueness proof, and shows three initial values under one law.

<!-- run:050-01 -->
```python
import math

a = -3.0
t0 = 2.0
y0 = 5.0

def y(t):
    return y0 * math.exp(a * (t - t0))

print("initial value: y(t0) =", y(t0))
print("   t      y(t)        y'(t) by difference    a * y(t)")
step = 1e-6
for t in (2.0, 2.25, 2.5, 3.0):
    derivative = (y(t + step) - y(t - step)) / (2 * step)
    print(f"{t:5.2f}  {y(t):10.6f}  {derivative:18.6f}  {a * y(t):14.6f}")

print("the product exp(-a (t - t0)) * y(t), which the uniqueness proof says is constant:")
print("  ", [round(math.exp(-a * (t - t0)) * y(t), 9) for t in (2.0, 2.25, 2.5, 3.0)])

print("same law y' = -3y, three initial values at t0 = 2: value at t = 2.5")
for start in (5.0, 1.0, 0.0):
    print(f"   y(2) = {start}:  y(2.5) = {start * math.exp(a * 0.5):.6f}")
```
<!-- out:050-01 -->
```text
initial value: y(t0) = 5.0
   t      y(t)        y'(t) by difference    a * y(t)
 2.00    5.000000          -15.000000      -15.000000
 2.25    2.361833           -7.085498       -7.085498
 2.50    1.115651           -3.346952       -3.346952
 3.00    0.248935           -0.746806       -0.746806
the product exp(-a (t - t0)) * y(t), which the uniqueness proof says is constant:
   [5.0, 5.0, 5.0, 5.0]
same law y' = -3y, three initial values at t0 = 2: value at t = 2.5
   y(2) = 5.0:  y(2.5) = 1.115651
   y(2) = 1.0:  y(2.5) = 0.223130
   y(2) = 0.0:  y(2.5) = 0.000000
```

- `a`, `t0`, `y0` are the three numbers of the problem. `def y(t)` returns `y0 * exp(a * (t - t0))`.
- The first `print` shows `y(t0)=5.0`: the initial condition.
- `step = 1e-6` is a small time. `(y(t + step) - y(t - step)) / (2 * step)` is the central difference: the change in y over a short interval centred at t, divided by the length of the interval. It estimates `y′(t)`.
- The loop prints, for four times, the value, the estimated derivative and `a * y(t)`. The last two columns agree at every row: −15, −7.085498, −3.346952, −0.746806. That is the differential equation, checked at four instants.
- The next line evaluates `exp(−a(t−t₀))·y(t)` at the same four times. It is 5.0 each time: the constant of proof step 8.
- The last loop keeps the law `y′=−3y` and changes the initial value. Starting at 5 gives 1.115651 at `t=2.5`; starting at 1 gives 0.223130; starting at 0 gives 0. One law, three solutions.

**Picture.** Look first at the short grey marks. At each point of the plane, the mark has the slope that the law `y′=−0.5y` assigns there. The marks are steep where y is far from zero and flat near `y=0`. They do not depend on t: every column of marks is the same. The dashed blue curves are solutions with different initial values; each one is tangent to the marks everywhere along its length. The thick red curve is the one solution that starts at the red dot `y(0)=2`. Conclude: the law is the field of slopes; a solution is a curve that follows it; the initial condition says which curve.

![A field of short slope marks for the law y prime equals minus one half y, with several dashed solution curves following the marks and one thick curve starting from the marked initial condition](../../figures/050_direction_field.png)

**Common mistake.** Leaving out the initial condition and calling one member of the family "the solution". The last three lines of the output show the result: under the same law, `y(2.5)` is 1.115651, 0.223130 or 0, depending on where the solution started. A statement such as "the solution of `y′=−3y` is `exp(−3t)`" silently chose `y(0)=1`. To notice the mistake: count the data. A first-order equation needs one starting value. The repair: always write the pair, the law and the initial condition.

**Why a researcher cares.** Exponential decay under a proportional law appears in training itself. [Chapter 18, section 18.7](../../../tutorial/18_optimization_deep_dive.md) shows that with decoupled weight decay a weight that receives no gradient "shrinks geometrically", `θ_T=(1−ηλ)^T θ₀ ≈ e^(−ηλT) θ₀`, with time constant `1/(ηλ)` steps. The names: θ ("theta") is one weight, `θ₀` its value at the start and `θ_T` its value after T training steps; η ("eta") is the learning rate; λ ("lambda") is the weight-decay coefficient (here λ is not an eigenvalue). Each step multiplies the weight by the number `1−ηλ`, so T steps multiply it by `(1−ηλ)^T`. The approximation `(1−x)^T≈e^(−xT)` for small x comes from writing `(1−x)^T=exp(T·ln(1−x))` and using `ln(1−x)≈−x`, the first-order Taylor polynomial of `ln(1+x)` (lesson 042) evaluated at `−x`. With the chapter's values `η=3×10⁻⁴`, `λ=0.1` and `T=10000`, the two sides are 0.740815 and 0.740818. The left side is a discrete recurrence. The right side is the solution of `θ′=−ηλθ`. Reading a recurrence as a differential equation gives the time scale at once: the coefficient has units of inverse time, and its reciprocal is the time over which the quantity falls by the factor e. A researcher who confuses the law with a solution cannot say how a quantity depends on where it started.

## Equilibria and separation need domain care

For an autonomous equation y′=g(y), the rate depends on state but not explicitly on time. An **equilibrium** is a constant solution y(t)=c with g(c)=0. For y′=y(1−y), both zero and one are equilibria. Dividing by y(1−y) loses them, so record them before any such division.

On an interval where y avoids zero and one, define H(s)=ln|s|−ln|1−s|. Its derivative is 1/[s(1−s)]. The chain rule then gives [H(y(t))]′=1. Thus H(y(t))=t+C. This is the rigorous content behind the shorthand “separate dy and dt”: use an antiderivative and the chain rule, not unproved arithmetic with infinitesimals.

For 0<y₀<1 and t₀=0, solving the equation gives

```text
y(t) = 1 / (1 + ((1−y₀)/y₀) exp(−t)).
```

The denominator is positive for all real t, the result stays between zero and one, and direct differentiation verifies the ODE. At y₀=1/2 it reduces to the sigmoid. For other initial regions the same algebra can have a zero denominator; a formula does not justify extending through that point.

Finite-time divergence can prevent a global solution even for a smooth rate law. The initial-value problem y′=y², y(0)=1 has solution y(t)=1/(1−t) on t<1. The value becomes unbounded as t approaches one from below. No finite continuous value at one can extend this solution across that time. “Locally well posed” will not mean “finite for all future time.”

### Step by step: equilibria and separation need domain care

This part works the logistic equation `y′=y(1−y)` by hand: its constant solutions, the careful version of "separating variables", the solution formula, and the example `y′=y²` whose solution stops existing at a finite time.

#### Idea 1: equilibria are constant solutions

**Say it aloud.** Read `y′=g(y)` as "y prime equals g of y"; by meaning: "the rate depends only on the present state, not on the clock." Such an equation is called **autonomous**. Read `g(c)=0` as "g of c equals zero"; by meaning: "at the state c the rate is zero, so a solution that sits at c stays at c."

**How to think about it.**

1. *What kind of object is an equilibrium?* A solution: the constant function `y(t)=c`. It is also named by the number c.
2. *How to find them?* A constant function has derivative 0. Put it into the equation: `0=g(c)`. So solve `g(c)=0`.
3. *Why list them first?* The next step divides by `g(y)`. Division by zero is not allowed, so that step is only valid where `g(y)≠0`, and it cannot produce the constant solutions. They must be recorded separately.

**By hand, every step.** Find the equilibria of `y′=y(1−y)`.

1. Solve `c(1−c)=0`. A product is zero exactly when one factor is zero. (Zero-product property.)
2. First factor: `c=0`. Second factor: `1−c=0`, so `c=1`.
3. The equilibria are `y=0` and `y=1`.
4. Sign of the rate between and outside them. For `0<y<1`: both factors positive, rate positive, y rises. For `y>1`: `1−y<0`, rate negative, y falls. For `y<0`: `y<0` and `1−y>0`, rate negative, y falls.

#### Idea 2: what "separate the variables" means, without infinitesimals

**Say it aloud.** Read `H(s)=ln|s|−ln|1−s|` as "H of s equals the natural log of the absolute value of s, minus the natural log of the absolute value of one minus s". Read `[H(y(t))]′=1` as "the derivative of H of y of t equals one"; by meaning: "the composite function H of y grows at the constant rate one, so it equals t plus a constant."

**How to think about it.** The shorthand in many books is: write `dy/(y(1−y))=dt` and integrate both sides. The original text gives the content behind that shorthand. Find a function H whose derivative is `1/g`. Then by the chain rule, `[H(y(t))]′=H′(y(t))·y′(t)=(1/g(y(t)))·g(y(t))=1`. A function with derivative 1 is `t+C`. No symbol was divided by another; only the chain rule and an antiderivative were used. The price is a domain condition: y must stay where `g(y)≠0`.

**By hand, every step.** First check `H′(s)=1/[s(1−s)]`.

1. The derivative of `ln|s|` is `1/s` for `s≠0`. (Lesson 041.)
2. The derivative of `ln|1−s|` is `(1/(1−s))·(−1)=−1/(1−s)` for `s≠1`. (Chain rule: the inside `1−s` has derivative −1.)
3. So `H′(s)=1/s+1/(1−s)`. (Subtracting a negative.)
4. Common denominator: `[(1−s)+s]/[s(1−s)]=1/[s(1−s)]`. (Add fractions; the numerator simplifies to 1.)

Now solve for the solution that starts at `y(0)=1/4`.

1. On an interval where `0<y<1`, `H(y(t))=t+C`. (From the chain-rule argument above.)
2. Find C from the initial condition: `C=H(1/4)=ln(1/4)−ln(3/4)=ln((1/4)/(3/4))=ln(1/3)`. (A difference of logarithms is the logarithm of the quotient.)
3. For `0<y<1` the absolute values can be dropped: `H(y)=ln y−ln(1−y)=ln(y/(1−y))`.
4. So `ln(y/(1−y))=t+ln(1/3)`.
5. Exponentiate both sides: `y/(1−y)=exp(t)·(1/3)=exp(t)/3`. (The exponential of a sum is a product; `exp(ln(1/3))=1/3`.)
6. Solve for y. Multiply by `1−y`: `y=(exp(t)/3)(1−y)`.
7. Expand and collect y: `y+(exp(t)/3)y=exp(t)/3`, so `y(1+exp(t)/3)=exp(t)/3`.
8. Divide: `y=(exp(t)/3)/(1+exp(t)/3)`. (The divisor is positive.)
9. Multiply numerator and denominator by `3·exp(−t)`: `y=1/(3·exp(−t)+1)=1/(1+3·exp(−t))`.

This is the formula of the original section with `(1−y₀)/y₀=(3/4)/(1/4)=3`.

Check by a different route: substitute. At `t=0`: `1/(1+3)=1/4`. The derivative of `1/(1+3e^(−t))` is `3e^(−t)/(1+3e^(−t))²` (reciprocal rule and chain rule). And `y(1−y)=[1/(1+3e^(−t))]·[3e^(−t)/(1+3e^(−t))]`, the same expression. The denominator is positive for every real t, so the formula is valid for all time, and `0<y<1` throughout: the assumption made in step 1 was true.

With `y₀=1/2` the constant is `(1−y₀)/y₀=1` and the solution is `1/(1+e^(−t))`, the **sigmoid** function. So the sigmoid is the solution of `y′=y(1−y)` that passes through 1/2 at time zero.

#### Idea 3: a solution can stop existing at a finite time

**Say it aloud.** Read `y(t)=1/(1−t)` on `t<1` as "y of t equals one over one minus t, for t less than one". By meaning: "the solution exists up to, but not including, time one, and it grows beyond every bound as t approaches one."

**How to think about it.** The rate law `y²` is as well behaved as a function can be: a polynomial. Yet the larger y is, the faster it grows, and the growth feeds itself fast enough to reach infinity in finite time. So "the rate law is smooth" does not imply "the solution exists for all time". A local existence theorem promises a solution on some interval around the starting time. It does not say how long that interval is.

**By hand, every step.** Check `y(t)=1/(1−t)` for `y′=y²`, `y(0)=1`.

1. `y(0)=1/(1−0)=1`.
2. Write `y=(1−t)^(−1)`. Derivative: `(−1)(1−t)^(−2)·(−1)=(1−t)^(−2)`. (Power rule and chain rule; the inside has derivative −1.)
3. `y²=(1−t)^(−2)`. The two sides agree for every `t<1`.
4. As t approaches 1 from below, `1−t` approaches 0 through positive values and `1/(1−t)` exceeds every bound: it is 10 at `t=0.9`, 100 at `t=0.99`, 1000 at `t=0.999`.

**In Python, line by line.** Exact fractions for the sign table, the `math` module for the solution.

<!-- run:050-02 -->
```python
import math
from fractions import Fraction as F

def g(y):
    return y * (1 - y)

print("rate g(y) = y(1 - y) at several states:")
for y in (F(-1, 2), F(0), F(1, 4), F(1, 2), F(3, 4), F(1), F(3, 2)):
    rate = g(y)
    kind = "equilibrium" if rate == 0 else ("rising" if rate > 0 else "falling")
    print(f"   y = {str(y):>4}   g(y) = {str(rate):>5}   {kind}")

def solution(t, y0=0.25):
    return 1 / (1 + (1 - y0) / y0 * math.exp(-t))

def H(s):
    return math.log(abs(s)) - math.log(abs(1 - s))

print("solution from y(0) = 1/4:   t, y(t), y' by difference, y(1 - y), H(y(t)) - t")
step = 1e-6
for t in (0.0, 1.0, 2.0, 5.0):
    value = solution(t)
    derivative = (solution(t + step) - solution(t - step)) / (2 * step)
    print(f"   {t:3.1f}  {value:.6f}  {derivative:.6f}  {g(value):.6f}  {H(value) - t:.6f}")
print(f"   ln(1/3) = {math.log(1 / 3):.6f}")

print("y' = y^2, y(0) = 1 has solution 1/(1 - t):")
for t in (0.0, 0.5, 0.9, 0.99, 0.999):
    print(f"   t = {t:<5}  y = {1 / (1 - t):10.3f}")
```
<!-- out:050-02 -->
```text
rate g(y) = y(1 - y) at several states:
   y = -1/2   g(y) =  -3/4   falling
   y =    0   g(y) =     0   equilibrium
   y =  1/4   g(y) =  3/16   rising
   y =  1/2   g(y) =   1/4   rising
   y =  3/4   g(y) =  3/16   rising
   y =    1   g(y) =     0   equilibrium
   y =  3/2   g(y) =  -3/4   falling
solution from y(0) = 1/4:   t, y(t), y' by difference, y(1 - y), H(y(t)) - t
   0.0  0.250000  0.187500  0.187500  -1.098612
   1.0  0.475367  0.249393  0.249393  -1.098612
   2.0  0.711235  0.205380  0.205380  -1.098612
   5.0  0.980187  0.019421  0.019421  -1.098612
   ln(1/3) = -1.098612
y' = y^2, y(0) = 1 has solution 1/(1 - t):
   t = 0.0    y =      1.000
   t = 0.5    y =      2.000
   t = 0.9    y =     10.000
   t = 0.99   y =    100.000
   t = 0.999  y =   1000.000
```

- `def g(y)` is the rate law. The first loop evaluates it at seven states as exact fractions and labels each: the rate is zero at 0 and 1 (equilibria), positive between them, negative outside. This is hand step 4 of Idea 1.
- `solution(t, y0=0.25)` is the formula of the original section with a default initial value 1/4. `H(s)` is the antiderivative of `1/g`.
- The second loop prints five columns for four times: t, the solution, its derivative by central difference, the rate `y(1−y)` at that state, and `H(y(t))−t`. Columns three and four agree at every row, so the function satisfies the equation. The last column is −1.098612 at every row, which is `ln(1/3)`, printed on the next line: `H(y(t))=t+C` with `C=ln(1/3)`, as hand step 2 found.
- The solution column rises from 0.25 toward 1 (0.980187 at `t=5`) and never reaches it.
- The last loop tabulates `1/(1−t)`: 1, 2, 10, 100, 1000.

**Picture.** Look first at the left panel. The two thick black horizontal lines are the equilibria `y=0` and `y=1`. The four curves between them are solutions with different starting values. Every one rises and flattens toward 1 without touching it; none crosses another. The dashed curve from `y(0)=0.25` is the one computed by hand. The curve from `y(0)=0.5` is the sigmoid. Then look at the right panel: the solution of `y′=y²` from `y(0)=1` climbs slowly at first and then turns almost vertical before the dashed line at `t=1`. Conclude: between two equilibria a solution is trapped for all time; with a rate law that grows fast enough, a solution can run off to infinity at a finite time, and nothing continues it past that time.

![Left: four solutions of the logistic equation rising between the equilibria zero and one. Right: the solution one over one minus t rising without bound as t approaches one](../../figures/050_logistic_and_blowup.png)

**Common mistake.** Dividing by `y(1−y)` first and losing the equilibria. Write the separated formula with its own letter: `y=1/(1+A·e^(−t))` with `A=e^(−C)`, where C is the additive constant of `H(y(t))=t+C` (hand steps 5 to 9 above, with `C=ln(1/3)`, give `A=e^(−ln(1/3))=3`). Do not put C itself in place of A: with `C=ln(1/3)≈−1.098612`, `1/(1+C·e^(−0))≈1/(1−1.098612)≈−10.14` (C is rounded to six decimal places here), not `1/4`. Separation on `0<y<1` gives `A=e^(−C)`, which is positive for every real C, so it produces neither equilibrium: `y=1` would need `A=0`, and no finite A gives `y=0`. Someone who starts from the formula reports "there is no solution with `y(0)=0`". There is: the constant zero, with rate `g(0)=0`, as the first table of the snippet shows. To notice the mistake: before dividing by an expression, ask where it is zero. The repair: list the equilibria first.

**Why a researcher cares.** The identity "the derivative of the sigmoid is sigmoid times one minus sigmoid" is the logistic equation read backwards. [Math foundations 3](../../../tutorial/00_math_foundations_3_calculus_optimization.md) states it in its section on the sigmoid: "its derivative is σ(x)(1−σ(x))". That factor is at most 1/4 (the rate table above shows the largest value 1/4 at `y=1/2`) and is close to zero near the equilibria 0 and 1. A gradient that passes through a saturated sigmoid is multiplied by a number close to zero: the same flatness near the equilibria that the left panel shows.

## The integral equation is an equivalent problem

Assume F is continuous where the candidate path lies. The fundamental theorem of calculus gives the equivalence

```text
y′(t)=F(t,y(t)), y(t₀)=y₀
  if and only if
y(t)=y₀ + ∫ from t₀ to t of F(s,y(s)) ds.
```

The forward direction integrates the derivative. In the reverse direction, continuity of y and F makes the integrand continuous; the right-hand side is differentiable with derivative F(t,y(t)), and its integral is zero at t₀. This equivalence turns the unknown function into a fixed point of an operation on functions. A **fixed point** of an operation T is an object u with T(u)=u.

We now prove a local theorem instead of assuming that every displayed ODE has a unique solution. Fix positive a,b. On the rectangle

```text
|t−t₀| ≤ a,   |u−y₀| ≤ b,
```

assume F is continuous, |F(t,u)|≤M for a finite M≥0, and

```text
|F(t,u)−F(t,v)| ≤ L |u−v|
```

for a finite L≥0, every time in the rectangle, and all permitted states u,v. This last condition is **Lipschitz continuity in the state**, uniform in time. It bounds how much changing the state changes its rate. Bounded continuous ∂F/∂u on the rectangle is one sufficient way to obtain L, by the mean value theorem. The Lipschitz condition itself does not require that derivative to exist.

Choose h>0 with h≤a, Mh≤b, and q=Lh<1. Such an h exists; for example take the minimum of a, b/(M+1), and 1/[2(L+1)]. Let I=[t₀−h,t₀+h]. We seek continuous functions on I whose values stay within distance b of y₀.

### Step by step: the integral equation is an equivalent problem

This part explains why a differential equation with an initial condition is the same problem as an integral equation, what a fixed point is, and what each assumption of the local theorem (the rectangle, M, L, h) is for. It then computes the first Picard iterates (the functions produced by applying that operation again and again, defined in Idea 3) by hand.

#### Idea 1: from a derivative statement to an integral statement

**Say it aloud.** Read `y(t)=y₀+∫ from t₀ to t of F(s,y(s)) ds` as "y of t equals y zero plus the integral from t zero to t of F of s and y of s, d s". By meaning: "the state now is the starting state plus all the change accumulated since the start." The letter s is the **integration variable**: it runs over the times between `t₀` and t. It is a different letter from t because t is the upper end of the interval.

**How to think about it.**

1. *What kind of statement is each side of "if and only if"?* The first is a statement about the slope of y at every instant, plus one value. The second is a statement about the value of y at every instant. They are equivalent: each implies the other.
2. *Why is the integral form useful?* It contains no derivative of the unknown. A continuous candidate can be put into the right side even if nothing is known about its derivative, and the right side returns a new function.
3. *What is assumed?* F is continuous, so that `s↦F(s,y(s))` is a continuous function of s whenever y is continuous, and the integral exists (lesson 043).

**By hand, every step.** Both directions of the equivalence.

Forward (the differential form implies the integral form).

1. Suppose `y′(s)=F(s,y(s))` for every s and `y(t₀)=y₀`.
2. Integrate both sides from `t₀` to t: `∫ y′(s) ds=∫ F(s,y(s)) ds`.
3. The left side is `y(t)−y(t₀)`. (Fundamental theorem of calculus, lesson 044: the integral of a continuous derivative is the change in the function.)
4. So `y(t)−y₀=∫ F(s,y(s)) ds`, and adding `y₀` gives the integral form.

Reverse (the integral form implies the differential form).

1. Suppose y is continuous and `y(t)=y₀+∫ from t₀ to t of F(s,y(s)) ds`.
2. At `t=t₀` the integral runs over an interval of length zero, so it is 0 and `y(t₀)=y₀`.
3. The integrand `F(s,y(s))` is continuous in s. (Composition of continuous functions. This is where continuity of F and of y is used.)
4. The integral of a continuous function, as a function of its upper limit, is differentiable, and its derivative is the integrand at the upper limit. (The other half of the fundamental theorem, lesson 044.)
5. So `y′(t)=0+F(t,y(t))`.

#### Idea 2: a fixed point of an operation on functions

**Say it aloud.** Read `T(u)=u` as "T of u equals u"; by meaning: "applying the operation T to the object u returns u unchanged." Here u is a function, and T takes a function and returns a function.

**How to think about it.**

1. *What kind of object is T?* A rule that turns one function into another: `(Tu)(t)=y₀+∫ from t₀ to t of F(s,u(s)) ds`. Feed in a candidate path u; T computes the rates along that path, accumulates them, and returns the path that those rates would produce.
2. *What does the integral equation say in this language?* `y=Ty`: the solution is a path that T leaves unchanged.
3. *What is the smallest example of a fixed point?* For numbers: the operation "halve and add one", `T(x)=x/2+1`, has the fixed point 2, because `2/2+1=2`. Lesson 015 solved recurrences this way.
4. *What is the plan?* Start from any candidate, apply T again and again, and show the results settle down to a fixed point. This is the same plan as iterating `x↦x/2+1` from any starting number, but with functions in place of numbers.

#### Idea 3: the rectangle, M, L and h

**Say it aloud.** Read `|t−t₀|≤a, |u−y₀|≤b` as "the absolute value of t minus t zero is at most a, and the absolute value of u minus y zero is at most b"; by meaning: "times within a of the start, and states within b of the starting state". Read `|F(t,u)−F(t,v)|≤L|u−v|` as "the absolute value of F at t and u minus F at t and v is at most L times the absolute value of u minus v"; by meaning: "two states that are close get rates that are close, with the same factor L everywhere in the rectangle."

**How to think about it.** Four numbers, each with one job.

- `a` and `b` describe the region of the time–state plane where the assumptions on F are known to hold. Nothing is claimed outside it.
- `M` bounds the size of the rate: `|F|≤M`. A path that changes at a rate of at most M moves at most `M·h` in time h. Requiring `Mh≤b` keeps the path inside the rectangle, so the assumptions stay valid along it.
- `L` is the **Lipschitz constant** in the state. It limits how fast the rate changes when the state changes. It is the number that will make the iteration shrink distances.
- `h` is the half-length of the time interval `I=[t₀−h, t₀+h]` on which the solution is constructed. It must satisfy three conditions: `h≤a` (stay in the rectangle in time), `Mh≤b` (stay in it in state), and `q=Lh<1` (the iteration contracts).

A bounded partial derivative `∂F/∂u` gives a Lipschitz constant by the mean value theorem (lesson 042): `F(t,u)−F(t,v)=∂F/∂u(t,ξ)·(u−v)`, so a bound on the derivative is a valid L. The reverse is not needed: `|u|` is Lipschitz with `L=1` and has no derivative at 0.

**By hand, every step.** Find valid constants for `y′=−y`, `y(0)=1`. Here `F(t,u)=−u`, `t₀=0`, `y₀=1`.

1. Choose the rectangle `|t|≤1`, `|u−1|≤1`. So `a=1`, `b=1`, and the states run over `0≤u≤2`.
2. Bound on the rate: `|F(t,u)|=|u|≤2` on the rectangle. Take `M=2`.
3. Lipschitz constant: `|F(t,u)−F(t,v)|=|−u+v|=|u−v|`. Take `L=1`.
4. Conditions on h: `h≤1`; `2h≤1`, so `h≤1/2`; `1·h<1`.
5. `h=1/2` satisfies all three. Then `q=Lh=1/2` and `I=[−1/2,1/2]`.

The original text's formula gives another valid choice: the minimum of `a`, `b/(M+1)` and `1/[2(L+1)]` is the minimum of 1, 1/3 and 1/4, which is 1/4. Both choices are correct. The constants are sufficient, not unique.

Now the first **Picard iterates**. They are the functions obtained by starting from the constant function `u₀(t)=y₀` and applying the operation T of Idea 2 again and again: `u₁=Tu₀`, `u₂=Tu₁`, and in general `u_{n+1}=Tu_n`. The construction is named after the mathematician Émile Picard; the original text states this rule in the next section and names it **Picard iteration** at the end of that section. Here `y₀=1`, so start with the constant function `u₀(t)=1`.

1. `u₁(t)=1+∫ from 0 to t of (−u₀(s)) ds=1+∫ from 0 to t of (−1) ds=1−t`. (The integral of a constant c over `[0,t]` is `ct`.)
2. `u₂(t)=1+∫ from 0 to t of −(1−s) ds=1+[−s+s²/2] from 0 to t=1−t+t²/2`. (Antiderivative of `−1+s` is `−s+s²/2`.)
3. `u₃(t)=1+∫ from 0 to t of −(1−s+s²/2) ds=1+[−s+s²/2−s³/6] from 0 to t=1−t+t²/2−t³/6`.

Check by a different route: these are the Taylor polynomials of `exp(−t)` about 0 (lesson 042), of degree 1, 2 and 3. The exact solution of `y′=−y`, `y(0)=1` is `exp(−t)`. Each application of T adds one more correct term.

**In Python, line by line.** SymPy does the integrals exactly.

<!-- run:050-03 -->
```python
import sympy as sp

t, s = sp.symbols("t s")
y0 = 1

def F(time, state):
    return -state

u = sp.Integer(1)                     # u_0(t) = y0, the constant function
print("u_0 =", u)
for n in (1, 2, 3, 4):
    integrand = F(s, u.subs(t, s))
    u = y0 + sp.integrate(integrand, (s, 0, t))
    print(f"u_{n} =", sp.expand(u))

exact = sp.exp(-t)
print("Taylor polynomial of exp(-t), degree 4:", sp.series(exact, t, 0, 5).removeO())

# the exact solution is a fixed point: applying T to it gives it back
applied = y0 + sp.integrate(F(s, exact.subs(t, s)), (s, 0, t))
print("T(exp(-t)) - exp(-t) =", sp.simplify(applied - exact))
# and it satisfies the differential equation and the initial value
print("y' - F(t, y) =", sp.simplify(sp.diff(exact, t) - F(t, exact)), "  y(0) =", exact.subs(t, 0))
```
<!-- out:050-03 -->
```text
u_0 = 1
u_1 = 1 - t
u_2 = t**2/2 - t + 1
u_3 = -t**3/6 + t**2/2 - t + 1
u_4 = t**4/24 - t**3/6 + t**2/2 - t + 1
Taylor polynomial of exp(-t), degree 4: t**4/24 - t**3/6 + t**2/2 - t + 1
T(exp(-t)) - exp(-t) = 0
y' - F(t, y) = 0   y(0) = 1
```

- `t, s = sp.symbols("t s")` creates two symbols: t for the time at which the result is evaluated, s for the integration variable.
- `def F(time, state): return -state` is the rate law of this example. It ignores `time`.
- `u = sp.Integer(1)` is the starting candidate, the constant function 1, as an exact SymPy integer.
- In the loop, `u.subs(t, s)` rewrites the current candidate as a function of s, `F(s, ...)` forms the integrand, and `sp.integrate(integrand, (s, 0, t))` computes the definite integral from 0 to t. The new candidate is `y0` plus that integral. Say: "u becomes y zero plus the integral from zero to t of F of s and u of s."
- The printed iterates are `1 − t`, `t²/2 − t + 1`, the cubic and the quartic: hand steps 1 to 3 and one more. SymPy chooses the order in which it prints the terms: `u_2`, `u_3` and `u_4` come out with the highest power first, while `u_1` comes out as `1 - t`, constant first. The printed order does not change the polynomial: `1 − t` and `−t + 1` are the same function.
- `sp.series(exact, t, 0, 5)` expands `exp(−t)` about `t=0` and stops before the power `t⁵`: it returns the terms up to `t⁴` followed by `O(t**5)`, SymPy's marker for "terms of order t⁵ and higher, left out". The `5` is the first power that is left out, which is why it is one more than the degree 4 wanted. `.removeO()` deletes that marker and leaves the polynomial. The result is the Taylor polynomial of `exp(−t)` of degree 4. It equals `u_4`.
- The last two lines apply T to the exact solution and get it back (the difference simplifies to 0: it is a fixed point), and confirm that it satisfies the equation and the initial value.

**Common mistake.** Reading the Picard iteration as time stepping. `u₃` is not "the state after three steps". It is a third approximation to the whole path on the interval. The index counts refinements of an entire function. Euler's method, later in this lesson, produces one number per time step, and its index counts steps in time. To notice the confusion: ask "what kind of object is `u_n`?" A function. "What kind of object is Euler's `Y_n`?" A number.

## Why the iteration converges

For two continuous functions u,v on I, define their **uniform distance**

```text
d(u,v) = sup over t in I of |u(t)−v(t)|.
```

The supremum is finite because continuous functions on a closed bounded interval are bounded. It is a distance: it is nonnegative, zero exactly when the functions agree everywhere, symmetric, and obeys the triangle inequality by the corresponding pointwise inequality. “Uniform” means a single bound controls every t in the interval.

This space of functions is complete in the needed sense. If a sequence is Cauchy in uniform distance, it is Cauchy at each t, so real completeness supplies a pointwise limit u(t). Given ε>0, the uniform Cauchy bound d(u_m,u_n)<ε/2 for all large m,n remains ≤ε/2 on letting m→∞ at each t. Thus u_n→u uniformly. The limit is continuous: approximate u by one continuous u_n within ε/3 everywhere, then use continuity of that u_n for the middle term in

```text
|u(t)−u(s)| ≤ |u(t)−u_n(t)| + |u_n(t)−u_n(s)|
              + |u_n(s)−u(s)|.
```

If every u_n stays in the closed state range |u_n−y₀|≤b, the limit also stays there. This proves completeness of the permitted continuous functions without invoking a general function-space theorem.

Define the operation

```text
(Tu)(t) = y₀ + ∫ from t₀ to t of F(s,u(s)) ds.
```

It maps the permitted functions back into themselves: the integral is continuous and its absolute value is at most M|t−t₀|≤Mh≤b. The Lipschitz condition gives

```text
d(Tu,Tv) ≤ Lh d(u,v) = q d(u,v).
```

An operation satisfying this inequality with q<1 is a **contraction**. Start with u₀(t)=y₀ and repeatedly set u_{n+1}=Tu_n. By induction,

```text
d(u_{n+1},u_n) ≤ qⁿ d(u₁,u₀).
```

For m>n, sum the intervening distances to obtain

```text
d(u_m,u_n) ≤ qⁿ d(u₁,u₀)/(1−q).
```

The right-hand side tends to zero, so completeness gives a uniform limit u. The contraction bound implies Tu_n→Tu; since Tu_n=u_{n+1}→u, we have Tu=u. The integral equivalence makes u a solution. Moreover,

```text
d(u,u_n) ≤ qⁿ d(u₁,u₀)/(1−q).
```

If v is another permitted solution, d(u,v)=d(Tu,Tv)≤q d(u,v). Since q<1, the distance must be zero. This proves uniqueness among solutions staying in the rectangle over I. On the interior of I the derivatives are ordinary two-sided derivatives; the integral construction supplies the corresponding one-sided derivatives at its endpoints. Any continuous solution with the same initial value stays in the state range on some sufficiently short interval around t₀, so the result also gives local uniqueness near the initial time. Extending a solution to a larger domain requires further reasoning.

If q=0, the contraction inequality makes Tu identical for every permitted u, so the first iterate u₁ is already the fixed point. The geometric argument above covers 0<q<1.

This construction is called **Picard iteration**. It repeatedly integrates a whole candidate path. It is different from stepping a state forward using Euler's method, which we develop below. The proof is not an assertion that those function integrals are always available in a closed form.

### Step by step: why the iteration converges

This is the longest proof of the lesson. This part restates it as a list of small claims, says where each assumption is used, and checks every bound on the example `y′=−y`, `y(0)=1` with `h=1/2`, `L=1`, `q=1/2`.

#### Idea 1: a distance between two functions

**Say it aloud.** Read `d(u,v)=sup over t in I of |u(t)−v(t)|` as "d of u and v equals the supremum over t in I of the absolute value of u of t minus v of t". By meaning: "the largest vertical gap between the two graphs anywhere on the interval." The **supremum** is the least upper bound (lesson 037); for continuous functions on a closed bounded interval it is attained, so it is a maximum.

**How to think about it.**

1. *What kind of object is `d(u,v)`?* One non-negative number, computed from two whole functions.
2. *Why "uniform"?* One number bounds the gap at every t at once. "`d(u,v)<0.01`" means the graphs are within 0.01 of one another everywhere on I, not only at some points.
3. *Why is it a distance?* It is zero only when the functions are equal at every t; it is symmetric; and it obeys the triangle inequality `d(u,w)≤d(u,v)+d(v,w)`, because `|u(t)−w(t)|≤|u(t)−v(t)|+|v(t)−w(t)|` at each t.
4. *What is the smallest example?* On `I=[−1/2,1/2]`, `u₀(t)=1` and `u₁(t)=1−t`. The gap is `|t|`, largest at the ends: `d(u₁,u₀)=1/2`.

#### Idea 2: the proof as eight small claims

**What is to be shown.** Under the assumptions of the previous section (F continuous on the rectangle, `|F|≤M`, Lipschitz in the state with constant L, and h with `h≤a`, `Mh≤b`, `q=Lh<1`): there is exactly one continuous function u on I that stays within b of `y₀` and satisfies `u=Tu`. By the integral equivalence, that u is the unique solution of the initial-value problem on I among functions that stay in the rectangle.

**What may be assumed.** The four assumptions listed above, completeness of the real numbers (lesson 037), and the properties of integrals from lessons 043 and 044.

Call a function **permitted** if it is continuous on I and stays within b of `y₀`.

**By hand, every step.**

1. *T sends permitted functions to permitted functions.* `(Tu)(t)−y₀` is the integral of F over an interval of length `|t−t₀|≤h`, and `|F|≤M`. So `|(Tu)(t)−y₀|≤M|t−t₀|≤Mh≤b`. (An integral is at most the bound on the integrand times the length of the interval. Uses `|F|≤M` and `Mh≤b`.) And Tu is continuous because it is an integral with a variable upper limit.
2. *T shrinks distances by the factor q.* For permitted u and v and any t in I:
   (every integral in these lines runs from `t₀` to t)
   `|(Tu)(t)−(Tv)(t)|=|∫ [F(s,u(s))−F(s,v(s))] ds|` (the `y₀` cancels)
   `≤|∫ |F(s,u(s))−F(s,v(s))| ds|` (the absolute value of an integral is at most the absolute value of the integral of the absolute value. The outer bars are needed when `t<t₀`: then the integral from `t₀` to t is minus the integral from t to `t₀`, so the integral of a non-negative function is negative or zero, and only its absolute value is a length-times-size bound)
   `≤|∫ L|u(s)−v(s)| ds|` (the Lipschitz condition; this is where L is used, and it applies because u and v stay in the rectangle)
   `≤L·d(u,v)·|t−t₀|` (each gap `|u(s)−v(s)|` is at most `d(u,v)`)
   `≤Lh·d(u,v)=q·d(u,v)`.
   The bound holds for every t, so `d(Tu,Tv)≤q·d(u,v)`. An operation with this property and `q<1` is a **contraction**.
3. *Successive iterates approach one another geometrically.* `d(u₂,u₁)=d(Tu₁,Tu₀)≤q·d(u₁,u₀)`. Then `d(u₃,u₂)=d(Tu₂,Tu₁)≤q·d(u₂,u₁)≤q²·d(u₁,u₀)`. By induction, `d(u_{n+1},u_n)≤qⁿ·d(u₁,u₀)`. (Claim 2, applied n times.)
4. *Iterates far apart in index are still close.* For `m>n`, by the triangle inequality, `d(u_m,u_n)≤d(u_{n+1},u_n)+d(u_{n+2},u_{n+1})+…+d(u_m,u_{m−1})≤(qⁿ+qⁿ⁺¹+…+q^(m−1))·d(u₁,u₀)`. The bracket is part of a geometric series with ratio q and first term `qⁿ`, so it is at most `qⁿ/(1−q)`. (Geometric sum, lesson 015; this is where `q<1` is used.) So `d(u_m,u_n)≤qⁿ·d(u₁,u₀)/(1−q)`.
5. *The iterates converge uniformly to a permitted function u.* The bound in claim 4 goes to zero as n grows, so the sequence is Cauchy in the uniform distance. At each fixed t the numbers `u_n(t)` are then a Cauchy sequence of real numbers, which converges (completeness, lesson 037). Call the limit `u(t)`. Here are the steps behind the original text's continuity argument.
   - Given `ε>0`, choose an index N such that `d(u_m,u_n)<ε/2` for all `m,n≥N`. Hold n fixed and let m tend to infinity at each t. Then `|u(t)−u_n(t)|≤ε/2` for every t, so `d(u,u_n)≤ε/2<ε`. The same N works for the whole interval: convergence is uniform.
   - To prove continuity, fix a point s in I and a tolerance `ε>0`. By uniform convergence, choose one index n with `d(u,u_n)<ε/3`. Keep this n fixed while t varies.
   - Continuity of this particular `u_n` at s supplies `δ>0` such that `|u_n(t)−u_n(s)|<ε/3` whenever t is in I and `|t−s|<δ`.
   - The three-term triangle inequality in the original text now gives `|u(t)−u(s)|<ε/3+ε/3+ε/3=ε`. Thus u is continuous at s, including relative to I at an endpoint. The order matters: choose n first, then δ; n must not change with t.
   - Finally, `|u_n(t)−y₀|≤b` passes to the pointwise limit, giving `|u(t)−y₀|≤b`. The closed state range contains its limits, so u is permitted.
6. *The limit is a fixed point.* `d(Tu_n,Tu)≤q·d(u_n,u)`, which goes to zero, so `Tu_n` converges to `Tu`. But `Tu_n=u_{n+1}`, which converges to u. A sequence has one limit, so `Tu=u`.
7. *Error bound.* Let m grow in claim 4: `d(u,u_n)≤qⁿ·d(u₁,u₀)/(1−q)`. This says how many iterations guarantee a given accuracy once the first iterate `u₁=Tu₀` has been computed, because the right side needs the number `d(u₁,u₀)`. To decide before any iteration has been run, replace `d(u₁,u₀)` by an upper bound known in advance: by claim 1, `|u₁(t)−y₀|≤M|t−t₀|≤Mh`, and `u₀` is the constant `y₀`, so `d(u₁,u₀)≤Mh`, which gives `d(u,u_n)≤qⁿ·Mh/(1−q)`. In the example below `Mh=2·(1/2)=1`, while the computed `d(u₁,u₀)` is 1/2.
8. *Uniqueness.* If v is another permitted fixed point, `d(u,v)=d(Tu,Tv)≤q·d(u,v)`. So `(1−q)·d(u,v)≤0`. Since `1−q>0` and a distance is not negative, `d(u,v)=0` and `u=v`.

Where each assumption was used: `|F|≤M` and `Mh≤b` in claim 1; the Lipschitz constant in claim 2; `q<1` in claims 4 and 8; completeness of the real numbers in claim 5; continuity of F to make the integrals and the integral equivalence valid. Drop the Lipschitz assumption and claim 2 fails. The next section shows a rate law without it that has many solutions.

Now check the bounds on the example. `u₀=1`, `u₁=1−t`, `u₂=1−t+t²/2`, on `I=[−1/2,1/2]`, `q=1/2`.

1. `d(u₁,u₀)=max|t|=1/2`.
2. `d(u₂,u₁)=max|t²/2|=(1/2)²/2=1/8`. Claim 3 promises at most `q·d(u₁,u₀)=1/4`. And `1/8≤1/4`.
3. `d(u₃,u₂)=max|t³/6|=(1/8)/6=1/48≈0.0208`. Claim 3 promises at most `q²·(1/2)=1/8`. And `1/48≤1/8`.
4. Claim 7 with `n=1`: `d(u,u₁)≤(1/2)·(1/2)/(1/2)=1/2`. The true value is the largest gap between `exp(−t)` and `1−t` on I, at `t=−1/2`: `e^(1/2)−1.5≈0.1487`. And `0.1487≤0.5`.
5. Claim 1: every iterate must stay within `b=1` of 1. `u₁` ranges over `[1/2,3/2]`: within 1/2 of 1.

The bounds hold with room to spare in this example. They are guarantees for every rate law with these constants, so they need not be tight for a particular law.

**In Python, line by line.** Plain Python. The uniform distance is computed as the largest gap on a grid of 1001 points of I.

<!-- run:050-04 -->
```python
import math

h = 0.5            # interval radius: I = [-1/2, 1/2]
L = 1.0            # Lipschitz constant of F(t, u) = -u in u
q = L * h
grid = [-h + k * (2 * h) / 1000 for k in range(1001)]

def iterate(n, t):
    """u_n(t) for y' = -y, y(0) = 1: the Taylor polynomial of exp(-t) of degree n."""
    return sum((-t) ** k / math.factorial(k) for k in range(n + 1))

def distance(f1, f2):
    return max(abs(f1(t) - f2(t)) for t in grid)

d10 = distance(lambda t: iterate(1, t), lambda t: iterate(0, t))
print(f"q = L h = {q}   d(u_1, u_0) = {d10:.6f}")
print(" n   d(u_n+1, u_n)   bound q^n d(u_1,u_0)   d(u, u_n)    bound q^n d(u_1,u_0)/(1-q)")
for n in range(0, 7):
    step_distance = distance(lambda t: iterate(n + 1, t), lambda t: iterate(n, t))
    to_solution = distance(lambda t: math.exp(-t), lambda t: iterate(n, t))
    print(f"{n:2d}   {step_distance:12.8f}   {q ** n * d10:18.8f}   {to_solution:10.8f}   {q ** n * d10 / (1 - q):14.8f}")

# every iterate stays in the permitted state range |u - 1| <= b with b = 1
worst = max(abs(iterate(n, t) - 1) for n in range(8) for t in grid)
print(f"largest |u_n(t) - 1| over n = 0..7 and the grid: {worst:.6f}  (must be <= 1)")
```
<!-- out:050-04 -->
```text
q = L h = 0.5   d(u_1, u_0) = 0.500000
 n   d(u_n+1, u_n)   bound q^n d(u_1,u_0)   d(u, u_n)    bound q^n d(u_1,u_0)/(1-q)
 0     0.50000000           0.50000000   0.64872127       1.00000000
 1     0.12500000           0.25000000   0.14872127       0.50000000
 2     0.02083333           0.12500000   0.02372127       0.25000000
 3     0.00260417           0.06250000   0.00288794       0.12500000
 4     0.00026042           0.03125000   0.00028377       0.06250000
 5     0.00002170           0.01562500   0.00002335       0.03125000
 6     0.00000155           0.00781250   0.00000165       0.01562500
largest |u_n(t) - 1| over n = 0..7 and the grid: 0.648721  (must be <= 1)
```

- `h`, `L`, `q` are the constants of the example. `grid` is a list of 1001 equally spaced times from −1/2 to 1/2.
- `iterate(n, t)` returns `u_n(t)`: the sum of `(−t)^k/k!` for k from 0 to n. `math.factorial(k)` is `k!`.
- `distance(f1, f2)` takes two functions and returns the largest absolute difference over the grid. `lambda t: iterate(1, t)` is a short way to write a function of t without naming it.
- `d10` is `d(u₁,u₀)`, printed as 0.500000.
- The table has, for n from 0 to 6: the measured `d(u_{n+1},u_n)`, the bound of claim 3, the measured distance to the exact solution, and the bound of claim 7.
- Read the second and third columns side by side: 0.125 against 0.25, 0.0208 against 0.125, 0.0026 against 0.0625. Every measured value is at or below its bound: at `n=0` the two are equal (0.5 and 0.5), because the bound `q⁰·d(u₁,u₀)` is `d(u₁,u₀)` itself; from `n=1` on the measured value is strictly below. Read the fourth and fifth: 0.6487 against 1.0, 0.1487 against 0.5, 0.0237 against 0.25. Below at every n.
- The measured distances fall much faster than the bounds: by `n=6` the measured distance is 0.00000165 and the bound is 0.0156. For this rate law the iterates are Taylor polynomials, whose errors fall like `hⁿ⁺¹/(n+1)!`, faster than any geometric rate.
- The last line checks claim 1 on the grid: the largest `|u_n(t)−1|` is 0.648721, below `b=1`.

**Picture.** Look first at the left panel. The flat grey line is the starting candidate `u₀=1`. The dashed orange line is `u₁=1−t`. Each later iterate bends closer to the thick dark curve, the exact solution `exp(−t)`; from `u₃` on, the curves cannot be told apart from it at this scale. Notice that each iterate improves at every t of the interval at once: the whole function moves. Then look at the right panel. The vertical axis is logarithmic, so a geometric sequence appears as a straight line. The red squares are the proved bound: a straight line, falling by the factor `q=1/2` per iteration. The blue circles are the measured distances: below the bound at every n, and curving downward. Conclude: the proof guarantees geometric convergence; this example does better; the guarantee is a ceiling, not a prediction.

![Left: Picard iterates u zero to u four approaching the exact solution on the interval from minus one half to one half. Right: measured uniform distance to the solution and the proved geometric bound, on a logarithmic axis](../../figures/050_picard_iterates.png)

**Common mistake.** Quoting the bound as the error. Claim 7 gives `d(u,u₁)≤0.5`; the measured distance is 0.1487. Someone who reports "the error after one iteration is 0.5" has reported a guarantee as a measurement. To notice: a bound comes with "at most"; a measurement comes from a comparison with the true answer. The repair: say which one you are stating. The same distinction returns in the Euler error analysis below, where the proved bound is about five times the measured error.

**Why a researcher cares.** "Show the update shrinks a distance by a fixed factor below one, then conclude geometric convergence and uniqueness" is a proof pattern used across optimization. Lesson [048](048_convexity_smoothness_and_gradient_descent.md) uses it: under strong convexity the objective gap is multiplied by at most `1−μ/L` per step, which gives a geometric bound. When a paper claims "linear convergence" or "converges at a geometric rate", it is claiming a contraction of some quantity. The questions to ask are the ones this proof makes explicit: which distance, which factor, and on which region are the assumptions known to hold.

## Continuity alone does not ensure uniqueness

Consider y′=2√|y| and y(0)=0 for t≥0. For each c≥0, the path that is zero on 0≤t≤c and (t−c)² for t≥c is differentiable at c with derivative zero. On either side it satisfies the equation, including the join. There are infinitely many such forward solutions.

The rate is continuous, but near zero its ratio of state change to state distance is

```text
|2√u−0|/|u−0| = 2/√u   for u>0,
```

which is unbounded as u→0. No finite state Lipschitz constant works there. This example shows why continuity alone cannot establish uniqueness. Failure of the Lipschitz hypothesis does not itself prove nonuniqueness for every equation; the explicit family proves it for this one.

### Step by step: continuity alone does not ensure uniqueness

This part checks by hand that one initial-value problem has many solutions, and locates the assumption of the theorem that fails.

#### Idea 1: many solutions through one starting point

**Say it aloud.** Read `y′=2√|y|` as "y prime equals two times the square root of the absolute value of y". Read the family as "the path that is zero up to time c and then equals t minus c, squared". By meaning: "the state may wait at zero for any length of time and then start to grow; every waiting time gives a valid solution."

**How to think about it.**

1. *What is the claim?* For every `c≥0`, the function that is 0 for `0≤t≤c` and `(t−c)²` for `t≥c` solves the equation with `y(0)=0`. So there are infinitely many solutions with the same initial condition.
2. *What must be checked?* That the function is differentiable everywhere, including at the join `t=c`, and that the equation holds on both pieces and at the join.
3. *Which assumption of the theorem fails?* Not continuity: `2√|y|` is continuous. The Lipschitz condition fails at `y=0`: the rate rises infinitely steeply as y leaves zero.
4. *What is it not saying?* It does not say that every non-Lipschitz equation has several solutions. The original text is careful: failure of the hypothesis removes the guarantee; the explicit family proves non-uniqueness for this equation.

**By hand, every step.** Take `c=1`.

1. For `t<1`: `y=0`, so `y′=0`. The right side is `2√0=0`. Equal.
2. For `t>1`: `y=(t−1)²`, so `y′=2(t−1)`. (Power rule and chain rule.) The right side is `2√((t−1)²)=2|t−1|=2(t−1)`, because `t−1>0`. Equal.
3. At the join `t=1`, use the definition of the derivative. From the left: `[y(1+k)−y(1)]/k=[0−0]/k=0` for `k<0`. From the right: `[y(1+k)−y(1)]/k=[k²−0]/k=k` for `k>0`, which tends to 0 as k tends to 0. Both one-sided limits are 0, so `y′(1)=0`.
4. The right side at the join: `2√|y(1)|=2√0=0`. Equal.
5. Initial value: `y(0)=0`, because `0<1`.

The same five checks work for every `c>0`. For `c=0` the path is `y(t)=t²` on `t≥0`, and the domain `t≥0` has no times `t<0`: check 1 and the left-hand limit in check 3 have nothing to check, and the derivative at `t=0` is the right-hand one, `[k²−0]/k=k→0`, so `y′(0)=0=2√|y(0)|`. For `t>0`, `y′=2t=2√(t²)` because `t>0`. Check 5 becomes `y(0)=0²=0`. The constant function 0 is also a solution (the equilibrium).

The Lipschitz condition near zero. Compare the states u and 0:

1. `|F(u)−F(0)|/|u−0|=2√u/u=2/√u` for `u>0`.
2. At `u=1/100`: `2/(1/10)=20`. At `u=1/10000`: `2/(1/100)=200`.
3. For any proposed constant `L>0`, choose a state `u≠0` in the state range with `|u|<4/L²`; such a u exists in any state range of positive length that contains 0. For `u≠0` the ratio is `2√|u|/|u|=2/√|u|` (step 1 with `|u|` in place of u, which covers negative u as well). From `0<|u|<4/L²`: `√|u|<2/L`, so `1/√|u|>L/2` and `2/√|u|>L`. The ratio exceeds L. For `L=0` any `u≠0` already gives a ratio `2/√|u|>0`. So no finite L works on any state range of positive length that contains 0. Example: for `L=10`, `4/L²=1/25`; `u=1/5000` gives the ratio `2/√(1/5000)≈141.4`, which exceeds 10.

**In Python, line by line.** Plain Python.

<!-- run:050-05 -->
```python
import math

def rate(y):
    return 2 * math.sqrt(abs(y))

def delayed(c):
    return lambda t: 0.0 if t <= c else (t - c) ** 2

step = 1e-6
print("each delayed path satisfies y' = 2 sqrt(|y|) and y(0) = 0:")
for c in (0.0, 1.0, 2.0):
    path = delayed(c)
    worst = 0.0
    for k in range(0, 41):
        t = 0.1 * k
        derivative = (path(t + step) - path(t - step)) / (2 * step)
        worst = max(worst, abs(derivative - rate(path(t))))
    print(f"   c = {c}:  y(0) = {path(0.0)}  y(3) = {path(3.0):.2f}  |y' - 2 sqrt|y||| below 0.00001 at all 41 grid times: {worst < 1e-5}")

print("the ratio |F(u) - F(0)| / |u - 0| = 2 / sqrt(u) near zero:")
for u in (1.0, 1e-2, 1e-4, 1e-6):
    print(f"   u = {u:<7}  ratio = {rate(u) / u:10.1f}")

state = 0.0
for _ in range(30):
    state = state + 0.1 * rate(state)
print("Euler from y(0) = 0 with step 0.1, after 30 steps:", state)
```
<!-- out:050-05 -->
```text
each delayed path satisfies y' = 2 sqrt(|y|) and y(0) = 0:
   c = 0.0:  y(0) = 0.0  y(3) = 9.00  |y' - 2 sqrt|y||| below 0.00001 at all 41 grid times: True
   c = 1.0:  y(0) = 0.0  y(3) = 4.00  |y' - 2 sqrt|y||| below 0.00001 at all 41 grid times: True
   c = 2.0:  y(0) = 0.0  y(3) = 1.00  |y' - 2 sqrt|y||| below 0.00001 at all 41 grid times: True
the ratio |F(u) - F(0)| / |u - 0| = 2 / sqrt(u) near zero:
   u = 1.0      ratio =        2.0
   u = 0.01     ratio =       20.0
   u = 0.0001   ratio =      200.0
   u = 1e-06    ratio =     2000.0
Euler from y(0) = 0 with step 0.1, after 30 steps: 0.0
```

- `rate(y)` is the right-hand side. `delayed(c)` returns a function: `lambda t: 0.0 if t <= c else (t - c) ** 2`. Calling `delayed(1.0)` gives the path that waits until time 1.
- For each of three waiting times, the inner loop visits 41 times from 0 to 4, estimates the derivative of the path by a central difference and compares it with the rate at the path's value. The printed `True` says the two agree to within 0.00001 at all 41 times. All three paths have `y(0)=0.0`. Their values at `t=3` are 9, 4 and 1: three different answers to one initial-value problem.
- The next loop prints the ratio `2/√u` for u shrinking toward zero: 2, 20, 200, 2000. It grows without bound.
- The last three lines run Euler's method (taught in the next section) from `y(0)=0`. The rate at 0 is 0, so every step adds zero, and after 30 steps the state is still 0.0.

**Picture.** Look first at the black dot at the origin: the single initial condition. Every curve in the picture starts there. The solid blue curve leaves at once; the dashed red one waits until `t=1`; the dash-dot green one waits until `t=2`; the dotted purple one waits until `t=3`; the dotted black line never leaves. Each is a solution. At `t=3` their values are 9, 4, 1, 0 and 0. Conclude: for this equation the initial condition does not determine the future.

![Five solutions of y prime equals two root of absolute y that all start at zero: one that leaves at once, three that wait at zero before rising as parabolas, and the zero solution](../../figures/050_nonunique.png)

**Common mistake.** Trusting a numerical method's output as "the solution". The last output line shows Euler's method returning 0 at every step. That is one of infinitely many solutions, selected by this computation rather than uniquely by the initial-value problem. Changing the method or perturbing the state may change the computed path, but many methods also stay at zero. For example, explicit midpoint estimates the middle state with half an Euler step, then uses the rate there for the full step. From zero its first rate is `2√0=0`, its middle state is `0+(Δ/2)·0=0`, its middle rate is again 0, and its next state is `0+Δ·0=0`. Repetition stays at zero. A perturbed numerical path need not itself be an exact solution. To notice the problem: before solving numerically, ask whether the rate law is Lipschitz near the states the solution will visit; a square root, an absolute value raised to a power below one, or a division by the state are warning signs. The repair is not numerical: the problem as posed does not have one answer, and more information is needed to choose.

## Euler steps approximate the integral

Choose a time step Δ>0 and grid t_n=t₀+nΔ. Approximating the integral over the next step by a rectangle at its left endpoint gives **explicit Euler**:

```text
Y₀ = y₀,
Y_{n+1} = Y_n + Δ F(t_n,Y_n).
```

The capital Y_n denotes the computed state, distinct from the exact y(t_n). The method evaluates the rate using the state it currently has. It does not know the exact state at later times. If F has state/time units, ΔF has state units, so the update is dimensionally valid.

Suppose an exact solution is C² on a neighborhood of [t₀,t₀+T], has |y″(t)|≤K on that interval, and the state Lipschitz bound L holds between every exact and computed state that occurs. Let T=NΔ. Taylor's theorem gives

```text
y(t_{n+1}) = y(t_n) + Δ F(t_n,y(t_n)) + r_n,
|r_n| ≤ KΔ²/2.
```

This is the one-step defect when starting from the exact state. It has order Δ²; some texts divide it by Δ and call that quantity local truncation error, of order Δ. State the convention instead of treating the two labels as a contradiction.

For e_n=|Y_n−y(t_n)|, subtract the exact relation from the numerical update and apply the triangle and Lipschitz bounds:

```text
e_{n+1} ≤ (1+LΔ)e_n + KΔ²/2,   e₀=0.
```

Iterating the inequality and summing a geometric series gives, when L>0,

```text
e_n ≤ (KΔ/(2L))[(1+LΔ)ⁿ−1]
    ≤ (KΔ/(2L))[exp(LT)−1]      for n≤N.
```

The second step uses 1+s≤exp(s) for s≥0, which follows from the nonnegative terms in the exponential series. If L=0, sum the n identical defects directly to get e_n≤KTΔ/2. Thus the maximum grid error is bounded by a constant times Δ on this fixed time interval under these assumptions. This is **first-order convergence**. The constant can be large, and this proof does not apply after a computed state leaves the region where the hypotheses hold. Floating-point rounding introduces additional defects not included in this exact-arithmetic bound.

### Step by step: Euler steps approximate the integral

This part derives Euler's method from the integral equation, carries it out by hand for two equations with the exact solution beside it, derives the error bound one inequality at a time, and measures the error as the step is halved.

#### Idea 1: one Euler step

**Say it aloud.** Read `Y_{n+1}=Y_n+ΔF(t_n,Y_n)` as "capital Y sub n plus one equals capital Y sub n plus delta times F of t n and capital Y n". By meaning, in the words of the original text: "advance the current state using its current rate." Read `t_n=t₀+nΔ` as "t sub n equals t zero plus n delta": the n-th grid time. Say "capital Y" for the computed value and "y of t n" for the exact value. They have different roles, even when their values agree.

**How to think about it.**

1. *Where does the formula come from?* The integral equation over one step says `y(t_{n+1})=y(t_n)+∫ from t_n to t_{n+1} of F(s,y(s)) ds`. The integrand is not known, because it contains the unknown y. Replace it over the whole step by its value at the left end, `F(t_n,y(t_n))`. The integral of a constant over an interval of length Δ is Δ times the constant. That gives the step.
2. *What does the method know?* Only the current computed state and the rate law. It evaluates the rate once per step.
3. *What is fixed and what varies?* The step Δ and the rate law are fixed. The computed state changes at each step.
4. *What are the units?* F is state per time, Δ is time, so `ΔF` is state. Adding it to a state is valid.
5. *Geometrically?* The rate is the slope of the tangent line. An Euler step follows the tangent line for a time Δ. Then it recomputes the slope at the new point.
6. *What is it not?* Euler's update does not guarantee the exact solution at the grid times, though it can reproduce those values. For `y′=2`, `y(0)=1`, the exact solution is the straight line `y(t)=1+2t`. Each step adds `2Δ`, so `Y_n=1+2nΔ=y(t_n)`. At `Δ=1/4`, both give 1, 3/2, 2, 5/2, 3. In Example A below, the exponential bends away from each tangent segment, so each step lands on a different solution curve.

**By hand, every step.** Example A: `y′=−y`, `y(0)=1`, step `Δ=1/4`, four steps, so the final time is 1. The exact solution is `exp(−t)`.

1. `n=0`: `t₀=0`, `Y₀=1`. Rate: `F=−Y₀=−1`. Change: `Δ·F=(1/4)(−1)=−1/4`. New state: `Y₁=1−1/4=3/4`.
2. `n=1`: `t₁=1/4`, `Y₁=3/4`. Rate: `−3/4`. Change: `(1/4)(−3/4)=−3/16`. New state: `Y₂=3/4−3/16=12/16−3/16=9/16`.
3. `n=2`: `t₂=1/2`, `Y₂=9/16`. Rate: `−9/16`. Change: `−9/64`. New state: `Y₃=36/64−9/64=27/64`.
4. `n=3`: `t₃=3/4`, `Y₃=27/64`. Rate: `−27/64`. Change: `−27/256`. New state: `Y₄=108/256−27/256=81/256`.
5. `t₄=1`. `Y₄=81/256≈0.316406`. Exact: `exp(−1)≈0.367879`. Signed error: `81/256−exp(−1)≈−0.051473`, rounded to six decimal places.

Pattern: each step multiplies the state by `1−Δ=3/4`, so `Y_n=(3/4)ⁿ` and `Y₄=(3/4)⁴=81/256`. This is the value 81/256 in the original text's Translation practice.

Check by a different route: `(3/4)⁴=3⁴/4⁴=81/256`. The same number.

Example B, where the rate depends on time: `y′=t−y`, `y(0)=1`, step `Δ=1/2`, four steps to `t=2`. The exact solution is `y(t)=t−1+2exp(−t)`. (Check: `y(0)=−1+2=1`; `y′=1−2exp(−t)`; `t−y=1−2exp(−t)`. Equal.)

1. `n=0`: `t₀=0`, `Y₀=1`. Rate: `t₀−Y₀=0−1=−1`. Change: `(1/2)(−1)=−1/2`. `Y₁=1/2`.
2. `n=1`: `t₁=1/2`, `Y₁=1/2`. Rate: `1/2−1/2=0`. Change: 0. `Y₂=1/2`.
3. `n=2`: `t₂=1`, `Y₂=1/2`. Rate: `1−1/2=1/2`. Change: `1/4`. `Y₃=3/4`.
4. `n=3`: `t₃=3/2`, `Y₃=3/4`. Rate: `3/2−3/4=3/4`. Change: `3/8`. `Y₄=3/4+3/8=9/8`.
5. `t₄=2`. `Y₄=9/8=1.125`. Exact: `2−1+2exp(−2)≈1.270671`. Signed error: `9/8−(1+2exp(−2))≈−0.145671`, rounded to six decimal places.

In Example B the rate must be evaluated with the time `t_n` of the left end of the step, together with the state `Y_n`.

**In Python, line by line.** Plain Python with exact fractions for the computed states.

<!-- run:050-06 -->
```python
import math
from fractions import Fraction as F

# Example A: y' = -y, y(0) = 1, step 1/4, four steps to t = 1.
step = F(1, 4)
t, state = F(0), F(1)
print("A:  n    t_n    Y_n       rate F = -Y_n   step*rate    exact exp(-t_n)   error Y_n - exact")
for n in range(5):
    rate = -state
    exact = math.exp(-float(t))
    print(f"   {n}   {str(t):>4}   {str(state):>7}   {str(rate):>8}       {str(step * rate):>8}     {exact:.6f}          {float(state) - exact:+.6f}")
    state = state + step * rate
    t = t + step

# Example B: y' = t - y, y(0) = 1, step 1/2, four steps to t = 2. Exact: y = t - 1 + 2 exp(-t).
step = F(1, 2)
t, state = F(0), F(1)
print("B:  n    t_n    Y_n    rate F = t_n - Y_n   exact       error")
for n in range(5):
    rate = t - state
    exact = float(t) - 1 + 2 * math.exp(-float(t))
    print(f"   {n}   {str(t):>4}   {str(state):>4}   {str(rate):>6}               {exact:.6f}   {float(state) - exact:+.6f}")
    state = state + step * rate
    t = t + step
```
<!-- out:050-06 -->
```text
A:  n    t_n    Y_n       rate F = -Y_n   step*rate    exact exp(-t_n)   error Y_n - exact
   0      0         1         -1           -1/4     1.000000          +0.000000
   1    1/4       3/4       -3/4          -3/16     0.778801          -0.028801
   2    1/2      9/16      -9/16          -9/64     0.606531          -0.044031
   3    3/4     27/64     -27/64        -27/256     0.472367          -0.050492
   4      1    81/256    -81/256       -81/1024     0.367879          -0.051473
B:  n    t_n    Y_n    rate F = t_n - Y_n   exact       error
   0      0      1       -1               1.000000   +0.000000
   1    1/2    1/2        0               0.713061   -0.213061
   2      1    1/2      1/2               0.735759   -0.235759
   3    3/2    3/4      3/4               0.946260   -0.196260
   4      2    9/8      7/8               1.270671   -0.145671
```

- `step = F(1, 4)` is the step as an exact fraction. `t, state = F(0), F(1)` sets the starting time and state.
- The loop runs five times, for n from 0 to 4. Inside it, in order: `rate = -state` evaluates the rate law at the current state; `exact = math.exp(-float(t))` evaluates the exact solution at the current time; the `print` shows the row; `state = state + step * rate` is the Euler step; `t = t + step` advances the time.
- The assignment `state = state + step * rate` rebinds the name `state` to the new value. The right side is computed first, with the old value. Say: "state becomes state plus step times rate."
- Table A reproduces the hand calculation: `Y_n` is 1, 3/4, 9/16, 27/64, 81/256; the changes are −1/4, −3/16, −9/64, −27/256. The last column is the error: 0 at the start, then −0.028801, −0.044031, −0.050492, −0.051473. The computed values are below the exact ones, and the gap grows with each step.
- Table B does the same for `y′=t−y`. In the Euler update itself the only change is `rate = t - state`: the rate now reads the time as well as the state. The block also changes three other things: the step is `F(1, 2)`, so four steps reach `t=2`; `exact` is the new exact solution `float(t) - 1 + 2 * math.exp(-float(t))`; and the `print` leaves out the `step*rate` column. The states are 1, 1/2, 1/2, 3/4, 9/8, as by hand.

**Picture.** Look first at the thick blue curve: the exact solution `exp(−t)`. The red dots joined by straight segments are the Euler values `Y₀` to `Y₄`, labelled. Each red segment is a piece of a tangent line: it starts at a computed point with the slope the law gives there, and runs straight for one step. The thin dotted grey curves are the exact solutions that pass through the computed points `Y₁`, `Y₂`, `Y₃`: after each step Euler is on a new solution curve, lower than the one before. The thick orange vertical bars are the errors at the grid times; they grow from left to right. A bar is a length, `|Y_n−y(t_n)|`, the `e_n` of the error proof below; snippet 050-06 prints the signed number `Y_n − exact`, which is negative here because every computed point lies below the curve. Conclude: each step commits a small error by following a straight line while the true curve bends, and the errors of earlier steps are carried forward.

![The exact solution exp of minus t with four Euler steps of size one quarter drawn as straight tangent segments below it, the solution curves through each computed point, and the error at each grid time as a vertical bar](../../figures/050_euler_steps.png)

**Moving picture.** [Euler steps: follow the slope, measure the error](../../viz/pages/050_euler_method.html) Build four steps of size Δ = 1/4 for y′ = −y from Y₀ = 1, ending at Y₄ = 81/256. Halve Δ while keeping T = 1 to compare endpoint errors, then inspect a large step that makes the computed values grow. Open the file in a browser (double-click it; it needs no server and no internet). It has 8 steps with a line to say aloud at each, step-count and progress sliders, accuracy and stability choices, a stability step slider, curve and error switches, and a button to halve Δ, 2 questions to answer before you look, and a Python program that prints the same numbers. Compute Y₁ = 3/4 and Y₂ = 9/16 by hand first.

#### Idea 2: the error of one step

**Say it aloud.** Read `|r_n|≤KΔ²/2` as "the absolute value of r n is at most K delta squared over two". By meaning: "starting from the exact state, one Euler step misses the exact next state by at most a constant times the square of the step." The number `r_n` is the **one-step defect**.

**How to think about it.** Taylor's theorem (lesson 042) writes the exact solution one step later as `y(t_n+Δ)=y(t_n)+Δy′(t_n)+(Δ²/2)y″(ξ)` for some ξ in the step. The first two terms are exactly an Euler step taken from the exact state, because `y′(t_n)=F(t_n,y(t_n))`. So the defect is the remainder `(Δ²/2)y″(ξ)`, and if `|y″|≤K` it is at most `KΔ²/2`. The second derivative measures how much the solution curve bends away from its tangent line.

Two words in the original hypothesis need definitions. **C²**, read "C two", means twice continuously differentiable: y′ and y″ exist and y″ is continuous. Lesson 047 defined C² for functions of several variables; for a function of one variable it is this. A **neighborhood** of the interval `[t₀,t₀+T]` is an open interval that contains it, such as `(t₀−0.1, t₀+T+0.1)` (lesson 045 defined a neighborhood of a point as an open ball around it; on the number line a ball is an open interval). So "C² on a neighborhood of `[t₀,t₀+T]`" says: on some open interval that contains the whole time range, the exact solution has a continuous second derivative. That is what Taylor's theorem with the remainder `(Δ²/2)y″(ξ)` needs at every step, the two end steps included.

**By hand, every step.** For `y′=−y`, `y(0)=1`: `y=exp(−t)`, `y″=exp(−t)`, so `|y″|≤1` for `t≥0`. Take `K=1`. With `Δ=1/4`:

1. Bound: `KΔ²/2=(1/16)/2=1/32=0.03125`.
2. Actual defect of the first step: exact `exp(−1/4)≈0.778801`; Euler from the exact state 1 gives `3/4`. Defect: `exp(−1/4)−3/4≈0.028801`, rounded to six decimal places.
3. The defect is less than 0.03125; the rounded comparison is `0.028801<0.03125`. The snippet below measures the defect without rounding intermediate values.

#### Idea 3: how the errors accumulate

**What is to be shown.** With `e_n=|Y_n−y(t_n)|`: `e_n≤(KΔ/(2L))[(1+LΔ)ⁿ−1]≤(KΔ/(2L))[exp(LT)−1]` for every step up to the final time `T=NΔ`, when `L>0`.

**What may be assumed.** The exact solution is C² (twice continuously differentiable, defined in Idea 2) with `|y″|≤K` on the interval; the Lipschitz bound L holds between the exact and computed states that occur; `e₀=0`.

**By hand, every step.**

1. Exact relation (Taylor): `y(t_{n+1})=y(t_n)+ΔF(t_n,y(t_n))+r_n`.
2. Numerical relation (the method): `Y_{n+1}=Y_n+ΔF(t_n,Y_n)`.
3. Subtract the first from the second: `Y_{n+1}−y(t_{n+1})=[Y_n−y(t_n)]+Δ[F(t_n,Y_n)−F(t_n,y(t_n))]−r_n`.
4. Take absolute values and use the triangle inequality: `e_{n+1}≤e_n+Δ|F(t_n,Y_n)−F(t_n,y(t_n))|+|r_n|`.
5. Lipschitz bound on the middle term: `|F(t_n,Y_n)−F(t_n,y(t_n))|≤L·e_n`. (This is where L is used: the two rates are evaluated at the same time and at two states that differ by `e_n`.)
6. Defect bound on the last term: `|r_n|≤KΔ²/2`.
7. Together: `e_{n+1}≤(1+LΔ)e_n+KΔ²/2`. Write `c=1+LΔ` and `d=KΔ²/2`, so `e_{n+1}≤c·e_n+d`.
8. Unroll from `e₀=0`: `e₁≤d`; `e₂≤cd+d`; `e₃≤c²d+cd+d`; in general `e_n≤d(1+c+c²+…+c^(n−1))`.
9. Geometric sum (lesson 015): `1+c+…+c^(n−1)=(cⁿ−1)/(c−1)`, and `c−1=LΔ`. So `e_n≤(KΔ²/2)·[(1+LΔ)ⁿ−1]/(LΔ)=(KΔ/(2L))[(1+LΔ)ⁿ−1]`.
10. Use `1+s≤exp(s)` with `s=LΔ`: `(1+LΔ)ⁿ≤exp(LΔn)≤exp(LT)` because `nΔ≤T`. So `e_n≤(KΔ/(2L))[exp(LT)−1]`.

Read the recurrence in step 7 in words: the new error is at most the old error, amplified by the factor `1+LΔ`, plus one new defect. Two effects: old errors are carried forward and may grow; each step adds a fresh one.

Why the result is proportional to Δ and not to Δ². Each step adds a defect of size about `Δ²`. Reaching a fixed final time T takes `N=T/Δ` steps. About `(T/Δ)·Δ²=TΔ` in total. One power of Δ is lost to the number of steps. This is **first-order convergence**: the error at a fixed time is bounded by a constant times the first power of the step.

Numbers for Example A (`Δ=1/4`, `L=1`, `K=1`, `T=1`): the bound of step 9 at `n=4` is `(1/8)[(5/4)⁴−1]=(1/8)(625/256−1)=(1/8)(369/256)=369/2048≈0.180176`. The measured error is 0.051473. The bound of step 10 is `(1/8)(e−1)≈0.214785`. Both hold; both are generous.

<!-- run:050-15 -->
```python
import math
from fractions import Fraction as F

step = F(1, 4)      # the step of Example A
L = 1               # |F(t,u) - F(t,v)| = |u - v| for F = -u
K = 1               # |y''(t)| = exp(-t) <= 1 on [0, 1]
defect = K * step**2 / 2
print("one-step defect bound K step^2 / 2 =", defect, "=", float(defect))

state = F(1)
bound = F(0)
print(" n   actual error e_n   recurrence bound   closed form (K step/2L)((1+L step)^n - 1)")
for n in range(5):
    actual = abs(float(state) - math.exp(-float(n * step)))
    closed = K * step / (2 * L) * ((1 + L * step) ** n - 1)
    print(f"{n:2d}   {actual:.6f}           {float(bound):.6f}           {float(closed):.6f}")
    state = state + step * (-state)
    bound = (1 + L * step) * bound + defect

final = float(K * step / (2 * L)) * (math.exp(L * 1.0) - 1)
print(f"bound that does not depend on n: (K step/2L)(exp(L T) - 1) = {final:.6f}")
```
<!-- out:050-15 -->
```text
one-step defect bound K step^2 / 2 = 1/32 = 0.03125
 n   actual error e_n   recurrence bound   closed form (K step/2L)((1+L step)^n - 1)
 0   0.000000           0.000000           0.000000
 1   0.028801           0.031250           0.031250
 2   0.044031           0.070312           0.070312
 3   0.050492           0.119141           0.119141
 4   0.051473           0.180176           0.180176
bound that does not depend on n: (K step/2L)(exp(L T) - 1) = 0.214785
```

- `step`, `L`, `K` are the constants of Example A. `defect` is `K·Δ²/2=1/32`.
- The loop keeps two quantities side by side: `state`, the Euler value, and `bound`, the right side of the recurrence, updated by `bound = (1 + L * step) * bound + defect`.
- Each row prints the measured error, the recurrence bound and the closed form of step 9. The last two columns are equal at every n (0.03125, 0.070312, 0.119141, 0.180176): the geometric-sum formula is the solution of the recurrence. The measured error is at or below the bound at every n: at `n=0` all three numbers are 0, because the computation starts from the exact value; from `n=1` on the measured error is strictly below, 0.028801 against 0.03125, then 0.044031 against 0.070312, and so on.
- The last line is the bound of step 10, which does not depend on n: 0.214785.

Why is the bound loose here? Step 5 assumed the worst: that an error in the state changes the rate in the direction that makes the error grow. For `y′=−y` the opposite happens. If the computed state is too low, its rate `−Y` is less negative than the true rate, which pulls the two together. The proof cannot see the sign; it only uses `|F(u)−F(v)|≤L|u−v|`. Allowing amplification makes this bound loose for the tested `y′=−y` example.

#### Idea 4: measure the order

**Say it aloud.** "First-order convergence bounds the error by a constant times the step, on a fixed time interval." When the leading error is a nonzero constant times the step: "as the step shrinks, halving it approximately halves the error; the log–log slope approaches one."

**How to think about it.** If the error is exactly `C·Δ^p` with `C>0`, then `log(error)=log C+p·log Δ`. That is a straight line with slope p on logarithmic axes. Real errors usually include further terms. For example, `E(Δ)=CΔ+O(Δ²)` with `C>0` means that the difference from `CΔ` is bounded in magnitude by a constant times `Δ²` for sufficiently small positive steps. Then `E(Δ/2)/E(Δ)` approaches 1/2; it need not equal 1/2 at a coarse step. An `O(Δ)` upper bound alone permits a smaller error, even zero, and does not establish a positive leading coefficient. Ratios and fitted slopes therefore measure the leading behaviour only over suitable small steps, with positive errors, an accurate reference, and rounding still negligible. Keep the final time fixed throughout.

**In Python, line by line.** Plain Python for the method, NumPy for the line fit.

<!-- run:050-07 -->
```python
import math
import numpy as np

def euler_endpoint(count):
    """Euler for y' = -y, y(0) = 1 on [0, 1] with `count` equal steps; returns Y_N."""
    step = 1.0 / count
    state = 1.0
    for _ in range(count):
        state = state + step * (-state)
    return state

exact = math.exp(-1.0)
counts = [2 ** k for k in range(0, 11)]
errors = []
print("   N      step        Y_N        error       error/previous   error/step   bound (step/2)(e - 1)")
for count in counts:
    error = abs(euler_endpoint(count) - exact)
    ratio = f"{error / errors[-1]:.4f}" if errors else "   -  "
    errors.append(error)
    print(f"{count:5d}  {1 / count:.6f}  {euler_endpoint(count):.6f}  {error:.6f}       {ratio}        {error * count:.4f}       {0.5 / count * (math.e - 1):.6f}")

slope, intercept = np.polyfit(np.log([1 / c for c in counts[4:]]), np.log(errors[4:]), 1)
print(f"fitted slope of log(error) against log(step), N >= 16: {slope:.4f}")
print(f"limit of error/step predicted by the leading term, exp(-1)/2: {exact / 2:.4f}")

print("one step from the exact state: defect r = exp(-step) - (1 - step)")
for step in (0.4, 0.2, 0.1, 0.05):
    defect = math.exp(-step) - (1 - step)
    print(f"   step = {step:<5}  defect = {defect:.6f}   defect/step^2 = {defect / step**2:.4f}   bound step^2/2 = {step**2 / 2:.6f}")
```
<!-- out:050-07 -->
```text
   N      step        Y_N        error       error/previous   error/step   bound (step/2)(e - 1)
    1  1.000000  0.000000  0.367879          -          0.3679       0.859141
    2  0.500000  0.250000  0.117879       0.3204        0.2358       0.429570
    4  0.250000  0.316406  0.051473       0.4367        0.2059       0.214785
    8  0.125000  0.343609  0.024271       0.4715        0.1942       0.107393
   16  0.062500  0.356074  0.011805       0.4864        0.1889       0.053696
   32  0.031250  0.362055  0.005824       0.4934        0.1864       0.026848
   64  0.015625  0.364987  0.002893       0.4967        0.1851       0.013424
  128  0.007812  0.366438  0.001442       0.4984        0.1845       0.006712
  256  0.003906  0.367160  0.000720       0.4992        0.1842       0.003356
  512  0.001953  0.367520  0.000360       0.4996        0.1841       0.001678
 1024  0.000977  0.367700  0.000180       0.4998        0.1840       0.000839
fitted slope of log(error) against log(step), N >= 16: 1.0056
limit of error/step predicted by the leading term, exp(-1)/2: 0.1839
one step from the exact state: defect r = exp(-step) - (1 - step)
   step = 0.4    defect = 0.070320   defect/step^2 = 0.4395   bound step^2/2 = 0.080000
   step = 0.2    defect = 0.018731   defect/step^2 = 0.4683   bound step^2/2 = 0.020000
   step = 0.1    defect = 0.004837   defect/step^2 = 0.4837   bound step^2/2 = 0.005000
   step = 0.05   defect = 0.001229   defect/step^2 = 0.4918   bound step^2/2 = 0.001250
```

- `euler_endpoint(count)` runs Euler for `y′=−y`, `y(0)=1` over `[0,1]` in `count` equal steps and returns the final computed state. The step is `1.0 / count`, so the final time is 1 for every count.
- `counts = [2 ** k for k in range(0, 11)]` is the list 1, 2, 4, …, 1024: each count is double the one before, so each step is half the one before.
- The table prints, for each count: the step, the computed value, the error at `t=1`, the ratio of this error to the previous one, the error divided by the step, and the proved bound.
- The ratio column: 0.3204, 0.4367, 0.4715, 0.4864, 0.4934, 0.4967, …, 0.4998. It approaches 1/2. Halving the step halves the error, more and more exactly as the step shrinks.
- The column `error/step` reaches about 0.1840 at `N=1024`. The error there is close to `0.184·Δ`. The predicted limit `exp(−1)/2≈0.1839` is printed to four decimal places two lines below.
- The bound column is `(Δ/2)(e−1)≈0.859·Δ`. It is above the error in every row, by a factor of about 4.7 for small steps.
- `np.polyfit(x, y, 1)` fits a straight line to points `(x, y)` by least squares and returns its slope and intercept. Here x is the logarithm of the step and y the logarithm of the error, for counts from 16 up. The fitted slope is 1.0056, consistent with a leading first-order error over this range.
- The last block measures the one-step defect `exp(−Δ)−(1−Δ)` for four steps. Halving the step from 0.4 to 0.2 to 0.1 to 0.05 takes the defect from 0.070320 to 0.018731 to 0.004837 to 0.001229: about a quarter each time. `defect/step²` approaches 1/2, and each defect is below the bound `Δ²/2`.

**By hand, every step.** Where the predicted limit `exp(−1)/2` of `error/step` comes from. Take N steps of size `Δ=1/N` on `[0,1]`, with `0<Δ<1`.

1. Euler multiplies by `1−Δ` at each step, so `Y_N=(1−Δ)^N=(1−Δ)^(1/Δ)`. (The pattern of Example A; `N=1/Δ`.)
2. Write the power as an exponential: `(1−Δ)^(1/Δ)=exp((1/Δ)·ln(1−Δ))`. (`b^c=exp(c·ln b)` for `b>0`; here `b=1−Δ>0`.)
3. The Taylor polynomial of `ln(1+x)` about 0 is `x−x²/2+x³/3−…` (lesson 042). Put `x=−Δ`: `ln(1−Δ)=−Δ−Δ²/2−Δ³/3−…`.
4. Divide by Δ: `(1/Δ)·ln(1−Δ)=−1−Δ/2−Δ²/3−…`.
5. The exponential of a sum is a product: `Y_N=e^(−1)·exp(−Δ/2−Δ²/3−…)`.
6. For small s, `exp(s)=1+s+(terms of order s²)` (lesson 042). With `s=−Δ/2−…`: `Y_N=e^(−1)·(1−Δ/2)+(terms of order Δ²)`.
7. The error is `e^(−1)−Y_N=e^(−1)·Δ/2+(terms of order Δ²)`. Divide by Δ: `error/Δ=e^(−1)/2+(terms of order Δ)`, which tends to `e^(−1)/2≈0.183940` as Δ shrinks.

Check by a different route: SymPy expands the same expressions, and the measured `error/step` approaches the predicted number.

<!-- run:050-16 -->
```python
import math
import sympy as sp

step = sp.symbols("step", positive=True)
print("ln(1 - step)          =", sp.series(sp.log(1 - step), step, 0, 4))
print("ln(1 - step) / step   =", sp.series(sp.log(1 - step) / step, step, 0, 3))
print("(1 - step)**(1/step)  =", sp.series((1 - step) ** (1 / step), step, 0, 2))
print("predicted error/step, exp(-1)/2 =", f"{math.exp(-1) / 2:.6f}")
for count in (16, 256, 1024):
    error = math.exp(-1) - (1 - 1 / count) ** count
    print(f"   N = {count:4d}:  measured error/step = {error * count:.6f}")
```
<!-- out:050-16 -->
```text
ln(1 - step)          = -step - step**2/2 - step**3/3 + O(step**4)
ln(1 - step) / step   = -1 - step/2 - step**2/3 + O(step**3)
(1 - step)**(1/step)  = exp(-1) - step*exp(-1)/2 + O(step**2)
predicted error/step, exp(-1)/2 = 0.183940
   N =   16:  measured error/step = 0.188885
   N =  256:  measured error/step = 0.184240
   N = 1024:  measured error/step = 0.184015
```

- `step = sp.symbols("step", positive=True)` makes a symbol for Δ and tells SymPy it is positive.
- `sp.series(expr, step, 0, n)` expands about `step=0` and stops before the power `stepⁿ`; `O(step**n)` marks the terms left out (the same function as in snippet 050-03). The three lines are hand steps 3, 4 and 5 to 6: the last says `Y_N=e^(−1)−Δ·e^(−1)/2+…`.
- The loop computes `(exp(−1)−(1−1/N)^N)·N`, the error divided by the step, for three counts: 0.188885, 0.184240, 0.184015, approaching 0.183940. These agree with the `error/step` column of snippet 050-07 (0.1889, 0.1842, 0.1840).

**Picture.** Both axes are logarithmic. Look first at the blue circles: the global error at `t=1` for steps from 1/2 down to 1/1024. Toward the small-step end they approach a straight line of slope one. A **decade** is a factor of 10. On a logarithmic axis equal distances mean equal factors, so one decade is the distance from 0.01 to 0.1, or from 0.1 to 1. For sufficiently small steps here, reducing the step by one decade reduces the error by about one decade. The dotted grey line above is the proved bound: an exact straight line of slope one. The blue curve becomes nearly parallel to it. The red squares are the one-step defect. Its slope approaches two: about two decades of error reduction per decade of step reduction. The dash-dot grey line is its bound `Δ²/2`; the defect approaches it from below as the step shrinks. Conclude: the measured slopes approach the leading powers, and the gap to each bound shows how loose that bound is for this problem.

![Log-log plot of error against step size: the global error at time one approaches slope one below its bound, and the one-step defect approaches slope two below its bound](../../figures/050_error_loglog.png)

**Common mistake.** Two errors in the bookkeeping of time, run for real.

<!-- run:050-10 -->
```python
total = 0.0
for _ in range(10):
    total = total + 0.1
print("ten steps of 0.1 added up:", repr(total), " equals 1.0?", total == 1.0)

# Mistake: stop the loop by comparing an accumulated float time with the final time.
t, state, steps = 0.0, 1.0, 0
while t < 1.0:
    state = state + 0.1 * (-state)
    t = t + 0.1
    steps += 1
print(f"while t < 1.0: took {steps} steps, stopped at t = {t!r}, state = {state:.6f}")

# Repair: count the steps with an integer and compute each time from the count.
state = 1.0
for n in range(10):
    state = state + 0.1 * (-state)
print(f"for n in range(10): took 10 steps, final time = {10 * 0.1!r}, state = {state:.6f}")
print(f"0.9^10 = {0.9 ** 10:.6f}   0.9^11 = {0.9 ** 11:.6f}")

# Mistake: compare errors of two step sizes at different final times.
import math
four_steps_half = (1 - 0.5) ** 4          # step 1/2, 4 steps: final time 2
four_steps_quarter = (1 - 0.25) ** 4      # step 1/4, 4 steps: final time 1
print(f"4 steps of 1/2 reach t = 2: error {abs(four_steps_half - math.exp(-2)):.4f};"
      f" 4 steps of 1/4 reach t = 1: error {abs(four_steps_quarter - math.exp(-1)):.4f}")
eight_steps_quarter = (1 - 0.25) ** 8     # step 1/4, 8 steps: final time 2
print(f"same final time t = 2: step 1/2 error {abs(four_steps_half - math.exp(-2)):.4f},"
      f" step 1/4 error {abs(eight_steps_quarter - math.exp(-2)):.4f}")
```
<!-- out:050-10 -->
```text
ten steps of 0.1 added up: 0.9999999999999999  equals 1.0? False
while t < 1.0: took 11 steps, stopped at t = 1.0999999999999999, state = 0.313811
for n in range(10): took 10 steps, final time = 1.0, state = 0.348678
0.9^10 = 0.348678   0.9^11 = 0.313811
4 steps of 1/2 reach t = 2: error 0.0728; 4 steps of 1/4 reach t = 1: error 0.0515
same final time t = 2: step 1/2 error 0.0728, step 1/4 error 0.0352
```

- *Stopping on an accumulated floating-point time.* Ten additions of 0.1 give `0.9999999999999999`, not 1.0, because 0.1 has no exact binary representation. The loop `while t < 1.0` therefore runs an eleventh step and stops at `t=1.0999999999999999`. The state is 0.313811, which is `0.9¹¹`, not the intended `0.9¹⁰≈0.348678`. To notice: print the number of steps and the final time. The repair: count steps with an integer, as the `for n in range(10)` loop does, and compute each time as `t0 + n * step`.
- *Comparing errors at different final times.* Four steps of 1/2 end at `t=2` with error 0.0728. Four steps of 1/4 end at `t=1` with error 0.0515. The ratio 0.71 suggests the method is worse than first order. But the two errors were measured at different times. At the same final time `t=2`, the errors are 0.0728 and 0.0352: a ratio of 0.48. The original text makes the same point about its second loop. To notice: for each run, write down `count × step`.

**Why a researcher cares.** Measuring the order tests the code against a predicted error pattern. A ratio far from 1/2 calls for checking the step range, reference accuracy and rounding as well as possible bugs: a wrong time argument, an off-by-one step count, or a state updated in the wrong order. The correct run above starts with ratios 0.3204 and 0.4367; only later do they approach 1/2. The same convergence study applies to other procedures with a step-size choice. Sampling from a diffusion model with a fixed number of reverse steps is one example: [Math foundations of neural networks 3, section 15](../../../tutorial/00_nn_foundations_3_generalization_and_generative_models.md) reports a run with "100 reverse steps". Fewer steps reduce the rate-evaluation cost for a fixed method, but their effect on sample quality needs measurement; this lesson's error theorem does not determine that quality.

## A stable equation can have unstable numerical steps

For y′=−a y with a>0, the exact solution decays. Euler gives Y_{n+1}=(1−aΔ)Y_n, hence Y_n=(1−aΔ)ⁿy₀. Its magnitudes tend to zero exactly when |1−aΔ|<1, or 0<aΔ<2, for nonzero y₀. At aΔ=2 the values alternate without decaying; above two their magnitudes grow. When 1<aΔ<2 they decay while changing sign, although a positive exact solution never changes sign.

Numerical **stability** here means decay of perturbations under repeated Euler steps for this scalar test equation. It is a specific definition for this setting, not a universal theorem about every differential equation or solver. Stability alone does not ensure useful accuracy: a step close to the boundary can have a poor decay rate. If one system has very different decay time scales, the fastest component may force Euler steps much smaller than the slow behavior seems to require. This motivates later study of **stiffness**, implicit methods, and adaptive solvers; those algorithms are not implemented here.

Gradient flow, x′=−∇f(x), connects this subject to optimization. Along a differentiable solution, the chain rule gives [f(x(t))]′=−‖∇f(x(t))‖²≤0. Applying Euler formally gives x_{n+1}=x_n−Δ∇f(x_n), gradient descent. The continuous decrease identity does not prove decrease for arbitrary discrete steps. The finite-step bounds in lesson 048 provide that separate argument. This section identifies the relation; it does not extend the scalar existence theorem above to every vector field without checking vector versions of its hypotheses.

### Step by step: a stable equation can have unstable numerical steps

This part derives the step-size limit for Euler's method on `y′=−ay` by hand, shows each regime with exact numbers, and then reads gradient descent as Euler's method on the gradient-flow equation.

#### Idea 1: the multiplier `1−aΔ`

**Say it aloud.** Read `Y_{n+1}=(1−aΔ)Y_n` as "capital Y sub n plus one equals one minus a times delta, all times capital Y sub n". Say "a times delta", not "a delta": spoken, "one minus a delta" sounds like "one minus delta", with the factor a lost. By meaning: "every Euler step multiplies the state by the same number." Read `|1−aΔ|<1` as "the absolute value of one minus a times delta is less than one"; by meaning: "that number shrinks whatever it multiplies." Call `1−aΔ` the **multiplier**.

**How to think about it.**

1. *What kind of object is the multiplier?* One number, fixed by the product `aΔ` of the decay rate and the step. The product has no units: a is in inverse time and Δ is in time.
2. *What does the exact solution do?* For `a>0` it is `y₀·exp(−at)`: always the same sign as `y₀`, always shrinking in size.
3. *What can Euler's values do?* They are `(1−aΔ)ⁿy₀`, a geometric sequence (lesson 015). A geometric sequence shrinks when its ratio is between −1 and 1, keeps its size when the ratio is 1 or −1, and grows when the ratio is beyond them. A negative ratio flips the sign at every step.
4. *What is "stability" here?* A narrow, specific meaning: Euler's values for this test equation decay. It is a statement about the method with a given step, not about the differential equation, which decays for every `a>0`.
5. *What is it not saying?* Stable is not the same as accurate. At `aΔ=1` the multiplier is 0, and Euler lands on zero in one step and stays there. That is stable, and it is wrong: the exact solution never reaches zero.

**By hand, every step.** First the update, then the condition.

1. Euler for `F(t,y)=−ay`: `Y_{n+1}=Y_n+Δ(−aY_n)`. (The method.)
2. Factor out `Y_n`: `Y_{n+1}=(1−aΔ)Y_n`. (Distributive law.)
3. Apply it n times: `Y_n=(1−aΔ)ⁿY₀`.
4. Decay condition: `|1−aΔ|<1`. An absolute value is less than 1 exactly when the number is between −1 and 1: `−1<1−aΔ<1`.
5. Right inequality: `1−aΔ<1`. Subtract 1: `−aΔ<0`. Multiply by −1, which reverses the inequality: `aΔ>0`. True for every positive a and Δ.
6. Left inequality: `−1<1−aΔ`. Add `aΔ` and add 1 to both sides: `aΔ<2`.
7. Together, for `a>0`, a step `Δ>0` and a nonzero starting value `y₀`: Euler's values decay in size to zero exactly when `0<aΔ<2`, that is, `0<Δ<2/a`. The condition `y₀≠0` is needed for "exactly when": if `y₀=0`, every value is 0 whatever the step, so the values "decay" even for `aΔ=5/2`.

The regimes, with `a=1`:

- `Δ=1/2`: multiplier `1/2`. Values 1, 1/2, 1/4, …: decay with no sign change.
- `Δ=1`: multiplier 0. Values 1, 0, 0, …
- `Δ=3/2`: multiplier `−1/2`. Values 1, −1/2, 1/4, −1/8, …: decay with a sign flip at every step. The exact solution is positive for all time, so every second value has the wrong sign.
- `Δ=2`: multiplier −1. Values 1, −1, 1, −1, …: no decay.
- `Δ=5/2`: multiplier `−3/2`. Values 1, −3/2, 9/4, −27/8, …: growth without bound.

Check by a different route: the limit `Δ<2/a` for a faster law. With `a=100` the limit is `Δ<1/50`. At `Δ=1/40`, `aΔ=5/2` and the multiplier is `−3/2`, as in the last line above.

**In Python, line by line.** Exact fractions.

<!-- run:050-08 -->
```python
from fractions import Fraction as F

a = 1
print("y' = -y, y(0) = 1.  Euler multiplier per step: 1 - a*step")
for step in (F(1, 2), F(1), F(3, 2), F(2), F(5, 2)):
    multiplier = 1 - a * step
    state = F(1)
    history = [state]
    for _ in range(6):
        state = state + step * (-a * state)
        history.append(state)
    if abs(multiplier) < 1:
        verdict = "decays"
    elif abs(multiplier) == 1:
        verdict = "does not decay"
    else:
        verdict = "grows"
    print(f"step {str(step):>3}  multiplier {str(multiplier):>4}  {verdict:<14}  {[str(v) for v in history]}")

print("a faster law needs a smaller step: y' = -100 y")
for step in (F(1, 200), F(1, 60), F(1, 50), F(1, 40)):
    multiplier = 1 - 100 * step
    print(f"   step {str(step):>5}  a*step = {str(100 * step):>3}  multiplier {str(multiplier):>4}  |Y_10| = {float(abs(multiplier) ** 10):.3e}")
```
<!-- out:050-08 -->
```text
y' = -y, y(0) = 1.  Euler multiplier per step: 1 - a*step
step 1/2  multiplier  1/2  decays          ['1', '1/2', '1/4', '1/8', '1/16', '1/32', '1/64']
step   1  multiplier    0  decays          ['1', '0', '0', '0', '0', '0', '0']
step 3/2  multiplier -1/2  decays          ['1', '-1/2', '1/4', '-1/8', '1/16', '-1/32', '1/64']
step   2  multiplier   -1  does not decay  ['1', '-1', '1', '-1', '1', '-1', '1']
step 5/2  multiplier -3/2  grows           ['1', '-3/2', '9/4', '-27/8', '81/16', '-243/32', '729/64']
a faster law needs a smaller step: y' = -100 y
   step 1/200  a*step = 1/2  multiplier  1/2  |Y_10| = 9.766e-04
   step  1/60  a*step = 5/3  multiplier -2/3  |Y_10| = 1.734e-02
   step  1/50  a*step =   2  multiplier   -1  |Y_10| = 1.000e+00
   step  1/40  a*step = 5/2  multiplier -3/2  |Y_10| = 5.767e+01
```

- For each of five steps the loop computes the multiplier `1 - a * step`, runs six Euler steps from 1 and stores every state in `history`.
- The `if`/`elif`/`else` block chooses the verdict from the size of the multiplier.
- Each output line shows the step, the multiplier, the verdict and the seven states. They are the five regimes listed by hand. The line for step 2 alternates 1, −1 forever; the line for step 5/2 reaches `729/64≈11.4` after six steps.
- The second loop changes the law to `y′=−100y` and prints the multiplier and the size of the tenth value for four steps. With step 1/200 the tenth value is about 0.001. With step 1/50 it is still 1. With step 1/40 it is about 57.7. The step that was fine for `a=1` is far too large for `a=100`.

That second table is the seed of **stiffness**. Suppose one system has a component that decays at rate 100 and another at rate 1. The fast component is gone almost at once, and the interesting behaviour is the slow one, on a time scale of about 1. But Euler's step must still satisfy `Δ<2/100`, forever, or the dead fast component is revived by the method and grows. The step is set by the fastest rate, and the number of steps needed is set by the slowest.

**Picture.** Four panels, one per value of `aΔ`, all for `y′=−y` from `y(0)=1`. In each, the solid blue curve is the exact solution and the dashed red line with markers is Euler. Look first at the leftmost panel (`aΔ=0.5`): Euler's values decay beside the exact curve. Second panel (`aΔ=1.5`): the values jump across zero at every step and shrink. Third panel (`aΔ=2`): they bounce between 1 and −1 with no decay. Fourth panel (`aΔ=2.5`): they bounce with growing size and leave the frame. The blue curve is the same decaying exponential in all four. Conclude: the equation did not change; only the step did. Instability here is a property of the method with that step.

![Four panels comparing the decaying exact solution of y prime equals minus y with Euler's values for a times step equal to one half, three halves, two and five halves: decay, oscillating decay, undamped oscillation and growth](../../figures/050_instability.png)

#### Idea 2: gradient descent is Euler's method on gradient flow

**Say it aloud.** Read `x′=−∇f(x)` as "x prime equals minus the gradient of f at x"; by meaning: "the point moves, at every instant, in the direction of steepest descent, with speed equal to the size of the gradient." This equation is **gradient flow**. Read `x_{n+1}=x_n−Δ∇f(x_n)` as "x n plus one equals x n minus delta times the gradient of f at x n": one step of gradient descent with step size Δ.

**How to think about it.**

1. *What kind of object is the solution of gradient flow?* A path `x(t)` in parameter space: for each time, a point (a vector). The rate law `F(x)=−∇f(x)` returns a vector.
2. *What does one Euler step look like?* `X_{n+1}=X_n+Δ·F(X_n)=X_n−Δ∇f(X_n)`. That is the gradient-descent update of lesson 048 with step size `α=Δ`. Nothing else is needed: the two formulas are the same formula.
3. *What does that identify?* The learning rate is the time step. After k steps of size α, gradient descent is an approximation to the flow at time `kα`. Small α: many small steps that follow the flow closely. Large α: few large steps that may leave it.
4. *What does the flow guarantee?* Along a solution, f never increases. By the chain rule (lesson 046), `d/dt f(x(t))=∇f(x(t))·x′(t)=∇f·(−∇f)=−‖∇f‖²≤0`.
5. *What does that guarantee about gradient descent?* Nothing by itself. The identity is about the continuous path. A finite step is a different object, and the decrease of f for finite steps needs its own argument: the descent lemma of lesson 048, which requires `α<2/L`.
6. *What is not claimed?* The existence theorem of this lesson was proved for one scalar unknown. The original text says it has not been extended here to vector fields.

**By hand, every step.** One variable: `f(x)=x²/2`, start at `x₀=1`.

1. Gradient: `f′(x)=x`. Gradient flow: `x′=−x`, `x(0)=1`.
2. Exact solution (first section, with `a=−1`): `x(t)=exp(−t)`.
3. Objective along the flow: `f(x(t))=exp(−2t)/2`. Its derivative is `−exp(−2t)`, which is `−x(t)²=−‖∇f‖²`. Negative for all t, as item 4 above says.
4. Euler with step Δ: `X_{n+1}=X_n−ΔX_n=(1−Δ)X_n`. This is the recurrence of Idea 1 with `a=1`, and it is also the gradient-descent recurrence `e_{k+1}=(1−αλ)e_k` of lesson 048 with `λ=1`, `α=Δ`.
5. With `Δ=1/2`: `X=1, 1/2, 1/4, …` and `f=1/2, 1/8, 1/32, …`: decreasing.
6. With `Δ=3`: `X₁=(1−3)·1=−2` and `f(X₁)=(−2)²/2=2`. The objective rose from 1/2 to 2 in one step.

So for the steps 1/2 and 2, the histories printed in lesson 048's Translation practice and in this lesson's are the same numbers, for one reason: they are the same computation. Snippet 050-08 above reproduces all four of lesson 048's histories.

Two variables with different curvatures: `f(x,y)=(x²+10y²)/2`, start at `(1,1)`.

1. Gradient: `(x, 10y)`. Gradient flow: `x′=−x`, `y′=−10y`. Two separate scalar equations.
2. Exact flow: `x(t)=exp(−t)`, `y(t)=exp(−10t)`. The y-coordinate dies ten times faster.
3. Gradient descent with step α: `x_{k+1}=(1−α)x_k`, `y_{k+1}=(1−10α)y_k`. Two multipliers.
4. Both must have size below 1: `0<α<2` and `0<10α<2`. The second is stricter: `α<2/10=0.2`. This is lesson 048's `α<2/λ_max` with `λ_max=10`.
5. At `α=0.19`: multipliers `0.81` and `−0.9`. Stable, with y flipping sign at every step.
6. At `α=0.21`: multipliers `0.79` and `−1.1`. The y-coordinate grows by 10 percent per step.

**In Python, line by line.** NumPy arrays hold the two coordinates.

<!-- run:050-09 -->
```python
import math
import numpy as np

curvatures = np.array([1.0, 10.0])        # f(x, y) = (x^2 + 10 y^2) / 2

def f(p):
    return 0.5 * float(curvatures @ (p * p))

def grad(p):
    return curvatures * p

start = np.array([1.0, 1.0])

def flow(t):
    """Exact gradient flow from `start`: each coordinate decays at its own rate."""
    return start * np.exp(-curvatures * t)

print("gradient descent with step alpha is Euler with time step alpha on x' = -grad f(x)")
for alpha in (0.01, 0.05, 0.19, 0.21):
    p = start.copy()
    values = [f(p)]
    worst_gap = 0.0
    for k in range(1, 41):
        p = p - alpha * grad(p)
        values.append(f(p))
        worst_gap = max(worst_gap, float(np.max(np.abs(p - flow(k * alpha)))))
    increases = sum(later > earlier for earlier, later in zip(values, values[1:]))
    print(f"alpha = {alpha:<5} multipliers {1 - alpha * curvatures}  f after 40 steps = {values[-1]:.3e}  "
          f"steps where f rose: {increases}  largest gap to the flow: {worst_gap:.3e}")

print("along the flow f never rises: f(x(t)) at t = 0, 0.1, 0.2, 0.5:",
      [round(f(flow(t)), 6) for t in (0.0, 0.1, 0.2, 0.5)])
t = 0.1
rate = (f(flow(t + 1e-6)) - f(flow(t - 1e-6))) / 2e-6
print(f"d/dt f(x(t)) at t = 0.1 by difference: {rate:.6f}   -|grad f|^2 there: {-float(grad(flow(t)) @ grad(flow(t))):.6f}")
```
<!-- out:050-09 -->
```text
gradient descent with step alpha is Euler with time step alpha on x' = -grad f(x)
alpha = 0.01  multipliers [0.99 0.9 ]  f after 40 steps = 2.249e-01  steps where f rose: 0  largest gap to the flow: 1.920e-02
alpha = 0.05  multipliers [0.95 0.5 ]  f after 40 steps = 8.258e-03  steps where f rose: 0  largest gap to the flow: 1.179e-01
alpha = 0.19  multipliers [ 0.81 -0.9 ]  f after 40 steps = 1.092e-03  steps where f rose: 0  largest gap to the flow: 1.050e+00
alpha = 0.21  multipliers [ 0.79 -1.1 ]  f after 40 steps = 1.024e+04  steps where f rose: 40  largest gap to the flow: 4.526e+01
along the flow f never rises: f(x(t)) at t = 0, 0.1, 0.2, 0.5: [5.5, 1.086042, 0.426738, 0.184167]
d/dt f(x(t)) at t = 0.1 by difference: -14.352259   -|grad f|^2 there: -14.352259
```

- `curvatures = np.array([1.0, 10.0])` holds the two curvatures. `f(p)` is `(x²+10y²)/2` written as half the dot product of the curvatures with the squared coordinates; `p * p` multiplies entry by entry and `@` is the dot product. `grad(p)` is `(x, 10y)`.
- `flow(t)` is the exact gradient-flow path: `start * np.exp(-curvatures * t)` multiplies each starting coordinate by its own decay factor.
- For each of four step sizes the loop runs 40 steps of `p = p - alpha * grad(p)`, the gradient-descent update. After step k it measures the largest coordinate gap between the iterate and the flow at time `k * alpha`.
- `increases` counts the steps at which f rose. `zip(values, values[1:])` pairs each value with the next one.
- The four result lines. `α=0.01`: multipliers 0.99 and 0.9, f never rose, and the largest measured coordinate gap over these 40 steps is about 0.0192: gradient descent follows the continuous path closely here. `α=0.05`: still monotone, gap about 0.118. `α=0.19`: multipliers 0.81 and −0.9; f still fell at every step, but the path is far from the flow (gap about 1.05) because y overshoots zero at each step. `α=0.21`: multipliers 0.79 and −1.1; f rose at all 40 steps and reached about 10⁴.
- The last two lines check the continuous side: f along the flow is 5.5, 1.086, 0.427, 0.184 at four times, and the measured rate of change of f at `t=0.1` agrees to six decimal places with `−‖∇f‖²≈−14.352259`.

**Picture.** The grey ellipses are contour lines of f; they are narrow in y because f is ten times more curved in that direction. The black star is the start `(1,1)` and the black cross is the minimum. Look first at the thick black curve: the exact gradient-flow path. It drops fast in y and then creeps along the x-axis. The blue circles (`α=0.02`) sit close to it: small steps approximate the flow. The green squares (`α=0.15`, so `10α=1.5`) cross the x-axis at every step and settle onto it after a few steps. The red triangles (`α=0.19`, `10α=1.9`) zigzag across the valley for many steps while moving slowly toward the minimum. Conclude: gradient descent traces the flow when the step is small against the largest curvature, and it oscillates in the steep direction as `α·λ_max` approaches 2.

![Contour ellipses of a quadratic with curvatures one and ten, the exact gradient-flow path from the point one one, and gradient-descent iterates for three step sizes: one follows the path, one overshoots briefly and one zigzags across the valley](../../figures/050_gradient_flow.png)

**Common mistake.** Arguing "gradient flow always decreases the loss, gradient descent is its discretization, so gradient descent always decreases the loss". The output line for `α=0.21` refutes it: `steps where f rose: 40`. The decrease identity belongs to the continuous path. To notice the error in an argument: look for the place where a statement about `x(t)` is applied to the iterates `x_k` with no bound on the step. The repair: for a finite step, use a finite-step result, such as the descent lemma (`α<2/L`), or measure.

**Why a researcher cares.** Three places, each checked.

- *The learning-rate limit is Euler's stability limit.* [code/12_optimization_experiments.py](../../../code/12_optimization_experiments.py), line 79: `lr = 0.019  # SGD stability needs lr*KAPPA < 2  ->  lr < 0.02`, for the surface `0.5*(x² + 100y²)` of [Chapter 18, section 18.2](../../../tutorial/18_optimization_deep_dive.md). That comment is `aΔ<2` with `a=100`. The chapter's toy surface is the stiff problem of this part: the steep direction limits the step, and the shallow direction then needs many steps.
- *Divergence in training.* [Chapter 18, section 18.10](../../../tutorial/18_optimization_deep_dive.md), "Reading loss curves (and what to do when training diverges)". A loss that oscillates with growing size is the fourth panel of the instability figure. The first thing to try is a smaller step.
- *The continuous view in the main tutorial.* [Math foundations 3](../../../tutorial/00_math_foundations_3_calculus_optimization.md) sets the exercise "Relate gradient descent to Euler's method for gradient flow" and links to this lesson.

**Where differential equations appear in current models.** This paragraph is a summary of primary sources (listed in Sources). Nothing in it is derived in this lesson, and only the toy experiment in "A small investigation" below is tested here. *Residual networks.* A residual block computes `y=F(x)+x` (He and co-authors, equation 1). Chen and co-authors write a stack of such blocks as `h_{t+1}=h_t+f(h_t,θ_t)` and say that "these iterative updates can be seen as an Euler discretization of a continuous transformation". They then define a model by the differential equation `dh(t)/dt=f(h(t),t,θ)` and let a numerical solver compute its output. The Transformer's sub-layers have the same additive form: [code/transformer.py](../../../code/transformer.py), line 142, returns `x + self.dropout(sublayer(self.norm(x)))`. Two cautions. A trained residual network has different weights in every layer and no factor `1/depth` on the update, and nothing forces its layers to approximate a smooth flow. So "a residual network is an Euler discretization" is a way to read the update rule and a source of model designs, not a theorem about trained networks. *Diffusion models.* Song and co-authors describe a stochastic differential equation that "smoothly transforms a complex data distribution to a known prior distribution by slowly injecting noise", and a reverse-time equation that removes the noise. A stochastic differential equation has a random term in its rate law; this course has not defined it. The same paper gives an ordinary differential equation, which it names the probability flow ODE, whose trajectories have the same distributions at each time. Generating a sample means solving such an equation numerically from noise to data. The number of sampling steps is then a step-size choice, and the trade between cost and accuracy studied in this lesson applies in kind, with solvers more elaborate than Euler's. Ho and co-authors' denoising diffusion model is formulated as a discrete chain of steps. Lipman and co-authors train a vector field directly and sample with "off-the-shelf numerical ODE solvers".

## Mental model

An ODE assigns a rate at each allowed time and state. A solution follows that rate continuously; a numerical method advances by a chosen rule based on finitely many rate evaluations. Think of Euler as taking a tangent prediction for one finite step, then recomputing. The tangent picture explains the update but cannot guarantee global existence, uniqueness, accuracy, or stability. Each needs stated assumptions and an argument.

## Speaking the language

Read y′(t)=F(t,y(t)) as “the time derivative of y equals F evaluated at the current time and state.” Read y(t₀)=y₀ as “the initial state at time t zero is y zero.” Distinguish “local existence,” “uniqueness on this interval,” “a one-step defect of order delta squared,” and “a global grid error of order delta for fixed final time.” The latter uses many steps and includes their propagated errors.

## Translation practice

“Advance the current state using its current rate” becomes `state = state + step * rate`. Rebinding the name stores the new approximation. It does not mutate a mathematical exact solution. For y′=−y, y(0)=1 and final time one, predict the following exact rational endpoint values before running it.

```python
from fractions import Fraction

for count in (1, 2, 4, 8):
    step = Fraction(1, count)
    state = Fraction(1)
    for _ in range(count):
        state = state + step * (-state)
    print(count, state)

for step in (Fraction(1, 2), Fraction(2), Fraction(3)):
    state = Fraction(1)
    trajectory = [state]
    for _ in range(4):
        state = state + step * (-state)
        trajectory.append(state)
    print(step, [str(value) for value in trajectory])
```

Expected output:

```text
1 0
2 1/4
4 81/256
8 5764801/16777216
1/2 ['1', '1/2', '1/4', '1/8', '1/16']
2 ['1', '-1', '1', '-1', '1']
3 ['1', '-2', '4', '-8', '16']
```

The first loop holds final time fixed while reducing the step. The second holds the number of steps fixed while changing both step size and final time; use it to inspect the multiplier behavior, not to compare endpoint errors at one common time. Exact `Fraction` arithmetic removes rounding from these particular computations but does not remove Euler discretization error. Repair the sentence “smaller steps prove the differential equation is stable”: step refinement concerns the numerical approximation, and a few samples prove neither stability nor convergence in general.

## Exercises

1. Solve y′=−3y, y(2)=5, and prove uniqueness without dividing by y.
2. For y′=y(1−y), list the equilibrium solutions and find the solution starting at y(0)=1/4. Verify its initial value and sign of its derivative.
3. For y′=y², y(0)=1, why does smoothness of the rate not guarantee a solution defined at t=1?
4. On |t|≤1, |u−1|≤1 for F(t,u)=−2u, give valid M,L,b and a positive interval radius h satisfying the contraction conditions.
5. Starting from u₀(t)=1 for y′=−y, y(0)=1, compute the first three Picard iterates. How are they different from three Euler time steps?
6. If q=1/2 and d(u₁,u₀)≤1/4, how many iterations guarantee d(u,u_n)≤1/64 using the derived bound?
7. Verify differentiability at the join of the delayed solution with c=2 for y′=2√|y|. Identify the failed Lipschitz condition.
8. For y′=−4y, give the positive Euler step range producing decay in magnitude. What happens at Δ=1/2 and Δ=3/4 for nonzero initial value?
9. Assume L=2, K=3, T=1 and exact arithmetic. Give a sufficient Euler step bound to make the proved global error bound at most ε=1/100, also requiring Δ=1/N.
10. For f(x)=x²/2, compare gradient flow with Euler/gradient descent from x₀=1. Give one positive step that makes the objective increase, and explain why this does not contradict the continuous decrease identity.

## Worked solutions

1. The solution is y(t)=5 exp(−3(t−2)). The derivative of exp(3(t−2))y(t) is zero for every solution, so the product is the constant five. This establishes uniqueness on every interval containing two where a solution is defined, including the zero-value issue without division.
2. The equilibria are zero and one. The chosen initial value gives y(t)=1/(1+3 exp(−t)). At zero it is 1/4, and its derivative is 3 exp(−t)/(1+3 exp(−t))²>0, equal to y(1−y). Dividing by the rate factors before listing the equilibria would omit valid solutions.
3. The verified solution 1/(1−t) diverges as t→1 from below. A differentiable extension would be continuous and finite at one, which is impossible. Local existence does not bound the solution forever. Every forward solution starting at one has y′=y²≥0 and therefore stays at least one. Differentiating 1/y throughout its forward interval gives (1/y)′=−1 and hence 1/y=1−t. This divergence cannot be avoided by selecting another solution through the same initial state.
4. The state range is [0,2], so M=4 and L=2 are valid; b=1 and a=1. Choose h=1/8. Then Mh=1/2≤1 and Lh=1/4<1. These constants are sufficient, not uniquely prescribed or maximal.
5. Integrating successively gives u₁=1−t, u₂=1−t+t²/2, and u₃=1−t+t²/2−t³/6. Each is a whole function on the interval. Euler instead produces state values at successive grid times from one finite-step recurrence; its iteration index counts steps in time, whereas Picard's counts refinements of an entire candidate path.
6. The bound is (1/2)ⁿ(1/4)/(1/2)=2^{−n−1}. It is at most 2^{−6} when n≥5. This is a sufficient bound on the function approximation, not an observed exact error.
7. Before two the derivative is zero; after two it is 2(t−2). At two, the difference quotient from the left is zero and from the right is h, tending to zero. The equation's right-hand side is also zero there. The ratio 2/√u is unbounded near the initial state, ruling out a finite local state Lipschitz constant.
8. Require 0<4Δ<2, hence 0<Δ<1/2. At Δ=1/2 the multiplier is −1, so magnitudes remain constant and signs alternate. At Δ=3/4 it is −2, so magnitudes double per step. Both differ from the exact exponential decay.
9. The bound is (3Δ/4)(exp(2)−1). It is at most 1/100 if Δ≤1/[75(exp(2)−1)]. Therefore take any integer N≥75(exp(2)−1) and Δ=1/N; N=480 is sufficient since the threshold is approximately 479.18. The assumptions must hold for the whole computed trajectory; the formula alone does not establish them for an arbitrary problem.
10. Gradient flow is x′=−x, with solution exp(−t) and decreasing objective exp(−2t)/2. Euler gives x_{n+1}=(1−Δ)x_n. At Δ=3, the first state is −2 and the objective rises from 1/2 to two. The chain-rule identity concerns the continuous solution, while Euler replaces its integral by a finite tangent step.

## Checkpoint

Verify a candidate solution by substitution and its initial value. Reconstruct the local contraction proof, including why the function space is complete and why the iterate stays in the permitted rectangle. Derive the Euler error recurrence and identify all bounds it requires. Explain a case of nonuniqueness, finite-time divergence, and numerical instability without conflating them. Vector existence theory, stiff and implicit solvers, adaptive control, and stochastic differential equations remain later work.

[Previous lesson](049_constraints_and_lagrange_multipliers.md) · [Next lesson](../06_probability/051_sample_spaces_events_and_probability.md) · [Course map](../../COURSE_MAP.md)

## Thinking like a researcher

### Questions to ask every time

Use this list, in this order, whenever a differential equation, a recurrence read as one, or a numerical solver appears.

1. **What is the unknown, and what kind of object is it?** A function of time (a number at each time, or a vector at each time). Name the state and its units.
2. **What is the law and what is the initial condition?** Both are needed. Write `y′=F(t,y)` and `y(t₀)=y₀`.
3. **Are there equilibria?** For an autonomous law `y′=g(y)`, solve `g(c)=0`. For a time-dependent law, seek one constant c with `F(t,c)=0` at every time in the interval. For `F(t,y)=t−y`, the zero-rate curve is `y=t`, but its derivative is 1 while `F(t,t)=0`, so it is not a solution. No constant c is an equilibrium on a time interval of positive length. Record the equilibria before dividing by the rate.
4. **Does a solution exist, is it unique, and for how long?** Is F continuous? Is it Lipschitz in the state near the states of interest? Could the solution leave every bound in finite time?
5. **Is this the exact solution or a numerical approximation?** Keep `y(t_n)` and `Y_n` apart, in notation and in speech.
6. **What is the step, and what is the final time?** `count × step = final time − start time`. Compare errors only at the same final time.
7. **What order is the method, and did I measure it?** With a nonzero leading error `CΔ^p`, the error ratio should approach `(1/2)^p` on refinement. Check the reference and rounding before interpreting that ratio.
8. **Is the step stable for the fastest rate in the problem?** For Euler on a decaying component with rate a: `aΔ<2`.
9. **Is a stated number a bound or a measurement?** A bound says "at most" and holds for a class of problems; a measurement is for this problem.

### Where this lives in real systems

Each pointer was checked by opening the file.

- **Learning-rate stability as `aΔ<2`.** [code/12_optimization_experiments.py](../../../code/12_optimization_experiments.py), line 79: `lr = 0.019  # SGD stability needs lr*KAPPA < 2  ->  lr < 0.02`, with `KAPPA = 100.0` on line 65. Explained in [Chapter 18, section 18.2](../../../tutorial/18_optimization_deep_dive.md).
- **A recurrence read as exponential decay.** [Chapter 18, section 18.7](../../../tutorial/18_optimization_deep_dive.md): `θ_T=(1−ηλ)^T θ₀ ≈ e^(−ηλT) θ₀`, time constant `1/(ηλ)` steps.
- **The residual update.** [code/transformer.py](../../../code/transformer.py), line 142: `return x + self.dropout(sublayer(self.norm(x)))`. [Neural-network foundations 2, section 5](../../../tutorial/00_nn_foundations_2_architectures.md): "A residual block instead parameterizes y=x+F(x)".
- **Diffusion as a chain of steps.** [Neural-network foundations 3, section 15](../../../tutorial/00_nn_foundations_3_generalization_and_generative_models.md), "Diffusion: from a noisy chain to a noise-prediction objective"; [Chapter 26](../../../tutorial/26_beyond_text.md) on diffusion transformers.
- **Gradient flow and Euler.** [Math foundations 3](../../../tutorial/00_math_foundations_3_calculus_optimization.md), the exercise "Relate gradient descent to Euler's method for gradient flow; adapted from lesson 050" and its solution.
- **Step-size analysis for gradient descent.** Lesson [048](048_convexity_smoothness_and_gradient_descent.md), "Exact quadratic trajectories show overshoot and instability".

### A small investigation

**Question.** If a stack of residual layers is read as Euler steps, does making the stack deeper converge to something, and at what rate?

**Setup.** Fix one layer function `f(x)=tanh(Wx)` with a fixed 2-by-2 matrix W, and one input `x₀`. A stack of depth N applies `x ← x+(1/N)f(x)` N times. That is Euler's method with step `1/N` on `x′=f(x)` from time 0 to time 1. This is an idealization: every layer shares one weight matrix and the update carries the factor `1/N`. A real residual network has neither property.

**Prediction, written before running.** For this W and input, I predict a nonzero leading error proportional to `1/N`. The distance to the limit should therefore fall by a factor approaching 1/2 as depth doubles. I also predict that this example's unscaled control will not appear to settle over the depths tested. That second prediction is specific to this rate law and input, not a consequence of omitting `1/N`.

**Method.** Take the output at depth 65,536 as a numerical reference, not the exact limit. For depths 2, 4, …, 128 compute the Euclidean distance from the output to the reference and the ratio of successive distances. A fixed reference has its own error: once that matters, refine the reference too before interpreting ratios. For the control, print the outputs of the unscaled stack `x ← x+f(x)` at depths 2, 4, 8, 16. Its time step is 1, so depth N reaches time N; the scaled stack always reaches time 1.

**Criterion, decided before running.** The measurements support the predicted error pattern if the ratio of successive distances is between 1.8 and 2.2 for every doubling from depth 4 on and moves toward 2 over the tested range. Ratios near 4 or 1 would fail that criterion and require checking the error model and reference. Inspect whether the control appears to settle over its tested depths as a separate prediction. These finite checks cannot prove convergence or nonconvergence.

<!-- run:050-11 -->
```python
import numpy as np

W = np.array([[0.5, -1.2], [1.0, 0.3]])
x0 = np.array([1.0, -0.5])

def layer_function(x):
    return np.tanh(W @ x)

def residual_stack(depth):
    """depth layers x <- x + (1/depth) f(x): Euler on x' = f(x) from time 0 to time 1."""
    x = x0.copy()
    for _ in range(depth):
        x = x + (1.0 / depth) * layer_function(x)
    return x

reference = residual_stack(2 ** 16)
print("reference (65536 layers):", np.round(reference, 6))
previous = None
print(" depth   output                    distance to reference   previous/this")
for depth in (2, 4, 8, 16, 32, 64, 128):
    out = residual_stack(depth)
    gap = float(np.linalg.norm(out - reference))
    ratio = "   -  " if previous is None else f"{previous / gap:.3f}"
    print(f"{depth:6d}   {np.round(out, 6)}   {gap:.6f}              {ratio}")
    previous = gap

# control: unit time steps, so depth N reaches time N rather than time 1
def unscaled_stack(depth):
    x = x0.copy()
    for _ in range(depth):
        x = x + layer_function(x)
    return x

print("control, no 1/depth factor:", [np.round(unscaled_stack(d), 3).tolist() for d in (2, 4, 8, 16)])
```
<!-- out:050-11 -->
```text
reference (65536 layers): [1.642789 0.353508]
 depth   output                    distance to reference   previous/this
     2   [1.754827 0.283021]   0.132367                 -
     4   [1.708577 0.321704]   0.073072              1.811
     8   [1.678324 0.338576]   0.038544              1.896
    16   [1.661241 0.346301]   0.019809              1.946
    32   [1.652188 0.349972]   0.010042              1.973
    64   [1.64753  0.351758]   0.005054              1.987
   128   [1.645169 0.352638]   0.002533              1.995
control, no 1/depth factor: [[2.386, 1.144], [1.312, 3.128], [-2.684, 5.72], [-10.682, -2.001]]
```

**Result.** The ratios are 1.811, 1.896, 1.946, 1.973, 1.987, 1.995: all inside the band, rising toward 2. The distance at depth 128 is 0.002533. The control outputs are `(2.386, 1.144)`, `(1.312, 3.128)`, `(−2.684, 5.72)`, `(−10.682, −2.001)`: they do not appear to settle over these depths. These measurements support both predictions over the tested range.

**What would have changed my mind.** Ratios near 4 would prompt a check for a vanishing first-order error term in this example; faster convergence does not contradict an upper bound. Ratios near 1 would prompt checks of reference resolution, rounding and the range of depths. They would not by themselves establish nonconvergence. For example, `Y_N=(1−1/N)^N` converges to `exp(−1)`, but its distance to the fixed reference `Y_16≈0.356074130452` tends to the positive number `exp(−1)−Y_16≈0.011805310720`. The ratio of successive reference distances therefore tends to 1. The Euler interpretation follows from the update formula, independently of such measurements.

A settling control would refute the prediction about this control over the tested range, but would not make `1/N` irrelevant. For `f(x)=−x`, `x₀=1`, the unscaled update reaches zero in one step and stays there. The scaled stack gives `(1−1/N)^N→exp(−1)`, a different limit. The unscaled stack advances to time N with unit steps; the scaled stack advances to time 1 with shrinking steps. What the investigation does not show: anything about trained networks. Whether their layers behave like steps of one smooth flow requires separate evidence.

### Say it in one minute

"A differential equation gives the rate of change of an unknown function in terms of the time and the function's current value. With an initial condition it asks for a function that starts there and obeys the law at every instant. Whether that function exists and is unique is a theorem with hypotheses: if the rate law is continuous and Lipschitz in the state, there is exactly one solution on a short interval, and the proof builds it by iterating an integral operator that shrinks distances. Without the Lipschitz condition there can be many solutions, and even a smooth law can blow up in finite time. Euler's method steps forward by following the tangent: new state equals old state plus step times rate. Under the error theorem's assumptions, the one-step defect is bounded by a constant times step squared, and the error over a fixed time interval by a constant times step. When the leading error is a nonzero multiple of the step, refinement ratios approach one half and the log–log slope approaches one, before rounding dominates. For a decaying equation with rate a and a nonzero start, Euler's values decay only if a times the positive step is below two; beyond that they oscillate and grow, although the true solution decays. Gradient descent is Euler's method on gradient flow. For a positive-definite quadratic, convergence from every start requires a positive learning rate strictly below two over the largest curvature. Continuous decrease does not by itself guarantee decrease after a finite step."

## More practice, fully worked

Work each problem on paper before reading its solution.

### Problem 1 (routine, by hand)

Apply Euler's method to `y′=2y`, `y(0)=3` with step `Δ=1/2` for three steps. Compare with the exact value at the final time, and explain the direction of the error.

**Worked solution.**

1. Each step: `Y_{n+1}=Y_n+(1/2)(2Y_n)=Y_n+Y_n=2Y_n`. The multiplier is `1+2Δ=2`.
2. `Y₀=3`, `Y₁=6`, `Y₂=12`, `Y₃=24`. The final time is `3·(1/2)=3/2`.
3. Exact solution: `y(t)=3·exp(2t)` (first section, `a=2`, `t₀=0`, `y₀=3`). At `t=3/2`: `3·exp(3)≈60.257`.
4. Error: `24−60.257≈−36.3`. Euler's value is less than half the exact one.
5. Direction: over one step of length 1/2 the exact solution multiplies by `exp(2·1/2)=e≈2.718`, and Euler multiplies by 2. Euler uses the rate at the start of the step for the whole step, but the rate `2y` keeps growing during the step. So Euler undershoots a growing exponential at every step.

Check: `1+s≤exp(s)` with `s=1` reads `2≤2.718`, the inequality used in the error proof. Here it shows directly that Euler's multiplier is below the exact one.

### Problem 2 (by hand, stability)

For `y′=−8y`, find the range of positive steps for which Euler's values decay. Give the multiplier for `Δ=1/8`, `1/5`, `1/4`, `3/10`, and say what the values do in each case.

**Worked solution.**

1. Multiplier: `1−8Δ`. Decay needs `0<8Δ<2`, so `0<Δ<1/4`.
2. `Δ=1/8`: multiplier `1−1=0`. Every value after the first is 0. Stable, and inaccurate: the exact solution after one step is `exp(−1)≈0.368` times the start, not 0.
3. `Δ=1/5`: multiplier `1−8/5=−3/5`. Values flip sign and shrink by the factor 3/5 per step.
4. `Δ=1/4`: multiplier `1−2=−1`. Values alternate with constant size.
5. `Δ=3/10`: multiplier `1−12/5=−7/5`. Values flip sign and grow by 40 percent per step.

Check: the snippet in Problem 7 prints these four multipliers: 0, −3/5, −1, −7/5.

### Problem 3 (find and repair the error)

A report says: "I ran Euler on `y′=−y`, `y(0)=1` for 4 steps with step 1/2 and for 4 steps with step 1/4. The errors against the exact solution were 0.0728 and 0.0515. Halving the step reduced the error only by the factor 0.71, so my implementation is not first order." Find the error and repair the test.

**Worked solution.**

1. Compute the final times. Four steps of 1/2 end at `t=2`. Four steps of 1/4 end at `t=1`.
2. The two errors were measured at different times against different exact values, `exp(−2)` and `exp(−1)`. Their ratio says nothing about the order.
3. Repair: hold the final time fixed. For `t=2`, step 1/2 needs 4 steps and step 1/4 needs 8 steps.
4. Step 1/2: `(1/2)⁴=0.0625`; exact `exp(−2)≈0.1353`; error 0.0728.
5. Step 1/4: `(3/4)⁸≈0.1001`; error `exp(−2)−(3/4)⁸≈0.0352`, rounded to four decimal places.
6. Ratio: `0.0352/0.0728≈0.48`. Close to 1/2, as first order predicts for steps this coarse.

Correct statement: "At the fixed final time 2, halving the step from 1/2 to 1/4 reduced the error from 0.0728 to 0.0352, a factor of 0.48, consistent with first order." These are the numbers printed by snippet 050-10.

### Problem 4 (explain aloud)

Without writing, explain to a colleague why Euler's method has a one-step error of order `Δ²` but an error of order `Δ` at a fixed final time. Speak for about thirty seconds. Then compare with the model answer.

**Model answer.** "In one step Euler follows the tangent line. Taylor's theorem bounds the gap from the exact next value by half a bound on the second derivative, times delta squared. To reach a fixed time T, I take T over delta steps. Each adds a defect bounded by a constant times delta squared. Earlier errors are carried along, amplified by at most a bounded factor that depends on the Lipschitz constant and T, not on delta. The resulting global error bound is a constant times delta. Halving delta halves that bound and quarters the one-step defect bound. The measured errors approach those reduction factors when they have nonzero leading terms of the corresponding powers, before rounding dominates."

Check your spoken answer against four points: it named Taylor's theorem or the curvature as the source of `Δ²`; it counted the steps as `T/Δ`; it said that earlier errors are carried forward with bounded amplification; it distinguished one step from a fixed final time.

### Problem 5 (coding)

Write a function `euler(rate, t0, y0, final_time, count)` that returns the lists of times and computed states, counts steps with an integer, and refuses a count that is not a positive integer. Write a second function that measures the observed order by halving the step. Test both on three equations with known solutions.

**Worked solution.**

<!-- run:050-12 -->
```python
import math

def euler(rate, t0, y0, final_time, count):
    """Explicit Euler for y' = rate(t, y), y(t0) = y0, with `count` equal steps up to final_time.

    Returns the list of times and the list of computed states (count + 1 entries each)."""
    if isinstance(count, bool) or not isinstance(count, int) or count < 1:
        raise ValueError(f"count must be a positive integer, got {count!r}")
    if final_time <= t0:
        raise ValueError("final_time must be after t0")
    step = (final_time - t0) / count
    times = [t0 + n * step for n in range(count + 1)]
    states = [y0]
    for n in range(count):
        states.append(states[n] + step * rate(times[n], states[n]))
    return times, states

def observed_order(rate, t0, y0, final_time, exact_value, count):
    """Estimate order from two finite, strictly positive endpoint errors."""
    coarse = abs(euler(rate, t0, y0, final_time, count)[1][-1] - exact_value)
    fine = abs(euler(rate, t0, y0, final_time, 2 * count)[1][-1] - exact_value)
    if not (math.isfinite(coarse) and math.isfinite(fine) and coarse > 0 and fine > 0):
        raise ValueError("Observed order requires two finite, positive errors")
    return math.log2(coarse) - math.log2(fine)

times, states = euler(lambda t, y: t - y, 0.0, 1.0, 2.0, 4)
print("times: ", times)
print("states:", states)

for name, rate, exact in (("y' = -y     ", lambda t, y: -y, math.exp(-2.0)),
                          ("y' = t - y  ", lambda t, y: t - y, 1 + 2 * math.exp(-2.0)),
                          ("y' = y(1-y) ", lambda t, y: y * (1 - y), None)):
    if exact is None:
        y_start = 0.25
        exact = 1 / (1 + 3 * math.exp(-2.0))
    else:
        y_start = 1.0
    orders = [observed_order(rate, 0.0, y_start, 2.0, exact, n) for n in (10, 100, 1000)]
    print(name, "observed order with N = 10, 100, 1000:", [round(o, 4) for o in orders])

for bad in (0, 2.5, True):
    try:
        euler(lambda t, y: -y, 0.0, 1.0, 1.0, bad)
    except ValueError as e:
        print("ValueError:", e)

# Euler solves this constant-rate problem exactly at both resolutions.
try:
    observed_order(lambda t, y: 1.0, 0.0, 0.0, 1.0, 1.0, 4)
except ValueError as e:
    print("Exactly solved case:", e)
```
<!-- out:050-12 -->
```text
times:  [0.0, 0.5, 1.0, 1.5, 2.0]
states: [1.0, 0.5, 0.5, 0.75, 1.125]
y' = -y      observed order with N = 10, 100, 1000: [1.0231, 1.0024, 1.0002]
y' = t - y   observed order with N = 10, 100, 1000: [1.0231, 1.0024, 1.0002]
y' = y(1-y)  observed order with N = 10, 100, 1000: [1.1989, 1.023, 1.0023]
ValueError: count must be a positive integer, got 0
ValueError: count must be a positive integer, got 2.5
ValueError: count must be a positive integer, got True
Exactly solved case: Observed order requires two finite, positive errors
```

How it works, line by line.

- `isinstance(count, int)` is true for integers, and also for the two booleans `True` and `False`: in Python the type `bool` is a subclass of `int`, and `True == 1`. With only `not isinstance(count, int) or count < 1`, the call `euler(..., True)` would pass the check and run one step. So the guard first asks `isinstance(count, bool)` and refuses a boolean. Say: "if count is a boolean, or is not an integer, or is less than one, refuse it." The first `raise` refuses 0, 2.5 and `True`, as the three count-refusal lines show. The second refuses a final time that is not after the start.
- `step = (final_time - t0) / count` makes `count × step` equal the length of the interval by construction.
- `times = [t0 + n * step for n in range(count + 1)]` computes each time from the integer n. Nothing is accumulated, so the mistake of snippet 050-10 cannot occur.
- The loop appends `states[n] + step * rate(times[n], states[n])`: one Euler step, with the time and the state of the left end of the step.
- `observed_order` runs the method with `count` and `2 * count` steps and takes the two endpoint errors. Both must be finite and strictly positive. `math.isfinite` rejects infinity and NaN; the positive checks reject zero errors. The result is `log2(coarse) − log2(fine)`, algebraically `log2(coarse / fine)`, without forming a ratio that could overflow or underflow. If a positive leading error behaves like `C·Δ^p`, this estimate approaches p as the step shrinks.
- The final case is `y′=1`, `y(0)=0`, with exact endpoint 1. Both resolutions reach it exactly, so both errors are zero. There is no order to estimate from that pair; the printed refusal states why.
- The first two output lines reproduce Example B: times 0, 0.5, 1, 1.5, 2 and states 1, 0.5, 0.5, 0.75, 1.125.
- The three order lines: for `y′=−y` and `y′=t−y` the observed order is 1.0231, 1.0024, 1.0002; for the logistic equation it is 1.1989, 1.023, 1.0023. All approach 1 as the step shrinks. The observed order is a limit: at coarse steps it can be off by a tenth or more.

### Problem 6 (connects to machine learning)

Let m be the positive number of examples and d the number of features. The matrix `X∈ℝ^(m×d)` has one example per row. The parameter vector `w∈ℝ^d` gives predictions `Xw∈ℝ^m`, and `y∈ℝ^m` holds the targets. Thus `Xw−y` is the vector of prediction errors. The least-squares loss `f(w)=(1/(2m))‖Xw−y‖²` is half their mean squared value. Its gradient has d entries and its Hessian `XᵀX/m` is d-by-d. Here assume X has linearly independent columns, as the example below does. Use the stability analysis to find the open interval of learning rates giving convergence from every start, and test a little below and above its upper threshold.

**Worked solution.** First the gradient, one step at a time.

1. Differentiating `f(w)=(1/2m)‖Xw−y‖²` gives `∇f(w)=(1/m)Xᵀ(Xw−y)` (the chain rule of lesson 046 applied to the squared length; the snippet's `grad` is this formula).
2. At a minimizer `w*` the gradient is zero: `(1/m)Xᵀ(Xw*−y)=0`, so `XᵀXw*=Xᵀy`. This holds even when `Xw*≠y`, that is, when the data cannot be fitted exactly.
3. Replace `Xᵀy` by `XᵀXw*` in step 1: `∇f(w)=(1/m)(XᵀXw−XᵀXw*)=(XᵀX/m)(w−w*)`. (Distributive law.)
4. So gradient flow `w′=−∇f(w)` is `w′=−(XᵀX/m)(w−w*)`.

In the eigenvector coordinates of the Hessian (lesson 047), each coordinate of `w−w*` obeys a separate scalar equation `e′=−λᵢe` with `λᵢ` an eigenvalue. Euler with step α multiplies that coordinate by `1−αλᵢ` per step. The multiplier has size below 1 exactly when `−1<1−αλᵢ<1`, that is, `0<αλᵢ<2`. Two conditions make the rest work. Every `λᵢ` must be positive (`XᵀX/m` positive definite, which holds exactly when the columns of X are linearly independent, lesson 025, because `hᵀ(XᵀX)h=‖Xh‖²`): an eigenvalue `λᵢ=0` gives the multiplier `1−α·0=1`, which never shrinks. The output below shows the three eigenvalues 0.0718, 1.2542 and 6.2784, all positive. And the step must be positive. Then `0<αλᵢ<2` for every i is the same as `0<α<2/λ_max`, because the largest eigenvalue gives the strictest condition. Prediction: convergence from every start for `0<α<2/λ_max`; divergence for `α>2/λ_max` from every start whose difference `w₀−w*` has a nonzero coordinate along the eigenvector of `λ_max` (the start `w₀=0` used below has one, as the diverging loss shows).

<!-- run:050-13 -->
```python
import numpy as np

rng = np.random.default_rng(0)
X = rng.normal(size=(50, 3)) * np.array([1.0, 3.0, 0.3])
w_true = np.array([1.0, -2.0, 0.5])
y = X @ w_true

def loss(w):
    residual = X @ w - y
    return 0.5 * float(residual @ residual) / len(y)

def grad(w):
    return X.T @ (X @ w - y) / len(y)

hessian = X.T @ X / len(y)
eigenvalues = np.linalg.eigvalsh(hessian)
limit = 2 / eigenvalues.max()
print("Hessian eigenvalues:", np.round(eigenvalues, 4))
print(f"upper learning-rate threshold (excluded), 2 / lambda_max = {limit:.12f}")

for factor in (0.5, 0.95, 1.05):
    lr = factor * limit
    w = np.zeros(3)
    for _ in range(200):
        w = w - lr * grad(w)
    print(f"lr = {factor:.2f} * limit = {lr:.4f}   loss after 200 steps = {loss(w):.1e}")

slow = 1 / eigenvalues.min()
print(f"time scale of the slowest direction 1/lambda_min = {slow:.2f};"
      f" steps of size 0.95*limit needed to cover it: {slow / (0.95 * limit):.0f}")
```
<!-- out:050-13 -->
```text
Hessian eigenvalues: [0.0718 1.2542 6.2784]
upper learning-rate threshold (excluded), 2 / lambda_max = 0.318554816468
lr = 0.50 * limit = 0.1593   loss after 200 steps = 7.8e-05
lr = 0.95 * limit = 0.3026   loss after 200 steps = 1.2e-06
lr = 1.05 * limit = 0.3345   loss after 200 steps = 4.3e+17
time scale of the slowest direction 1/lambda_min = 13.93; steps of size 0.95*limit needed to cover it: 46
```

- `rng = np.random.default_rng(0)` creates a random number generator with a fixed seed. `X` is a 50-by-3 matrix whose three columns have different scales, so the Hessian's eigenvalues differ widely. `y = X @ w_true` makes the minimum loss zero.
- `np.linalg.eigvalsh(hessian)` returns the eigenvalues of a symmetric matrix in increasing order: 0.0718, 1.2542, 6.2784.
- `limit = 2 / eigenvalues.max()` is the excluded upper threshold, approximately 0.318554816468. At `α=2/λ_max`, the top-direction multiplier is `1−(2/λ_max)λ_max=−1`: a nonzero error alternates without decaying. The interval `0<α<2/λ_max` has no largest member. Rounding the threshold to 0.3186 would even put it slightly above the boundary; the code uses the unrounded value.
- The loop runs 200 steps of gradient descent at 0.5, 0.95 and 1.05 times the limit. Below the limit the loss falls to `7.8e-05` and `1.2e-06`. At 1.05 times the limit it reaches `4.3e+17`. The prediction holds on both sides.
- The last line is the stiffness of this problem in numbers: the slowest direction has time scale `1/λ_min≈13.93`, and at 0.95 of the excluded upper threshold it takes about 46 steps to cover one such time scale. The ratio `λ_max/λ_min≈87` is the condition number; it sets how many steps the slow direction needs when the fast direction limits the step.

What goes wrong when this is misunderstood: a diverging run is "fixed" by many small changes when one number, the learning rate against the largest curvature, was over the limit; or a run that is stable but slow is blamed on the model when the cause is the ratio of curvatures.

### Problem 7 (hard: a bound against a measurement)

Exercise 9 of this lesson found that, for `L=2`, `K=3`, `T=1`, the proved bound guarantees a maximum grid error of at most 1/100 once `N≥480`. Give a concrete initial-value problem with those constants, and find the smallest positive step count whose maximum grid error meets that tolerance. Measure the error over the entire grid, including the start and endpoint. Explain the gap.

**Worked solution.**

1. A problem with these constants: `y′=−2y`, `y(0)=3/4` on `[0,1]`. Then `F(t,u)=−2u` has `L=2`. The solution is `y=(3/4)exp(−2t)`, with `y″=4y=3exp(−2t)`, so `|y″|≤3` on `[0,1]`: `K=3`.
2. The bound: `(KΔ/(2L))[exp(LT)−1]=(3Δ/4)(e²−1)`. Setting it at most 1/100 gives `Δ≤1/[75(e²−1)]`, so `N≥75(e²−1)≈479.18`: `N=480`.
3. At grid index n, Euler gives `Y_n=(3/4)(1−2/N)^n` and the exact value is `y(n/N)=(3/4)exp(−2n/N)`. The **endpoint error** compares only the values at `n=N`. The **maximum grid error** takes the largest absolute difference over every integer `n=0,…,N`. The theorem bounds this second quantity. An endpoint can pass while an earlier point fails, so the search must use the maximum.

<!-- run:050-14 -->
```python
from fractions import Fraction as F
import math

# Problem 1: y' = 2y, y(0) = 3, step 1/2, three steps.
state, step = F(3), F(1, 2)
history = [state]
for _ in range(3):
    state = state + step * (2 * state)
    history.append(state)
print("P1:", [str(v) for v in history], " exact y(3/2) = 3 e^3 =", round(3 * math.exp(3), 3))

# Problem 2: step range for y' = -8y, and the multiplier at four step sizes.
for step in (F(1, 8), F(1, 5), F(1, 4), F(3, 10)):
    print(f"P2: step {str(step):>4}  multiplier {str(1 - 8 * step):>5}")

# Problem 7: compare the maximum grid error with the bound from Exercise 9.
bound_n = 75 * (math.exp(2) - 1)
print("P7: bound requires N >=", round(bound_n, 2))
# a concrete problem meeting those constants: y' = -2y, y(0) = 3/4, so |y''| = 4|y| <= 3 on [0, 1]
def grid_errors(count):
    return [abs(0.75 * (1 - 2 / count) ** n - 0.75 * math.exp(-2 * n / count))
            for n in range(count + 1)]

def max_grid_error(count):
    return max(grid_errors(count))

for count in (21, 28, 29, 480):
    errors = grid_errors(count)
    maximum = max(errors)
    print(f"    N = {count:3d}: endpoint error {errors[-1]:.12f};"
          f" maximum grid error {maximum:.12f} at n = {errors.index(maximum)}")
needed = next(n for n in range(1, 1000) if max_grid_error(n) <= 0.01)
print("    smallest N with maximum grid error <= 1/100:", needed)
print(f"    tolerance / maximum grid error at N = 480: {0.01 / max_grid_error(480):.2f}")
```
<!-- out:050-14 -->
```text
P1: ['3', '6', '12', '24']  exact y(3/2) = 3 e^3 = 60.257
P2: step  1/8  multiplier     0
P2: step  1/5  multiplier  -3/5
P2: step  1/4  multiplier    -1
P2: step 3/10  multiplier  -7/5
P7: bound requires N >= 479.18
    N =  21: endpoint error 0.009819965843; maximum grid error 0.013686573335 at n = 10
    N =  28: endpoint error 0.007336328376; maximum grid error 0.010158098214 at n = 14
    N =  29: endpoint error 0.007080486504; maximum grid error 0.009797435317 at n = 14
    N = 480: endpoint error 0.000423216456; maximum grid error 0.000575811648 at n = 240
    smallest N with maximum grid error <= 1/100: 29
    tolerance / maximum grid error at N = 480: 17.37
```

How the snippet works, line by line.

- The P1 block runs three Euler steps of `y′=2y` with exact fractions and stores each state in `history`: 3, 6, 12, 24, as in Problem 1.
- The P2 loop prints the multiplier `1 − 8·step` for each of the four step sizes of Problem 2.
- `bound_n = 75 * (math.exp(2) - 1)` is the threshold of Exercise 9, 479.18.
- `grid_errors(count)` returns one absolute error per grid point, in time order. The comprehension visits `n=0` through `n=count`; `errors[-1]` is the endpoint error. `max(errors)` is the maximum grid error, and `errors.index(maximum)` identifies where it occurs. Say: "compare the computed and exact states at every grid time, then take the largest gap."
- `max_grid_error(count)` returns that largest gap. At `N=21`, the endpoint error is about 0.009820, below 0.01, but the grid maximum is about 0.013687 at `n=10`, above 0.01. This is why the endpoint cannot replace the maximum in this exercise.
- `next(n for n in range(1, 1000) if max_grid_error(n) <= 0.01)` checks positive step counts in increasing order. The part inside `next` is a **generator expression**: it produces only the counts that pass the condition. `next(...)` takes the first passing count and stops. Say: "the first positive step count whose largest grid error is at most one hundredth." The search checks every count from 1 through 29, so it does not assume that the errors decrease with the count. All counts below 29 fail; the printed maximum for 28 is about 0.010158, while 29 gives about 0.009797.

4. Measured: with `N=480` the maximum grid error is approximately 0.000576, at `n=240` (`t=1/2`). The tolerance 0.01 is about 17.37 times that maximum. The smallest positive N with a maximum grid error at most 1/100 is 29. These are measurements for this problem, not guarantees for every rate law with the same constants.
5. The gap: the bound must hold for every problem with `L=2` and `K=3`, including `y′=+2y`, where errors really are amplified by `exp(LT)=e²` over the interval. For `y′=−2y` errors are damped, not amplified, and the second derivative is 3 only at the start and falls to `3e^(−2)≈0.41` by the end. The proof uses the largest values of both.

The lesson for research: a bound tells you a step size that is certain to be enough. It does not tell you the step size that is needed. Report which of the two a number is. The output lines marked P1 and P2 check Problems 1 and 2.

## Notebook

The companion notebook is [pq050_differential_equations_and_euler_error.ipynb](../../../notebooks/prereq_steps/pq050_differential_equations_and_euler_error.ipynb). It follows this lesson in order. Each code cell is preceded by what it does, a "Say it aloud" line and a "Predict first" prompt, and is followed by "What to notice". Values you can change are marked `# <- edit me`: the rate and initial value of the first law, the starting values of the logistic solutions, the number of Picard iterations, the number of Euler steps, the products `aΔ` in the stability panels and the learning rates of gradient descent. The notebook draws this lesson's figures live from your numbers, adds a log–log error plot for an equation and a method you can change, and ends with five "Try it" exercises with worked answers that run. Its source of truth is the paired file `notebooks/prereq_steps/pq050_differential_equations_and_euler_error.py`.

## Sources

Every URL below was opened on 2026-12-08, and the cited statement was read on the page.

**Primary sources**

1. OpenStax, *Calculus Volume 2*, section 4.2 "Direction Fields and Numerical Methods", <https://openstax.org/books/calculus-volume-2/pages/4-2-direction-fields-and-numerical-methods>, accessed 2026-12-08. Theorem 4.1 "Euler's Method": for the initial-value problem `y′=f(x,y)`, `y(x0)=y0`, define `x_n = x0 + nh`, `y_n = y_{n−1} + h f(x_{n−1}, y_{n−1})`. Supports the statement of Euler's method ("Step by step: Euler steps") and the idea of a direction field (first figure).
2. K. He, X. Zhang, S. Ren, J. Sun, "Deep Residual Learning for Image Recognition", arXiv:1512.03385 (submitted 10 December 2015), <https://arxiv.org/abs/1512.03385>, full text <https://ar5iv.labs.arxiv.org/html/1512.03385>, accessed 2026-12-08. Section 3.2: "we consider a building block defined as: y = F(x, {W_i}) + x". Supports the labelled paragraph on current models.
3. R. T. Q. Chen, Y. Rubanova, J. Bettencourt, D. Duvenaud, "Neural Ordinary Differential Equations", arXiv:1806.07366 (submitted 19 June 2018), <https://arxiv.org/abs/1806.07366>, full text <https://ar5iv.labs.arxiv.org/html/1806.07366>, accessed 2026-12-08. Equation 1, `h_{t+1} = h_t + f(h_t, θ_t)`, with "These iterative updates can be seen as an Euler discretization of a continuous transformation"; equation 2, `dh(t)/dt = f(h(t), t, θ)`; the abstract says a black-box differential equation solver computes the output. Supports the labelled paragraph and "A small investigation".
4. Y. Song, J. Sohl-Dickstein, D. P. Kingma, A. Kumar, S. Ermon, B. Poole, "Score-Based Generative Modeling through Stochastic Differential Equations", arXiv:2011.13456 (submitted 26 November 2020), <https://arxiv.org/abs/2011.13456>, full text <https://ar5iv.labs.arxiv.org/html/2011.13456>, accessed 2026-12-08. Abstract: "a stochastic differential equation (SDE) that smoothly transforms a complex data distribution to a known prior distribution by slowly injecting noise, and a corresponding reverse-time SDE that transforms the prior distribution back into the data distribution by slowly removing the noise". Section 4.3 gives a deterministic process "whose trajectories share the same marginal probability densities", named the probability flow ODE. Supports the labelled paragraph.
5. J. Ho, A. Jain, P. Abbeel, "Denoising Diffusion Probabilistic Models", arXiv:2006.11239 (submitted 19 June 2020), <https://arxiv.org/abs/2006.11239>, accessed 2026-12-08. Abstract: "We present high quality image synthesis results using diffusion probabilistic models". Supports the mention of the discrete-chain formulation, which the main tutorial describes.
6. Y. Lipman, R. T. Q. Chen, H. Ben-Hamu, M. Nickel, M. Le, "Flow Matching for Generative Modeling", arXiv:2210.02747 (submitted 6 October 2022), <https://arxiv.org/abs/2210.02747>, accessed 2026-12-08. Abstract: a paradigm "built on Continuous Normalizing Flows (CNFs)", "regressing vector fields of fixed conditional probability paths", which "allows fast and reliable sample generation using off-the-shelf numerical ODE solvers". Supports the last sentence of the labelled paragraph.
7. Python Software Foundation, "Floating-Point Arithmetic: Issues and Limitations", Python 3.13 tutorial, <https://docs.python.org/3.13/tutorial/floatingpoint.html>, accessed 2026-12-08. "the decimal value 0.1 cannot be represented exactly as a base 2 fraction"; "since 0.1 is not exactly 1/10, summing three values of 0.1 may not yield exactly 0.3, either". Used for the first mistake in snippet 050-10.
8. Python Software Foundation, "`fractions` — Rational numbers", Python 3.13 documentation, <https://docs.python.org/3.13/library/fractions.html>, accessed 2026-12-08. "A Fraction instance can be constructed from a pair of rational numbers, from a single number, or from a string." Used in snippets 050-02, 050-06, 050-08, 050-14, 050-15.
9. NumPy Developers, "`numpy.polyfit`", NumPy v2.5 Manual, <https://numpy.org/doc/stable/reference/generated/numpy.polyfit.html>, accessed 2026-12-08. "Least squares polynomial fit"; returns "Polynomial coefficients, highest power first." The page recommends the newer `numpy.polynomial` interface for new code; `polyfit` is used here for a one-line straight-line fit in snippet 050-07.
10. SymPy Development Team, "Integrals", SymPy 1.14.0 documentation, <https://docs.sympy.org/latest/modules/integrals/integrals.html>, accessed 2026-12-08. "The integrals module in SymPy implements methods to calculate definite and indefinite integrals of expressions"; `integrate(f, (x, a, b))` returns the definite integral. Used in snippet 050-03.
11. Python Software Foundation, "math — Mathematical functions", Python 3.13 documentation, <https://docs.python.org/3.13/library/math.html#math.isfinite>, accessed 2026-12-08. `isfinite`: "Check if x is neither an infinity nor a NaN"; `log2`: "Base-2 logarithm of x". Supports the finite, positive error checks and logarithms in snippet 050-12.

**Secondary sources to expand with**

- Wikipedia, "Euler method", <https://en.wikipedia.org/wiki/Euler_method>: states that "The Euler method is a first-order method", with error per step proportional to the square of the step size and "the global error (error at a given time) is proportional to the step size"; it also says the method "can also be numerically unstable, especially for stiff equations" and defines the "(linear) stability region". A quick reference for the two results measured in this lesson.
- Wikipedia, "Picard–Lindelöf theorem", <https://en.wikipedia.org/wiki/Picard%E2%80%93Lindel%C3%B6f_theorem>: the name under which the local existence and uniqueness theorem of this lesson is usually found, for a rate law "continuous in t and Lipschitz continuous in y", with the general statement and proof sketch.
- MIT OpenCourseWare, 18.03 *Differential Equations* (Spring 2010), video lectures, <https://ocw.mit.edu/courses/18-03-differential-equations-spring-2010/video_galleries/video-lectures/>: "Lecture 2: Euler's Numerical Method for y'=f(x,y)" is a full lecture on the method with examples of its errors; the later lectures cover the solution techniques this lesson leaves out.
- OpenStax, *Calculus Volume 2*, section 4.2 (primary source 1): more routine practice with direction fields and Euler tables.

**Unverified**

- Nothing in this lesson's added text rests on an unopened source. The statements about residual networks and diffusion models are quoted or paraphrased from the papers above and are labelled as a summary; none of them is derived or tested here beyond the toy experiment in "A small investigation".
- The name "stiffness" and the remark that the fastest rate sets the step are the original text's; the layer illustrates them with `y′=−100y` and a least-squares problem and does not analyse implicit or adaptive methods.

[Previous lesson](049_constraints_and_lagrange_multipliers.md) · [Next lesson](../06_probability/051_sample_spaces_events_and_probability.md) · [Course map](../../COURSE_MAP.md)
