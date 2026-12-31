# 049 Constraints and Lagrange multipliers

<!-- steps-layer: 2026-12-08 -->

This lesson has a step-by-step layer added on 2026-12-08. The original text is unchanged. Each section is followed by a "Step by step" part that slows it down: how to say each formula, how to think about it, the algebra by hand with no step skipped, the same thing in Python line by line, and a picture. Run every snippet yourself. Each snippet is a complete program: paste it into a new file, run it, and compare your output with the output printed under it. The layer also works two problems that the original text does not contain and that every machine-learning researcher meets: the maximum-entropy distribution (in the step-by-step part on affine constraints) and the update with a limited KL divergence (in the step-by-step part on spheres).

## Prerequisites

Complete lessons 037–048 and the linear algebra sequence. We use nullspaces, row spaces, orthogonal complements, gradients, the chain rule, and Hessian tests. A constrained problem changes which nearby points are allowed. Its necessary conditions must therefore come from feasible changes, not from unrestricted coordinate perturbations.

## Learning goals

Describe equality constraints and their tangent directions. Prove a multiplier necessary condition under an explicit local-parametrization hypothesis, and construct the required parametrizations for affine constraints and spheres. Derive the constrained second variation and distinguish it from the objective's ambient Hessian. Handle simple inequality boundaries directly and explain failure at singular constraint descriptions.

## Feasibility changes the meaning of a local extremum

Let f:U→ℝ be an objective on an open domain U⊆ℝⁿ. Equality constraints are C¹ functions h₁,…,h_m assembled into h:U→ℝᵐ. Their **feasible set** is `F={x∈U:h(x)=0}`. A feasible point satisfies every equation. Minimizing f subject to these equations compares only points in F.

A **constrained local minimum** at a∈F means f(x)≥f(a) for every feasible x sufficiently near a. It is strict if the inequality is strict for nearby feasible x≠a. A maximum reverses the comparison. Nearby infeasible points are irrelevant to these definitions, even if they have lower objective values.

For f(x,y)=x²+y² with constraint x+y=1, the unconstrained minimum (0,0) is not feasible. Write x=t,y=1−t. The restricted objective is `t²+(1−t)²=2(t−1/2)²+1/2`, so the unique constrained global minimum is (1/2,1/2), with value 1/2. This exact parametrization already solves the problem without a new optimization theorem.

### Step by step: feasibility changes the meaning of a local extremum

This part takes the section above one idea at a time: the three objects in a constrained problem, the meaning of "local minimum" when only some points are allowed, and the first worked example with every line of algebra.

#### Idea 1: three objects, the objective, the constraint and the feasible set

**Say it aloud.** Read `f:U→ℝ` symbol by symbol as "f maps U to the real numbers". By meaning: "f takes a point of the domain U and returns one real number; that number is what we want to make small or large." Read `h(x)=0` as "h of x equals zero"; by meaning: "the point x obeys the rule." Read `F={x∈U:h(x)=0}` as "F is the set of all x in U such that h of x equals zero"; by meaning: "F collects every point that obeys the rule." Do not read `h(x)=0` as "h is zero". The function h is not the zero function. It takes the value zero at some points, and those points are the ones we keep.

**How to think about it.** Ask these questions in order.

1. *What kind of object is each thing?* `f` is a function from points to numbers, called the **objective**. `h` is also a function from points to numbers (or to lists of m numbers when there are m equations), called the **constraint function**. `F` is a set of points, called the **feasible set**. "Feasible" means "allowed".
2. *What are the inputs?* Points `x` of `ℝⁿ`: lists of n real numbers. In the first example n is 2 and a point is a pair `(x, y)`.
3. *What is fixed and what varies?* The functions f and h are fixed. The point varies, but only inside F.
4. *What is the smallest example?* `f(x,y)=x²+y²` and `h(x,y)=x+y−1`. The rule "x plus y equals one" is rewritten as "x plus y minus one equals zero" so that it has the form `h=0`.
5. *What is it not saying?* The constraint is not part of the objective. Nothing is added to f. The constraint only removes points from the comparison.

The original text calls the constraint functions **C¹**, read "C one": every first partial derivative exists on U and is continuous there. It is the one-derivative version of lesson 047's C² ("its first and second coordinate partial derivatives exist there and are continuous"); for one variable, lesson 044 calls it "continuously differentiable". Example: `h(x,y)=x+y−1` has partial derivatives 1 and 1 at every point; constant functions are continuous, so h is C¹.

Why write the rule as `h=0` and not as `x+y=1`? One reason: every equation can be put in this form by moving everything to one side, so one theory covers every equation. A second reason: the derivative of h will tell us which directions keep the rule true, and for that we need a function, not a sentence.

**By hand, every step.** Decide whether each of four points is feasible for `h(x,y)=x+y−1`.

1. Point `(0,0)`: `h = 0 + 0 − 1 = −1`. Not zero. Not feasible. (Substitution.)
2. Point `(1,0)`: `h = 1 + 0 − 1 = 0`. Feasible.
3. Point `(1/4,3/4)`: `h = 1/4 + 3/4 − 1 = 4/4 − 1 = 0`. Feasible.
4. Point `(2,−1)`: `h = 2 + (−1) − 1 = 0`. Feasible. A feasible point may have a negative coordinate; the rule only fixes the sum.

Check by a different route: a point is feasible exactly when `y = 1 − x`. For the four points, `1 − x` is 1, 0, 3/4 and −1. The second coordinates are 0, 0, 3/4 and −1. They agree for the last three points and disagree for the first, as found.

#### Idea 2: a constrained local minimum compares only with nearby feasible points

**Say it aloud.** Read "`f(x)≥f(a)` for every feasible x sufficiently near a" as "f of x is at least f of a, for every allowed point x that is close enough to a". By meaning: "no allowed neighbour of a has a smaller value." The two words that carry the meaning are "feasible" and "near". Do not say "a is where f is smallest": that sentence drops both words.

**How to think about it.**

1. *What kind of statement is it?* A "for every" statement about points. To disprove a constrained local minimum at a, you need smaller values arbitrarily close to a: for every r > 0, find a feasible x with `0<‖x−a‖<r` and `f(x)<f(a)`. One lower value at a fixed distance does not suffice; the defining neighbourhood could be smaller. To prove a local minimum, find one positive r for which all feasible points within r have value at least f(a).
2. *What does "sufficiently near" mean?* There is some positive distance r such that the comparison holds for every feasible x closer to a than r. You may choose r as small as you like, but it must be positive.
3. *What is the role of infeasible points?* None. The original text says it directly: nearby infeasible points are irrelevant, even if they have lower objective values.
4. *What changes for "strict"?* The comparison becomes `f(x)>f(a)` for nearby feasible `x≠a`: no ties.
5. *What changes for a maximum?* The inequality reverses: `f(x)≤f(a)`.
6. *What is it not saying?* "Local" does not mean "global". A constrained local minimum only beats its feasible neighbours. A **global** constrained minimum beats every feasible point.

#### Idea 3: the first example, solved by walking along the line

The problem: make `f(x,y)=x²+y²` as small as possible among the points with `x+y=1`.

**Say it aloud.** Read `x=t, y=1−t` as "x equals t and y equals one minus t". By meaning: "one free number t names every point of the line; as t moves, the point slides along the line." This is a **parametrization**: a rule that produces every feasible point from a free number, called the **parameter**. Read `t²+(1−t)²=2(t−1/2)²+1/2` as "t squared plus the square of one minus t equals two times the square of t minus one half, plus one half".

**How to think about it.** This linear constraint has two unknowns and one nonzero equation, so one unknown is free. Choose `x` as the free one and call it t. The equation then forces `y=1−t`. Every feasible point is `(t,1−t)` for exactly one t, and every t gives a feasible point because `t+(1−t)=1`. The constrained problem in two variables has become an ordinary problem in one variable with no constraint: minimize `g(t)=f(t,1−t)`. This function g is the **restricted objective**: f seen only along the feasible set.

**By hand, every step.**

1. Substitute `x=t` and `y=1−t` into f: `g(t) = t² + (1−t)²`. (Substitution.)
2. Expand the second square: `(1−t)² = (1−t)(1−t) = 1 − t − t + t² = 1 − 2t + t²`. (Distributive law, twice.)
3. Add the two parts: `g(t) = t² + 1 − 2t + t² = 2t² − 2t + 1`. (Collect like terms.)
4. Take the factor 2 out of the two terms that contain t: `g(t) = 2(t² − t) + 1`. (Distributive law, read from right to left.)
5. Complete the square inside the bracket. Half of the coefficient of t is `−1/2`, and `(t − 1/2)² = t² − t + 1/4`. So `t² − t = (t − 1/2)² − 1/4`. (Completing the square, lesson 013.)
6. Put that into step 4: `g(t) = 2[(t − 1/2)² − 1/4] + 1`. (Substitution.)
7. Multiply out the 2: `g(t) = 2(t − 1/2)² − 1/2 + 1`. (Distributive law.)
8. Add the numbers: `g(t) = 2(t − 1/2)² + 1/2`. (Arithmetic.)
9. A square of a real number is never negative, and it is zero only when the number is zero. So `2(t − 1/2)² ≥ 0`, with equality only at `t = 1/2`. (Property of squares.)
10. So `g(t) ≥ 1/2` for every t, and `g(t) = 1/2` only at `t = 1/2`. The point is `(t, 1−t) = (1/2, 1/2)` and the value is `1/2`.

The conclusion is about every t, so it is a **global** statement: `(1/2,1/2)` is the unique constrained global minimum.

Check by a different route, with the derivative from lesson 039. `g(t) = 2t² − 2t + 1` has `g′(t) = 4t − 2`. Setting `4t − 2 = 0` gives `t = 1/2`. The second derivative is `g″(t) = 4 > 0`, so this point is a minimum of g. The value is `2·(1/4) − 2·(1/2) + 1 = 1/2 − 1 + 1 = 1/2`. Both routes agree.

**In Python, line by line.** The snippet uses plain Python and exact fractions. It tests the unconstrained minimum for feasibility, then walks along the line.

<!-- run:049-01 -->
```python
from fractions import Fraction

def f(x, y):
    return x * x + y * y

def h(x, y):
    return x + y - 1

print("unconstrained minimum (0, 0): f =", f(0, 0), " h =", h(0, 0), " feasible?", h(0, 0) == 0)
print()
print("points on the line x + y = 1, written as (t, 1 - t):")
for k in range(0, 9):
    t = Fraction(k, 8)
    x = t
    y = 1 - t
    print(f"  t = {str(t):>3}  point ({str(x):>3}, {str(y):>3})  h = {h(x, y)}  f = {str(f(x, y)):>5} = {float(f(x, y)):.5f}")
```
<!-- out:049-01 -->
```text
unconstrained minimum (0, 0): f = 0  h = -1  feasible? False

points on the line x + y = 1, written as (t, 1 - t):
  t =   0  point (  0,   1)  h = 0  f =     1 = 1.00000
  t = 1/8  point (1/8, 7/8)  h = 0  f = 25/32 = 0.78125
  t = 1/4  point (1/4, 3/4)  h = 0  f =   5/8 = 0.62500
  t = 3/8  point (3/8, 5/8)  h = 0  f = 17/32 = 0.53125
  t = 1/2  point (1/2, 1/2)  h = 0  f =   1/2 = 0.50000
  t = 5/8  point (5/8, 3/8)  h = 0  f = 17/32 = 0.53125
  t = 3/4  point (3/4, 1/4)  h = 0  f =   5/8 = 0.62500
  t = 7/8  point (7/8, 1/8)  h = 0  f = 25/32 = 0.78125
  t =   1  point (  1,   0)  h = 0  f =     1 = 1.00000
```

- `from fractions import Fraction` makes exact rational arithmetic available. Say: "from fractions import Fraction".
- `def f(x, y): return x * x + y * y` defines the objective. After this line the name `f` holds a function. Say: "f of x and y returns x times x plus y times y."
- `def h(x, y): return x + y - 1` defines the constraint function. A point is feasible exactly when `h` returns 0.
- The first `print` evaluates both functions at `(0, 0)`. `f` is 0, the smallest value f takes anywhere, but `h` is −1, so the comparison `h(0, 0) == 0` is `False`. The point is not allowed.
- `for k in range(0, 9):` runs the indented lines nine times, with `k` holding 0, 1, …, 8 in turn.
- `t = Fraction(k, 8)` builds the exact fraction k/8, so t takes the values 0, 1/8, …, 1. Say: "t is k eighths."
- `x = t` and `y = 1 - t` build the point `(t, 1 − t)`. After these lines `x` and `y` are `Fraction` values.
- The last `print` shows t, the point, the value of h (always 0, so every one of these points is feasible) and the value of f as an exact fraction and as a decimal. `str(t)` turns a fraction into text; `:>3` pads the text on the left to three characters so the columns line up; `:.5f` shows five decimal places.

Read the last column from top to bottom. It falls from 1 to 0.5 and rises back to 1. The smallest value in the table is at `t = 1/2`, as the algebra proved. The table also shows the symmetry `g(t) = g(1 − t)`: rows equally far from the middle have equal values. A table of nine points is evidence, not proof. The square-completion argument is the proof, because it covers every real t.

**Picture.** Look first at the grey circles. Each circle is a **contour line** (also called a level curve) of f: the set of points where f has one value, printed on the curve. Small circles near the centre have small values. Next find the blue line: it is the feasible set `x+y=1`. The black cross at the centre is the unconstrained minimum; it is not on the blue line. Now slide along the blue line in your mind and read the contour values you cross: 1.6, 1, then about 0.5 near the red dot, then 1 and 1.6 again. The red dot `(0.5, 0.5)` is where the blue line reaches the smallest contour it ever touches. At that point the line does not cross the contour; it touches it and turns back. Ignore the arrows for now. The step-by-step part on the multiplier theorem returns to them.

![Contour circles of x squared plus y squared with the line x plus y equals one drawn across them; the gradient of f and the gradient of h point the same way at the point one half, one half](../../figures/049_line_on_contours.png)

**Moving picture.** [Lagrange multipliers: slide until the gradients line up](../../viz/pages/049_lagrange_multiplier.html) Slide along x + y = 1 and watch the level curve of f = x² + y² shrink until it touches the line at (1/2, 1/2). There f = 1/2 and ∇f = λ∇h with λ = 1; away from that point the gradient arrows separate. Open the file in a browser (double-click it; it needs no server and no internet). It has 6 steps with a line to say aloud at each, a slider for t in (t, 1 − t) and a button to slide to the minimum, 2 questions to answer before you look, and a Python program that prints the same numbers. First substitute (t, 1 − t) into f and complete the square by hand.

**Common mistake.** Reporting the unconstrained minimum. Someone minimizes `x²+y²`, finds `(0,0)` with value 0, and reports "the minimum is 0". The first output line of the snippet shows the error: `h = -1`, `feasible? False`. To notice it: substitute your answer into the constraint before you report it. The repair: compare only feasible points; the constrained minimum value is 1/2, not 0. The constrained minimum can never be below the unconstrained one, because the feasible points are some of the points, not more of them. Here `1/2 ≥ 0`.

**Why a researcher cares.** Probabilities are constrained numbers. A model's output distribution over V tokens is V numbers that are not negative and sum to one, as [Chapter 16, section 16.3](../../../tutorial/16_probability_and_information_theory.md) states. "Which distribution maximizes the likelihood of these counts?" is a constrained problem: the same chapter (section 16.4) answers it with a Lagrange multiplier and gets the relative frequencies `count/N`. Without the constraint the question has no answer, because making every `q_w` larger always raises the likelihood. When a derivation in a paper ignores a constraint such as "sums to one" or "has norm one", it compares against points that are not allowed, and the "optimum" it reports may not be a valid distribution at all.

## Feasible curves reveal tangent directions

A **feasible curve** through a is a differentiable map c:(−ε,ε)→F with c(0)=a. Its velocity v=c′(0) is a tangent direction realized by that curve. Differentiating h(c(t))=0 gives

```text
J_h(a)v=0.
```

Thus every such velocity lies in the nullspace of the constraint Jacobian. Its rows are the transposes of the constraint gradients. A point is **regular for this constraint description** if these rows are independent, so J_h(a) has full row rank m. We first consider 1≤m<n, leaving at least one prospective free direction.

Regularity and the kernel describe a candidate tangent space. To prove that every vector in that kernel is realized by a feasible curve, some further local argument is needed. We will supply explicit coordinate descriptions for our examples and state exactly which such description the general argument assumes.

### Step by step: feasible curves reveal tangent directions

This part explains what a feasible curve is, what its velocity is, why differentiating the constraint along the curve gives `J_h(a)v=0`, and what "regular" means, with the unit circle as the example.

#### Idea 1: a feasible curve and its velocity

**Say it aloud.** Read `c:(−ε,ε)→F` as "c maps the open interval from minus epsilon to epsilon into F". By meaning: "c is a moving point; for each time t between −ε and ε it gives a feasible point." Read `c(0)=a` as "c of zero equals a": the moving point is at a when the clock reads zero. Read `v=c′(0)` as "v equals c prime of zero"; by meaning: "v is the velocity of the moving point at the instant it passes through a."

**How to think about it.**

1. *What kind of object is c?* A function from one real number (time) to a point of `ℝⁿ`. It is a list of n ordinary functions of t, one per coordinate.
2. *What kind of object is v?* A vector in `ℝⁿ`: the list of the n derivatives of the coordinate functions at `t=0` (lesson 045). It has a direction and a length.
3. *Why a curve and not a straight step?* On a curved feasible set, a straight tangent step `a+tv` may leave the set. On this unit circle it leaves for every nonzero t and nonzero tangent v: `‖a+tv‖²=1+t²‖v‖²>1`. A feasible curve can bend with the set when bending is needed. A curved set can also contain straight lines: `(1,0,t)` stays on the cylinder `x²+y²=1` in three dimensions and has zero acceleration. The velocity is what the curve and the straight step have in common at the instant `t=0`.
4. *What is ε for?* It only says the curve exists for a short time before and after zero. Its size does not matter.
5. *What is the smallest example?* The unit circle `x²+y²=1`, the point `a=(1,0)` and the curve `c(t)=(cos t, sin t)`.

**By hand, every step.** For the unit circle, `h(x,y)=x²+y²−1`, `a=(1,0)` and `c(t)=(cos t, sin t)`.

1. Check `c(0)=a`: `cos 0 = 1` and `sin 0 = 0`, so `c(0)=(1,0)`. (Values of cosine and sine at zero, lesson 017.)
2. Check that the curve is feasible for every t: `h(c(t)) = cos²t + sin²t − 1 = 1 − 1 = 0`. (The identity `cos²t+sin²t=1`.)
3. Differentiate each coordinate: `c′(t) = (−sin t, cos t)`. (Derivatives of cosine and sine, lesson 041.)
4. Evaluate at zero: `v = c′(0) = (−sin 0, cos 0) = (0, 1)`.

The velocity at `(1,0)` points straight up. The circle at its rightmost point is, for an instant, moving vertically.

#### Idea 2: differentiate the constraint along the curve

**Say it aloud.** Read `J_h(a)v=0` as "J sub h at a, times v, equals zero". By meaning, as the original text says: "the constraint Jacobian at a sends the velocity v to zero." In plain words: "moving with velocity v does not change the constraint value, to first order."

**How to think about it.**

1. *What kind of object is `J_h(a)`?* A matrix with m rows and n columns (lesson 045). Row i holds the partial derivatives of the i-th constraint function at a, so row i is the gradient `∇h_i(a)` written as a row. With one constraint it has one row.
2. *What kind of object is `J_h(a)v`?* A list of m numbers. Entry i is the dot product `∇h_i(a)·v`: the rate at which `h_i` changes when you move with velocity v.
3. *Where does the equation come from?* The function `t ↦ h(c(t))` is constant: it is 0 for every t, because the curve stays in F. A constant function has derivative 0. The chain rule (lesson 046) computes the same derivative as `J_h(c(t))c′(t)`. At `t=0` that is `J_h(a)v`. Two expressions for one derivative must be equal.
4. *Which set is this?* The set of all v with `J_h(a)v=0` is the **kernel** or **nullspace** of the matrix (lesson 025). Every velocity of a feasible curve lies in it.
5. *What is it not saying?* It does not say that every vector in the kernel is the velocity of some feasible curve. That is the reverse direction, and the original text is careful to say it needs a further argument. The next section supplies it.

**By hand, every step.** Continue with the circle at `a=(1,0)`.

1. Partial derivatives of `h(x,y)=x²+y²−1`: `∂h/∂x = 2x` and `∂h/∂y = 2y`. (Power rule; the other variable is held fixed.)
2. The Jacobian is the row `J_h(x,y) = [2x, 2y]`. At `a=(1,0)`: `J_h(a) = [2, 0]`.
3. Multiply by the velocity `v=(0,1)`: `J_h(a)v = 2·0 + 0·1 = 0`. (Row times column.) The equation holds.
4. Find the whole kernel. A vector `(v₁,v₂)` is in it when `2v₁ + 0v₂ = 0`, that is, `v₁ = 0`. The kernel is every vector `(0,s)` with s real: the vertical line of directions.
5. Rank: the single row `[2,0]` is not the zero row, so the rank is 1, which equals m. The point is regular.

Check by a different route: differentiate `h(c(t))` directly without the chain rule. `h(c(t)) = cos²t + sin²t − 1`. Its derivative is `2cos t·(−sin t) + 2 sin t·cos t = 0` for every t. (Chain rule on each square.) It is zero, as it must be.

The same steps for two constraints in three variables, which the next part uses. Take `h₁=x+y+z−1` and `h₂=x−y−1`. The Jacobian is the same at every point:

```text
J_h = [ 1   1   1 ]
      [ 1  −1   0 ]
```

A vector `(v₁,v₂,v₃)` is in the kernel when `v₁+v₂+v₃=0` and `v₁−v₂=0`. The second equation gives `v₂=v₁`. The first then gives `v₃=−2v₁`. The kernel is every multiple of `(1,1,−2)`. The two rows are not multiples of one another, so the rank is 2. Here `n=3`, `m=2`, and the kernel has dimension `n−m=1`: one free direction.

**In Python, line by line.** Plain Python with the `math` module. The snippet checks feasibility of the curve, estimates the velocity from two nearby points and multiplies it by the Jacobian. Then it compares a direction outside the kernel with one inside it.

<!-- run:049-02 -->
```python
import math

def h(x, y):
    return x * x + y * y - 1

def c(t):
    return (math.cos(t), math.sin(t))

a = c(0.0)
print("c(0) =", a, " h(c(0)) =", h(*a))

for t in (-0.2, -0.1, 0.0, 0.1, 0.2):
    x, y = c(t)
    print(f"t = {t:+.1f}  c(t) = ({x:.6f}, {y:.6f})  h(c(t)) = {h(x, y):+.12f}")

step = 1e-6
xp, yp = c(step)
xm, ym = c(-step)
v = ((xp - xm) / (2 * step), (yp - ym) / (2 * step))
print(f"velocity c'(0) by central difference = ({v[0]:.6f}, {v[1]:.6f})")

jacobian = (2 * a[0], 2 * a[1])
print("constraint Jacobian J_h(a) = [2x, 2y] at a =", jacobian)
print(f"J_h(a) v = {jacobian[0] * v[0] + jacobian[1] * v[1]:.6f}")

w = (1.0, 0.0)
print("for the direction w = (1, 0):  J_h(a) w =", jacobian[0] * w[0] + jacobian[1] * w[1])
for t in (0.1, 0.01, 0.001):
    print(f"  straight move a + t w: h = {h(a[0] + t * w[0], a[1] + t * w[1]):.6f}   move a + t v: h = {h(a[0] + t * v[0], a[1] + t * v[1]):.8f}")
```
<!-- out:049-02 -->
```text
c(0) = (1.0, 0.0)  h(c(0)) = 0.0
t = -0.2  c(t) = (0.980067, -0.198669)  h(c(t)) = +0.000000000000
t = -0.1  c(t) = (0.995004, -0.099833)  h(c(t)) = +0.000000000000
t = +0.0  c(t) = (1.000000, 0.000000)  h(c(t)) = +0.000000000000
t = +0.1  c(t) = (0.995004, 0.099833)  h(c(t)) = +0.000000000000
t = +0.2  c(t) = (0.980067, 0.198669)  h(c(t)) = +0.000000000000
velocity c'(0) by central difference = (0.000000, 1.000000)
constraint Jacobian J_h(a) = [2x, 2y] at a = (2.0, 0.0)
J_h(a) v = 0.000000
for the direction w = (1, 0):  J_h(a) w = 2.0
  straight move a + t w: h = 0.210000   move a + t v: h = 0.01000000
  straight move a + t w: h = 0.020100   move a + t v: h = 0.00010000
  straight move a + t w: h = 0.002001   move a + t v: h = 0.00000100
```

- `def h(x, y)` is the constraint function of the unit circle. `def c(t)` returns the point `(cos t, sin t)` as a tuple.
- `a = c(0.0)` stores the starting point. `h(*a)` passes the two entries of `a` as the two arguments; the star unpacks the tuple.
- The first loop prints five points of the curve and the constraint value at each. All five values print as zero to twelve places: the curve is feasible.
- `step = 1e-6` is a small time. `xp, yp = c(step)` and `xm, ym = c(-step)` are the curve one step after and one step before zero.
- `v = ((xp - xm) / (2 * step), (yp - ym) / (2 * step))` is the **central difference**: the change in position divided by the change in time, taken symmetrically around zero. It estimates the derivative `c′(0)`. The output `(0.000000, 1.000000)` matches the hand result `(0,1)`.
- `jacobian = (2 * a[0], 2 * a[1])` is the row `[2x, 2y]` at a, which is `(2.0, 0.0)`.
- The next `print` forms the dot product of the row with v and gets 0.
- `w = (1.0, 0.0)` is a direction that is not in the kernel: `J_h(a)w = 2`.
- The last loop takes straight steps of size t from a in direction w and in direction v, and prints the constraint value after each.

Read the last three lines as two columns. Moving along w, the constraint value is about `2t`: 0.21, 0.0201, 0.002001. The exact violation is `h(1+t,0)=2t+t²`. Dividing t by ten reduces it by approximately a factor of ten for small t; the factor tends to ten as t tends to zero. That is a first-order violation, and its rate is the number `J_h(a)w=2`. Moving along the straight line in direction v, the violation is exactly `t²`: 0.01, 0.0001, 0.000001. Dividing t by ten divides it by a hundred. So a straight step along a kernel direction still leaves the circle, but only at second order. This is the precise meaning of "tangent".

**Picture.** Look first at the black dot `a=(1,0)` on the blue circle. The thick orange arc is the feasible curve through a. The green arrow is its velocity `v=(0,1)`; it lies along the dotted green tangent line, which is the point a plus the kernel. The red arrow is the constraint gradient `∇h(a)=(2,0)`, the row of the Jacobian. The two arrows make a right angle: that right angle is the equation `J_h(a)v=0`. The black cross marks where you land if you move from a along the red arrow: off the circle at once. Conclude: the gradient of the constraint points across the feasible set, and the velocities of feasible curves point along it.

![The unit circle with the point one zero marked; a green velocity arrow points straight up along the tangent line and a red gradient arrow points to the right, at a right angle to it](../../figures/049_tangent_direction.png)

**Common mistake.** Calling a tangent direction a "feasible direction" and stepping along it. The output above shows what happens: `move a + t v: h = 0.01000000` at `t=0.1`. The point `(1, 0.1)` is not on the circle. If a tangent step leaves the feasible set, an optimizer must return the point to the set to keep feasibility. For the unit sphere, divide the nonzero stepped point z by its norm. For a sphere of radius r centred at the origin, use `r z/‖z‖`; dividing alone gives radius one. To notice the mistake: evaluate h after the step. The repair in the theory: use curves, not straight lines. The repair in code: step, then return to the set. For an affine equality constraint, every straight step from a feasible point along a kernel vector stays in the affine feasible set.

**Why a researcher cares.** The output of softmax always sums to one, so any change in the logits moves the probabilities along the constraint `Σpᵢ=1`. The constraint gradient is the all-ones vector, and the velocity of the probabilities must be perpendicular to it: the changes sum to zero. [Chapter 8, section 8.3](../../../tutorial/08_math_deep_dive.md) says this in words ("they must still sum to 1") and derives the softmax Jacobian `diag(p) − ppᵀ`. Multiply the all-ones row by that matrix and every entry is `pⱼ − pⱼ = 0`: the Jacobian's output always lies in the kernel of the constraint. When you check a hand-derived gradient for a normalized quantity, "do the changes sum to zero?" is a fast test that catches a wrong sign or a missing term.

## The multiplier theorem here assumes a supplied local parametrization

A **regular local parametrization** here is a C¹ map φ from an open neighborhood of u₀∈ℝ^(n−m) onto the feasible set near a, with these properties:

- φ(u₀)=a and h(φ(u))=0.
- φ is one-to-one on that neighborhood, and its inverse on the local feasible image is continuous.
- The columns of Dφ(u₀) span `ker J_h(a)`.

The first two conditions make u actual local coordinates: nearby coordinate values produce nearby feasible points, and nearby feasible points return to nearby coordinates. The last condition supplies every first-order feasible direction. Since the kernel has dimension n−m, Dφ(u₀) has independent columns. Given v in that kernel, choose w with Dφ(u₀)w=v; the curve c(t)=φ(u₀+tw) realizes it.

We assume such a parametrization, along with regularity of J_h(a), for the following theorem. We do not infer its existence from rank alone here. A general theorem constructing these coordinates is the implicit function theorem, whose proof remains later work. The affine and sphere constructions below establish the needed hypothesis directly.

Suppose a is a constrained local extremum of differentiable f. Then f∘φ has an ordinary local extremum at the interior coordinate point u₀. Fermat's theorem and the chain rule give

```text
Dφ(u₀)ᵀ ∇f(a)=0.
```

Therefore ∇f(a) is perpendicular to `ker J_h(a)`. Each row of J_h(a) is already perpendicular to that kernel. The row space has dimension m; the kernel has dimension n−m, so its orthogonal complement has dimension m. Inclusion and equal dimensions make the row space exactly that complement. Hence there is a vector λ∈ℝᵐ such that

```text
∇f(a)=J_h(a)ᵀ λ = Σ_i λ_i ∇h_i(a).
```

The numbers λ_i are **Lagrange multipliers**. Independent constraint gradients make λ unique at this fixed point. Define the **Lagrangian** by `L(x,λ)=f(x)−λᵀh(x)`. The necessary equations are `∇_x L(a,λ)=0` together with h(a)=0. Using a plus sign in the definition would reverse multiplier signs consistently. These equations select candidates; maxima, minima, and other stationary points can all satisfy them.

### Step by step: the multiplier theorem and its hypothesis

This part slows the theorem down. It first says what a local parametrization is and what each of its three conditions is for. Then it restates the theorem, lists what may be assumed, and walks the proof one step at a time, naming where each hypothesis is used. Then it solves a problem with two constraints by hand.

#### Idea 1: a regular local parametrization gives the feasible set coordinates

**Say it aloud.** Read `φ(u₀)=a` as "phi of u zero equals a". Read `h(φ(u))=0` as "h of phi of u equals zero"; by meaning: "every point that φ produces is feasible." Read "the columns of `Dφ(u₀)` span `ker J_h(a)`" as "the columns of the derivative of phi at u zero span the kernel of the constraint Jacobian at a"; by meaning: "every tangent direction can be reached by moving the coordinates u." Here `Dφ(u₀)` is the total derivative of φ at `u₀` (lesson 045, where it is written DF(a)), stored as a matrix with n rows and `n−m` columns: entry (i, j) is `∂φᵢ/∂uⱼ(u₀)`, so column j is the velocity in `ℝⁿ` of the point `φ(u)` when only the coordinate `uⱼ` moves. For the line, `φ(u)=(u,1−u)` gives the 2-by-1 matrix with the single column `(1,−1)`.

**How to think about it.**

1. *What kind of object is φ?* A function from `n−m` free numbers (the coordinates u) to points of `ℝⁿ`. For the line `x+y=1`, `n−m=1` and `φ(t)=(t,1−t)`. That parametrization of the first section was already a φ.
2. *Why `n−m` coordinates?* Here the m constraint gradients are independent, so the Jacobian has rank m and its kernel has dimension `n−m`. The supplied local parametrization uses that many coordinates. Counting nonlinear equations alone would not justify this count.
3. *What does each condition do?*
   - `φ(u₀)=a` and `h(φ(u))=0`: φ passes through the point of interest and produces only feasible points.
   - φ is one-to-one with a continuous inverse on the local feasible set: each nearby feasible point has exactly one coordinate value, and nearby feasible points have nearby coordinates. So "feasible x near a" and "u near u₀" describe the same points. This is what lets a statement about u be turned back into a statement about feasible x.
   - The columns of `Dφ(u₀)` span the kernel: no tangent direction is missed.
4. *What would break it?* A φ that covers only part of the feasible set near a (then some feasible neighbours are never compared), or a φ whose derivative is zero at `u₀` (then it reaches no direction at first order). Example of the second failure: `φ(t)=(t³,1−t³)` passes through `(0,1)` at `t=0` and stays on the line, but `φ′(0)=(0,0)`.
5. *What is the theorem not claiming?* It does not claim that such a φ always exists when the Jacobian has full rank. That is the content of the implicit function theorem, which this course has not proved. Here, φ is supplied for each example.

**By hand, every step.** Verify that for a kernel vector v the curve `c(t)=φ(u₀+tw)` has velocity v, on the line example. Take `φ(u)=(u,1−u)`, `u₀=1/2`, `a=(1/2,1/2)`.

1. `Dφ(u₀)` is the column of derivatives of the two coordinates: `(1,−1)`. (Derivative of u is 1; derivative of `1−u` is −1.)
2. The kernel of `J_h=[1,1]` is every `(v₁,v₂)` with `v₁+v₂=0`: every multiple of `(1,−1)`. The column from step 1 spans it.
3. Take the kernel vector `v=(3,−3)`. Solve `Dφ(u₀)w=v`: `(1,−1)w=(3,−3)` gives `w=3`.
4. The curve is `c(t)=φ(1/2+3t)=(1/2+3t, 1/2−3t)`. (Substitution.)
5. Its velocity is `c′(0)=(3,−3)=v`, and `c(0)=(1/2,1/2)=a`. It is feasible: the coordinates add to 1 for every t.

So every kernel vector is realized by a feasible curve. That was the missing reverse direction of the previous section, now proved for this example.

#### Idea 2: the theorem, restated, and its proof one step at a time

**What is to be shown.** If a is a constrained local extremum of f, then there are numbers `λ₁,…,λ_m` with `∇f(a)=λ₁∇h₁(a)+…+λ_m∇h_m(a)`.

**What may be assumed.** (H1) f is differentiable. (H2) The constraint functions are C¹ and `J_h(a)` has full row rank m, with `1≤m<n`. (H3) A regular local parametrization φ is given. (H4) a is a constrained local minimum or maximum.

**Say it aloud.** Read `∇f(a)=J_h(a)ᵀλ` as "the gradient of f at a equals J h at a transpose times lambda". By meaning, as the original text says: "the objective gradient is a linear combination of the constraint normals." For one constraint: "the gradient of f and the gradient of h lie on one line." Read `Dφ(u₀)ᵀ∇f(a)=0` as "D phi at u zero, transpose, times the gradient of f at a, equals zero"; by meaning: "the gradient of f has zero dot product with every tangent direction that φ produces."

**How to think about it.** The proof has two halves. The first half is calculus: at an extremum, f does not change at first order along any feasible direction. The second half is linear algebra: a vector that is perpendicular to the kernel of a matrix must be a combination of the rows of that matrix. Ask at every line: "is this a statement about the n ambient coordinates x, or about the n−m free coordinates u?"

**By hand, every step.** The proof.

1. Define `G(u)=f(φ(u))`. This is f seen through the coordinates: an ordinary function of `n−m` free variables. (Definition. It is the restricted objective.)
2. G has an ordinary local extremum at `u₀`. Reason for a minimum: for u near `u₀`, the point `φ(u)` is feasible and near a, so `G(u)=f(φ(u))≥f(a)=G(u₀)`. (Uses H4, the first condition of H3: `φ(u₀)=a` and φ gives feasible points, and continuity of φ at `u₀`, which holds because φ is C¹: for the distance r of H4 there is a δ > 0 such that `‖u−u₀‖<δ` gives `‖φ(u)−a‖<r`. The second condition of H3, one-to-one with a continuous inverse, is not used here, and neither is "onto": the argument only needs φ(u) to be a feasible point near a, not every feasible point to be of that form. Those parts are used in the second-order sufficient condition later.)
3. `u₀` is an interior point of the domain of G, because φ is defined on an open neighbourhood of `u₀`. So Fermat's theorem applies: `∇G(u₀)=0`. (Lesson 047: at an interior local extremum of a differentiable function, the gradient is zero. Uses H1 and that φ is C¹.)
4. Compute `∇G(u₀)` by the chain rule: `∇G(u₀)=Dφ(u₀)ᵀ∇f(a)`. (Lesson 046. Entry k of this vector is the dot product of `∇f(a)` with column k of `Dφ(u₀)`.) In detail: the chain rule multiplies derivative matrices, `DG(u₀)=Df(a)·Dφ(u₀)`, where `Df(a)=∇f(a)ᵀ` is a 1-by-n row and `Dφ(u₀)` is n-by-`(n−m)`, so `DG(u₀)=∇f(a)ᵀDφ(u₀)` is a 1-by-`(n−m)` row. The gradient is that row written as a column: transpose both sides and use `(AB)ᵀ=BᵀAᵀ` to get `∇G(u₀)=DG(u₀)ᵀ=Dφ(u₀)ᵀ∇f(a)`. That is why `Dφ(u₀)` moves to the left and is transposed.
5. Steps 3 and 4 together: `∇f(a)` has zero dot product with every column of `Dφ(u₀)`. (Equating two expressions for `∇G(u₀)`.)
6. The columns of `Dφ(u₀)` span the kernel of `J_h(a)`. A vector with zero dot product against every vector of a spanning list has zero dot product against every combination of them. So `∇f(a)` is perpendicular to the whole kernel. (Third condition of H3; linearity of the dot product.)
7. Each row of `J_h(a)` is perpendicular to the kernel: that is what `J_h(a)v=0` says, row by row. So the **row space** (all combinations of the rows) lies inside the **orthogonal complement** of the kernel (all vectors perpendicular to the kernel). (Definition of the kernel.)
8. Count dimensions. The row space has dimension m. (H2: full row rank.) The kernel has dimension `n−m`. (Rank–nullity theorem, lesson 025.) The orthogonal complement of a subspace of dimension `n−m` in `ℝⁿ` has dimension `n−(n−m)=m`.
9. A subspace of dimension m that sits inside another subspace of dimension m is equal to it. So the row space is exactly the orthogonal complement of the kernel. (A basis of the smaller one is m independent vectors in the larger one, hence a basis of the larger one.)
10. By step 6, `∇f(a)` is in that orthogonal complement. By step 9, it is in the row space. So `∇f(a)=λ₁∇h₁(a)+…+λ_m∇h_m(a)` for some numbers `λᵢ`. In matrix form: `∇f(a)=J_h(a)ᵀλ`. This is what was to be shown.
11. Uniqueness: if two lists of multipliers gave the same combination, their difference would be a combination of the rows equal to zero. Independent rows allow only the zero combination. So the two lists are equal. (H2 again.)

Where each hypothesis was used: H4, the first condition of H3 and the continuity of φ in step 2 (the onto, one-to-one and continuous-inverse parts of H3 are not used for this necessary condition; the sufficient condition in the curvature section uses them); H1 in steps 3 and 4; the "columns span the kernel" part of H3 in step 6; H2 in steps 8 and 11. If the Jacobian has rank r, its row space has dimension r and its kernel has dimension `n−r`. The orthogonal complement still has dimension r and still equals the row space: this linear-algebra identity does not need full row rank. Without regularity, however, some kernel vectors may not be velocities of feasible curves. Constrained optimality then need not imply step 6, because the spanning condition in H3 can fail. The singular example later in this lesson shows that failure.

#### Idea 3: the Lagrangian packs the equations into one function

**Say it aloud.** Read `L(x,λ)=f(x)−λᵀh(x)` as "L of x and lambda equals f of x minus lambda transpose h of x". For one constraint: "f minus lambda times h". Read `∇_x L(a,λ)=0` as "the gradient of L with respect to x, at a and lambda, equals zero"; by meaning: "differentiate L in the x variables only, holding λ fixed, and set every partial derivative to zero."

**How to think about it.**

1. *What kind of object is L?* A function of `n+m` numbers: the n coordinates of x and the m multipliers. It is a bookkeeping device. Its x-gradient is `∇f−Σλᵢ∇hᵢ`, so `∇_xL=0` is the multiplier equation.
2. *How many equations and unknowns?* `∇_xL=0` gives n equations. `h=0` gives m equations. The unknowns are n coordinates and m multipliers. `n+m` equations, `n+m` unknowns.
3. *What is a multiplier?* A number that says how much of each constraint gradient is needed to build the objective gradient. It is found by solving; it is not chosen in advance.
4. *What is it not?* As the original text says, a multiplier is not a penalty term added arbitrarily to the objective. A penalty method chooses a fixed weight and minimizes `f+weight·h²`; this is a different optimization problem whose minimizer can differ from the constrained minimizer. It can also agree: with `f=x²+y²`, `h=y` and a positive weight ρ, both the constrained objective on `y=0` and the penalized objective `x²+(1+ρ)y²` have their unique minimum at `(0,0)`.
5. *What do the equations give?* Candidates. The theorem says "if a is an extremum, then the equations hold". It does not say "if the equations hold, then a is an extremum". Minima, maxima and points that are neither can all solve them.

**By hand, every step.** Minimize `f(x,y,z)=x²+y²+z²` subject to `x+y+z=1` and `x−y=1`.

1. Write the constraints as `h₁=x+y+z−1=0` and `h₂=x−y−1=0`.
2. Gradients: `∇f=(2x,2y,2z)`, `∇h₁=(1,1,1)`, `∇h₂=(1,−1,0)`. (Power rule.)
3. Regularity: `(1,1,1)` and `(1,−1,0)` are not multiples of one another, so the rank is 2 at every point.
4. Multiplier equations `∇f=λ₁∇h₁+λ₂∇h₂`, one per coordinate:
   - x: `2x=λ₁+λ₂`
   - y: `2y=λ₁−λ₂`
   - z: `2z=λ₁`
5. Add the x and y equations: `2x+2y=2λ₁`, so `x+y=λ₁`. (Adding equals to equals.)
6. From the z equation, `λ₁=2z`. So `x+y=2z`. (Substitution.)
7. Put that into the first constraint: `2z+z=1`, so `3z=1` and `z=1/3`. (Substitution; divide by 3.)
8. Then `λ₁=2z=2/3` and `x+y=2/3`.
9. The second constraint says `x−y=1`. Add it to `x+y=2/3`: `2x=5/3`, so `x=5/6`. Subtract instead: `2y=2/3−1=−1/3`, so `y=−1/6`.
10. Subtract the y equation from the x equation: `2x−2y=2λ₂`, so `λ₂=x−y=1`.
11. The candidate is `a=(5/6,−1/6,1/3)` with `λ=(2/3,1)`.

Check by a different route: the tangent direction. The kernel of the Jacobian is every multiple of `(1,1,−2)`, as computed in the previous part. The gradient at a is `(5/3,−1/3,2/3)`. Its dot product with `(1,1,−2)` is `5/3−1/3−4/3=0`. The gradient is perpendicular to the only feasible direction, as step 6 of the proof requires.

Classify by parametrization, because the equations alone do not. The feasible set is the line `a+s(1,1,−2)`. Then `f=‖a‖²+2s(a·(1,1,−2))+s²‖(1,1,−2)‖²`. The middle term is zero: `a·(1,1,−2)=5/6−1/6−2/3=0`. And `‖(1,1,−2)‖²=1+1+4=6`. So `f=‖a‖²+6s²`, which is smallest at `s=0`. The candidate is the unique global constrained minimum, with value `‖a‖²=25/36+1/36+4/36=30/36=5/6`.

**In Python, line by line.** Exact fractions for the check, then NumPy to find the multipliers as a least-squares problem.

<!-- run:049-03 -->
```python
from fractions import Fraction as F
import numpy as np

a = (F(5, 6), F(-1, 6), F(1, 3))
grad_f = tuple(2 * value for value in a)
row1 = (F(1), F(1), F(1))
row2 = (F(1), F(-1), F(0))
tangent = (F(1), F(1), F(-2))

def dot(u, v):
    return sum(ui * vi for ui, vi in zip(u, v))

print("feasible?  x+y+z =", dot(row1, a), "  x-y =", dot(row2, a))
print("gradient of f at a:", [str(g) for g in grad_f])
print("row1 . tangent =", dot(row1, tangent), "  row2 . tangent =", dot(row2, tangent))
print("grad f . tangent =", dot(grad_f, tangent))

lam1, lam2 = F(2, 3), F(1)
combo = tuple(lam1 * r1 + lam2 * r2 for r1, r2 in zip(row1, row2))
print("lam1*row1 + lam2*row2 =", [str(value) for value in combo])
print("equals grad f?", combo == grad_f)

J = np.array([[1.0, 1.0, 1.0], [1.0, -1.0, 0.0]])
g = np.array([float(value) for value in grad_f])
lam, residual, rank, _ = np.linalg.lstsq(J.T, g, rcond=None)
print("NumPy least squares: lambda =", np.round(lam, 12), " rank =", rank)
print("J^T lambda equals grad f to 12 decimal places:", bool(np.max(np.abs(J.T @ lam - g)) < 1e-12))

b = np.array([1.0, 0.0, 0.0])
gb = 2 * b
lam_b = np.linalg.lstsq(J.T, gb, rcond=None)[0]
print("at the feasible point (1, 0, 0): best lambda =", np.round(lam_b, 4),
      " leftover =", np.round(gb - J.T @ lam_b, 4))
```
<!-- out:049-03 -->
```text
feasible?  x+y+z = 1   x-y = 1
gradient of f at a: ['5/3', '-1/3', '2/3']
row1 . tangent = 0   row2 . tangent = 0
grad f . tangent = 0
lam1*row1 + lam2*row2 = ['5/3', '-1/3', '2/3']
equals grad f? True
NumPy least squares: lambda = [0.66666667 1.        ]  rank = 2
J^T lambda equals grad f to 12 decimal places: True
at the feasible point (1, 0, 0): best lambda = [0.6667 1.    ]  leftover = [ 0.3333  0.3333 -0.6667]
```

- `from fractions import Fraction as F` imports `Fraction` under the short name `F`. `import numpy as np` loads NumPy, the array library.
- `a = (F(5, 6), F(-1, 6), F(1, 3))` is the candidate point as exact fractions.
- `grad_f = tuple(2 * value for value in a)` doubles each coordinate: the gradient `(2x,2y,2z)`.
- `row1`, `row2` are the two constraint gradients. `tangent` is the kernel direction `(1,1,−2)`.
- `def dot(u, v)` multiplies matching entries and adds them. `zip(u, v)` pairs the entries.
- The first four `print` lines confirm, exactly: the point is feasible (both left sides equal 1); the gradient is `(5/3,−1/3,2/3)`; both rows are perpendicular to the tangent; the gradient is perpendicular to the tangent.
- `combo = …` forms `(2/3)·row1 + 1·row2` entry by entry. It equals `grad_f`: the printed `True` is the multiplier equation.
- `J = np.array(…)` is the 2-by-3 Jacobian as floating-point numbers. `g` is the gradient as floats.
- `np.linalg.lstsq(J.T, g, rcond=None)` finds the λ that makes `Jᵀλ` as close to `g` as possible in Euclidean length. `J.T` is the transpose, a 3-by-2 matrix: three equations, two unknowns. The function returns four things; the first is the solution and the third is the rank. Say: "least squares of J transpose against g."
- The solution is `[0.66666667, 1.]`, the rank is 2, and the next line confirms that `Jᵀλ` reproduces the gradient to twelve decimal places. Three equations in two unknowns usually have no exact solution. Here they have one, and that is the content of the theorem.
- The last three lines repeat the computation at a different feasible point, `(1,0,0)`. The best λ leaves a leftover `(0.3333, 0.3333, −0.6667)`, which is a multiple of the tangent `(1,1,−2)`. The gradient there has a part along the feasible line, so `(1,0,0)` is not a candidate.

**Picture.** Return to the first figure of this lesson, the line on the contour circles, and now read the arrows. At the red dot, the red arrow `∇f` and the dashed blue arrow `∇h` lie on one line: `∇f=λ∇h` with `λ=1`. At the orange square, another feasible point, the red arrow `∇f` leans away from the direction of `∇h`. The dotted green arrow is the part of `∇f` that lies along the blue line. That part is the first-order rate at which f changes as you slide along the constraint. It is not zero, so sliding against it lowers f, and the orange square cannot be a minimum. At the red dot that part is zero: there is no first-order gain in either feasible direction. Conclude: "the gradients line up" and "the gradient has no part along the constraint" are the same statement.

**Common mistake.** Three mistakes with the multiplier equations, run with SymPy (a library for exact symbolic algebra).

<!-- run:049-12 -->
```python
import sympy as sp

x, y, lam = sp.symbols("x y lambda", real=True)

# Mistake A: leave out the constraint equation.
print("two equations only:", sp.solve([2 * x - lam, 2 * y - lam], [x, y, lam], dict=True))

# Mistake B: treat every solution of the multiplier equations as a minimum.
f = x**2
h = x**2 + y**2 - 1
equations = [sp.diff(f, x) - lam * sp.diff(h, x), sp.diff(f, y) - lam * sp.diff(h, y), h]
for solution in sp.solve(equations, [x, y, lam], dict=True):
    print("candidate", (solution[x], solution[y]), " lambda =", solution[lam], " f =", f.subs(solution))

# Mistake C: mix the two sign conventions for the Lagrangian.
minus = sp.solve([2 * x - lam, 2 * y - lam, x + y - 1], [x, y, lam], dict=True)[0]
plus = sp.solve([2 * x + lam, 2 * y + lam, x + y - 1], [x, y, lam], dict=True)[0]
print("L = f - lambda h:", minus)
print("L = f + lambda h:", plus)
```
<!-- out:049-12 -->
```text
two equations only: [{x: lambda/2, y: lambda/2}]
candidate (0, -1)  lambda = 0  f = 0
candidate (0, 1)  lambda = 0  f = 0
candidate (-1, 0)  lambda = 1  f = 1
candidate (1, 0)  lambda = 1  f = 1
L = f - lambda h: {lambda: 1, x: 1/2, y: 1/2}
L = f + lambda h: {lambda: -1, x: 1/2, y: 1/2}
```

- *Leaving out the constraint.* The first line solves only `2x=λ` and `2y=λ`. SymPy returns `x=λ/2, y=λ/2` with λ free: a whole line of "solutions". These two independent linear equations in three unknowns leave one free variable: λ. To notice: check which equations were included, and inspect their solution set. Counting nonlinear equations alone does not determine the number of solutions. The repair: the system is `∇_xL=0` together with `h=0`.
- *Treating every solution as a minimum.* The next four lines solve the full system for `f=x²` on the unit circle. There are four candidates. Two have `f=0` (minima) and two have `f=1` (maxima). The equations are the same for both kinds. To notice: evaluate f at every candidate, and classify with an argument (a parametrization, an inequality, or the curvature test later in this lesson).
- *Mixing sign conventions.* The last two lines solve the first example with `L=f−λh` and with `L=f+λh`. The point is the same; the multiplier is `1` in one and `−1` in the other. To notice: a multiplier copied from a source with the other convention has the opposite sign. The repair: write the Lagrangian you are using at the top of the page. This lesson uses `L=f−λh`.

**Why a researcher cares.** Many closed-form results in machine-learning papers come from these steps: write the Lagrangian, set the x-gradient to zero, solve for x in terms of λ, then fix λ with the constraint. [Chapter 24, section 24.7](../../../tutorial/24_post_training.md) derives the optimal policy under a KL penalty this way, and [Chapter 43](../../../tutorial/43_rl_for_post_training.md) repeats it as a ten-step bridge from reinforcement learning to direct preference optimization. The step that is most often skipped in papers is the classification: a stationary point of the Lagrangian is reported as "the optimum" with no argument that it is a maximum. A careful reader asks for that argument. In both chapters it is supplied by an inequality (KL divergence is never negative), which is the same kind of certificate this lesson uses below.

## Affine constraints have explicit coordinates

For Ax=b with A of full row rank m, take U=ℝⁿ and suppose a is one feasible point. Let N have orthonormal columns forming a basis of null(A), and set `φ(u)=a+Nu`. Then Aφ(u)=b. Conversely, every feasible x satisfies x−a∈null(A), so x=a+Nu for the unique coordinate vector `u=Nᵀ(x−a)`. Both coordinate directions are continuous, and Dφ=N has the required range. This verifies the parametrization hypothesis globally on the affine feasible set. On a smaller open domain, restrict the coordinate neighborhood to keep φ(u) in that domain.

For the earlier x+y=1 example, multipliers give `2x=λ`, `2y=λ`, and x+y=1. Thus x=y=1/2 and λ=1. The parametrized square-completion argument proves this candidate is the global minimum. The multiplier equations alone did not supply that classification or a global guarantee.

If an affine system has full rank n with n variables and a feasible point, that point is the entire feasible set. It is both a constrained minimum and maximum of every objective. This zero-free-coordinate case is best handled directly; it does not require a curve or the positive-dimensional parametrization theorem above.

### Step by step: affine constraints, and the maximum-entropy distribution

An **affine** constraint is a linear equation with a constant: `Ax=b`. Its feasible set is flat (a line, a plane, or a higher-dimensional flat set). This part builds the coordinates of the original section by hand for the line `x+y=1`, solves the multiplier equations for that example with every step, and then works the most important affine-constrained problem in machine learning: which list of probabilities has the largest entropy.

#### Idea 1: the nullspace parametrization `φ(u)=a+Nu`

**Say it aloud.** Read `φ(u)=a+Nu` as "phi of u equals a plus N u". By meaning: "start at one feasible point a; add any combination of the nullspace directions; every feasible point is reached exactly once." Read `u=Nᵀ(x−a)` as "u equals N transpose times x minus a"; by meaning: "to find the coordinates of a feasible point x, take its displacement from a and measure it along the nullspace directions."

**How to think about it.**

1. *What kind of object is each thing?* `a` is a point (one particular solution of `Ax=b`). `N` is a matrix with n rows and `n−m` columns; its columns are a basis of the nullspace of A, chosen **orthonormal**: each column has length one and different columns are perpendicular. `u` is a list of `n−m` free numbers.
2. *Why does φ(u) stay feasible?* `A(a+Nu)=Aa+ANu=b+0=b`, because every column of N is in the nullspace of A.
3. *Why is every feasible point reached?* If `Ax=b` and `Aa=b`, then `A(x−a)=0`, so `x−a` is in the nullspace and is a combination of the columns of N.
4. *Why orthonormal columns?* Then `NᵀN` is the identity, and `Nᵀ(a+Nu−a)=NᵀNu=u`: the formula `u=Nᵀ(x−a)` recovers the coordinates with no system to solve.
5. *Why is this "global"?* The same a and N work for the whole feasible set, not only near one point. A flat set needs no bending, so one set of straight coordinates covers it.

**By hand, every step.** Build the parametrization for `x+y=1`.

1. `A=[1,1]`, `b=1`. One feasible point: `a=(1,0)`, because `1+0=1`.
2. Nullspace of A: every `(v₁,v₂)` with `v₁+v₂=0`, so every multiple of `(1,−1)`.
3. Make the basis vector have length one. The length of `(1,−1)` is `√(1²+(−1)²)=√2`. Divide by it: `N=(1/√2,−1/√2)`. (Normalizing, lesson 022.)
4. Check `AN=1/√2−1/√2=0` and `NᵀN=1/2+1/2=1`.
5. The parametrization: `φ(u)=(1,0)+u(1/√2,−1/√2)=(1+u/√2, −u/√2)`.
6. Feasibility: the two coordinates add to `1+u/√2−u/√2=1` for every u.
7. Which u gives the solution `(1/2,1/2)`? `u=Nᵀ(x−a)=(1/√2)(1/2−1)+(−1/√2)(1/2−0)=−1/(2√2)−1/(2√2)=−1/√2≈−0.7071`.

Check by a different route: put `u=−1/√2` into step 5. First coordinate: `1+(−1/√2)/√2=1−1/2=1/2`. Second: `−(−1/√2)/√2=1/2`. It is the solution.

This φ and the earlier `(t,1−t)` are two parametrizations of the same line. They use a different starting point and a different unit of length. The minimum point does not depend on that choice.

#### Idea 2: the multiplier equations for the first example

**Say it aloud.** Read `2x=λ, 2y=λ, x+y=1` as "two x equals lambda; two y equals lambda; x plus y equals one". By meaning: "each partial derivative of f equals lambda times the matching partial derivative of h, and the point is feasible."

**How to think about it.** There are three unknowns (x, y, λ) and three equations. The plan is always the same: use the first group of equations to write each coordinate in terms of λ; put those expressions into the constraint; solve for λ; go back for the coordinates.

**By hand, every step.**

1. `f=x²+y²`, `h=x+y−1`. Gradients: `∇f=(2x,2y)`, `∇h=(1,1)`. (Power rule.)
2. Regularity: `∇h=(1,1)` is not the zero vector at any point, so every feasible point is regular.
3. Multiplier equations `∇f=λ∇h`: `2x=λ·1` and `2y=λ·1`.
4. Solve each for the coordinate: `x=λ/2` and `y=λ/2`. (Divide both sides by 2.)
5. Substitute into the constraint: `λ/2+λ/2=1`, so `λ=1`.
6. Back-substitute: `x=1/2`, `y=1/2`.
7. The candidate is `(1/2,1/2)` with `λ=1` and value `f=1/4+1/4=1/2`.

Check by a different route: this is the point and the value that the square-completion argument found in the first section. That argument also proved it is the global minimum. The multiplier equations found the point in four lines but did not tell us whether it is a minimum, a maximum or neither. For that, use the restricted objective `2(t−1/2)²+1/2`.

**In Python, line by line.** Three parts: exact substitution in plain Python, the same system in SymPy, and the nullspace coordinates in NumPy.

<!-- run:049-04 -->
```python
from fractions import Fraction as F
import numpy as np
import sympy as sp

# Part 1: plain Python, exact. Solve 2x = lam, 2y = lam, x + y = 1 by substitution.
# x = lam/2 and y = lam/2, so lam/2 + lam/2 = 1.
lam = F(1) / (F(1, 2) + F(1, 2))
x = lam / 2
y = lam / 2
print("by substitution: x =", x, " y =", y, " lambda =", lam, " f =", x * x + y * y)

# Part 2: SymPy solves the same three equations as a system.
xs, ys, ls = sp.symbols("x y lambda")
lagrangian = xs**2 + ys**2 - ls * (xs + ys - 1)
equations = [sp.diff(lagrangian, xs), sp.diff(lagrangian, ys), xs + ys - 1]
print("equations set to zero:", equations)
print("SymPy solution:", sp.solve(equations, [xs, ys, ls], dict=True))

# Part 3: NumPy, the nullspace parametrization phi(u) = a + N u.
A = np.array([[1.0, 1.0]])
a = np.array([1.0, 0.0])
N = np.array([[1.0], [-1.0]]) / np.sqrt(2.0)
print("A N =", A @ N, "  N^T N =", N.T @ N)
for u in (-1.0, -np.sqrt(0.5), 0.0):
    point = a + N[:, 0] * u
    print(f"u = {u:+.4f}  phi(u) = ({point[0]:.4f}, {point[1]:.4f})  A phi(u) = {(A @ point)[0]:.4f}  f = {point @ point:.4f}")
```
<!-- out:049-04 -->
```text
by substitution: x = 1/2  y = 1/2  lambda = 1  f = 1/2
equations set to zero: [-lambda + 2*x, -lambda + 2*y, x + y - 1]
SymPy solution: [{lambda: 1, x: 1/2, y: 1/2}]
A N = [[0.]]   N^T N = [[1.]]
u = -1.0000  phi(u) = (0.2929, 0.7071)  A phi(u) = 1.0000  f = 0.5858
u = -0.7071  phi(u) = (0.5000, 0.5000)  A phi(u) = 1.0000  f = 0.5000
u = +0.0000  phi(u) = (1.0000, 0.0000)  A phi(u) = 1.0000  f = 1.0000
```

- Part 1 repeats hand steps 4 to 6. `lam = F(1) / (F(1, 2) + F(1, 2))` solves `λ/2+λ/2=1` by dividing 1 by the total coefficient of λ. The name is `lam` because `lambda` is a Python keyword and cannot be used as a variable name.
- `xs, ys, ls = sp.symbols("x y lambda")` creates three SymPy symbols: unknowns that stand for themselves.
- `lagrangian = xs**2 + ys**2 - ls * (xs + ys - 1)` is `L=f−λh` as a symbolic expression.
- `sp.diff(lagrangian, xs)` differentiates L with respect to x. The list `equations` holds `∂L/∂x`, `∂L/∂y` and the constraint. The printed list `[-lambda + 2*x, -lambda + 2*y, x + y - 1]` is the system, each entry understood as "equals zero".
- `sp.solve(equations, [xs, ys, ls], dict=True)` solves the system exactly and returns a list of solutions, each a dictionary from symbol to value. There is one: `x=1/2, y=1/2, λ=1`.
- Part 3: `A`, `a` and `N` are the matrix, the feasible point and the unit nullspace vector of the hand calculation, as NumPy arrays. `A @ N` is a matrix product; it prints `[[0.]]`. `N.T @ N` prints `[[1.]]`.
- The loop evaluates `φ(u)=a+Nu` at three coordinates. `A @ point` is 1 each time: feasible. At `u=−0.7071` the point is `(0.5, 0.5)` and f is 0.5, the minimum. At `u=0` the point is a itself.

**Common mistake.** Thinking the multiplier is the minimum value, or that it has no meaning. In this example `λ=1` and the minimum value is `1/2`: different numbers. The multiplier has its own meaning, measured in "A small investigation" near the end of this lesson: it is the rate at which the best value changes when the constraint level changes. To notice the confusion: the units differ. If f is in units of f and h in units of h, then λ is in units of f per unit of h.

#### Idea 3: entropy, and the distribution that maximizes it

This idea is not in the original text. It needs three definitions, taught here.

A **probability vector** on a finite set of n outcomes is a list `p=(p₁,…,p_n)` of numbers with `pᵢ≥0` for every i and `p₁+…+p_n=1`. Read `pᵢ` as "the share of the total that outcome i receives" (lesson 005 called this a share of a whole). The words "distribution" and "probability vector" mean the same thing in this lesson. The **uniform** distribution gives every outcome the same share, `1/n`.

The **entropy** of p is

```text
H(p) = −Σᵢ pᵢ ln pᵢ = −(p₁ ln p₁ + p₂ ln p₂ + … + p_n ln p_n),
```

where `ln` is the natural logarithm (lesson 041) and a term with `pᵢ=0` counts as zero. With the natural logarithm the unit of entropy is the **nat**. Each `pᵢ` is at most 1, so each `ln pᵢ` is at most 0, each product `pᵢ ln pᵢ` is at most 0, and the minus sign in front makes H at least 0.

**Say it aloud.** Read `H(p)=−Σᵢ pᵢ ln pᵢ` as "H of p equals minus the sum over i of p sub i times the natural log of p sub i". By meaning: "entropy measures how spread out the distribution is: zero when one outcome has everything, largest when the shares are equal." Do not say "entropy of the outcomes". Entropy is a number that belongs to the whole distribution, not to any one outcome.

**How to think about it.**

1. *What kind of object is H?* A function from probability vectors to non-negative numbers.
2. *What is the smallest example?* Two outcomes. `p=(1,0)` gives `H=−(1·ln 1+0)=0`. `p=(1/2,1/2)` gives `H=−(1/2·ln(1/2)+1/2·ln(1/2))=−ln(1/2)=ln 2≈0.693`.
3. *What is the question?* Among all probability vectors on n outcomes, which has the largest entropy? The objective is H. The constraint is `p₁+…+p_n=1`, which is affine: `A=[1,1,…,1]`, `b=1`.
4. *What about `pᵢ≥0`?* Those are inequality constraints. The plan: work on the open domain where every `pᵢ>0`, where H is differentiable; find the candidate; then prove with an inequality that it beats every probability vector, including those with zeros.
5. *Why should a researcher want the largest entropy?* The maximum-entropy distribution is the most spread-out distribution that is consistent with what you have fixed. It commits to nothing beyond the constraints.

**By hand, every step.** First the derivative of one term, then the multiplier equations.

1. The term is `g(p)=−p ln p` for `p>0`. It is a product of `−p` and `ln p`.
2. Product rule (lesson 040): `g′(p)=(−1)·ln p+(−p)·(1/p)`. (The derivative of `−p` is −1; the derivative of `ln p` is `1/p`.)
3. Simplify: `(−p)(1/p)=−1`. So `g′(p)=−ln p−1`.
4. Each `pᵢ` appears in exactly one term of H. So `∂H/∂pᵢ=−ln pᵢ−1`. (Other terms do not contain `pᵢ`; their partial derivative is 0.)
5. The constraint is `h(p)=p₁+…+p_n−1=0`, with `∂h/∂pᵢ=1`. The gradient `(1,1,…,1)` is never zero: every point is regular.
6. Multiplier equations `∇H=λ∇h`: for every i, `−ln pᵢ−1=λ`.
7. Solve for `pᵢ`: `ln pᵢ=−1−λ`, so `pᵢ=e^(−1−λ)`. (Apply the exponential function to both sides.)
8. Look at what step 7 says. The right side does not contain i. Every `pᵢ` equals the same number.
9. Use the constraint: n equal numbers that add to 1 are each `1/n`. So `pᵢ=1/n`: the uniform distribution.
10. The multiplier: `e^(−1−λ)=1/n` gives `−1−λ=−ln n`, so `λ=ln n−1`. For `n=4`: `λ=ln 4−1≈1.3863−1=0.3863`.
11. The value: `H=−n·(1/n)·ln(1/n)=−ln(1/n)=ln n`. For `n=4`: `ln 4≈1.3863`.

The equations gave one candidate. Now the certificate: a proof that the uniform distribution has the largest entropy of all probability vectors.

Step A, an inequality for the logarithm: `ln x≤x−1` for every `x>0`, with equality only at `x=1`. Proof. Let `k(x)=x−1−ln x`. Then `k′(x)=1−1/x` and `k″(x)=1/x²>0`. A function with positive second derivative on an interval is convex (lesson 048). `k′(1)=0`, and for a differentiable convex function a point with zero derivative is a global minimum (lesson 048). So `k(x)≥k(1)=1−1−0=0`. The minimum is attained only at `x=1`, because `k′(x)<0` for `x<1` and `k′(x)>0` for `x>1`.

Step B, the gap. For probability vectors p and q with every `qᵢ>0`, define

```text
D(p‖q) = Σᵢ pᵢ ln(pᵢ/qᵢ),        terms with pᵢ=0 count as zero.
```

This number is the **Kullback–Leibler divergence** of p from q, or **KL divergence** for short. Claim: `D(p‖q)≥0`, with equality only when `p=q`.

1. For each i with `pᵢ>0`, apply step A to `x=qᵢ/pᵢ`: `ln(qᵢ/pᵢ)≤qᵢ/pᵢ−1`.
2. Multiply by `pᵢ>0`: `pᵢ ln(qᵢ/pᵢ)≤qᵢ−pᵢ`. (Multiplying an inequality by a positive number keeps its direction.)
3. Add over all i with `pᵢ>0`: `Σ pᵢ ln(qᵢ/pᵢ)≤Σ qᵢ−Σ pᵢ`, sums over those i. The second sum is 1 (the p's with `pᵢ>0` carry the whole total). The first sum is at most 1 (it is part of the q's). So the right side is at most `1−1=0`.
4. `ln(qᵢ/pᵢ)=−ln(pᵢ/qᵢ)` (the logarithm of a reciprocal is the negative of the logarithm). So the left side is `−D(p‖q)`. Then `−D(p‖q)≤0`, that is, `D(p‖q)≥0`.
5. Equality needs equality in every use of step A: `qᵢ/pᵢ=1` wherever `pᵢ>0`. Then the q's on those i already add to 1, so every other `qᵢ` is 0, which the assumption `qᵢ>0` forbids unless there are no other i. So `p=q`.

Step C, apply it with q uniform, `qᵢ=1/n`:

```text
D(p‖uniform) = Σ pᵢ ln(pᵢ·n) = Σ pᵢ ln pᵢ + (ln n) Σ pᵢ = −H(p) + ln n.
```

(The logarithm of a product is the sum of the logarithms; `Σpᵢ=1`.) Since `D≥0`, we get `H(p)≤ln n` for every probability vector p, with equality only for the uniform one. The proof covers vectors with zero entries too. So the uniform distribution is the unique global maximum of entropy, and the maximum value is `ln n`.

Check by a different route: numbers. For `n=4`, `(0.4,0.3,0.2,0.1)` has entropy `1.2799<1.3863`, computed below.

**In Python, line by line.** Plain Python: the `math` module for logarithms and the `random` module for a search.

<!-- run:049-05 -->
```python
import math
import random

def entropy(p):
    total = 0.0
    for p_i in p:
        if p_i > 0:
            total = total - p_i * math.log(p_i)
    return total

print("ln 4 =", f"{math.log(4):.6f}")
for p in ([0.25, 0.25, 0.25, 0.25], [0.4, 0.3, 0.2, 0.1], [0.7, 0.1, 0.1, 0.1], [1.0, 0.0, 0.0, 0.0]):
    print(p, " sum =", f"{sum(p):.2f}", " H =", f"{entropy(p):.6f}")

p = [0.4, 0.3, 0.2, 0.1]
print("partial derivatives -ln(p_i) - 1 at", p, ":", [f"{-math.log(p_i) - 1:.4f}" for p_i in p])
u = [0.25] * 4
print("partial derivatives -ln(p_i) - 1 at", u, ":", [f"{-math.log(p_i) - 1:.4f}" for p_i in u])

random.seed(0)
best = 0.0
for _ in range(100000):
    raw = [random.random() for _ in range(4)]
    s = sum(raw)
    trial = [value / s for value in raw]
    best = max(best, entropy(trial))
print(f"largest entropy among 100000 random distributions: {best:.6f}")
print("is it below ln 4?", best < math.log(4))
```
<!-- out:049-05 -->
```text
ln 4 = 1.386294
[0.25, 0.25, 0.25, 0.25]  sum = 1.00  H = 1.386294
[0.4, 0.3, 0.2, 0.1]  sum = 1.00  H = 1.279854
[0.7, 0.1, 0.1, 0.1]  sum = 1.00  H = 0.940448
[1.0, 0.0, 0.0, 0.0]  sum = 1.00  H = 0.000000
partial derivatives -ln(p_i) - 1 at [0.4, 0.3, 0.2, 0.1] : ['-0.0837', '0.2040', '0.6094', '1.3026']
partial derivatives -ln(p_i) - 1 at [0.25, 0.25, 0.25, 0.25] : ['0.3863', '0.3863', '0.3863', '0.3863']
largest entropy among 100000 random distributions: 1.386284
is it below ln 4? True
```

- `def entropy(p)` starts a running `total` at 0.0 and, for each entry that is positive, subtracts `p_i * math.log(p_i)`. `math.log` with one argument is the natural logarithm. The `if p_i > 0` implements the rule "a zero term counts as zero".
- The first loop prints four distributions on four outcomes with their sums and entropies. From top to bottom the distributions become less spread out and the entropy falls: 1.386294, 1.279854, 0.940448, 0. The first value equals `ln 4`, printed on the first line.
- The next two `print` lines evaluate the partial derivatives `−ln pᵢ−1`. At `(0.4,0.3,0.2,0.1)` they are four different numbers, so no single λ can equal all of them: that point is not a candidate. At the uniform point all four are `0.3863`, which is `ln 4−1`, the multiplier from hand step 10.
- `random.seed(0)` fixes the random number generator so that the run is repeatable.
- The search loop builds 100,000 probability vectors: four random positive numbers divided by their sum. It keeps the largest entropy it sees.
- The best value found is 1.386284: close to `ln 4=1.386294` and below it. The search supports the proof and cannot replace it; a search can only fail to find a counterexample.

**Common mistake.** Calling `math.log` on a zero share.

<!-- run:049-13 -->
```python
import math

p = [0.5, 0.5, 0.0]
try:
    h = -sum(p_i * math.log(p_i) for p_i in p)
    print(h)
except ValueError as e:
    print(type(e).__name__ + ":", e)

h = -sum(p_i * math.log(p_i) for p_i in p if p_i > 0)
print("with the zero term skipped: H =", f"{h:.6f}", " ln 2 =", f"{math.log(2):.6f}")

def kl(a, b):
    return sum(a_i * math.log(a_i / b_i) for a_i, b_i in zip(a, b) if a_i > 0)

q = [0.5, 0.25, 0.25]
p = [0.7, 0.2, 0.1]
print(f"KL(p || q) = {kl(p, q):.6f}")
print(f"KL(q || p) = {kl(q, p):.6f}")
print(f"KL(q || q) = {kl(q, q):.6f}")
```
<!-- out:049-13 -->
```text
ValueError: math domain error
with the zero term skipped: H = 0.693147  ln 2 = 0.693147
KL(p || q) = 0.099273
KL(q || p) = 0.116622
KL(q || q) = 0.000000
```

The first line of output is the real error: `ValueError: math domain error`. The logarithm of 0 is not defined, so the formula `−Σ pᵢ ln pᵢ` typed directly fails when any share is zero. To notice it: the error message, or in NumPy a `nan` in the result. The repair is the convention stated in the definition: skip the terms with `pᵢ=0` (the second output line gives the correct `ln 2`). The last three lines belong to the next part and show a second mistake: `D(p‖q)` and `D(q‖p)` are different numbers, 0.099273 and 0.116622. KL divergence is not symmetric, so the order of its two arguments must be stated every time.

#### Idea 4: maximum entropy with a fixed mean gives the exponential form

Now add a second affine constraint. Each outcome i carries a known number `vᵢ` (a value, a score, a cost). The **mean** of the values under p is the weighted mean `Σᵢ pᵢvᵢ` from lesson 005, with the shares as weights. Require the mean to equal a given number m.

**Say it aloud.** Read `pᵢ=e^(−μvᵢ)/Z` as "p sub i equals e to the minus mu v sub i, divided by Z". By meaning: "each share is the exponential of a multiple of that outcome's value; Z is the sum of those exponentials, so that the shares add to one." Read `Z=Σⱼ e^(−μvⱼ)` as "Z equals the sum over j of e to the minus mu v sub j". Z is the **normalizer**.

**How to think about it.**

1. *What is fixed and what varies?* The values `vᵢ` and the target mean m are fixed. The shares vary.
2. *How many constraints?* Two: `Σpᵢ−1=0` and `Σpᵢvᵢ−m=0`. Both are affine. The Jacobian has rows `(1,1,…,1)` and `(v₁,…,v_n)`. They are independent unless every `vᵢ` is the same number. So the description is regular whenever at least two values differ.
3. *What to expect?* Two multipliers. One will be used up by "sums to one". The other, called μ here, remains as a knob that sets the mean.
4. *What would break it?* A target m outside the range of the values. A weighted mean always lies between the smallest and largest value (lesson 005). If m equals the smallest value, the only feasible p puts everything on the smallest outcomes and the positive-share analysis does not apply.

**By hand, every step.** The general derivation, then numbers.

1. Multiplier equations `∇H=λ₁∇h₁+λ₂∇h₂`, entry i: `−ln pᵢ−1=λ₁+λ₂vᵢ`.
2. Solve for `ln pᵢ`: `ln pᵢ=−1−λ₁−λ₂vᵢ`.
3. Exponentiate: `pᵢ=e^(−1−λ₁)·e^(−λ₂vᵢ)`. (The exponential of a sum is the product of the exponentials.)
4. The first factor is the same for every i. Call it c. Write μ for `λ₂`. Then `pᵢ=c·e^(−μvᵢ)`.
5. Use "sums to one": `c·Σⱼ e^(−μvⱼ)=1`, so `c=1/Z` with `Z=Σⱼ e^(−μvⱼ)`.
6. Result: `pᵢ=e^(−μvᵢ)/Z`. The number μ is fixed by the mean constraint `Σpᵢvᵢ=m`.

This is the **exponential form**. With scores `zᵢ=−μvᵢ` it reads `pᵢ=e^(zᵢ)/Σⱼe^(zⱼ)`, which is the **softmax** function of the scores. Softmax is what entropy maximization produces when a mean is held fixed.

Now numbers: three outcomes with values 0, 1, 2 and required mean `m=4/7`.

1. Write `x=e^(−μ)`. Then `e^(−μ·0)=1`, `e^(−μ·1)=x`, `e^(−μ·2)=x²`. So `p=(1,x,x²)/Z` with `Z=1+x+x²`.
2. Mean: `(0·1+1·x+2·x²)/(1+x+x²)=4/7`.
3. Multiply both sides by `7(1+x+x²)`, which is positive: `7x+14x²=4+4x+4x²`.
4. Move everything to the left: `10x²+3x−4=0`.
5. Quadratic formula (lesson 013): `x=(−3±√(9+160))/20=(−3±√169)/20=(−3±13)/20`.
6. The two roots are `10/20=1/2` and `−16/20=−4/5`. Since `x=e^(−μ)` is positive, `x=1/2`.
7. `Z=1+1/2+1/4=7/4`. So `p=(1,1/2,1/4)/(7/4)=(4/7,2/7,1/7)`.
8. The multiplier: `e^(−μ)=1/2` gives `μ=ln 2≈0.6931`.

Check by a different route: the constraints. Sum: `4/7+2/7+1/7=1`. Mean: `0·4/7+1·2/7+2·1/7=4/7`. Both hold. And each share is half of the one before it: a constant ratio, which is what "exponential in the value" means when the values are equally spaced.

The certificate, for any values and any feasible p. Let `p*` be the exponential-form distribution with the right mean. For a feasible p:

```text
D(p‖p*) = Σ pᵢ ln pᵢ − Σ pᵢ ln p*ᵢ
        = −H(p) − Σ pᵢ (−μvᵢ − ln Z)
        = −H(p) + μ Σ pᵢvᵢ + ln Z
        = −H(p) + μm + ln Z.
```

Line by line: the first line is the definition of D. The second line uses `Σpᵢ ln pᵢ=−H(p)` and `ln p*ᵢ=−μvᵢ−ln Z`. The third line multiplies out the sum, `−Σpᵢ(−μvᵢ−ln Z)=μΣpᵢvᵢ+(ln Z)Σpᵢ`, and uses the first constraint `Σpᵢ=1` to write `(ln Z)Σpᵢ=ln Z`. The last line uses the second constraint `Σpᵢvᵢ=m`. The same calculation with `p=p*` gives `0=−H(p*)+μm+ln Z`. Subtract: `D(p‖p*)=H(p*)−H(p)`. Since `D≥0` with equality only at `p=p*`, the exponential-form distribution has strictly more entropy than every other feasible distribution. The mean constraint is where the proof uses feasibility: without `Σpᵢvᵢ=m`, the term `μΣpᵢvᵢ` would not be the same for p and `p*`.

**In Python, line by line.** Part 1 checks the three-outcome example exactly and walks along the feasible set. Part 2 solves a six-outcome example that has no tidy closed form: a die with faces 1 to 6 whose mean is required to be 4.5 and not the fair die's 3.5.

<!-- run:049-06 -->
```python
import math
import random
from fractions import Fraction as F

# Part 1: three outcomes with values 0, 1, 2 and required mean 4/7, exact.
p = [F(4, 7), F(2, 7), F(1, 7)]
values = [0, 1, 2]
print("sum =", sum(p), " mean =", sum(v * p_i for v, p_i in zip(values, p)))
print("ratios p1/p0 and p2/p1:", p[1] / p[0], p[2] / p[1])

def entropy(q):
    return -sum(q_i * math.log(q_i) for q_i in q if q_i > 0)

h_star = entropy([float(p_i) for p_i in p])
print(f"entropy of (4/7, 2/7, 1/7) = {h_star:.6f}")

# Every distribution with sum 1 and mean 4/7 is p + s * (1, -2, 1).
for s in (F(-1, 14), F(-1, 28), F(0), F(1, 28), F(1, 14)):
    q = [p[0] + s, p[1] - 2 * s, p[2] + s]
    print(f"s = {str(s):>5}  q = {[str(x) for x in q]}  mean = {sum(v * x for v, x in zip(values, q))}  H = {entropy([float(x) for x in q]):.6f}")

# Part 2: a die with faces 1..6 and required mean 4.5. Find x with mean(x) = 4.5 by bisection.
faces = [1, 2, 3, 4, 5, 6]

def tilted(x):
    weights = [x ** face for face in faces]
    z = sum(weights)
    return [w / z for w in weights]

def mean(q):
    return sum(face * q_i for face, q_i in zip(faces, q))

low, high = 1.0, 3.0
for _ in range(60):
    middle = (low + high) / 2
    if mean(tilted(middle)) < 4.5:
        low = middle
    else:
        high = middle
x = (low + high) / 2
q = tilted(x)
print(f"x = {x:.6f}   multiplier mu = -ln x = {-math.log(x):.6f}")
print("p =", [f"{q_i:.5f}" for q_i in q])
print(f"sum = {sum(q):.6f}  mean = {mean(q):.6f}  H = {entropy(q):.6f}  (uniform: H = ln 6 = {math.log(6):.6f}, mean 3.5)")

random.seed(1)
worse = 0
trials = 0
while trials < 20000:
    d = [random.uniform(-1, 1) for _ in faces]
    # remove the parts of d that would change the sum or the mean
    centred = [face - 3.5 for face in faces]
    d = [d_i - sum(d) / 6 for d_i in d]
    coefficient = sum(d_i * c_i for d_i, c_i in zip(d, centred)) / sum(c_i * c_i for c_i in centred)
    d = [d_i - coefficient * c_i for d_i, c_i in zip(d, centred)]
    trial = [q_i + 0.05 * d_i for q_i, d_i in zip(q, d)]
    if min(trial) <= 0:
        continue
    trials += 1
    assert abs(sum(trial) - 1) < 1e-12 and abs(mean(trial) - 4.5) < 1e-12
    if entropy(trial) < entropy(q):
        worse += 1
print(f"{worse} of {trials} random feasible distributions have lower entropy than p")
```
<!-- out:049-06 -->
```text
sum = 1  mean = 4/7
ratios p1/p0 and p2/p1: 1/2 1/2
entropy of (4/7, 2/7, 1/7) = 0.955700
s = -1/14  q = ['1/2', '3/7', '1/14']  mean = 4/7  H = 0.898205
s = -1/28  q = ['15/28', '5/14', '3/28']  mean = 4/7  H = 0.941403
s =     0  q = ['4/7', '2/7', '1/7']  mean = 4/7  H = 0.955700
s =  1/28  q = ['17/28', '3/14', '5/28']  mean = 4/7  H = 0.940691
s =  1/14  q = ['9/14', '1/7', '3/14']  mean = 4/7  H = 0.892118
x = 1.449254   multiplier mu = -ln x = -0.371049
p = ['0.05435', '0.07877', '0.11416', '0.16545', '0.23977', '0.34749']
sum = 1.000000  mean = 4.500000  H = 1.613581  (uniform: H = ln 6 = 1.791759, mean 3.5)
20000 of 20000 random feasible distributions have lower entropy than p
```

- Part 1. `p` holds `(4/7,2/7,1/7)` as exact fractions. The first `print` confirms sum 1 and mean 4/7. The second prints the two ratios of neighbouring shares, both 1/2.
- `entropy` uses a generator expression: it adds `q_i * math.log(q_i)` over the positive entries and negates the total.
- Every vector that keeps both constraints has the form `p+s(1,−2,1)`: adding s to the first and last shares and removing 2s from the middle keeps the sum (`s−2s+s=0`) and the mean (`0·s+1·(−2s)+2·s=0`). The loop prints five such vectors. Each has mean 4/7. The entropy column reads 0.898205, 0.941403, 0.955700, 0.940691, 0.892118: largest at `s=0`.
- Part 2. `tilted(x)` builds the exponential form for the die with `x=e^(−μ)`: weights `x¹,x²,…,x⁶` divided by their sum. `mean(q)` is the weighted mean of the faces.
- The **bisection** loop finds the x whose mean is 4.5. It keeps an interval `[low, high]` with mean below 4.5 at `low` and above at `high`. Each pass evaluates the middle and keeps the half that still contains the target. The sixty iterations narrow the interval to the precision printed; near the end, rounding can make a midpoint equal an endpoint. Bisection works here because the mean increases as x increases; the calculation below proves this.
- Result: `x=1.449254`, so `μ=−ln x=−0.371049`. The multiplier is negative because the target mean is above the fair mean: larger faces must receive more weight, and `e^(−μv)` grows with v when μ is negative.
- The shares are 0.05435, 0.07877, 0.11416, 0.16545, 0.23977, 0.34749. Each is 1.449254 times the one before. The entropy is 1.613581, below the fair die's `ln 6=1.791759`: fixing the mean away from 3.5 costs entropy.
- The last loop tests the certificate by search. It draws a random direction `d`, removes from it the part that would change the sum and the part that would change the mean, and adds a small multiple to p. In detail: `d = [d_i - sum(d) / 6 ...]` subtracts the average entry, so the entries of d add to 0 and the sum of the shares will not change. `centred` holds the faces minus their average 3.5, that is `(−2.5,−1.5,−0.5,0.5,1.5,2.5)`, whose entries also add to 0: it is perpendicular to `(1,…,1)`. The next two lines subtract from d its component along `centred` (the coefficient is the dot product divided by the squared length, the projection of lesson 027). After that, d has zero dot product with `centred`, and because d sums to 0, also zero dot product with the faces themselves: `Σdᵢ·faceᵢ=Σdᵢ(faceᵢ−3.5)+3.5Σdᵢ=0`. So the mean does not change either. Because `centred` is perpendicular to `(1,…,1)`, subtracting a multiple of it keeps the entries of d summing to 0: the second removal does not undo the first. (With the uncentred faces, whose entries sum to 21, it would.) The `assert` line confirms that the trial keeps both constraints. All 20,000 trials have lower entropy than p.

**By hand, every step.** Why the die mean increases with x. Let `pᵢ(x)=x^(vᵢ)/Z(x)` for `x>0`, where the values `vᵢ` are the faces and `Z(x)=Σᵢx^(vᵢ)`. Write `m(x)=Σᵢpᵢ(x)vᵢ`. The **variance** is `Varₚ(v)=Σᵢpᵢ(vᵢ−m)²`: the weighted mean of the squared deviations from the mean. Read it as "variance of v under p". It is nonnegative because every term is nonnegative; with positive shares and different values, it is positive.

1. Differentiate Z: `Z′(x)=Σᵢvᵢx^(vᵢ−1)`. Divide by Z to get `Z′/Z=m/x`.
2. The quotient rule gives `pᵢ′=pᵢ(vᵢ/x−Z′/Z)=pᵢ(vᵢ−m)/x`.
3. Differentiate the mean: `m′=Σᵢvᵢpᵢ′=(Σᵢpᵢvᵢ²−m²)/x`.
4. Expand the variance: `Σᵢpᵢ(vᵢ−m)²=Σᵢpᵢvᵢ²−2mΣᵢpᵢvᵢ+m²Σᵢpᵢ=Σᵢpᵢvᵢ²−m²`.
5. So `m′(x)=Varₚ(v)/x>0`. This proves the branch direction in the bisection loop. With `x=e^(−μ)`, the chain rule also gives `dm/dμ=−Varₚ(v)<0`, which explains Problem 5's reversed branch direction.

**Picture.** Look first at the left panel. The solid blue bars are the fair die: six equal shares, entropy 1.792. The hatched orange bars are the maximum-entropy die with mean 4.5. The printed numbers on top are its shares. Check with your eyes that each orange bar is the same multiple of the bar on its left: the bars grow geometrically. Then look at the right panel. The horizontal axis is s, the position along the feasible set of the three-outcome example; the vertical axis is entropy. The curve has one peak, at the red dot `s=0`, which is the distribution `(4/7,2/7,1/7)` found by hand. Conclude: among all distributions with a given mean, exactly one has the largest entropy, and its shares are an exponential function of the values.

![Left: bar chart of a fair die and of the maximum-entropy die with mean four and a half, whose bars grow by a constant factor. Right: entropy along the feasible line of the three-outcome example, with a single peak at the hand-computed distribution](../../figures/049_max_entropy.png)

**Why a researcher cares.** This derivation gives softmax a maximum-entropy interpretation. Many neural classifiers and language models use softmax to turn scores into probabilities. The main tutorial states the result in [section 30 of Math foundations 4](../../../tutorial/00_math_foundations_4_probability_statistics_information.md) ("maximize entropy subject to a fixed expected score; its multiplier gives an exponential law") and in [section 29 of Math foundations 3](../../../tutorial/00_math_foundations_3_calculus_optimization.md). The multiplier μ is tied to the sampling **temperature** T, with a sign that depends on what the values are. Sampling at temperature T uses `softmax(z/T)`, whose shares are proportional to `e^(zᵢ/T)`. If the values are the scores themselves, `vᵢ=zᵢ`, then matching `e^(−μzᵢ)` with `e^(zᵢ/T)` needs `−μ=1/T`, so `μ=−1/T` (Problem 6 below finds `λ₂=−1/T` this way). If the values are costs or energies, `vᵢ=−zᵢ`, then `μ=+1/T`. Either way the size of the multiplier is one over the temperature: [Chapter 16](../../../tutorial/16_probability_and_information_theory.md), in the part "Temperature: a derivation", shows that the entropy of `softmax(z/T)` rises with T. In code, [code/01_first_taste.py](../../../code/01_first_taste.py) line 122 is `probs = torch.softmax(logits.double() / temperature, dim=-1)`, and attention weights are computed by the same function in [code/transformer.py](../../../code/transformer.py) line 64, `attn = scores.softmax(dim=-1)`. What goes wrong when this is misunderstood: people say "softmax is the maximum-entropy distribution" with no constraint named. Without a mean constraint the maximum-entropy distribution is uniform. The exponential form is the answer to a specific constrained question, and the constraint is part of the statement.

#### Idea 5: when the constraints leave no freedom

The original section ends with the case of n independent affine equations in n unknowns.

**Say it aloud.** "Full rank n with n variables" by meaning: "the equations pin down one point, and no direction is left to move in."

**How to think about it.** Take `x+y=1` and `x−y=0`. Adding them gives `2x=1`, so `x=1/2`, and then `y=1/2`. The feasible set is the single point `(1/2,1/2)`. Every objective has its constrained minimum and its constrained maximum there, because there is nothing to compare with. The kernel of the Jacobian contains only the zero vector, so there is no feasible curve with a nonzero velocity. The theorem of the previous section required `m<n`, so it does not apply, and it is not needed. A multiplier vector still exists here for any objective, because two independent rows span all of `ℝ²`; it carries no information about optimality.

## Spheres also have explicit local coordinates

Consider h(x)=‖x‖²−r² with r>0 and n≥2. At any feasible a, `J_h(a)=2aᵀ` has rank one. Let Q have orthonormal columns forming a basis of a⊥. For u∈ℝ^(n−1) with ‖u‖<r, define

```text
φ(u)=a √(1−‖u‖²/r²)+Qu.
```

The two terms are perpendicular and Q preserves coordinate lengths. Consequently `‖φ(u)‖²=r²(1−‖u‖²/r²)+‖u‖²=r²`. The positive square root is differentiable throughout this coordinate domain, φ(0)=a, and Dφ(0)=Q because the square-root factor has zero derivative at zero.

This parametrizes the hemisphere with aᵀx>0. To check coverage, decompose a point there as `x=as+Qu`, with `u=Qᵀx` and s=aᵀx/r²>0. Its sphere equation forces `s=√(1−‖u‖²/r²)`. The inverse u=Qᵀx is continuous. All sufficiently near sphere points satisfy aᵀx>0; for example ‖x−a‖<r/2 gives `aᵀx≥r²−r‖x−a‖>r²/2`. Thus this is the required local parametrization, with derivative range a⊥=ker J_h(a).

For f(x,y)=3x+4y on the unit circle, stationarity gives `(3,4)=2λ(x,y)`. Taking norms yields |λ|=5/2. The two candidates are ±(3/5,4/5), with objective values ±5. Cauchy–Schwarz gives `|3x+4y|≤5√(x²+y²)=5`, certifying the global maximum and minimum. The sign of λ depends on both the objective and the chosen sign convention for h.

### Step by step: spheres, and the update with a limited KL divergence

A sphere is the simplest curved constraint. This part checks the sphere's local coordinates by hand in two dimensions, solves `3x+4y` on the unit circle with every step, and then works a second curved constraint that the original text does not contain: a limit on the KL divergence from a given distribution.

#### Idea 1: local coordinates on the unit circle

**Say it aloud.** Read `φ(u)=a√(1−‖u‖²/r²)+Qu` as "phi of u equals a times the square root of one minus the squared norm of u over r squared, plus Q u". By meaning: "move a distance u sideways along the tangent directions, and shrink the part along a by exactly the amount that keeps the point on the sphere." Read `a⊥` as "a perp": the set of all vectors perpendicular to a.

**How to think about it.**

1. *What kind of object is each thing?* `a` is a point of the sphere, so `‖a‖=r`. `Q` is a matrix whose columns are an orthonormal basis of `a⊥`: `n−1` unit vectors, perpendicular to a and to one another. `u` is a list of `n−1` free numbers.
2. *Why the square root?* The two parts `a·s` and `Qu` are perpendicular, so by Pythagoras their squared lengths add: `s²r²+‖u‖²`. Setting this equal to `r²` and solving gives `s=√(1−‖u‖²/r²)`.
3. *Why "local"?* The formula uses the positive square root, so it only produces points on the same side as a: the hemisphere `aᵀx>0`. It also needs `‖u‖<r`. A sphere cannot be covered by one such chart. Near a, one chart is enough.
4. *What does the derivative at 0 say?* `Dφ(0)=Q`: at first order, moving the coordinates moves the point along the tangent directions only. The square-root factor does not move at first order because its derivative at 0 is 0.

**By hand, every step.** The unit circle, `r=1`, at `a=(3/5,4/5)`.

1. `a⊥` is every vector `(v₁,v₂)` with `(3/5)v₁+(4/5)v₂=0`. One solution is `(−4,3)`; its length is `√(16+9)=5`. The unit vector is `Q=(−4/5,3/5)`.
2. Check: `a·Q=(3/5)(−4/5)+(4/5)(3/5)=−12/25+12/25=0`, and `‖Q‖²=16/25+9/25=1`.
3. `φ(u)=a√(1−u²)+Qu`, for `−1<u<1`.
4. Squared length: `‖φ(u)‖²=(1−u²)‖a‖²+2u√(1−u²)(a·Q)+u²‖Q‖²`. (Expand the square of a sum of two vectors, lesson 022.)
5. Use `‖a‖²=1`, `a·Q=0`, `‖Q‖²=1`: `‖φ(u)‖²=(1−u²)+0+u²=1`. Feasible for every u.
6. Derivative of the factor `s(u)=√(1−u²)`: `s′(u)=−u/√(1−u²)`. (Chain rule: derivative of the square root is one over twice the root, times the derivative of the inside, `−2u`.) At zero: `s′(0)=0`.
7. So `φ′(0)=a·s′(0)+Q=Q=(−4/5,3/5)`.
8. The inverse: for a point x of the circle on a's side, `u=Qᵀx`. Check on `φ(u)`: `Q·φ(u)=√(1−u²)(Q·a)+u(Q·Q)=0+u=u`.

#### Idea 2: `3x+4y` on the unit circle, every step

**Say it aloud.** Read `(3,4)=2λ(x,y)` as "the vector three, four equals two lambda times the vector x, y". By meaning: "the gradient of the objective is a multiple of the gradient of the constraint, which points along the radius."

**How to think about it.** The objective is linear, so its gradient `(3,4)` is the same at every point, and its contour lines are parallel straight lines. The constraint gradient `2(x,y)` points along the radius. They line up exactly where the radius points along `(3,4)` or against it. So expect two candidates, opposite one another.

**By hand, every step.**

1. `f=3x+4y`, `h=x²+y²−1`. `∇f=(3,4)`, `∇h=(2x,2y)`.
2. Regularity: `∇h=(2x,2y)` is zero only at the origin, which is not on the circle. Every feasible point is regular.
3. Multiplier equations: `3=2λx` and `4=2λy`.
4. λ cannot be 0, because then the first equation would read `3=0`. So dividing by `2λ` is allowed: `x=3/(2λ)` and `y=4/(2λ)`.
5. Substitute into the constraint: `9/(4λ²)+16/(4λ²)=1`.
6. Add the fractions: `25/(4λ²)=1`.
7. Multiply both sides by `4λ²`: `25=4λ²`, so `λ²=25/4`.
8. Two solutions: `λ=5/2` and `λ=−5/2`.
9. For `λ=5/2`: `2λ=5`, so `(x,y)=(3/5,4/5)`, and `f=9/5+16/5=25/5=5`.
10. For `λ=−5/2`: `2λ=−5`, so `(x,y)=(−3/5,−4/5)`, and `f=−5`.

Classify. The Cauchy–Schwarz inequality (lesson 022) says `|u·w|≤‖u‖‖w‖`. With `u=(3,4)` and `w=(x,y)` on the circle: `|3x+4y|≤5·1=5`. So no feasible point has a value above 5 or below −5. The candidate with value 5 is the global maximum and the one with value −5 is the global minimum.

Check by a different route: angles. Every point of the circle is `(cos θ, sin θ)`. Then `f=3cos θ+4 sin θ`. Its derivative in θ is `−3 sin θ+4 cos θ`, which is zero when `tan θ=4/3`. That happens at the angle of the point `(3/5,4/5)` and at the opposite angle. The same two points.

**In Python, line by line.** Exact candidates, the local coordinates, and a walk around the whole circle.

<!-- run:049-07 -->
```python
import math
from fractions import Fraction as F

# Part 1: the two candidates, exact.
for sign in (1, -1):
    lam = sign * F(5, 2)
    x = F(3) / (2 * lam)
    y = F(4) / (2 * lam)
    print(f"lambda = {str(lam):>4}  point ({x}, {y})  x^2 + y^2 = {x * x + y * y}  3x + 4y = {3 * x + 4 * y}")

# Part 2: the local parametrization at a = (3/5, 4/5) with Q = (-4/5, 3/5).
a = (0.6, 0.8)
q = (-0.8, 0.6)

def phi(u):
    root = math.sqrt(1 - u * u)
    return (a[0] * root + q[0] * u, a[1] * root + q[1] * u)

for u in (-0.5, -0.1, 0.0, 0.1, 0.5):
    x, y = phi(u)
    print(f"u = {u:+.1f}  phi(u) = ({x:.6f}, {y:.6f})  norm^2 = {x * x + y * y:.12f}  3x+4y = {3 * x + 4 * y:.6f}  Q.phi = {q[0] * x + q[1] * y:+.1f}")

step = 1e-6
derivative = tuple((p - m) / (2 * step) for p, m in zip(phi(step), phi(-step)))
print(f"phi'(0) by central difference = ({derivative[0]:.6f}, {derivative[1]:.6f})   Q = {q}")

# Part 3: walk the whole circle and look for the largest and smallest value.
best = max(range(3600), key=lambda k: 3 * math.cos(k * math.pi / 1800) + 4 * math.sin(k * math.pi / 1800))
theta = best * math.pi / 1800
print(f"largest value on a 0.1 degree grid: {3 * math.cos(theta) + 4 * math.sin(theta):.6f} at ({math.cos(theta):.4f}, {math.sin(theta):.4f})")
```
<!-- out:049-07 -->
```text
lambda =  5/2  point (3/5, 4/5)  x^2 + y^2 = 1  3x + 4y = 5
lambda = -5/2  point (-3/5, -4/5)  x^2 + y^2 = 1  3x + 4y = -5
u = -0.5  phi(u) = (0.919615, 0.392820)  norm^2 = 1.000000000000  3x+4y = 4.330127  Q.phi = -0.5
u = -0.1  phi(u) = (0.676992, 0.735990)  norm^2 = 1.000000000000  3x+4y = 4.974937  Q.phi = -0.1
u = +0.0  phi(u) = (0.600000, 0.800000)  norm^2 = 1.000000000000  3x+4y = 5.000000  Q.phi = +0.0
u = +0.1  phi(u) = (0.516992, 0.855990)  norm^2 = 1.000000000000  3x+4y = 4.974937  Q.phi = +0.1
u = +0.5  phi(u) = (0.119615, 0.992820)  norm^2 = 1.000000000000  3x+4y = 4.330127  Q.phi = +0.5
phi'(0) by central difference = (-0.800000, 0.600000)   Q = (-0.8, 0.6)
largest value on a 0.1 degree grid: 4.999999 at (0.6004, 0.7997)
```

- Part 1 loops over `sign` equal to 1 and −1, sets `lam` to `±5/2`, and computes `x=3/(2λ)`, `y=4/(2λ)` as fractions. Both points have `x²+y²=1`; the values are 5 and −5.
- Part 2. `a` and `q` are the point and the unit tangent as floats. `phi(u)` implements `a√(1−u²)+Qu`.
- The loop prints five coordinates. The column `norm^2` is 1 to twelve places every time: the chart stays on the circle. The column `3x+4y` peaks at `u=0` with the value 5 and is symmetric: 4.974937 at `u=±0.1`. The last column is `Q·φ(u)`, which returns u: the inverse map.
- The central difference of `phi` at 0 gives `(−0.8, 0.6)`, which is Q, as hand step 7 says.
- Part 3 is a check that does not use calculus. `range(3600)` numbers the points of a 0.1 degree grid on the circle; `k * math.pi / 1800` is the angle in radians. `max(..., key=...)` returns the k whose objective value is largest. The largest value on the grid is 4.999999 at `(0.6004, 0.7997)`: next to the exact answer `(0.6, 0.8)` with value 5.

**Picture.** Look first at the straight grey lines: they are the contour lines of `f=3x+4y`, labelled with their values, and f increases toward the upper right. The blue circle is the constraint. Follow the circle and read the values: the highest contour the circle reaches is `f=5`, which it touches at the red triangle; the lowest is `f=−5`, touched at the purple triangle. At both triangles the contour line is tangent to the circle. Now the arrows. Red solid arrows are `∇f=(3,4)`, the same everywhere. Blue dashed arrows are `∇h`, pointing along the radius. At the red triangle they point the same way (`λ=5/2>0`). At the purple triangle they point opposite ways (`λ=−5/2<0`). At the orange square `(1,0)` they are not on one line, and the dotted green arrow shows the part of `∇f` along the circle: moving that way raises f, so `(1,0)` is not an extremum. Conclude: a contour line of the objective is tangent to the constraint curve exactly where the two gradients lie on one line, and that is where the candidates are.

![The unit circle crossed by parallel contour lines of three x plus four y; at the highest and lowest touching points the gradient of f and the gradient of h lie on one line, and at the point one zero they do not](../../figures/049_circle_gradients.png)

**Common mistake.** Reading the sign of λ as "positive means maximum". In this example the maximum has `λ=5/2` and the minimum has `λ=−5/2`. But replace h by `−h=1−x²−y²`, which describes the same circle. Then `∇h` flips, and the maximum has `λ=−5/2`. The sign of λ depends on the objective and on which way the constraint function was written, as the original text says. To classify a candidate, use an inequality, a parametrization, or the curvature test of the next section.

#### Idea 3: the best new distribution within a KL budget

This idea is not in the original text. It is the constrained problem behind "trust region" and "KL-regularized" updates.

The setting. There is an old distribution `q=(q₁,…,q_n)` with every `qᵢ>0`. Each outcome i has a number `rᵢ`, called its **reward**. We want a new distribution p whose mean reward `Σpᵢrᵢ` is as large as possible. With no further rule the answer is extreme: put all the share on the outcome with the largest reward. The rule that prevents this is a **budget** on how far p may move from q, measured by the KL divergence of Idea 3 in the previous part:

```text
maximize    Σᵢ pᵢ rᵢ
subject to  Σᵢ pᵢ = 1    and    D(p‖q) = Σᵢ pᵢ ln(pᵢ/qᵢ) = ε,
```

with a given `ε>0`. Assume the rewards are not all equal; otherwise every distribution has the same mean reward.

**Say it aloud.** Read `D(p‖q)` as "the KL divergence of p from q" or "D of p, double bar, q". Read `pᵢ=qᵢe^(ηrᵢ)/Z` as "p sub i equals q sub i times e to the eta r sub i, divided by Z". By meaning: "take the old share, multiply it by an exponential of the reward, and rescale so that the shares add to one." This is the **exponential reweighting** of q. Do not say "the KL distance between p and q": it is not symmetric, so it is not a distance, and "between" hides the order.

**How to think about it.**

1. *What kind of constraint is the budget?* A curved one. For three outcomes and a small enough positive budget, the set of p with `D(p‖q)=ε` is a closed curve around q inside the probability triangle, like a circle around a centre but measured with KL and not with Euclidean length. `D(q‖q)=0`, and D grows as p moves away from q. "Small enough" is a real condition: on the edge of the triangle where `pₖ=0`, the smallest value of D is `−ln(1−qₖ)` (reached at q with its k-th share removed and the rest rescaled). For `q=(1/2,1/4,1/4)` that is `−ln(3/4)≈0.288` for k = 2 or 3, so at that threshold the level set touches an edge and above it need not form a closed loop inside the triangle. The shape depends on the number of outcomes: for two outcomes, a sufficiently small positive level selects two points, not a curve. The budget used below, `(ln 2)/4≈0.173`, is below this.
2. *How many constraints and multipliers?* Two constraints, two multipliers. As with the fixed mean, one multiplier is used up by "sums to one", and the other becomes a knob, called η here.
3. *Is the description regular?* On the open domain where every `pᵢ>0`, the constraint gradients are `(1,…,1)` and the vector with entries `ln(pᵢ/qᵢ)+1`. They are dependent only if `ln(pᵢ/qᵢ)` is the same for every i, which forces `pᵢ=c·qᵢ` and then `p=q` (both sum to one). On the budget edge `D=ε>0`, so `p≠q`, and the two gradients are independent.
4. *Can the theorem be applied?* The theorem of this lesson needs a supplied local parametrization, and none has been built for this curved set. So use the multiplier equations only to find the candidate, and then prove that it is the maximum with a direct inequality. This is honest and it is also stronger: the inequality gives a global result.
5. *What about a budget written as `D(p‖q)≤ε`?* The certificate below covers it: it proves the candidate beats every p with `D≤ε`.

**By hand, every step.** Why the smallest divergence on the edge `pₖ=0` is `−ln(1−qₖ)`.

1. On the remaining outcomes define `q̃ᵢ=qᵢ/(1−qₖ)`. These positive shares add to one.
2. Since `qᵢ=(1−qₖ)q̃ᵢ`, the logarithm rule gives `ln(pᵢ/qᵢ)=ln(pᵢ/q̃ᵢ)−ln(1−qₖ)` for every positive pᵢ. Zero shares contribute zero as before.
3. Multiply by pᵢ and sum over `i≠k`: `D(p‖q)=D(p‖q̃)−ln(1−qₖ)`, because those pᵢ add to one. Here `D(p‖q̃)` uses only the remaining outcomes.
4. The earlier nonnegativity proof gives `D(p‖q̃)≥0`, with equality exactly at `p=q̃` on those outcomes. This proves the edge minimum and its attaining distribution. For `q=(1/2,1/4,1/4)` and `k=3`, that distribution is `(2/3,1/3,0)` and the minimum is `ln(4/3)≈0.288` (three decimal places).

**By hand, every step.** The general derivation.

1. `f(p)=Σpᵢrᵢ`, so `∂f/∂pᵢ=rᵢ`.
2. `h₁(p)=Σpᵢ−1`, so `∂h₁/∂pᵢ=1`.
3. `h₂(p)=Σpᵢ ln(pᵢ/qᵢ)−ε`. One term is `pᵢ ln pᵢ−pᵢ ln qᵢ`. Its derivative in `pᵢ` is `(ln pᵢ+1)−ln qᵢ=ln(pᵢ/qᵢ)+1`. (Product rule on `pᵢ ln pᵢ`, as in the entropy calculation; `ln qᵢ` is a constant.)
4. Multiplier equations, entry i: `rᵢ=λ₁+λ₂(ln(pᵢ/qᵢ)+1)`.
5. `λ₂` cannot be 0: then `rᵢ=λ₁` for every i, and the rewards would all be equal, which was excluded. So dividing by `λ₂` is allowed.
6. Solve for the logarithm: `ln(pᵢ/qᵢ)=(rᵢ−λ₁)/λ₂−1`.
7. Exponentiate and multiply by `qᵢ`: `pᵢ=qᵢ·e^(rᵢ/λ₂)·e^(−λ₁/λ₂−1)`.
8. The last factor does not depend on i. Write `η=1/λ₂`. "Sums to one" fixes the constant factor as `1/Z` with `Z=Σⱼ qⱼe^(ηrⱼ)`.
9. Result: `pᵢ=qᵢe^(ηrᵢ)/Z`. The number η is fixed by the budget: choose η so that `D(p‖q)=ε`.

**By hand, every step.** Why divergence along the exponential family is monotone on each side of zero. Let `m(η)=Σᵢpᵢ(η)rᵢ`. As defined for the die, `Varₚ(r)=Σᵢpᵢ(η)(rᵢ−m(η))²` is the weighted mean squared deviation.

1. Differentiate `Z=Σᵢqᵢe^(ηrᵢ)`: `Z′=Σᵢqᵢrᵢe^(ηrᵢ)`, so `Z′/Z=m`.
2. The quotient rule gives `pᵢ′=pᵢ(rᵢ−Z′/Z)=pᵢ(rᵢ−m)`.
3. Differentiate m: `m′=Σᵢrᵢpᵢ′=Σᵢpᵢrᵢ²−m²=Varₚ(r)`, using the square expansion proved for the die.
4. Substitute `ln(pᵢ/qᵢ)=ηrᵢ−ln Z` into the definition of D: `D(p(η)‖q)=ηm−ln Z`.
5. Differentiate: `D′=m+ηm′−Z′/Z=η Varₚ(r)`. For finite η the shares are positive. Nonconstant rewards then give positive variance, so D increases for η > 0 and decreases as η increases toward zero from below.

For a small enough budget there are two such η, one positive and one negative, as there were two values of λ on the circle. Positive η raises the shares of high-reward outcomes: the maximum. Negative η raises the shares of low-reward outcomes: the minimum. Not every budget has both, because D of the reweighted distribution from q is bounded. As η grows from zero, D grows by the derivative just proved, and the reweighted distribution tends to q restricted to the highest-reward outcomes, so D tends to `−ln Q_max`, where `Q_max` is the total q-share of the outcomes with the highest reward. Likewise, as η decreases from 0 to −∞, D grows toward `−ln Q_min`. So a unique positive solution exists exactly when `0<ε<−ln Q_max`, and a unique negative one exactly when `0<ε<−ln Q_min`. For the numbers below, `q=(1/2,1/4,1/4)` and `r=(0,1,2)`: `Q_max=1/4` gives `ln 4≈1.386`, and `Q_min=1/2` gives `ln 2≈0.693`. With ε = 1 the maximum exists and the minimum is not of this form; with ε ≥ ln 4 no η works, and the best distribution within the budget puts everything on the best outcome.

The certificate. Fix `η>0` and let `p*ᵢ=qᵢe^(ηrᵢ)/Z` with `D(p*‖q)=ε`. For any probability vector p:

```text
D(p‖p*) = Σ pᵢ ln(pᵢ/qᵢ) − Σ pᵢ (ηrᵢ − ln Z)
        = D(p‖q) − η Σ pᵢrᵢ + ln Z.
```

(Uses `ln p*ᵢ=ln qᵢ+ηrᵢ−ln Z` and `Σpᵢ=1`.) Since `D(p‖p*)≥0`, rearranging and dividing by `η>0` gives

```text
Σ pᵢrᵢ ≤ (D(p‖q) + ln Z)/η ≤ (ε + ln Z)/η     whenever D(p‖q) ≤ ε.
```

For `p=p*` the left side of the first display is 0, so `Σp*ᵢrᵢ=(ε+ln Z)/η` exactly. So every distribution inside the budget has mean reward at most that of `p*`, with equality only for `p=p*`. The positivity of η was used when dividing: with `η<0` the inequality reverses, and that candidate is the minimum.

Now numbers. Old distribution `q=(1/2,1/4,1/4)`, rewards `r=(0,1,2)`, budget `ε=(ln 2)/4≈0.1733`. The budget is chosen so that the answer is exact.

1. Try `e^η=2`. Weights `qᵢ·2^(rᵢ)`: `(1/2)·1=1/2`, `(1/4)·2=1/2`, `(1/4)·4=1`.
2. `Z=1/2+1/2+1=2`.
3. `p*=(1/4,1/4,1/2)`.
4. Ratios `p*ᵢ/qᵢ`: `1/2`, `1`, `2`.
5. `D(p*‖q)=(1/4)ln(1/2)+(1/4)ln 1+(1/2)ln 2=−(1/4)ln 2+0+(1/2)ln 2=(1/4)ln 2`. That is ε. So `η=ln 2` is the right knob setting.
6. Mean reward under q: `0·1/2+1·1/4+2·1/4=3/4`. Under `p*`: `0·1/4+1·1/4+2·1/2=5/4`.

Check by a different route: the certificate's formula. `(ε+ln Z)/η=((1/4)ln 2+ln 2)/ln 2=5/4`. It agrees with step 6.

The update moved half of outcome 1's share to outcome 3, left outcome 2 where it was, and raised the mean reward from 3/4 to 5/4. It did not put everything on outcome 3 (mean reward 2), because that distribution has `D=ln(1/q₃)=ln 4≈1.386`, far above the budget.

**In Python, line by line.** Part 1 repeats the hand example exactly. Part 2 goes the practical way: the budget is given and η is found by bisection. Part 3 searches for a counterexample.

<!-- run:049-08 -->
```python
import math
import random
from fractions import Fraction as F

q = [F(1, 2), F(1, 4), F(1, 4)]
r = [0, 1, 2]

# Part 1: the hand example, exact where it can be. e^eta = 2.
weights = [q_i * 2 ** r_i for q_i, r_i in zip(q, r)]
z = sum(weights)
p = [w / z for w in weights]
print("weights q_i * 2^r_i =", [str(w) for w in weights], " Z =", z)
print("p* =", [str(p_i) for p_i in p], " sum =", sum(p))
print("ratios p*_i / q_i =", [str(p_i / q_i) for p_i, q_i in zip(p, q)])
print("expected reward under q =", sum(q_i * r_i for q_i, r_i in zip(q, r)),
      "  under p* =", sum(p_i * r_i for p_i, r_i in zip(p, r)))

def kl(a, b):
    return sum(float(a_i) * math.log(float(a_i) / float(b_i)) for a_i, b_i in zip(a, b) if a_i > 0)

print(f"KL(p* || q) = {kl(p, q):.12f}   (ln 2)/4 = {math.log(2) / 4:.12f}")

# Part 2: go the other way. Given the budget eps, find eta by bisection.
qf = [float(q_i) for q_i in q]

def tilt(eta):
    w = [q_i * math.exp(eta * r_i) for q_i, r_i in zip(qf, r)]
    total = sum(w)
    return [w_i / total for w_i in w]

for eps in (0.01, math.log(2) / 4, 0.5):
    low, high = 0.0, 50.0
    for _ in range(80):
        middle = (low + high) / 2
        if kl(tilt(middle), qf) < eps:
            low = middle
        else:
            high = middle
    eta = (low + high) / 2
    p_eta = tilt(eta)
    print(f"eps = {eps:.6f}  eta = {eta:.6f}  p = {[round(x, 6) for x in p_eta]}  reward = {sum(x * y for x, y in zip(p_eta, r)):.6f}")

# Part 3: no feasible distribution does better. Random search inside the KL budget.
eps = math.log(2) / 4
random.seed(2)
best_reward = 0.0
kept = 0
for _ in range(200000):
    raw = [random.random() for _ in range(3)]
    total = sum(raw)
    trial = [x / total for x in raw]
    if kl(trial, qf) <= eps:
        kept += 1
        best_reward = max(best_reward, sum(x * y for x, y in zip(trial, r)))
print(f"{kept} random distributions were inside the budget; their best reward = {best_reward:.6f}; p* gives 1.25")
```
<!-- out:049-08 -->
```text
weights q_i * 2^r_i = ['1/2', '1/2', '1']  Z = 2
p* = ['1/4', '1/4', '1/2']  sum = 1
ratios p*_i / q_i = ['1/2', '1', '2']
expected reward under q = 3/4   under p* = 5/4
KL(p* || q) = 0.173286795140   (ln 2)/4 = 0.173286795140
eps = 0.010000  eta = 0.167370  p = [0.436703, 0.258133, 0.305163]  reward = 0.868460
eps = 0.173287  eta = 0.693147  p = [0.25, 0.25, 0.5]  reward = 1.250000
eps = 0.500000  eta = 1.276441  p = [0.108531, 0.19448, 0.696989]  reward = 1.588458
106896 random distributions were inside the budget; their best reward = 1.249324; p* gives 1.25
```

- Part 1. `weights` multiplies each old share by `2 ** r_i`. `z` is their sum and `p` the normalized result. The printed values are the hand values: weights `1/2, 1/2, 1`, `Z=2`, `p*=(1/4,1/4,1/2)`, ratios `1/2, 1, 2`, mean rewards `3/4` and `5/4`.
- `def kl(a, b)` computes `Σ aᵢ ln(aᵢ/bᵢ)` over the positive entries of a, converting fractions to floats for the logarithm. The line after it shows `D(p*‖q)` and `(ln 2)/4` agree to twelve places.
- Part 2. `tilt(eta)` builds `qᵢe^(ηrᵢ)/Z` for a given η. For each of three budgets, bisection finds the η with `D(tilt(η)‖q)=ε`. It works because D of the tilted distribution from q increases as η increases from 0.
- The three result lines: a small budget 0.01 gives `η=0.167` and mean reward 0.868, a small move from q's 0.75. The budget `(ln 2)/4` gives `η=ln 2≈0.693147` (six decimal places) and `p=(0.25,0.25,0.5)`, the hand result. A large budget 0.5 gives `η=1.276` and mean reward 1.588. A larger budget buys a larger η and a larger reward.
- Part 3 draws 200,000 random probability vectors, keeps the 106,896 that are inside the budget, and records their best mean reward: 1.249324. The exact optimum is 1.25. No random point beats it, as the certificate proves.

**Picture.** The triangle is the set of all probability vectors on three outcomes: the horizontal axis is `p₁`, the vertical axis is `p₂`, and `p₃` is what remains. Look first at the black square: the old distribution q. The closed blue curve around it is the budget edge `D(p‖q)=0.1733`; every point inside it is within budget. The grey straight lines are contour lines of the mean reward, labelled; reward increases toward the lower left corner, where `p₃` is largest. The dashed orange curve is the path of exponentially reweighted distributions `q·e^(ηr)/Z` as η grows from 0: it starts at q and bends toward the corner of the best outcome. The red dot is where that path crosses the budget edge, and it is also where the contour line `reward 1.25` touches the blue curve without crossing it. Conclude: for this budget, which is below the saturation threshold `−ln Q_max`, the best point is on the exponential path, and the picture is the same tangency picture as the line on the circles and the lines on the circle.

![The triangle of probability vectors on three outcomes, with a closed curve of constant KL divergence around the old distribution, straight contour lines of mean reward, and the path of exponentially reweighted distributions crossing the curve where a reward line touches it](../../figures/049_kl_update.png)

**Common mistake.** Swapping the arguments of the KL divergence. The budget above is on `D(p‖q)`: new distribution first. With the other order, `D(q‖p)=Σqᵢ ln(qᵢ/pᵢ)`, the derivative with respect to `pᵢ` is `−qᵢ/pᵢ`, the multiplier equation becomes `rᵢ=λ₁−λ₂qᵢ/pᵢ`, and the solution is `pᵢ=λ₂qᵢ/(λ₁−rᵢ)`: no exponential appears. The snippet in the previous part printed `D(p‖q)=0.099273` and `D(q‖p)=0.116622` for one pair, so the two orders are different functions with different optima. To notice the mistake: check which distribution the sum is weighted by. The repair: always write both arguments and say "of p from q".

**Why a researcher cares.** Three places where this shape appears, each checked.

- Post-training of language models. [Chapter 24, section 24.7](../../../tutorial/24_post_training.md) derives `π*(y|x)=π_ref(y|x)exp(r(x,y)/β)/Z(x)`: "the reference re-weighted by `e^(r/β)`". That chapter uses a penalty `−β·KL` in the objective where this lesson uses a budget ε. For nonconstant rewards and `0<ε<−ln Q_max`, the unique maximizing distribution uses the whole budget and has one positive η; the penalty weight is `β=1/η`. At `ε=−ln Q_max`, the distribution q restricted and renormalized to the best outcomes is reached only as η tends to infinity. Above that threshold, it is still optimal for the inequality budget and leaves some budget unused. For this lesson’s q and r, `p=(0,0,1)` has the largest possible reward, 2, and `D(p‖q)=ln 4≈1.386294<2` (six decimal places), so budget 2 need not be exhausted. The direct preference optimization paper states the same closed form as its equation 4 (see Sources).
- Policy optimization. [Chapter 43](../../../tutorial/43_rl_for_post_training.md) says "A trust region bounds movement while a local approximation remains useful. TRPO constrains KL". The trust-region policy optimization paper maximizes an objective subject to an average KL divergence of at most δ (its equation 12; see Sources).
- Sampling temperature. With q uniform, the reweighting `qᵢe^(ηrᵢ)/Z` is softmax of `ηr`: the previous part's result. Maximum entropy with a fixed mean and maximum mean within a KL budget from the uniform distribution are one problem read in two directions.

What goes wrong when this is misunderstood: treating the penalty weight as a detail. The weight β (or the budget ε) decides how far the new distribution moves. [Chapter 24, section 24.6](../../../tutorial/24_post_training.md) measures what happens as it changes: reward goes up and KL goes up together.

## Curvature must include the bending of the constraint

Suppose f,h, and the supplied parametrization are C². At a stationary candidate, fix its multiplier vector λ and define

```text
H_L = H_f(a) − Σ_i λ_i H_{h_i}(a).
```

This is the Hessian with respect to x while λ is held fixed. It is not the joint Hessian in the combined variables (x,λ). For a C² feasible curve c with c(0)=a and c′(0)=v, differentiating each constraint twice gives

```text
0 = vᵀH_{h_i}(a)v + ∇h_i(a)ᵀc″(0).
```

Meanwhile `(f∘c)″(0)=vᵀH_f(a)v+∇f(a)ᵀc″(0)`. Substitute ∇f(a)=Σ_i λ_i∇h_i(a) and use the constraint equations to eliminate the acceleration c″(0). The result is the **constrained second variation**:

```text
(f∘c)″(0)=vᵀH_L v.
```

The constraint curvature contributes even when the ambient objective has a zero Hessian. At a constrained local minimum, the one-variable second derivative along every feasible curve is nonnegative. Since the parametrization realizes every tangent vector, `vᵀH_Lv≥0` for all v∈ker J_h(a) is necessary. A maximum requires the reverse sign.

For a sufficient condition, suppose the form is positive for every nonzero tangent v. Write F(u)=f(φ(u)). Its gradient at u₀ is zero. The curve calculation with c(t)=φ(u₀+tw) gives

```text
wᵀH_F(u₀)w = (Dφ(u₀)w)ᵀH_L(Dφ(u₀)w).
```

Independent columns make Dφ(u₀)w nonzero whenever w≠0. Thus H_F is positive definite, and lesson 047 proves a strict local minimum in coordinate space. The continuous inverse parametrization transfers this conclusion to all nearby feasible points. A negative-definite tangent form gives a strict maximum; an indefinite tangent form gives a constrained saddle. Zero tangent curvature can leave the test inconclusive.

For f=3x+4y on the unit circle, H_f=0 while H_h=2I. At the value-five candidate, λ=5/2 gives H_L=−5I, negative on the tangent line, so it is a strict local maximum. At the other candidate H_L=5I, giving a strict local minimum. Using H_f alone would miss both classifications. For affine constraints, all constraint Hessians vanish, so only the restriction of H_f to feasible directions remains.

### Step by step: curvature must include the bending of the constraint

The multiplier equations find candidates. This part is about the second-order test that classifies them. It explains the matrix `H_L`, walks the derivation of the constrained second variation one differentiation at a time, and computes every quantity for `3x+4y` on the unit circle.

#### Idea 1: the Lagrangian Hessian `H_L`

**Say it aloud.** Read `H_L=H_f(a)−Σᵢλᵢ H_{hᵢ}(a)` as "H sub L equals the Hessian of f at a, minus the sum over i of lambda i times the Hessian of h i at a". By meaning: "the curvature of the objective, corrected by the curvature of each constraint, with the multipliers as weights." Read `vᵀH_Lv` as "v transpose H L v"; by meaning: "the second-order rate of change of f along a feasible curve that leaves a with velocity v."

**How to think about it.**

1. *What kind of object is `H_L`?* An n-by-n symmetric matrix of numbers. It is the matrix of second partial derivatives of `L(x,λ)=f(x)−λᵀh(x)` with respect to x only, evaluated at the candidate a with its multipliers held fixed.
2. *What is it not?* It is not the Hessian of L in all `n+m` variables `(x,λ)` together. The original text warns about this.
3. *Which vectors v matter?* Only tangent vectors: v in the kernel of `J_h(a)`. The sign of `vᵀH_Lv` for a v that is not tangent says nothing about the constrained problem.
4. *Why would the constraint's curvature matter?* When staying feasible requires a normal component of acceleration, that component can change the objective at second order. At a candidate the objective gradient is a combination of the constraint gradients, so its dot product with that acceleration contributes even when the objective is linear. On the circle, a nonzero tangent velocity requires inward acceleration; a straight line on a cylinder requires none.
5. *What happens for affine constraints?* Their Hessians are zero matrices, so `H_L=H_f`. Only the restriction to tangent directions remains.

#### Idea 2: the constrained second variation, one differentiation at a time

**What is to be shown.** For a C² feasible curve c with `c(0)=a` and `c′(0)=v`, at a point a that satisfies the multiplier equation with multipliers λ: `(f∘c)″(0)=vᵀH_Lv`.

**What may be assumed.** f and every `hᵢ` are C² (two continuous derivatives). The curve is feasible: `hᵢ(c(t))=0` for every t and every i. The multiplier equation `∇f(a)=Σλᵢ∇hᵢ(a)` holds.

**Say it aloud.** Read `(f∘c)″(0)` as "the second derivative of f composed with c, at zero". By meaning: "walk along the curve, record the value of f as a function of time, and take the second derivative of that record at the starting instant." Read `c″(0)` as "c double prime of zero": the acceleration of the moving point.

**By hand, every step.**

1. Start from feasibility of one constraint: `hᵢ(c(t))=0` for every t.
2. Differentiate once in t with the chain rule: `∇hᵢ(c(t))ᵀc′(t)=0` for every t. (Lesson 046. This is the equation of the tangent-direction section, at every time.)
3. Differentiate again. The left side is a dot product of two things that both depend on t, so use the product rule: `[d/dt ∇hᵢ(c(t))]ᵀc′(t)+∇hᵢ(c(t))ᵀc″(t)=0`.
4. The derivative of the gradient along the curve is the Hessian times the velocity: `d/dt ∇hᵢ(c(t))=H_{hᵢ}(c(t))c′(t)`. (Chain rule applied to each entry of the gradient; lesson 047.)
5. Put step 4 into step 3 and set `t=0`: `vᵀH_{hᵢ}(a)v+∇hᵢ(a)ᵀc″(0)=0`. (The Hessian is symmetric, so `(Hv)ᵀv=vᵀHv`.) This is the first displayed equation of the original section.
6. Do the same two differentiations to `f(c(t))`. It is not constant, so nothing is set to zero: `(f∘c)″(0)=vᵀH_f(a)v+∇f(a)ᵀc″(0)`.
7. Replace `∇f(a)` using the multiplier equation: `∇f(a)ᵀc″(0)=Σᵢλᵢ∇hᵢ(a)ᵀc″(0)`.
8. Replace each `∇hᵢ(a)ᵀc″(0)` using step 5: it equals `−vᵀH_{hᵢ}(a)v`. So `∇f(a)ᵀc″(0)=−ΣᵢλᵢvᵀH_{hᵢ}(a)v`.
9. Put step 8 into step 6: `(f∘c)″(0)=vᵀH_f(a)v−ΣᵢλᵢvᵀH_{hᵢ}(a)v=vᵀ[H_f(a)−ΣᵢλᵢH_{hᵢ}(a)]v=vᵀH_Lv`. This is what was to be shown.

Where each hypothesis was used: feasibility in steps 1 to 5; C² in steps 3, 4 and 6; the multiplier equation in step 7. Notice that the acceleration `c″(0)` disappeared. Two feasible curves with the same velocity can have different accelerations, but the second derivative of f along them is the same number.

Now every quantity for `f=3x+4y` on the unit circle at `a=(3/5,4/5)`, with `λ=5/2`.

1. Tangent: `v=(−4/5,3/5)`. A feasible curve with this velocity: `c(t)=a cos t+v sin t`. (It has `c(0)=a`. Its squared length is `cos²t+sin²t=1` because a and v are perpendicular unit vectors.)
2. `c′(t)=−a sin t+v cos t`, so `c′(0)=v`. `c″(t)=−a cos t−v sin t`, so `c″(0)=−a`. The acceleration points from a toward the centre of the circle.
3. Hessians: `H_f` is the zero matrix (f is linear). `H_h=2I` (the second partials of `x²+y²−1` are 2, 2 and 0).
4. Check step 5 of the derivation: `vᵀH_hv=2‖v‖²=2`, and `∇h(a)ᵀc″(0)=(2a)·(−a)=−2‖a‖²=−2`. Their sum is 0.
5. Direct second derivative: `f(c(t))=(3,4)·a cos t+(3,4)·v sin t=5 cos t+0·sin t=5 cos t`. (`(3,4)·a=9/5+16/5=5`; `(3,4)·v=−12/5+12/5=0`.) Then `(f∘c)″(t)=−5 cos t`, and at zero it is −5.
6. The formula: `H_L=0−(5/2)·2I=−5I`, so `vᵀH_Lv=−5‖v‖²=−5`.

Steps 5 and 6 agree: −5. The tangent form is negative, so the candidate is a strict local maximum. At the other candidate `λ=−5/2`, `H_L=+5I`, the tangent form is +5, and it is a strict local minimum.

Check by a different route: the affine example. For `x²+y²` on `x+y=1`, `H_f=2I` and `H_h=0`, so `H_L=2I`. A unit tangent is `v=(1,−1)/√2`, and `vᵀH_Lv=2`. The restricted objective `g(t)=2t²−2t+1` has `g″=4`, but its curve `(t,1−t)` has velocity `(1,−1)` of length `√2`. The form scales with the square of the velocity: `2·(√2)²=4`. Consistent.

#### Idea 3: the test, and what it can and cannot decide

**How to think about it.** At a candidate a, compute `vᵀH_Lv` for the tangent vectors v.

- Positive for every nonzero tangent v: strict constrained local minimum. (Sufficient condition.)
- Negative for every nonzero tangent v: strict constrained local maximum.
- Positive for some tangent v and negative for another: neither; a constrained saddle.
- Zero for some nonzero tangent v and no sign change: the test does not decide. Exercise 7 of this lesson shows `x⁴` and `−x⁴` on the line `y=0`: both have zero tangent curvature at the origin; one is a minimum and the other a maximum.

The necessary condition is weaker than the sufficient one: at a minimum the form is `≥0` on tangent vectors, which allows zero. The proof of the sufficient condition in the original text again goes through the coordinates: the Hessian of `G(u)=f(φ(u))` at `u₀` is positive definite, lesson 047 gives a strict local minimum in u, and the continuous inverse of φ turns "u near `u₀`" back into "feasible x near a". That last step, slowly, with every condition of H3 named:

1. Lesson 047 gives a distance ρ > 0 with `G(u)>G(u₀)` for every u with `0<‖u−u₀‖<ρ`.
2. φ covers the feasible set near a ("onto"): there is r > 0 such that every feasible x with `‖x−a‖<r` equals `φ(u)` for some u in the neighbourhood, namely `u=φ⁻¹(x)`.
3. The inverse φ⁻¹ is continuous at a, and `φ⁻¹(a)=u₀`. So there is δ > 0, which may be taken at most r, such that every feasible x with `‖x−a‖<δ` has `‖φ⁻¹(x)−u₀‖<ρ`.
4. Take a feasible x with `0<‖x−a‖<δ` and put `u=φ⁻¹(x)`. Then `‖u−u₀‖<ρ` by step 3, and `u≠u₀` because `φ(u)=x≠a=φ(u₀)`. (One-to-one is what makes `φ⁻¹(x)` a single well-defined coordinate value in steps 2 and 3.)
5. So step 1 applies: `f(x)=f(φ(u))=G(u)>G(u₀)=f(a)`. Every feasible x near a, other than a, has a larger value: a strict constrained local minimum.

This is where the onto, one-to-one and continuous-inverse parts of H3 are used; the necessary condition did not need them.

**In Python, line by line.** Plain Python. The snippet compares f along the circle with f along the straight tangent line, estimates the second derivative by differences and evaluates the form.

<!-- run:049-09 -->
```python
import math

a = (0.6, 0.8)
v = (-0.8, 0.6)
lam = 2.5

def f(x, y):
    return 3 * x + 4 * y

def on_circle(t):
    return (a[0] * math.cos(t) + v[0] * math.sin(t), a[1] * math.cos(t) + v[1] * math.sin(t))

def on_tangent_line(t):
    return (a[0] + t * v[0], a[1] + t * v[1])

print("  t      f on the circle   f on the tangent line   5 - (5/2) t^2")
for t in (0.0, 0.1, 0.2, 0.4):
    print(f"{t:4.1f}   {f(*on_circle(t)):14.6f}   {f(*on_tangent_line(t)):18.6f}   {5 - 2.5 * t * t:14.6f}")

step = 1e-4
second = (f(*on_circle(step)) - 2 * f(*on_circle(0.0)) + f(*on_circle(-step))) / step**2
print(f"second derivative of f along the circle at t = 0, by differences: {second:.5f}")

# H_L = H_f - lam * H_h = 0 - lam * 2 I
h_l = [[-2 * lam, 0.0], [0.0, -2 * lam]]
form = sum(v[i] * h_l[i][j] * v[j] for i in range(2) for j in range(2))
print(f"v^T H_L v = {form:.5f}")
h_f_form = 0.0
print(f"v^T H_f v = {h_f_form:.5f}   (the objective's own Hessian is the zero matrix)")

# The same test at the other candidate (-3/5, -4/5), whose multiplier is -5/2: H_L = -2 lam_other I.
lam_other = -2.5
form_min = sum(v[i] * (-2 * lam_other if i == j else 0.0) * v[j] for i in range(2) for j in range(2))
print(f"at (-3/5, -4/5): v^T H_L v = {form_min:.5f}")
```
<!-- out:049-09 -->
```text
  t      f on the circle   f on the tangent line   5 - (5/2) t^2
 0.0         5.000000             5.000000         5.000000
 0.1         4.975021             5.000000         4.975000
 0.2         4.900333             5.000000         4.900000
 0.4         4.605305             5.000000         4.600000
second derivative of f along the circle at t = 0, by differences: -5.00000
v^T H_L v = -5.00000
v^T H_f v = 0.00000   (the objective's own Hessian is the zero matrix)
at (-3/5, -4/5): v^T H_L v = 5.00000
```

- `on_circle(t)` is the feasible curve `a cos t+v sin t`. `on_tangent_line(t)` is the straight path `a+tv`, which is not feasible for `t≠0`.
- The table has four columns: t, f on the circle, f on the tangent line, and the quadratic `5−(5/2)t²`. Along the tangent line f stays at exactly 5: f is linear and v is perpendicular to its gradient, so nothing changes at any order. Along the circle f falls: 4.975021 at `t=0.1`. The quadratic column, built from `vᵀH_Lv=−5`, matches the circle column closely for small t (4.975000 against 4.975021) and less closely at `t=0.4`, as a second-order approximation should.
- `second = (f(c(step)) − 2 f(c(0)) + f(c(−step))) / step**2` is the **second central difference**, a standard estimate of a second derivative. It prints −5.00000.
- `h_l` is the matrix `−2λI=−5I` as a list of rows. The double loop `sum(v[i] * h_l[i][j] * v[j] ...)` computes `vᵀH_Lv` entry by entry: −5.00000.
- The next line prints `vᵀH_fv=0`: the objective's own Hessian sees nothing.
- The last three lines repeat the test at the other candidate `(−3/5,−4/5)`. Its multiplier is `λ=−5/2`, stored as `lam_other`, and the formula is the same as before, `H_L=−2λI`; with this λ it is `−2·(−5/2)I=+5I`. The vector v is tangent there too: `(−0.8,0.6)·(−0.6,−0.8)=0.48−0.48=0`. The form is +5.

**Picture.** Look first at the left panel: the blue circle, the red dot a, and the dashed orange tangent line through a. Both paths leave a with the same velocity v (green arrow). Then look at the right panel, which plots the objective against the distance travelled along each path. The dashed orange line is flat at 5: along the straight tangent line the linear objective does not change. The solid blue curve bends down: along the circle the objective falls. The dotted grey parabola `5−(5/2)t²` is the prediction from `vᵀH_Lv=−5`; near `t=0` it lies on the blue curve. Conclude: the objective has no curvature of its own, and all of the bending in the blue curve comes from the constraint curving away from the tangent line toward lower values of f.

![Left: the unit circle and its tangent line at the maximum. Right: the objective three x plus four y is constant along the tangent line and falls like five cosine t along the circle, matching the parabola predicted by the Lagrangian Hessian](../../figures/049_constraint_curvature.png)

**Common mistake.** Testing the candidate with the objective's Hessian `H_f` alone. For `3x+4y` on the circle the snippet prints `v^T H_f v = 0.00000`. Someone who uses `H_f` concludes "the second-order test is inconclusive" or, worse, "the point is flat". The correct form is −5 and the point is a strict maximum. To notice the mistake: ask whether any constraint is curved; if one is, `H_f` is not enough. The repair: subtract `λᵢH_{hᵢ}` for each constraint and restrict to tangent vectors. A second version of the same mistake is testing `H_L` on all vectors and not only on tangent ones: for `xy` on `x+y=10` (Problem 1 below) `H_L=H_f` has eigenvalues +1 and −1, so it is indefinite on the plane, yet on the tangent direction `(1,−1)` the form is −2 and the candidate is a maximum. The numbers: the second partial derivatives of `xy` are `f_xx=0`, `f_xy=1`, `f_yy=0`, so `H_f=[[0,1],[1,0]]`; the constraint is affine, so `H_L=H_f`. Trace 0 and determinant −1 (lesson 026: the eigenvalues add to the trace and multiply to the determinant) give eigenvalues with sum 0 and product −1: +1 and −1. The tangent direction is the kernel of `J_h=[1,1]`, spanned by `(1,−1)`: `H_f(1,−1)=(−1,1)`, and `(1,−1)·(−1,1)=−1−1=−2`.

**Why a researcher cares.** The entropy problems of this lesson can be classified with this test and no inequality. The constraints there are affine, so `H_L` is the Hessian of the entropy, which is diagonal with entries `−1/pᵢ` (differentiate `−ln pᵢ−1` once more). Every entry is negative, so `vᵀH_Lv<0` for every nonzero v, tangent or not, and the candidate is a strict local maximum. [Section 29 of Math foundations 3](../../../tutorial/00_math_foundations_3_calculus_optimization.md) uses this argument: "The Hessian is diagonal with entries −1/pᵢ, proving strict concavity inside." In research on the curvature of loss surfaces, the same care is needed whenever parameters are constrained or a quantity is normalized: the curvature that matters is the curvature along the directions the parameters can move, with the constraint's own bending included. A Hessian computed in the ambient coordinates can report flatness or sharpness that is not there.

## Inequality boundaries need one-sided reasoning

The minimum of f(x)=x on x≥0 occurs at zero, where f′(0)=1. Unconstrained stationarity fails because negative perturbations are not feasible. A feasible inward ray is x(t)=td for t≥0 and d≥0. At a local minimum, its right derivative must satisfy f′(0)d≥0; here it does.

Two-sided feasible curves through that boundary have derivative zero there: their nonnegative coordinate has a local minimum at t=0, so Fermat applies to the curve coordinate itself. Therefore looking only at two-sided curve velocities would miss the informative inward rays. For any explicitly feasible one-sided differentiable curve, the same difference-quotient argument gives the necessary condition `∇f(a)ᵀc′(0)≥0` at a minimum.

On [0,1], the function (x−2)² has negative derivative throughout the interval, so MVT makes it decreasing. Its minimum is at x=1, despite derivative −2 there. Allowed inward directions have d≤0, giving (−2)d≥0. This direct boundary argument is fully justified for the stated feasible directions. General inequality systems, active-constraint qualifications, and Karush–Kuhn–Tucker conditions require additional theorems and are not established by these examples.

### Step by step: inequality boundaries need one-sided reasoning

Everything so far used equality constraints. This part takes the two one-variable examples of the section slowly: a minimum at the edge of an allowed interval, where the derivative is not zero.

#### Idea 1: at a boundary, only inward directions are tested

**Say it aloud.** Read `x≥0` as "x is greater than or equal to zero". Read `f′(0)d≥0` as "f prime of zero times d is greater than or equal to zero"; by meaning: "moving a little in the allowed direction d does not lower f at first order." Read "right derivative" as the limit of `[f(a+t)−f(a)]/t` as t goes to zero through positive values only.

**How to think about it.**

1. *What is the feasible set?* An interval with an edge, such as `x≥0` or `0≤x≤1`. An interior point can move both ways. An edge point can move only inward.
2. *Why does Fermat's theorem fail?* Its proof compares f at `a+t` and at `a−t`. At an edge one of those points is not feasible, so one of the two comparisons is not available.
3. *What replaces it?* Keep the comparison that is available. If a is a minimum and `a+td` is feasible for small `t>0`, then `f(a+td)−f(a)≥0`. Divide by `t>0` and let t go to zero: `f′(a)d≥0`. One inequality per inward direction, in place of one equation.
4. *What is it not saying?* It is a necessary condition for a minimum, not a sufficient one. And it is not the general theory of inequality constraints: the original text says that the Karush–Kuhn–Tucker conditions need further theorems that this course has not established.
5. *What is the smallest example?* `f(x)=x` on `x≥0`. The minimum is at 0 because `x≥0` means `f(x)≥0=f(0)`. The derivative is 1 everywhere, never zero. The inward directions are `d≥0`, and `f′(0)d=d≥0` holds.

**By hand, every step.** Minimize `f(x)=(x−2)²` on `0≤x≤1`.

1. Derivative: `f′(x)=2(x−2)`. (Chain rule: twice the inside, times the derivative of the inside, 1.)
2. Unconstrained stationary point: `2(x−2)=0` gives `x=2`. It is not in `[0,1]`. Not feasible.
3. Sign of the derivative on the interval: for `0≤x≤1`, `x−2` is between −2 and −1, so `f′(x)` is between −4 and −2. Negative throughout.
4. A function with negative derivative on an interval is decreasing there. (Mean value theorem, lesson 042: `f(b)−f(a)=f′(ξ)(b−a)<0` for `a<b`.)
5. So the smallest value on `[0,1]` is at the right end: `x=1`, with `f(1)=(1−2)²=1`.
6. Derivative at the minimizer: `f′(1)=2(1−2)=−2`. Not zero.
7. Inward directions at `x=1` point left: `d≤0`. Then `f′(1)d=(−2)d≥0`. The one-sided condition holds.
8. One-sided difference quotient with `d=−1`: `[f(1−t)−f(1)]/t=[(−1−t)²−1]/t=[1+2t+t²−1]/t=2+t`, which tends to 2 as t tends to 0. And `f′(1)·(−1)=2`. They agree.

Check by a different route: compare the two ends and the unconstrained minimum. `f(0)=4`, `f(1)=1`, and `x=2` is not allowed. The smaller end value is at `x=1`.

**In Python, line by line.** Plain Python with exact fractions.

<!-- run:049-10 -->
```python
from fractions import Fraction as F

def f(x):
    return (x - 2) ** 2

def slope(x):
    return 2 * (x - 2)

grid = [F(k, 10) for k in range(0, 11)]
best = min(grid, key=f)
print("smallest value on the grid 0, 1/10, ..., 1 is f =", f(best), "at x =", best)
print("derivative there:", slope(best), "  (not zero)")

print("one-sided difference quotients at x = 1, moving inward (d = -1):")
for t in (F(1, 10), F(1, 100), F(1, 1000)):
    quotient = (f(1 - t) - f(1)) / t
    print(f"  t = {str(t):>6}  [f(1 - t) - f(1)] / t = {str(quotient):>9} = {float(quotient):.3f}")
print("limit f'(1) * d =", slope(1) * (-1), " which is >= 0:", slope(1) * (-1) >= 0)

print("the outward move (d = +1) leaves [0, 1]:  f(1 + 1/10) =", f(1 + F(1, 10)), "< f(1) =", f(1), "but 11/10 is not feasible")
```
<!-- out:049-10 -->
```text
smallest value on the grid 0, 1/10, ..., 1 is f = 1 at x = 1
derivative there: -2   (not zero)
one-sided difference quotients at x = 1, moving inward (d = -1):
  t =   1/10  [f(1 - t) - f(1)] / t =     21/10 = 2.100
  t =  1/100  [f(1 - t) - f(1)] / t =   201/100 = 2.010
  t = 1/1000  [f(1 - t) - f(1)] / t = 2001/1000 = 2.001
limit f'(1) * d = 2  which is >= 0: True
the outward move (d = +1) leaves [0, 1]:  f(1 + 1/10) = 81/100 < f(1) = 1 but 11/10 is not feasible
```

- `f` and `slope` are the function and its derivative.
- `grid = [F(k, 10) for k in range(0, 11)]` is a list comprehension: the eleven fractions 0, 1/10, …, 1.
- `best = min(grid, key=f)` returns the grid point with the smallest f. It is `x=1`, with `f=1`. The derivative there prints as −2.
- The loop computes the one-sided difference quotient `[f(1−t)−f(1)]/t` for three values of t. The exact values are 21/10, 201/100, 2001/1000: that is `2+t` each time, as hand step 8 found. They approach 2.
- The next line prints the limit `f′(1)·d=2` and confirms it is not negative.
- The last line shows why the outward direction is excluded: `f(11/10)=81/100` is smaller than `f(1)=1`, but `11/10` is outside the interval.

**Picture.** Look first at the shaded band: it is the feasible interval `[0,1]`. The thick blue curve is f on that interval; the dotted grey curve is f outside it. The red dot at `x=1` is the constrained minimum. The dashed red line through it is the tangent line, and it slopes downward: the derivative is −2. The black cross at `x=2` is the unconstrained minimum, outside the band. The green arrow shows the inward direction, along which f rises. The grey dotted arrow shows the outward direction, along which f would fall but which is not allowed. Conclude: at a boundary minimum the slope need not be zero; it only needs to point so that every allowed move goes uphill.

![The parabola x minus two squared with the interval from zero to one shaded; the lowest feasible point is at x equals one, where the tangent line slopes down, and the unconstrained minimum at x equals two lies outside the interval](../../figures/049_boundary_minimum.png)

**Common mistake.** Solving `f′(x)=0`, getting `x=2`, and either reporting it (it is infeasible) or concluding "there is no minimum on the interval because the only stationary point is outside". A continuous function on a closed bounded interval always has a minimum (lesson 038). If it is differentiable throughout the interior and has no interior stationary point, the minimum must be at an end. With continuity alone, an interior minimum can occur where the derivative does not exist: `f(x)=|x−1/2|` on `[0,1]` has minimum 0 at `1/2` and value `1/2` at both ends, while its derivative is −1 to the left and +1 to the right. To notice the mistake: check the interval and differentiability. The repair for a continuous function on a closed bounded interval: compare both endpoints and every interior point where the derivative is zero or does not exist.

**Why a researcher cares.** The KL budget of the previous part is often written as an inequality, `D(p‖q)≤ε`. For nonconstant rewards and `0<ε<−ln Q_max`, the certificate in the previous part proves that the solution uses the whole budget. Above that threshold, an optimum can leave budget unused because it already assigns all probability to the best outcomes. An inequality such as the trust-region constraint in [Chapter 43](../../../tutorial/43_rl_for_post_training.md) must therefore be checked for activity; it is not automatically an equality. The opposite case also occurs in this lesson: the constraints `pᵢ≥0` in the entropy problems are **inactive** at the solution (every share is strictly positive), so they can be ignored once the certificate has confirmed the answer. An inequality constraint is **active** at a point when it holds with equality there (the KL budget at the solution, `D(p‖q)=ε`, or x = 0 for the constraint x ≥ 0 at the minimum of x), and **inactive** when it holds strictly (`pᵢ>0`). A continuous inactive inequality remains satisfied throughout a sufficiently small neighbourhood. An active inequality holds with equality; whether it removes directions requires checking the inequality itself. For example, `g(x)=−x²≤0` is active at zero, yet `g(td)=−t²d²≤0` for every real t and d, so it excludes no direction. Deciding which inequality constraints are active is the first step of every such problem, and guessing wrong gives a candidate that is either infeasible or not optimal.

## Singular constraints can defeat the multiplier equation

Let h(x,y)=x²+y² and impose h=0. The only feasible point is the origin, so it minimizes and maximizes f(x,y)=x over that set. But ∇h(0,0)=0 while ∇f(0,0)=(1,0). No multiplier can satisfy ∇f=λ∇h. The constraint Jacobian lost rank, and its kernel incorrectly suggests every ambient direction as a candidate first-order freedom.

A singular description need not mean the feasible set itself is geometrically complicated. The equations y=0 and y³=0 describe the same line, but the latter's gradient vanishes everywhere on that line. Regularity is a property of the chosen constraint representation at the point. Check it before interpreting failed or missing multiplier equations.

### Step by step: singular constraints can defeat the multiplier equation

The theorem assumed that the constraint Jacobian has full row rank. This part shows, with two small examples computed by hand, what happens when it does not.

#### Idea 1: a feasible set that is one point, described by a function with zero gradient

**Say it aloud.** Read `∇h(0,0)=0` as "the gradient of h at the origin is the zero vector". By meaning: "at this point the constraint function is flat to first order, so its gradient gives no direction." Say "the constraint description is singular at this point", not "the constraint is singular": the same feasible set may have another description that is regular.

**How to think about it.**

1. *What is the feasible set?* `x²+y²=0` holds only when both squares are zero: the single point `(0,0)`.
2. *Is the origin an extremum of `f=x` on that set?* Yes, of every kind. With one feasible point there is nothing to compare, so it is both the constrained minimum and the constrained maximum.
3. *Does a multiplier exist?* The equation would be `∇f=λ∇h`, that is, `(1,0)=λ(0,0)=(0,0)`. No λ makes `1=0`.
4. *Which step of the proof failed?* The inference in step 6 needs every kernel vector to be realizable as a feasible velocity. Here the rank is 0, the kernel is `ℝ²`, and its orthogonal complement and the row space are both `{0}`. The linear-algebra identity still holds. But every feasible curve is constant at the origin and has velocity zero. Those curves cannot show that `∇f=(1,0)` is perpendicular to all of `ℝ²`; its dot product with the kernel vector `(1,0)` is 1. The required spanning condition on the parametrization fails.
5. *What is it not saying?* It does not say the theorem is wrong. The theorem's hypothesis is false here, so the theorem makes no claim.

**By hand, every step.**

1. `h=x²+y²`, so `∇h=(2x,2y)`. At the origin: `(0,0)`.
2. `f=x`, so `∇f=(1,0)` everywhere.
3. Multiplier equation, first entry: `1=λ·0=0`. False for every λ. No solution.
4. Rank of `J_h(0,0)=[0,0]`: zero. The description is singular at the only feasible point.

Second example: one line, two descriptions. The line `y=0` can be written as `h=y=0` or as `h=y³=0`, because `y³=0` exactly when `y=0`. Take the objective `f=y`, which is 0 at every point of the line, so every point of the line is a constrained minimum and maximum.

1. With `h=y`: `∇h=(0,1)`, never zero. `∇f=(0,1)`. The equation `(0,1)=λ(0,1)` holds with `λ=1`.
2. With `h=y³`: `∇h=(0,3y²)`. On the line `y=0`, this is `(0,0)` at every point.
3. The equation `(0,1)=λ(0,0)` has no solution.

Same set, same objective, same extrema. One description gives a multiplier and the other gives none.

**In Python, line by line.** NumPy least squares, used as a detector: it finds the best λ and shows what is left over.

<!-- run:049-11 -->
```python
import numpy as np

# Case 1: h = x^2 + y^2, feasible set is the single point (0, 0); objective f = x.
grad_f = np.array([1.0, 0.0])
grad_h = np.array([0.0, 0.0])        # (2x, 2y) at the origin
lam = np.linalg.lstsq(grad_h.reshape(2, 1), grad_f, rcond=None)[0]
print("case 1: grad h =", grad_h, " rank of J_h =", np.linalg.matrix_rank(grad_h.reshape(1, 2)))
print("        best lambda =", lam, " leftover grad f - lambda grad h =", grad_f - lam[0] * grad_h)

# Case 2: the same line described two ways; objective f = y.
grad_f = np.array([0.0, 1.0])
for name, grad_h in (("h = y  ", np.array([0.0, 1.0])), ("h = y^3", np.array([0.0, 0.0]))):
    lam = np.linalg.lstsq(grad_h.reshape(2, 1), grad_f, rcond=None)[0]
    leftover = grad_f - lam[0] * grad_h
    print(f"case 2: {name}  grad h at origin = {grad_h}  lambda = {lam[0]:.1f}  leftover = {leftover}  solvable: {bool(np.allclose(leftover, 0))}")

# Away from the origin the description h = y^3 is still singular on the whole line y = 0.
for x in (-1.0, 0.5, 2.0):
    y = 0.0
    print(f"        on the line at ({x}, {y}): grad of y^3 = (0, {3 * y * y})")
```
<!-- out:049-11 -->
```text
case 1: grad h = [0. 0.]  rank of J_h = 0
        best lambda = [0.]  leftover grad f - lambda grad h = [1. 0.]
case 2: h = y    grad h at origin = [0. 1.]  lambda = 1.0  leftover = [0. 0.]  solvable: True
case 2: h = y^3  grad h at origin = [0. 0.]  lambda = 0.0  leftover = [0. 1.]  solvable: False
        on the line at (-1.0, 0.0): grad of y^3 = (0, 0.0)
        on the line at (0.5, 0.0): grad of y^3 = (0, 0.0)
        on the line at (2.0, 0.0): grad of y^3 = (0, 0.0)
```

- Case 1. `grad_h.reshape(2, 1)` turns the gradient into a column, so that `lstsq` solves "column times λ is as close as possible to `grad_f`". `np.linalg.matrix_rank` reports rank 0. The best λ is 0 and the leftover is `[1. 0.]`: the whole objective gradient is left unexplained.
- Case 2 loops over the two descriptions. For `h = y` the leftover is zero and `solvable` is `True` with `λ=1`. For `h = y^3` the leftover is `[0. 1.]` and `solvable` is `False`. `np.allclose(leftover, 0)` tests its numerical tolerances (source 11). With a zero reference and the defaults, each absolute entry must be at most `1e-8`. It does not identify the cause of an error or prove exact equality; the preceding algebra decides exact solvability here.
- The last loop evaluates the gradient of `y³` at three points of the line. It is `(0, 0.0)` at each: the description is singular along the whole line, not only at the origin.

**Common mistake.** Writing a constraint in squared form. To impose `Σpᵢ=1`, someone writes `h(p)=(Σpᵢ−1)²=0`. It describes the same set. Its gradient is `2(Σpᵢ−1)·(1,…,1)`, which is the zero vector at every feasible point. The multiplier equation then reads `∇f=λ·0`, so it can hold only where `∇f=0`: the method silently turns into the unconstrained condition and reports no candidates for almost every objective. To notice it: evaluate the constraint gradient at a feasible point before solving; if it is zero, the description is singular. The repair: use the unsquared form `Σpᵢ−1`. This is also the reason behind the sentence in the original text that a multiplier is not a penalty term: a squared penalty has zero gradient on the feasible set, so it cannot balance the objective's gradient there.

**Why a researcher cares.** Automatic solvers and hand derivations both fail quietly on singular descriptions: a solver returns "no solution" or a huge multiplier, and a derivation that divides by the constraint gradient divides by zero. When a published closed form has a multiplier that grows without bound as some quantity goes to zero, a loss of rank in the constraints is the first thing to check. The regularity check costs one line: compute the rank of the constraint Jacobian at the candidate, as snippet 049-11 does.

## Mental model

At a constrained extremum, the objective has no first-order change along the feasible tangent directions. Its gradient can point in normal directions that the constraints prohibit. Curved constraints also change the second-order motion, so classification uses the Lagrangian Hessian on the tangent space. This model needs actual feasible coordinates or another theorem establishing which directions are realizable.

## Speaking the language

Read `J_h(a)v=0` as “the constraint Jacobian at a sends velocity v to zero.” Read `∇f=J_hᵀλ` as “the objective gradient is a linear combination of constraint normals.” Say “regular constraint description,” “local feasible coordinates,” “necessary candidate equations,” and “Hessian restricted to tangent directions.” A multiplier is not a penalty term added arbitrarily to the objective.

## Translation practice

“Keep x+y=1” becomes (x,y)=(t,1−t). “Inspect constrained curvature on the circle” becomes vᵀH_Lv for a tangent v. Predict all five exact rows before executing this calculation.

```python
from fractions import Fraction as F

for t in (F(1, 4), F(1, 2), F(3, 4)):
    x, y = t, 1 - t
    print("line", x, y, x*x + y*y)

tangent = (F(-4, 5), F(3, 5))
for sign in (1, -1):
    point = (sign * F(3, 5), sign * F(4, 5))
    objective = 3 * point[0] + 4 * point[1]
    multiplier = objective / 2
    curvature = -2 * multiplier * sum(v*v for v in tangent)
    print("circle", objective, multiplier, curvature)
```

Expected output:

```text
line 1/4 3/4 5/8
line 1/2 1/2 1/2
line 3/4 1/4 5/8
circle 5 5/2 -5
circle -5 -5/2 5
```

The tangent has squared length one and is perpendicular to both circle candidates. `Fraction` preserves the rational values; the loop merely evaluates already-derived formulas. Explain aloud why the curvature signs are opposite although the linear objective's own Hessian is zero. Repair “solving the multiplier equations proves a minimum”: feasibility, regularity, and classification remain separate checks.

## Exercises

1. For x²+y²=4 at a=(0,2), compute the constraint Jacobian and its kernel.
2. Minimize x²+2y² subject to x+y=3. Find the multiplier and certify the classification through a parametrization.
3. Find the extrema of 3x+4y on x²+y²=4, including multipliers for h=x²+y²−4.
4. Verify the unit-circle parametrization φ(u)=(√(1−u²),u) near a=(1,0), including its derivative and inverse.
5. For f(x,y)=x on the unit circle at (1,0), find λ and the constrained curvature along unit tangent (0,1).
6. For f=x² on the unit circle, do all solutions of the multiplier equations identify minima? Classify the axis candidates.
7. Under the affine constraint y=0, compare f=x⁴ and g=−x⁴ at the origin. What does their second-order tangent test decide?
8. Explain why the sole feasible point of x²+y²=0 can minimize f=x without satisfying a multiplier equation.
9. Minimize (x−2)² on [0,1]. Give the derivative at the minimizer and verify its sign on inward directions.
10. Compare h=y and h=y³ for the objective f=y on their common feasible line. Which representation supplies a multiplier equation at the origin?

## Worked solutions

1. J_h(a)=[0,4], so its kernel is the set of vectors (v₁,0). The Jacobian has rank one. The sphere construction proves these candidate tangent directions are realizable.
2. Stationarity gives 2x=λ and 4y=λ. Together with x+y=3 this gives (x,y)=(2,1), λ=4, and value six. With x=t,y=3−t the objective is `3(t−2)²+6`, proving a unique global constrained minimum.
3. The points are ±(6/5,8/5), with objective values ±10 and multipliers ±5/4 respectively. Cauchy–Schwarz bounds the magnitude by 5·2=10, so these are global extrema.
4. Its squared norm is one for |u|<1. At zero it equals (1,0) and its derivative is (0,1). It covers the right hemisphere, with inverse u=y, which is continuous. This establishes the needed local-coordinate conditions explicitly.
5. (1,0)=2λ(1,0) gives λ=1/2. H_L=−I, so the tangent quadratic form is −1. The tangent test proves a strict local maximum, even though H_f=0.
6. No. The candidates (±1,0) have value one and are maxima; (0,±1) have value zero and are minima. Feasibility gives 0≤x²≤1. Necessary multiplier equations include both types.
7. Both tangent Hessians vanish at zero, so the second-order test is inconclusive. On the feasible line, x⁴ is positive away from zero and −x⁴ negative, giving respectively a strict constrained minimum and maximum.
8. The feasible set contains only the origin, making it a constrained minimum and maximum. The constraint gradient is zero but the objective gradient is (1,0), so no λ works. Regularity failed.
9. The function decreases throughout [0,1], so its minimum is at one, with value one. Its derivative there is −2; inward directions satisfy d≤0, hence (−2)d≥0 as a one-sided minimum requires.
10. For h=y, ∇h=(0,1)=∇f, so λ=1 works. For h=y³, ∇h=(0,0) at the origin, so no multiplier works. The objective is identically zero on the same feasible line in both descriptions; only the second representation is singular there.

## Checkpoint

Construct the feasible coordinates before invoking the parametrization-based multiplier theorem. Derive the normal-space equation from tangent orthogonality, then derive the second variation by eliminating curve acceleration. Classify an affine and a spherical example, and explain why a one-sided boundary or singular constraint cannot silently inherit the same argument. General implicit-function and KKT theorems remain separate proof obligations.

[Previous lesson](048_convexity_smoothness_and_gradient_descent.md) · [Next lesson](050_differential_equations_and_euler_error.md) · [Course map](../../COURSE_MAP.md)

## Thinking like a researcher

### Questions to ask every time

Use this list, in this order, whenever a problem says "subject to".

1. **What is the objective, and is it to be made large or small?** Write f and the word "maximize" or "minimize".
2. **What is the feasible set?** Write each constraint as `h=0` (or as an inequality), and name the domain where the functions are defined and differentiable.
3. **Is there a parametrization?** If the feasible set can be written with free coordinates (a line, a plane, a circle), substitute and solve an unconstrained problem. This is often the shortest route and it classifies the answer too.
4. **Is the constraint description regular at the point?** Check that the constraint gradients are independent. If not, the multiplier equation may have no solution at a true extremum.
5. **How many equations and unknowns?** `n+m` of each: n from `∇f=Σλᵢ∇hᵢ`, m from the constraints.
6. **Which sign convention?** `L=f−λh` here. State it.
7. **Have I classified every candidate?** The equations give candidates only. Classify with an inequality that covers all feasible points (best), a parametrization, or `vᵀH_Lv` on tangent vectors (local only).
8. **Are there boundaries or inequality constraints?** Decide which are active. Check the ends.
9. **Does a second route agree?** A numeric search over feasible points, or the sensitivity check `dV/dc=λ` from the investigation below.

### Where this lives in real systems

Each pointer was checked by opening the file.

- **Softmax as the answer to a constrained problem.** [Math foundations 4, section 30](../../../tutorial/00_math_foundations_4_probability_statistics_information.md) "Softmax and maximum entropy"; [Math foundations 3, section 29](../../../tutorial/00_math_foundations_3_calculus_optimization.md) "Constraints and Lagrange multipliers", which links back to this lesson.
- **Temperature as a multiplier.** [code/01_first_taste.py](../../../code/01_first_taste.py), line 122: `probs = torch.softmax(logits.double() / temperature, dim=-1)`. [Chapter 16](../../../tutorial/16_probability_and_information_theory.md), "Temperature: a derivation".
- **Attention weights are constrained to sum to one.** [code/transformer.py](../../../code/transformer.py), line 64: `attn = scores.softmax(dim=-1)`.
- **Maximum likelihood under "sums to one".** [Chapter 16, section 16.4](../../../tutorial/16_probability_and_information_theory.md) finds `q_w=n_w/N` with a Lagrange multiplier.
- **The KL-regularized optimum.** [Chapter 24, section 24.7](../../../tutorial/24_post_training.md), step (i), and the ten-step bridge in [Chapter 43](../../../tutorial/43_rl_for_post_training.md), whose step 3 reads "A Lagrange multiplier c for normalization gives …".
- **Trust regions.** [Chapter 43](../../../tutorial/43_rl_for_post_training.md): "TRPO constrains KL; proximal policy optimization, PPO, offers simpler surrogates."
- **The softmax Jacobian keeps the sum fixed.** [Chapter 8, section 8.3](../../../tutorial/08_math_deep_dive.md).

### A small investigation

**Question.** Does the multiplier measure anything? Change the constraint level a little and watch the best value.

**Prediction, written before running.** Let `V(c)` be the best value of f when the constraint reads `h=c` in place of `h=0`. Prediction: `V′(c)=λ`, the multiplier at the solution. Reason: moving the constraint by a small amount moves the solution a small step `Δx` with `∇h·Δx≈Δc`, and the value changes by `∇f·Δx=λ∇h·Δx≈λΔc`. So for `x²+y²` on `x+y=c` at `c=1` the rate should be `λ=1`; for the maximum of `3x+4y` on `x²+y²=s` at `s=1` it should be `λ=5/2`; and for the minimum on the same circle it should be `λ=−5/2`.

**Method.** Both problems have closed forms. For the line: `x=y=c/2`, so `V(c)=c²/2`. For the circle of squared radius s: Cauchy–Schwarz gives `V(s)=5√s` for the maximum and `−5√s` for the minimum. Compute the difference quotient `[V(level+d)−V(level)]/d` for `d=1/10, 1/100, 1/1000`.

**Criterion, decided before running.** The prediction is confirmed if in each of the three cases the quotients approach the multiplier, and the gap to the multiplier shrinks by about a factor of ten when d shrinks by ten (the behaviour of a difference quotient of a smooth function). It is refuted if any sequence approaches a different number, for example the optimal value itself (1/2 or 5).

<!-- run:049-14 -->
```python
from fractions import Fraction as F
import math

# Problem A: minimize x^2 + y^2 subject to x + y = c.  Solution x = y = c/2, lambda = c.
def value_a(c):
    return (c / 2) ** 2 + (c / 2) ** 2

print("A: constraint level c, optimal value V(c), difference quotient [V(c + d) - V(c)] / d at c = 1, lambda = 1")
for d in (F(1, 10), F(1, 100), F(1, 1000)):
    quotient = (value_a(1 + d) - value_a(F(1))) / d
    print(f"   d = {str(d):>6}  quotient = {str(quotient):>9} = {float(quotient):.4f}")

# Problem B: maximize 3x + 4y subject to x^2 + y^2 = s.  Maximum value 5 sqrt(s), lambda = 5/2 at s = 1.
def value_b(s):
    return 5 * math.sqrt(s)

print("B: constraint level s, optimal value V(s) = 5 sqrt(s), quotient at s = 1, lambda = 5/2")
for d in (0.1, 0.01, 0.001):
    print(f"   d = {d:<6}  quotient = {(value_b(1 + d) - value_b(1)) / d:.4f}")

# Control: the lower candidate of problem B, lambda = -5/2.
print("B, minimum branch: V(s) = -5 sqrt(s), lambda = -5/2")
for d in (0.1, 0.01, 0.001):
    print(f"   d = {d:<6}  quotient = {(-value_b(1 + d) + value_b(1)) / d:.4f}")
```
<!-- out:049-14 -->
```text
A: constraint level c, optimal value V(c), difference quotient [V(c + d) - V(c)] / d at c = 1, lambda = 1
   d =   1/10  quotient =     21/20 = 1.0500
   d =  1/100  quotient =   201/200 = 1.0050
   d = 1/1000  quotient = 2001/2000 = 1.0005
B: constraint level s, optimal value V(s) = 5 sqrt(s), quotient at s = 1, lambda = 5/2
   d = 0.1     quotient = 2.4404
   d = 0.01    quotient = 2.4938
   d = 0.001   quotient = 2.4994
B, minimum branch: V(s) = -5 sqrt(s), lambda = -5/2
   d = 0.1     quotient = -2.4404
   d = 0.01    quotient = -2.4938
   d = 0.001   quotient = -2.4994
```

**Result.** Case A: 1.05, 1.005, 1.0005, approaching `λ=1`; the gaps are 0.05, 0.005, 0.0005. Case B: 2.4404, 2.4938, 2.4994, approaching `λ=5/2`; the gaps are 0.0596, 0.0062, 0.0006. The minimum branch: the same numbers with a minus sign, approaching `−5/2`. All three parts of the criterion hold. None of the sequences approaches the optimal value (1/2 or 5).

**What would have changed my mind.** A limit equal to the optimal value would have meant that the multiplier is only a by-product of the algebra. A correct magnitude with the wrong sign in the minimum branch would have meant that the sign convention `L=f−λh` does not match `V′=λ`. What this investigation does not show: a proof. The reason given in the prediction is a first-order sketch, and a full proof needs the solution to depend differentiably on the level, which this course has not established. The result is a measured fact for two problems with closed forms.

This reading explains the knobs of this lesson. In the KL-budget problem, `λ₂=1/η` is the extra mean reward bought per extra unit of budget. Check with the numbers of snippet 049-08: from budget 0.01 to 0.1733 the reward rose from 0.868 to 1.25 while `1/η` fell from 5.97 to 1.44. A larger budget buys more reward, at a falling rate.

### Say it in one minute

"A constrained problem compares only the points that satisfy the constraint. At a constrained extremum the objective cannot change at first order along any direction that stays on the constraint set. With the regular constraint description and supplied local parametrization used here, those directions fill the kernel of the constraint Jacobian. A vector with no component along the kernel is a combination of the constraint gradients, so the objective's gradient equals a combination of the constraint gradients, and the coefficients are the Lagrange multipliers. In a picture: a contour line of the objective is tangent to the constraint curve. That gives n plus m equations for n plus m unknowns. The equations need the constraint gradients to be independent, and they give candidates only: I still have to classify each one, with an inequality, a parametrization, or the Hessian of the Lagrangian on tangent vectors, which includes the bending of the constraint. Two results I should be able to derive on a whiteboard: maximizing entropy with only 'sums to one' gives the uniform distribution, and with a fixed mean it gives shares that are exponential in the values, which is softmax. For a positive KL budget below the saturation threshold, maximizing mean reward gives the old distribution reweighted by an exponential of the reward; at or above that threshold, the best reward is already attainable by concentrating on the best outcomes. In both, KL being non-negative is the certificate that the candidate is the true optimum. And a multiplier is the rate at which the best value changes when the constraint level changes."

## More practice, fully worked

Work each problem on paper before reading its solution.

### Problem 1 (routine, by hand)

Maximize `f(x,y)=xy` subject to `x+y=10`. Find the multiplier and classify the candidate.

**Worked solution.**

1. `h=x+y−10`. `∇f=(y,x)` (the partial derivative of `xy` in x is y, and in y is x). `∇h=(1,1)`, never zero: regular.
2. Multiplier equations: `y=λ` and `x=λ`.
3. Constraint: `λ+λ=10`, so `λ=5`.
4. Candidate: `(5,5)`, value `25`, multiplier `5`.
5. Classify by parametrization: `(t,10−t)` gives `g(t)=t(10−t)=10t−t²`.
6. Complete the square: `10t−t²=−(t²−10t)=−[(t−5)²−25]=25−(t−5)²`.
7. `(t−5)²≥0`, so `g(t)≤25` with equality only at `t=5`. The candidate is the unique global constrained maximum.

Check: `g(4)=24`, `g(6)=24`, `g(9/2)=99/4=24.75`, all below 25. There is no constrained minimum: `g(t)` decreases without bound as t grows.

### Problem 2 (by hand, a distance)

Find the point of the line `3x+4y=25` closest to the origin, and the distance.

**Worked solution.**

1. Minimizing the distance `√(x²+y²)` is the same as minimizing its square, because the square root is increasing. So `f=x²+y²`, `h=3x+4y−25`.
2. `∇f=(2x,2y)`, `∇h=(3,4)`, never zero: regular.
3. Multiplier equations: `2x=3λ` and `2y=4λ`. So `x=3λ/2` and `y=2λ`.
4. Constraint: `3·(3λ/2)+4·(2λ)=25`, that is `9λ/2+8λ=25`, that is `25λ/2=25`, so `λ=2`.
5. Candidate: `(3,4)`, with `f=9+16=25` and distance `5`.
6. Classify with Cauchy–Schwarz: for every feasible point, `25=3x+4y≤‖(3,4)‖·‖(x,y)‖=5‖(x,y)‖`. So `‖(x,y)‖≥5`. The candidate attains 5, so it is the global minimum.

Check: the point `(3,4)` is a multiple of the normal `(3,4)`, so the segment from the origin to it is perpendicular to the line, as the closest point must be.

### Problem 3 (find and repair the error)

A solution reads: "Minimize `f=x` on `x²+y²=1`. `∇f=(1,0)=2λ(x,y)` gives `y=0` and `x=1/(2λ)`. The constraint gives `x=±1`. At `(1,0)`, `λ=1/2>0`. A positive multiplier means a minimum, so the minimum is at `(1,0)`." Find what is wrong and write a correct solution.

**Worked solution.**

1. The algebra up to the two candidates `(1,0)` and `(−1,0)` is correct. Their multipliers are `λ=1/2` and `λ=−1/2`.
2. The error is the sentence "a positive multiplier means a minimum". The sign of λ depends on how h is written and does not classify a candidate.
3. Evaluate f: `f(1,0)=1` and `f(−1,0)=−1`. The smaller value is at `(−1,0)`.
4. Certificate: on the circle `x²≤x²+y²=1`, so `−1≤x≤1`. So `f≥−1` everywhere on the circle, with equality only at `(−1,0)`.
5. Second-order check at `(1,0)`: `H_f=0`, `H_h=2I`, `H_L=−(1/2)·2I=−I`. On the tangent `(0,1)` the form is −1: a strict local maximum. This is exercise 5 of this lesson.

Correct statement: "The candidates are `(1,0)` and `(−1,0)`. Since `−1≤x≤1` on the circle, the minimum is at `(−1,0)` with value −1 and the maximum is at `(1,0)` with value 1."

### Problem 4 (explain aloud)

Without writing, explain to a colleague why the gradient of the objective must be parallel to the gradient of the constraint at a constrained extremum with one constraint. Speak for about thirty seconds. Then compare with the model answer.

**Model answer.** "Stand at a point on the constraint curve. I can only move along the curve. Differentiating the constant constraint along any feasible curve shows that its velocity is perpendicular to the constraint gradient. For the reverse direction, use the supplied local parametrization φ: its derivative columns span that perpendicular space, so for any such v choose w with `Dφ(u₀)w=v`. The feasible curve `c(t)=φ(u₀+tw)` then has `c′(0)=v`. This proves that every perpendicular direction can be realized. Now split the objective's gradient into a part along the tangent and a part along the constraint's gradient. If the tangent part is not zero, I can slide along the curve in that direction and raise the objective, or slide the other way and lower it. So the point is neither a maximum nor a minimum. At an extremum the tangent part must be zero, which leaves only the part along the constraint's gradient. That is what parallel means, and the factor between the two gradients is the multiplier. This uses a nonzero constraint gradient and the supplied parametrization, and it gives a necessary condition only."

Check your spoken answer against four points: it said "along the curve" or "tangent"; it split the gradient into two parts; it stated the nonzero-gradient and supplied-parametrization hypotheses; it said the condition is necessary and not sufficient.

### Problem 5 (coding)

Write a function `max_entropy_with_mean(values, target)` that returns the multiplier μ and the maximum-entropy distribution on the given values with the given mean. It must refuse a target that is not strictly between the smallest and largest value, and a list with fewer than two values. Show it on the lesson's examples.

**Worked solution.**

<!-- run:049-15 -->
```python
import math

def max_entropy_with_mean(values, target, tolerance=1e-12):
    """The distribution on `values` with the largest entropy among those with mean `target`."""
    if len(values) < 2:
        raise ValueError("need at least two values")
    if not min(values) < target < max(values):
        raise ValueError(f"target {target} is not strictly between {min(values)} and {max(values)}")

    def tilted(mu):
        shift = max(-mu * v for v in values)
        weights = [math.exp(-mu * v - shift) for v in values]
        z = sum(weights)
        return [w / z for w in weights]

    def mean(p):
        return sum(v * p_i for v, p_i in zip(values, p))

    low, high = -1.0, 1.0
    while mean(tilted(low)) < target:
        low *= 2
    while mean(tilted(high)) > target:
        high *= 2
    while high - low > tolerance:
        middle = (low + high) / 2
        if middle == low or middle == high:
            break
        if mean(tilted(middle)) > target:
            low = middle
        else:
            high = middle
    mu = (low + high) / 2
    return mu, tilted(mu)

mu, p = max_entropy_with_mean([0, 1, 2], 4 / 7)
print(f"values 0,1,2 mean 4/7: mu = {mu:.6f} (ln 2 = {math.log(2):.6f})  p = {[round(x, 6) for x in p]}")

mu, p = max_entropy_with_mean([1, 2, 3, 4, 5, 6], 3.5)
print(f"die, mean 3.5: mu = {round(mu, 6) + 0.0:.6f}  p = {[round(x, 6) for x in p]}")

mu, p = max_entropy_with_mean([1, 2, 3, 4, 5, 6], 4.5)
print(f"die, mean 4.5: mu = {mu:.6f}  p = {[round(x, 5) for x in p]}")

mu, p = max_entropy_with_mean([0, 0.0001], 0.000025)
print(f"small values, mean 0.000025: mu = {mu:.10f}  p = {[round(x, 6) for x in p]}")

for bad in (([1, 2, 3], 3), ([5], 5)):
    try:
        max_entropy_with_mean(*bad)
    except ValueError as e:
        print("ValueError:", e)
```
<!-- out:049-15 -->
```text
values 0,1,2 mean 4/7: mu = 0.693147 (ln 2 = 0.693147)  p = [0.571429, 0.285714, 0.142857]
die, mean 3.5: mu = 0.000000  p = [0.166667, 0.166667, 0.166667, 0.166667, 0.166667, 0.166667]
die, mean 4.5: mu = -0.371049  p = [0.05435, 0.07877, 0.11416, 0.16545, 0.23977, 0.34749]
small values, mean 0.000025: mu = 10986.1228866811  p = [0.75, 0.25]
ValueError: target 3 is not strictly between 1 and 3
ValueError: need at least two values
```

How it works, line by line.

- The two `raise ValueError` lines refuse bad input. A mean must lie strictly between the smallest and largest value for a distribution with all shares positive to exist.
- `tilted(mu)` builds `e^(−μv)/Z`. The line `shift = max(-mu * v for v in values)` finds the largest exponent, and each weight is computed as `exp(−μv − shift)`. Subtracting the same number from every exponent multiplies every weight by the same factor, which the division by `z` removes, and it keeps `exp` from overflowing when μ is large.
- The two `while` loops widen the bracket `[low, high]` by doubling until the mean at `low` is at least the target and the mean at `high` is at most the target. The mean falls as μ rises, because larger μ puts more weight on smaller values.
- The last `while` loop bisects until the bracket width is at most `tolerance`, or until floating-point rounding makes the midpoint equal an endpoint. The `break` prevents an endless loop when no representable float lies strictly between the bounds. For values `[0, 0.0001]` and target `0.000025`, the answer is `p=(3/4,1/4)`: the mean equation forces the second share to be `1/4`, so `exp(−0.0001μ)=1/3` and `μ=10000 ln 3≈10986.1228866811` (ten decimal places). Here the final float gap is about `1.82e-12`, larger than `1e-12`, so the endpoint guard is needed.
- Results: the three-value example returns `μ≈0.693147` (six decimal places), agreeing with the exact `ln 2`, and `(4/7,2/7,1/7)` as decimals. The die with mean 3.5 returns `μ=0` and the uniform distribution: when the target is the uniform mean, the mean constraint costs nothing and its multiplier is zero. The die with mean 4.5 returns `μ=−0.371049`, as in snippet 049-06.
- The two refusals print their messages.

### Problem 6 (connects to machine learning)

A model produces scores `z=(2, 1, 0.1, −1)` and samples at temperature `T=0.7`, that is, from `p=softmax(z/T)`. Show numerically that p is the maximum-entropy distribution among all distributions with the same expected score `Σpᵢzᵢ`, and that the multiplier of the score constraint is `−1/T`.

**Worked solution.** From Idea 4 of the affine part with values `vᵢ=zᵢ`: the maximum-entropy distribution with a fixed mean of z satisfies `−ln pᵢ−1=λ₁+λ₂zᵢ`, so `pᵢ∝e^(−λ₂zᵢ)`. Read `∝` as "is proportional to": `pᵢ=c·e^(−λ₂zᵢ)` for one constant c that does not depend on i, fixed by the shares adding to one. Softmax at temperature T has `pᵢ∝e^(zᵢ/T)`. Matching the exponents gives `λ₂=−1/T`. The snippet checks the stationarity equation by least squares and then tests other distributions with the same sum and the same expected score.

<!-- run:049-16 -->
```python
import numpy as np

z = np.array([2.0, 1.0, 0.1, -1.0])
temperature = 0.7

def softmax(scores):
    shifted = scores - scores.max()
    weights = np.exp(shifted)
    return weights / weights.sum()

def entropy(p):
    return float(-(p * np.log(p)).sum())

p = softmax(z / temperature)
target = float(p @ z)
print("softmax(z / T) =", np.round(p, 6))
print(f"expected score = {target:.6f}   entropy = {entropy(p):.6f}")

# Stationarity: -ln p_i - 1 = lam1 + lam2 * z_i for one pair (lam1, lam2).
design = np.column_stack([np.ones(4), z])
lams, *_ = np.linalg.lstsq(design, -np.log(p) - 1, rcond=None)
print("lam1, lam2 =", np.round(lams, 6), "  -1/T =", round(-1 / temperature, 6))
print("stationarity holds:", bool(np.allclose(design @ lams, -np.log(p) - 1)))

# Other distributions with the same sum and the same expected score all have less entropy.
rng = np.random.default_rng(0)
basis = np.linalg.svd(design.T)[2][2:]          # two directions orthogonal to (1,1,1,1) and to z
print("directions keep sum and score:", bool(np.allclose(basis @ design, 0)))
lower = 0
for _ in range(10000):
    trial = p + 0.005 * rng.uniform(-1, 1, size=2) @ basis
    assert trial.min() > 0
    lower += entropy(trial) < entropy(p)
print(f"{lower} of 10000 distributions with the same expected score have lower entropy")
```
<!-- out:049-16 -->
```text
softmax(z / T) = [0.757767 0.1816   0.050204 0.01043 ]
expected score = 1.691724   entropy = 0.717774
lam1, lam2 = [ 2.134522 -1.428571]   -1/T = -1.428571
stationarity holds: True
directions keep sum and score: True
10000 of 10000 distributions with the same expected score have lower entropy
```

- `softmax` subtracts the largest score before exponentiating (the same overflow guard as in Problem 5), then normalizes.
- `p @ z` is the dot product: the expected score, 1.691724.
- `design` is a 4-by-2 matrix with a column of ones and a column of scores. Solving `design @ lams = −ln p − 1` by least squares finds `λ₁≈2.134522` and `λ₂≈−1.428571`, agreeing with `−1/T≈−1.428571` (six decimal places). The next line confirms that the numerical fit is within `np.allclose`’s tolerances (source 11); the preceding algebra establishes the exact stationarity equation.
- `np.linalg.svd(design.T)[2][2:]` returns two unit vectors perpendicular to both columns of `design`. In exact arithmetic, moving p along them changes neither the sum nor the expected score. The printed `True` checks this within `np.allclose`’s tolerances. How it works: `design.T` is the 2-by-4 constraint Jacobian, with rows `(1,1,1,1)` and z. `np.linalg.svd` computes its singular value decomposition (lesson 028), here written `design.T = U @ np.diag(S) @ Vh[:len(S), :]`, with shapes `(2,2) @ (2,2) @ (2,4)`, and returns the three factors as a tuple `(U, S, Vh)`; index `[2]` picks `Vh`, which by default is a 4-by-4 matrix with orthonormal rows (source 10). A 2-by-4 matrix of rank 2 has only two singular values, so only the first two rows of `Vh` contribute to the product, and the matrix sends each remaining row, viewed as a column vector, to zero. `[2:]` keeps rows 2 and 3 (counting from 0): an orthonormal basis of the kernel of the constraint Jacobian, the tangent directions of the feasible set. With k independent constraints on n shares the slice would be `[k:]`, giving `n−k` directions.
- The loop adds small random combinations of those two directions to p. All 10,000 trials have lower entropy.

Conclusion: choosing a temperature is choosing a multiplier. A lower T is a larger `|λ₂|`, a higher expected score and a lower entropy. Sampling at temperature T gives the most spread-out distribution that achieves that expected score.

### Problem 7 (hard: weights for a combined estimate)

Three independent measurements of one quantity have variances `s₁=1`, `s₂=4`, `s₃=4`. A combined estimate is the weighted mean with weights `w₁,w₂,w₃` that sum to one. Take as given a fact that the probability lessons prove later: the variance of that combined estimate is `Σwᵢ²sᵢ`. Find the weights that make it smallest, for general positive `sᵢ` and for these numbers. Prove that the candidate is the global minimum.

**Worked solution.**

1. `f(w)=Σwᵢ²sᵢ`, `h(w)=Σwᵢ−1`. `∂f/∂wᵢ=2wᵢsᵢ`, `∂h/∂wᵢ=1`. Regular everywhere.
2. Multiplier equations: `2wᵢsᵢ=λ` for every i. So `wᵢ=λ/(2sᵢ)`. (Divide by `2sᵢ>0`.)
3. Constraint: `(λ/2)Σⱼ(1/sⱼ)=1`, so `λ=2/Σⱼ(1/sⱼ)`.
4. Back-substitute: `wᵢ=(1/sᵢ)/Σⱼ(1/sⱼ)`. Each weight is proportional to the inverse of its variance. This is called inverse-variance weighting.
5. Numbers: `1/s=(1,1/4,1/4)`, sum `3/2`. Weights: `(1,1/4,1/4)/(3/2)=(2/3,1/6,1/6)`. `λ=2/(3/2)=4/3`.
6. Value: `(2/3)²·1+(1/6)²·4+(1/6)²·4=4/9+1/9+1/9=6/9=2/3`.
7. Classification. The constraint is affine, so `H_L=H_f`, the diagonal matrix with entries `2sᵢ>0`. It is positive definite on all vectors, so f is convex (lesson 048), and its restriction to the flat feasible set is convex. Through the coordinates `φ(u)=a+Nu` the restricted function `G(u)=f(a+Nu)` is a convex function with zero gradient at the candidate, and for a differentiable convex function a zero gradient gives a global minimum (lesson 048). So the candidate is the global constrained minimum.

Check by a different route: equal weights `(1/3,1/3,1/3)` give `(1/9)(1+4+4)=1`, which is larger than `2/3`. And the value equals `λ/2`: `Σwᵢ·(wᵢsᵢ)=Σwᵢ·(λ/2)=λ/2=2/3`. The snippet confirms the numbers of Problems 1, 2 and 7 exactly.

<!-- run:049-17 -->
```python
from fractions import Fraction as F

# xy on x + y = 10, parametrized as (t, 10 - t)
for t in (F(3), F(4), F(9, 2), F(5), F(11, 2), F(6), F(7)):
    print(f"t = {str(t):>4}  xy = {str(t * (10 - t)):>5}")
# inverse-variance weights for variances 1, 4, 4
variances = [F(1), F(4), F(4)]
inverse = [1 / s for s in variances]
weights = [w / sum(inverse) for w in inverse]
print("weights:", [str(w) for w in weights], " variance of the weighted mean:", sum(w * w * s for w, s in zip(weights, variances)))
equal = [F(1, 3)] * 3
print("equal weights variance:", sum(w * w * s for w, s in zip(equal, variances)))
print("lambda = 2 w_i s_i:", [str(2 * w * s) for w, s in zip(weights, variances)])
# closest point on 3x + 4y = 25 to the origin
x, y = F(3), F(4)
print("3x+4y =", 3 * x + 4 * y, " distance^2 =", x * x + y * y, " lambda =", 2 * x / 3, 2 * y / 4)
```
<!-- out:049-17 -->
```text
t =    3  xy =    21
t =    4  xy =    24
t =  9/2  xy =  99/4
t =    5  xy =    25
t = 11/2  xy =  99/4
t =    6  xy =    24
t =    7  xy =    21
weights: ['2/3', '1/6', '1/6']  variance of the weighted mean: 2/3
equal weights variance: 1
lambda = 2 w_i s_i: ['4/3', '4/3', '4/3']
3x+4y = 25  distance^2 = 25  lambda = 2 2
```

The first block is Problem 1: `xy` along `(t,10−t)` peaks at 25. The `weights` line is Problem 7: `2/3, 1/6, 1/6` with variance `2/3`, against 1 for equal weights; `2wᵢsᵢ` is `4/3` for every i, which is the multiplier. The last line is Problem 2: the point `(3,4)` is on the line, its squared distance is 25, and both ratios `2x/3` and `2y/4` give `λ=2`.

The machine-learning connection: averaging several noisy estimates of one gradient or one metric with weights proportional to inverse variance is this result. The less noisy estimate counts for more, by exactly this rule.

## Notebook

The companion notebook is [pq049_constraints_and_lagrange_multipliers.ipynb](../../../notebooks/prereq_steps/pq049_constraints_and_lagrange_multipliers.ipynb). It follows this lesson in order. Each code cell is preceded by what it does, a "Say it aloud" line and a "Predict first" prompt, and is followed by "What to notice". Values you can change are marked `# <- edit me`: the level of the line constraint, the coefficients of the linear objective on the circle, the target mean of the die, the old distribution, the rewards and the KL budget. The notebook draws this lesson's figures live from your numbers, adds a plot of mean reward against budget that you can change, and ends with five "Try it" exercises with worked answers that run. Its source of truth is the paired file `notebooks/prereq_steps/pq049_constraints_and_lagrange_multipliers.py`.

## Sources

Every URL below was opened on 2026-12-08, and the cited statement was read on the page.

**Primary sources**

1. OpenStax, *Calculus Volume 3*, section 4.8 "Lagrange Multipliers", <https://openstax.org/books/calculus-volume-3/pages/4-8-lagrange-multipliers>, accessed 2026-12-08. Theorem 4.20 states the one-constraint method for functions of two variables: if f restricted to the curve `g(x,y)=0` has a local extremum at a point where `∇g≠0`, "there is a number λ called a Lagrange multiplier, for which `∇f(x0,y0)=λ∇g(x0,y0)`". Supports the statement of the multiplier condition and the nonzero-gradient hypothesis used in every step-by-step part. The proofs in this lesson are the original text's own.
2. E. T. Jaynes, "Information Theory and Statistical Mechanics", *Physical Review* 106, 620 (published 15 May 1957), <https://journals.aps.org/pr/abstract/10.1103/PhysRev.106.620>, accessed 2026-12-08. The abstract speaks of "a type of statistical inference which is called the maximum-entropy estimate" and of "the maximum-entropy principle". Supports the name and the idea of choosing the maximum-entropy distribution under constraints ("Step by step: affine constraints", Ideas 3 and 4).
3. R. Rafailov, A. Sharma, E. Mitchell, S. Ermon, C. D. Manning, C. Finn, "Direct Preference Optimization: Your Language Model is Secretly a Reward Model", arXiv:2305.18290 (submitted 29 May 2023), <https://arxiv.org/abs/2305.18290>, full text <https://arxiv.org/html/2305.18290>, accessed 2026-12-08. Section 4, equation 4: "the optimal solution to the KL-constrained reward maximization objective in Eq. 3 takes the form" `π_r(y|x) = (1/Z(x)) π_ref(y|x) exp((1/β) r(x,y))`. Supports "Why a researcher cares" in the sphere part.
4. J. Schulman, S. Levine, P. Moritz, M. I. Jordan, P. Abbeel, "Trust Region Policy Optimization", arXiv:1502.05477 (submitted 19 February 2015), <https://arxiv.org/abs/1502.05477>, full text <https://ar5iv.labs.arxiv.org/html/1502.05477>, accessed 2026-12-08. Section 4, equation 12: "We therefore propose solving the following optimization problem to generate a policy update": maximize the objective subject to an average KL divergence of at most δ. Supports the trust-region pointer.
5. J. Peters, K. Mülling, Y. Altün, "Relative Entropy Policy Search", author-hosted full text <https://www.ias.informatik.tu-darmstadt.de/uploads/Team/JanPeters/Peters2010_REPS.pdf>, accessed 2026-12-08; bibliographic entry (AAAI 2010, pages 1607–1612) at <https://cs.utexas.edu/~shivaram/readings/b2hd-PetersMA2010.html>, accessed 2026-12-08. The abstract says "many of these problems may be addressed by constraining the information loss", and the body bounds "the loss of information measured using relative entropy" between the observed data distribution and the one generated by the new policy. An earlier instance of an update limited by a relative entropy (KL) bound. Not used for any formula in this lesson.
6. Python Software Foundation, "`math` — Mathematical functions", Python 3.13 documentation, <https://docs.python.org/3.13/library/math.html>, accessed 2026-12-08. `math.log`: "With one argument, return the natural logarithm of x (to base e)." Implementation note: "The current implementation will raise ValueError for invalid operations like sqrt(-1.0) or log(0.0)". Used in snippets 049-05, 049-06, 049-08 and for the error shown in 049-13.
7. Python Software Foundation, "`fractions` — Rational numbers", Python 3.13 documentation, <https://docs.python.org/3.13/library/fractions.html>, accessed 2026-12-08. "A Fraction instance can be constructed from a pair of rational numbers, from a single number, or from a string." Used in every snippet that builds a `Fraction`.
8. NumPy Developers, "`numpy.linalg.lstsq`", NumPy v2.5 Manual, <https://numpy.org/doc/stable/reference/generated/numpy.linalg.lstsq.html>, accessed 2026-12-08. "Return the least-squares solution to a linear matrix equation"; "x minimizes the Euclidean 2-norm ||b - ax||"; returns the solution, residuals, rank and singular values. Used in snippets 049-03, 049-11 and 049-16.
9. SymPy Development Team, "Solvers", SymPy 1.14.0 documentation, <https://docs.sympy.org/latest/modules/solvers/solvers.html>, accessed 2026-12-08. `solve(f, *symbols, **flags)`: "Algebraically solves equations and systems of equations"; `dict=True`: "Return list (perhaps empty) of solution mappings." Used in snippets 049-04 and 049-12.
10. NumPy Developers, "`numpy.linalg.svd`", NumPy v2.5 Manual, <https://numpy.org/doc/stable/reference/generated/numpy.linalg.svd.html>, checked in this repair on 2026-12-08. The compact factorization is explicitly conditioned on "full_matrices=False". The default full SVD returns square U and Vh; reconstructing this lesson's 2-by-4 matrix needs `U @ np.diag(S) @ Vh[:len(S), :]`. Keeping the full Vh also supplies the two nullspace rows used in snippet 049-16.
11. NumPy Developers, "`numpy.allclose`", NumPy v2.5 Manual, <https://numpy.org/doc/stable/reference/generated/numpy.allclose.html>, checked in this repair on 2026-12-08. "Returns True if two arrays are element-wise equal within a tolerance." The page gives the test `absolute(a - b) <= (atol + rtol * absolute(b))`, with defaults `rtol=1e-5` and `atol=1e-8`. Supports the numerical checks explained after snippets 049-11 and 049-16.

**Secondary sources to expand with**

- S. Boyd and L. Vandenberghe, *Convex Optimization*, Cambridge University Press; the book is offered as a PDF at <https://web.stanford.edu/~boyd/cvxbook/>. The standard text for constrained optimization beyond this lesson: duality, inequality constraints and the Karush–Kuhn–Tucker conditions that this lesson leaves unproved.
- I. Goodfellow, Y. Bengio, A. Courville, *Deep Learning*, chapter 4 "Numerical Computation", section 4.4 "Constrained Optimization", <https://www.deeplearningbook.org/contents/numerical.html>. A short treatment written for machine-learning readers; it introduces "the generalized Lagrangian" and the KKT approach for inequality constraints.
- J. Schulman, F. Wolski, P. Dhariwal, A. Radford, O. Klimov, "Proximal Policy Optimization Algorithms", arXiv:1707.06347, <https://arxiv.org/abs/1707.06347>. The successor to the trust-region method; its abstract describes methods that "have some of the benefits of trust region policy optimization (TRPO)". Read after Chapter 43.
- OpenStax, *Calculus Volume 3*, section 4.8 (primary source 1): more routine practice problems in two and three variables, with pictures of level curves touching constraint curves.

**Unverified**

- The official AAAI page for source 5 (<https://ojs.aaai.org/index.php/AAAI/article/view/7727>) refused automated access, so the year and page range rest on the bibliographic page cited above, and the full text on the author-hosted PDF.
- The end page of source 2 is not shown on the abstract page; only the start page 620 is cited.
- The statement in "A small investigation" that `V′(c)=λ` in general is not proved in this course. It is presented as a measured result for two problems with closed forms, with a first-order sketch of the reason.

[Previous lesson](048_convexity_smoothness_and_gradient_descent.md) · [Next lesson](050_differential_equations_and_euler_error.md) · [Course map](../../COURSE_MAP.md)
