# 045 Multivariable derivatives gradients and Jacobians

<!-- steps-layer: 2026-12-08 -->

This lesson has a step-by-step layer added on 2026-12-08. The original text is unchanged. Each section is followed by a "Step by step" part that slows it down: how to say each formula, how to think about it, the arithmetic by hand with no step skipped, the same thing in Python line by line, and a picture. Run every snippet yourself. Each snippet is a complete program: paste it into a new file, run it, and compare your output with the output printed under it. This lesson and the next one (046) are the mathematics of backpropagation, so the pace here is slow on purpose.

## Prerequisites

Complete lessons 021–030 on linear algebra and 037–044 on calculus. You need Euclidean norms, dot products, linear maps, single-variable derivatives, the mean-value theorem, and local remainder notation. This lesson treats vectors as columns when a matrix acts on a perturbation. Dataset rows in an implementation are a separate storage convention.

## Learning goals

Distinguish partial derivatives, directional derivatives, and a total derivative. Read a Jacobian as a linear map with an input and output shape. Derive gradients of small objectives, explain steepest local change, and recognize examples where coordinate derivatives exist but fail to describe the function's behavior.

## Inputs can change in several directions

A scalar function f:ℝⁿ→ℝ takes n coordinates and produces one value. An example is `f(x,y)=x²y+3y`. A vector-valued function F:ℝⁿ→ℝᵐ produces m outputs. Temperature as a function of location and a model's collection of predictions are different examples of such maps; their units and domains must still be stated.

We work near a point a inside an **open** domain: some ball `{x:‖x−a‖<ρ}` lies entirely in the allowed domain for a positive radius ρ. This allows sufficiently small perturbations in any direction. Boundaries and constrained directions require additional care; a formula valid inside the domain does not automatically define a two-sided derivative on its boundary.

For vector input h, the Euclidean norm `‖h‖=sqrt(Σ_j h_j²)` measures the perturbation's length in the selected coordinates. Saying h→0 means ‖h‖→0 through all allowed directions, not just along coordinate axes. A multivariable limit is one claim about every sufficiently nearby point.

### Step by step: inputs can change in several directions

This part takes the section above one idea at a time: what a function of two inputs is, how to evaluate one, what "near a point" means when there is more than one input, and how to measure the size of a change that has several components.

#### Idea 1: a function with two inputs and one output

**Say it aloud.** Read `f:ℝⁿ→ℝ` symbol by symbol as "f, from R n to R". By meaning: "f is a rule that takes a list of n real numbers and returns one real number." Read `f(x,y)=x²y+3y` as "f of x and y equals x squared times y, plus three y". By meaning: "to get the output, square the first input, multiply by the second input, then add three times the second input." Read `F:ℝⁿ→ℝᵐ` as "capital F, from R n to R m": n numbers in, m numbers out. Do not read `x²y` as "x to the power two y"; the exponent is 2 only, and `y` is a separate factor.

**How to think about it.** Ask these questions in order.

1. *What kind of object is this?* `f` is a function. `f(2,1)` is a number. Keep the two apart: the function is the rule, and `f(2,1)` is one output of the rule.
2. *What are its inputs?* An ordered pair `(x, y)`. Order matters: `f(2,1)` and `f(1,2)` are different questions.
3. *What is the output?* One real number. A function with one output number is called a **scalar function** ("scalar" means a single number, as in lesson 021).
4. *What is fixed and what varies?* The rule is fixed. The inputs vary. In single-variable calculus (lessons 037 to 044) there was one input to vary. Now there are two, and they can vary separately or together. That one fact is the whole reason this lesson exists.
5. *What is the smallest example?* `f(x,y)=x+y`. Two inputs, one output.
6. *What is it not saying?* It does not say `x` and `y` are related to each other. They are **independent inputs**: you may choose each one freely.

**By hand, every step.** Evaluate `f(x,y)=x²y+3y` at the input `(2,1)`.

1. Substitute `x=2` and `y=1`: `f(2,1) = 2²·1 + 3·1`. (Substitution: replace each letter by its value.)
2. Compute the power first: `2² = 4`. So `f(2,1) = 4·1 + 3·1`. (Order of operations: powers before products.)
3. Compute the first product: `4·1 = 4`. (Multiplication.)
4. Compute the second product: `3·1 = 3`. (Multiplication.)
5. Add: `4 + 3 = 7`. So `f(2,1) = 7`. (Addition.)

Now swap the inputs, to see that order matters. `f(1,2) = 1²·2 + 3·2 = 2 + 6 = 8`. The outputs differ: `7 ≠ 8`.

Check by a different route. Factor the formula first: `x²y+3y = y(x²+3)` (distributive law, read from right to left). Then `f(2,1) = 1·(4+3) = 7`. The check agrees.

**Say it aloud.** A function with several outputs is written with a capital letter and its outputs are listed in parentheses: `F(x,y)=(x²+y, xy, x−2y)`. Say: "capital F of x and y is the triple: x squared plus y; x times y; x minus two y." It has two inputs and three outputs, so `F:ℝ²→ℝ³`. Each output on its own is a scalar function. They are called the **components** of F and written `F₁, F₂, F₃` ("F one, F two, F three").

#### Idea 2: "near a point" and the open ball

**Say it aloud.** Read `{x : ‖x−a‖<ρ}` as "the set of all x such that the norm of x minus a is less than rho". By meaning: "every point whose distance from a is less than rho." The Greek letter ρ ("rho") is a positive radius. In two dimensions this set is a disc without its edge; the general word is **open ball**.

**How to think about it.**

1. *What kind of object is `a`?* A point: a fixed list of input values, for example `a=(2,1)`. It is the place where the derivative will be taken.
2. *What kind of object is the ball?* A set of points. It is the "room to move" around `a`.
3. *Why is the room needed?* A derivative compares `f(a)` with `f` at nearby points. If some nearby points are not allowed inputs, the comparison cannot be made in those directions.
4. *What would break it?* A point on the edge of the domain. Take `f(x,y)=sqrt(x)+y`, whose domain needs `x≥0`. At `a=(0,1)` every ball around `a` contains points with negative `x`, where `f` is not defined. So no ball around `a` lies inside the domain, and `a` is not an interior point.
5. *What is it not saying?* It does not say the ball is large. Any positive radius will do, even `ρ=0.000001`.

#### Idea 3: the size of a change, and what `h→0` means

A **perturbation** is a small change added to the input. It is written `h` and it has one component for each input: `h=(h₁,h₂)`. The changed input is `a+h`, added component by component (lesson 021).

**Say it aloud.** Read `‖h‖=sqrt(Σ_j h_j²)` as "the norm of h equals the square root of the sum over j of h sub j squared". By meaning: "the straight-line length of the change: square every component, add the squares, take the square root." This is the Euclidean norm from lesson 022. Read `h→0` as "h tends to the zero vector". By meaning: "the length of h shrinks toward zero, and h may arrive from any direction and along any path."

**How to think about it.**

1. *What kind of object is `h`?* A vector with the same number of components as the input.
2. *What kind of object is `‖h‖`?* One nonnegative number.
3. *What is the new difficulty?* On a number line a change can come from the left or from the right: two directions. In a plane a change can come from infinitely many directions, and along curved paths too. A limit as `h→0` is one claim about all of them at once.
4. *What is it not saying?* `h→0` does not mean "let `h₁→0` with `h₂=0`, then let `h₂→0` with `h₁=0`". Those are only the two axis directions. A later section of this lesson shows a function that behaves well along both axes and badly along the diagonal.

**By hand, every step.** Find the length of `h=(1/100, −1/50)`.

1. Square the first component: `(1/100)² = 1/10000`. (Square of a fraction: square the numerator and the denominator.)
2. Square the second component: `(−1/50)² = 1/2500`. (A negative number squared is positive.)
3. Write both with the denominator 10000: `1/2500 = 4/10000`. (Equivalent fractions: multiply numerator and denominator by 4.)
4. Add: `1/10000 + 4/10000 = 5/10000`. (Same denominators: add the numerators.)
5. Take the square root: `sqrt(5/10000) = sqrt(5)/100`. (Square root of a quotient; `sqrt(10000)=100`.)
6. Approximate: `sqrt(5) ≈ 2.236`, so `‖h‖ ≈ 0.02236`.

Check by a different route. The length must be at least as large as the largest single component in absolute value, `1/50 = 0.02`, and at most the sum of the absolute values, `0.01+0.02 = 0.03`. The value `0.02236` lies between `0.02` and `0.03`. The check agrees.

**In Python, line by line.** The snippet evaluates `f`, shows that input order matters, measures a perturbation, and tests whether changed inputs stay inside a ball. It uses plain Python and the standard `math` module only.

<!-- run:045-01 -->
```python
import math

def f(x, y):
    return x * x * y + 3 * y

print("f(2, 1) =", f(2, 1))
print("f(1, 2) =", f(1, 2))

a = (2.0, 1.0)
h = (1 / 100, -1 / 50)
length = math.sqrt(h[0] ** 2 + h[1] ** 2)
print("length of h =", round(length, 5))

moved = (a[0] + h[0], a[1] + h[1])
print("a + h =", moved)
print("f(a + h) =", round(f(moved[0], moved[1]), 6))

rho = 0.05
for name, change in [("east", (0.03, 0.0)), ("north", (0.0, 0.03)),
                     ("north-east", (0.03, 0.03)), ("south-west", (-0.04, -0.04))]:
    size = math.hypot(change[0], change[1])
    print(f"{name:11s} size {size:.4f}  inside the ball of radius {rho}: {size < rho}")
```
<!-- out:045-01 -->
```text
f(2, 1) = 7
f(1, 2) = 8
length of h = 0.02236
a + h = (2.01, 0.98)
f(a + h) = 6.899298
east        size 0.0300  inside the ball of radius 0.05: True
north       size 0.0300  inside the ball of radius 0.05: True
north-east  size 0.0424  inside the ball of radius 0.05: True
south-west  size 0.0566  inside the ball of radius 0.05: False
```

- `import math` loads the standard mathematics module. Say: "import math."
- `def f(x, y):` starts a function with two parameters. `return x * x * y + 3 * y` computes the formula. `x * x` is `x²`; Python has no implied multiplication, so every `*` is written. Say: "define f of x and y; return x times x times y plus three times y."
- `print("f(2, 1) =", f(2, 1))` calls the function with `x=2`, `y=1` and prints `7`. The next line swaps the arguments and prints `8`.
- `a = (2.0, 1.0)` binds the name `a` to a tuple of two floats: the base point. `h = (1 / 100, -1 / 50)` is the perturbation; the divisions make floats `0.01` and `-0.02`.
- `length = math.sqrt(h[0] ** 2 + h[1] ** 2)` is the norm written out: `h[0]` is the first component (Python counts from zero), `** 2` squares it. Say: "length is the square root of h zero squared plus h one squared."
- `moved = (a[0] + h[0], a[1] + h[1])` adds component by component. A tuple does not add like a vector: `a + h` on two tuples would glue them into one tuple of four numbers, so the sum is written out.
- `rho = 0.05` is the radius. The loop takes four named changes. `math.hypot(p, q)` returns `sqrt(p² + q²)`, the same norm in one call. `size < rho` is a comparison; it produces `True` or `False`.

What to notice in the output: "east" and "north" are inside the ball, and "north-east", built from the same two component sizes, is `0.0424` long and still inside. "South-west" has components of size `0.04`, each less than the radius, yet its length `0.0566` is outside. A change is inside the ball when its length is small, not when each component is small.

**Picture.** Look first at the black dot: it is the base point `a=(2,1)`. The horizontal axis is the first input `x` and the vertical axis is the second input `y`. The curved lines are **contour lines**: each one joins the inputs where `f` has one fixed output value, printed on the line, in the way a hiking map joins points of equal height. The dashed circle is the edge of a ball around `a`. The arrows are eight perturbations of equal length in eight directions. Conclude two things. First, there are many ways to leave `a`, not two. Second, the output changes by different amounts in different directions: some arrows cross several contour lines and some cross almost none.

![Contour map of f(x,y)=x²y+3y with the point (2,1), a dashed circle around it, and eight arrows of equal length leaving the point in eight directions](../../figures/045_ball_and_directions.png)

**Common mistake.** Treating "each component is small" as "the change is small". The snippet above shows the wrong move: the south-west change has both components under the radius `0.05`, and its length `0.0566` is over it. The repair is to compute the norm and compare that one number with the radius. In `n` dimensions the gap grows: a change with every component equal to `c` has length `|c|·sqrt(n)`: squaring and adding gives `sqrt(nc²) = sqrt(n)·|c|`. The absolute value matters when `c` is negative; for `n=2`, `c=−1`, the length is `sqrt(2)`, not `−sqrt(2)`. So with a million parameters a change of `0.001` in each one has length `1`.

**Why a researcher cares.** A neural network's loss is a scalar function of all its parameters: millions of inputs, one output. Every statement in this lesson about `f(x,y)` is a statement about that loss with `n=2` in place of `n` in the millions. The small Transformer in [code/09_transformer_numpy_backprop.py](../../../code/09_transformer_numpy_backprop.py) holds its inputs in the `params` dictionaries of its modules, and its one output is the number returned by `SoftmaxCrossEntropy.forward` (line 361). [Chapter 15, section 15.1](../../../tutorial/15_backprop_by_hand.md) states the plan: one scalar loss, and one derivative for every parameter. If you forget that parameters can change together, you will trust a result that was tested one parameter at a time and be surprised when a joint change behaves differently.

## Partial derivatives change one coordinate at a time

The **partial derivative** with respect to coordinate j is the ordinary derivative of the one-variable restriction obtained by fixing all the other coordinates:

```text
∂f/∂x_j(a) = lim_{t→0} [f(a+t e_j)−f(a)]/t,
```

where e_j is the j-th coordinate unit vector. Read ∂ as “partial.” The other coordinates are held fixed, not set to zero unless the chosen point actually gives them zero values.

For `f(x,y)=x²y+3y`, holding y constant gives `∂f/∂x=2xy`; holding x constant gives `∂f/∂y=x²+3`. At (2,1), these are four and seven. They describe two separate directional experiments. Both are slopes of the same scalar objective, with units of objective per corresponding input unit.

For F with components F₁,...,F_m, collect the coordinate partials into the **Jacobian matrix**:

```text
J_F(a)_{ij} = ∂F_i/∂x_j(a),       shape m-by-n.
```

An output index selects a row; an input index selects a column. This arrangement makes `J_F(a)h` an m-component output perturbation when h has n components. A transposed array may store related numbers, but it represents a different map unless the convention changes explicitly.

### Step by step: partial derivatives and the Jacobian

This part takes the section above one idea at a time: cutting a two-input function down to a one-input function (a slice), the partial derivative as the slope of that slice, the partial derivative from the limit definition, the two general formulas, and then the Jacobian matrix built one entry at a time and checked one column at a time.

#### Idea 1: a slice turns a two-input function into a one-input function

A **slice** (the original text says "one-variable restriction") is what you get when you fix every input except one. The result is an ordinary function of one variable, and lessons 039 to 041 already taught how to differentiate those.

**Say it aloud.** "Hold y at one and let x vary." "Hold x at two and let y vary." Each sentence names one slice of `f` through the point `(2,1)`.

**How to think about it.**

1. *What kind of object is a slice?* A function of one variable. It has a graph you can draw on paper.
2. *What is fixed and what varies?* In the x-slice, `y` is fixed at its value at the point (here 1) and `x` varies. In the y-slice, `x` is fixed at 2 and `y` varies.
3. *How many slices pass through one point?* For two inputs, two coordinate slices: one for each input.
4. *What is it not saying?* Fixing `y` at 1 does not mean `y` is 1 everywhere. It is a choice made for this one experiment at this one point.

**By hand, every step.** Find both slices of `f(x,y)=x²y+3y` through `(2,1)`.

The x-slice: fix `y=1`.

1. Substitute `y=1` and leave `x` as a letter: `f(x,1) = x²·1 + 3·1`. (Substitution.)
2. Multiply: `x²·1 = x²` and `3·1 = 3`. So `f(x,1) = x²+3`. (Multiplying by one.)
3. Name the slice: `p(x) = x²+3`. It is a parabola.
4. Its value at `x=2` is `p(2) = 4+3 = 7`, the same as `f(2,1)`. (The slice passes through the point.)

The y-slice: fix `x=2`.

1. Substitute `x=2` and leave `y` as a letter: `f(2,y) = 2²·y + 3y`. (Substitution.)
2. Compute the power: `2²=4`. So `f(2,y) = 4y+3y`. (Powers first.)
3. Collect like terms: `4y+3y = 7y`. (Distributive law: `(4+3)y`.)
4. Name the slice: `q(y) = 7y`. It is a straight line through the origin.
5. Its value at `y=1` is `q(1) = 7`, again the same as `f(2,1)`.

#### Idea 2: the partial derivative is the slope of the slice

**Say it aloud.** Read `∂f/∂x` as "partial f, partial x" or "the partial derivative of f with respect to x". The symbol `∂` is a rounded d; say "partial", not "dee". By meaning: "how fast the output changes per unit of x, when x alone moves and every other input is held where it is." Read `∂f/∂x_j(a)` as "the partial derivative of f with respect to x sub j, evaluated at the point a". Read `e_j` as "e sub j": the vector with a one in position `j` and zeros elsewhere, so `e₁=(1,0)` and `e₂=(0,1)` when there are two inputs. Then `a+t e_j` is "the point a with t added to coordinate j and nothing added to the others".

When naming a **partial derivative**, say which input varies. There are as many partial derivatives as inputs. Later, "the derivative of f" means the **total derivative**: one linear map that handles changes in all inputs together. That phrase does not select a single input.

**How to think about it.**

1. *What kind of object is `∂f/∂x(a)`?* A number: a slope.
2. *What are its units?* Units of output per unit of that one input. If `f` is a loss and `x` is a weight, the units are "loss per unit of weight".
3. *What is fixed and what varies?* Every input except `x_j` is fixed at its value in `a`. The step `t` varies and shrinks to zero.
4. *What would break it?* The limit may fail to exist, as for `|x|` at zero in lesson 039.
5. *What is it not saying?* It says nothing about what happens when two inputs change together. That needs the total derivative of the next section.

**By hand, every step.** Compute `∂f/∂x(2,1)` from the limit definition, for `f(x,y)=x²y+3y`.

1. Write the definition with `a=(2,1)` and `e₁=(1,0)`: `∂f/∂x(2,1) = lim_{t→0} [f(2+t,1) − f(2,1)]/t`. (Definition; adding `t e₁` changes only the first coordinate.)
2. Evaluate `f(2+t,1) = (2+t)²·1 + 3·1`. (Substitution.)
3. Expand the square: `(2+t)² = 4 + 4t + t²`. (Square of a sum: `(u+v)² = u²+2uv+v²`.)
4. So `f(2+t,1) = 4 + 4t + t² + 3 = 7 + 4t + t²`. (Addition.)
5. Subtract `f(2,1)=7`: `f(2+t,1) − f(2,1) = 4t + t²`. (Subtraction.)
6. Divide by `t`, which is not zero inside a limit: `(4t+t²)/t = 4 + t`. (Divide each term by the nonzero number `t`.)
7. Let `t→0`: `4+t → 4`. (Limit of a sum; the limit of `t` is 0.)

So `∂f/∂x(2,1) = 4`.

Compute `∂f/∂y(2,1)` the same way.

1. Definition with `e₂=(0,1)`: `∂f/∂y(2,1) = lim_{t→0} [f(2,1+t) − f(2,1)]/t`.
2. Evaluate `f(2,1+t) = 2²·(1+t) + 3·(1+t)`. (Substitution.)
3. Powers first: `4·(1+t) + 3·(1+t)`.
4. Distribute: `4+4t+3+3t = 7+7t`. (Distributive law, then collect like terms.)
5. Subtract 7: `7t`.
6. Divide by nonzero `t`: `7`.
7. Let `t→0`: the quotient is the constant 7, so the limit is 7.

So `∂f/∂y(2,1) = 7`.

Check by a different route: use the slices of Idea 1 and the derivative rules of lesson 040. The x-slice is `p(x)=x²+3`, so `p′(x)=2x` and `p′(2)=4`. The y-slice is `q(y)=7y`, so `q′(y)=7`. Both agree.

Now the general symbols, valid at every point and not only at `(2,1)`.

1. For `∂f/∂x`, treat `y` as a constant number. In `x²y`, the factor `y` is a constant multiplier, so the derivative is `y·(2x) = 2xy`. (Constant-multiple rule and power rule.)
2. The term `3y` contains no `x`. It is a constant in this experiment, so its derivative is 0. (Derivative of a constant.)
3. Add: `∂f/∂x = 2xy`. At `(2,1)`: `2·2·1 = 4`. It matches.
4. For `∂f/∂y`, treat `x` as a constant number. In `x²y`, the factor `x²` is a constant multiplier of `y`, so the derivative is `x²·1 = x²`. (Constant-multiple rule; derivative of `y` with respect to `y` is 1.)
5. The term `3y` has derivative 3.
6. Add: `∂f/∂y = x²+3`. At `(2,1)`: `4+3 = 7`. It matches.

**In Python, line by line.** The snippet computes the difference quotient of the definition for smaller and smaller `t`, with exact fractions, so every printed value is exact and there is no rounding to explain away.

<!-- run:045-02 -->
```python
from fractions import Fraction

def f(x, y):
    return x * x * y + 3 * y

a_x, a_y = Fraction(2), Fraction(1)
base = f(a_x, a_y)
print("f(2, 1) =", base)

print("t         quotient in x      quotient in y")
for k in range(5):
    t = Fraction(1, 10 ** k)
    in_x = (f(a_x + t, a_y) - base) / t
    in_y = (f(a_x, a_y + t) - base) / t
    print(f"{str(t):9s} {str(in_x):18s} {str(in_y)}")

t = Fraction(-1, 1000)
print("negative t:", (f(a_x + t, a_y) - base) / t, (f(a_x, a_y + t) - base) / t)
```
<!-- out:045-02 -->
```text
f(2, 1) = 7
t         quotient in x      quotient in y
1         5                  7
1/10      41/10              7
1/100     401/100            7
1/1000    4001/1000          7
1/10000   40001/10000        7
negative t: 3999/1000 7
```

- `from fractions import Fraction` loads exact rational numbers (lesson 004 used them).
- `def f(x, y)` is the same function as before. It works on fractions without change, because `*` and `+` are defined for `Fraction`.
- `a_x, a_y = Fraction(2), Fraction(1)` binds two names in one statement: the coordinates of the base point, as exact fractions. `base = f(a_x, a_y)` holds `7`.
- `for k in range(5):` runs with `k = 0, 1, 2, 3, 4`. `t = Fraction(1, 10 ** k)` is `1`, `1/10`, `1/100`, `1/1000`, `1/10000`.
- `in_x = (f(a_x + t, a_y) - base) / t` is the difference quotient with only `x` moved. Say: "f at x plus t, same y, minus the base value, all divided by t."
- `in_y = (f(a_x, a_y + t) - base) / t` moves only `y`.
- `str(t)` turns the fraction into text such as `1/10`, and `:9s` pads it to nine characters so the columns line up.
- The last two lines repeat the experiment with a negative step.

What to notice: the x-quotient is exactly `4 + t` at every row (`5`, `41/10`, `401/100`, and so on), as step 6 of the hand derivation says, and it approaches 4. With `t = −1/1000` it is `3999/1000`, which is `4 + t` again: the limit is two-sided. The y-quotient is exactly 7 at every `t`, because the y-slice is a straight line and a straight line has the same slope over every interval.

**Picture.** Look first at the left panel. It is the contour map of `f` again, with the point `(2,1)`. The solid horizontal line through the point is the x-slice (`y` held at 1). The dashed vertical line is the y-slice (`x` held at 2). Now look at the middle panel: it is the graph of the x-slice alone, `p(x)=x²+3`, with its tangent line at `x=2`. The tangent's slope, 4, is `∂f/∂x(2,1)`. The right panel is the y-slice alone, `q(y)=7y`; its slope, 7, is `∂f/∂y(2,1)`. Conclude that a partial derivative is an ordinary single-variable derivative. The only new skill is choosing which slice to cut.

![Left: contour map of f with a horizontal and a vertical line through (2,1). Middle: the parabola x²+3 with its tangent of slope 4 at x=2. Right: the line 7y with slope 7 at y=1](../../figures/045_slices.png)

**Moving picture.** [Two slopes, one plane, one arrow: the gradient](../../viz/pages/045_surface_gradient.html) draws the same `f(x,y)=x²y+3y` as a surface in three dimensions that you can turn by dragging. It shows the two slices through `(2,1)` as cuts of the surface, their tangents with slopes 4 and 7, the tangent plane that the two tangents span, and the arrow `(4,7)` on the floor. Then the point moves and the slopes change with it. Open the file in a browser (double-click it). The picture is drawn with the three.js library, which the page loads from the internet the first time unless `prereq/viz/vendor/three.min.js` exists; see [the README of the moving pictures](../../viz/README.md). Find both slices by hand, as above, before you open it.

**Common mistake.** Setting the other input to zero instead of holding it at its value. The original text warns: "held fixed, not set to zero". Here is what the wrong move produces.

<!-- run:045-03 -->
```python
from fractions import Fraction

def f(x, y):
    return x * x * y + 3 * y

t = Fraction(1, 1000)
right = (f(2 + t, Fraction(1)) - f(2, Fraction(1))) / t
wrong = (f(2 + t, Fraction(0)) - f(2, Fraction(0))) / t
print("y held at its value 1:", right)
print("y set to 0 by mistake:", wrong)
print("the formula 2xy at (2, 1):", 2 * 2 * 1)
print("the formula 2xy at (2, 0):", 2 * 2 * 0)
```
<!-- out:045-03 -->
```text
y held at its value 1: 4001/1000
y set to 0 by mistake: 0
the formula 2xy at (2, 1): 4
the formula 2xy at (2, 0): 0
```

The mistaken quotient is 0, not about 4. No error message appears; the program runs and prints a wrong slope. You notice it by asking, "at which point did I evaluate?" The mistaken line computed the partial derivative at `(2,0)`, a different point, where `2xy` is 0. The repair: every input that does not move keeps the value it has at the point `a`.

#### Idea 3: the Jacobian matrix, one entry at a time

When a function has several outputs, each output has a partial derivative with respect to each input. The **Jacobian matrix** is the table that holds all of them.

**Say it aloud.** Read `J_F(a)_{ij} = ∂F_i/∂x_j(a)` as "the i j entry of the Jacobian of F at a equals the partial derivative of F sub i with respect to x sub j, at a". By meaning: "row i, column j holds how fast output number i changes per unit of input number j." The name is said "ja-KOH-bee-an" (after the mathematician Jacobi). The shape rule in four words: **outputs by inputs**. A function with `m` outputs and `n` inputs has an `m`-by-`n` Jacobian: `m` rows and `n` columns.

**How to think about it.**

1. *What kind of object is it?* A matrix of numbers once a point `a` is chosen. Before a point is chosen, each entry is a formula.
2. *What does the row index mean?* Which output. Row 1 is about `F₁`.
3. *What does the column index mean?* Which input. Column 1 holds every output's response to the first input.
4. *How do I remember "outputs by inputs"?* The Jacobian will multiply an input change `h` (with `n` components) and must return an output change (with `m` components). Lesson 023: an `m`-by-`n` matrix times an `n`-vector gives an `m`-vector. The number of columns must equal the number of inputs for the product to exist.
5. *What is the smallest example?* One input and one output: a 1-by-1 Jacobian, which is the ordinary derivative `f′(a)`.
6. *What is it not saying?* A table of partial derivatives is not yet a guarantee that `J h` predicts the output change well. That guarantee is the next section's subject.

**By hand, every step.** Let `P(x,y,z) = (xy+z, yz²)`. It has three inputs and two outputs, so `P:ℝ³→ℝ²` and its Jacobian is 2-by-3: two rows (outputs), three columns (inputs). Write the components as `P₁ = xy+z` and `P₂ = yz²`. Fill the six entries one at a time.

Row 1 (the output `P₁ = xy+z`):

1. Entry (1,1), `∂P₁/∂x`: hold `y` and `z`. In `xy`, `y` is a constant multiplier of `x`, so the derivative is `y`. The term `z` has no `x`, derivative 0. Entry: `y`.
2. Entry (1,2), `∂P₁/∂y`: hold `x` and `z`. In `xy`, `x` is a constant multiplier of `y`, derivative `x`. The term `z` gives 0. Entry: `x`.
3. Entry (1,3), `∂P₁/∂z`: hold `x` and `y`. The term `xy` has no `z`, derivative 0. The term `z` has derivative 1. Entry: `1`.

Row 2 (the output `P₂ = yz²`):

4. Entry (2,1), `∂P₂/∂x`: `yz²` contains no `x` at all. Entry: `0`. (Here `P₂` is independent of `x`. In general, a zero Jacobian entry means zero first-order response at the evaluation point. It does not rule out higher-order changes.)
5. Entry (2,2), `∂P₂/∂y`: hold `z`. `z²` is a constant multiplier of `y`, derivative `z²`. Entry: `z²`.
6. Entry (2,3), `∂P₂/∂z`: hold `y`. `y` is a constant multiplier of `z²`, and the power rule gives `2z`. Entry: `2yz`.

For example, at `(2,3,0)` this last entry is `2·3·0 = 0`. Yet changing `z` from 0 to `t` changes `P₂` by `3t²`. The zero entry misses that quadratic change; it does not mean that `P₂` is independent of `z`.

Assemble, rows for outputs and columns for inputs:

```text
                 x     y     z        <- inputs (columns)
J_P(x,y,z) = [   y     x     1  ]     <- output P₁ (row 1)
             [   0     z²   2yz ]     <- output P₂ (row 2)
```

Evaluate at the point `a=(2,3,1)`.

7. Row 1: `y=3`, `x=2`, `1`. So `[3, 2, 1]`.
8. Row 2: `0`, `z²=1`, `2yz = 2·3·1 = 6`. So `[0, 1, 6]`.

```text
J_P(2,3,1) = [ 3  2  1 ]
             [ 0  1  6 ]
```

Check by a different route: nudge one input at a time and see how both outputs move. Each nudge gives one **column**.

- Base value: `P(2,3,1) = (2·3+1, 3·1²) = (7, 3)`.
- Nudge `x` by `t`: `P(2+t,3,1) = ((2+t)·3+1, 3·1) = (7+3t, 3)`. Change: `(3t, 0)`. Divide by `t`: `(3, 0)`. That is column 1.
- Nudge `y` by `t`: `P(2,3+t,1) = (2(3+t)+1, (3+t)·1) = (7+2t, 3+t)`. Change: `(2t, t)`. Divide by `t`: `(2, 1)`. That is column 2.
- Nudge `z` by `t`: `P(2,3,1+t) = (6+1+t, 3(1+t)²) = (7+t, 3+6t+3t²)`. Change: `(t, 6t+3t²)`. Divide by `t`: `(1, 6+3t)`. As `t→0` this tends to `(1, 6)`. That is column 3.

All three columns agree with the table. Notice the pattern: **one nudged input fills one whole column**, and the leftover `3t` in the last column is the part that vanishes in the limit.

**In Python, line by line.** The snippet does that column-by-column check. First with plain Python and exact fractions, then with NumPy and floating-point numbers, so you can see what changes between the two.

<!-- run:045-04 -->
```python
from fractions import Fraction
import numpy as np

def P(x, y, z):
    return (x * y + z, y * z * z)

a = [Fraction(2), Fraction(3), Fraction(1)]
base = P(*a)
print("P(a) =", [str(v) for v in base])

t = Fraction(1, 1000)
columns = []
for j in range(3):
    moved = list(a)
    moved[j] = moved[j] + t
    changed = P(*moved)
    column = [(new - old) / t for new, old in zip(changed, base)]
    columns.append(column)
    print(f"nudge input {j + 1}: column {j + 1} =", [str(v) for v in column])

rows = [[str(columns[j][i]) for j in range(3)] for i in range(2)]
print("as rows (outputs) by columns (inputs):")
for row in rows:
    print("  ", row)

def P_array(v):
    x, y, z = v
    return np.array([x * y + z, y * z * z])

def numerical_jacobian(func, point, step=1e-6):
    point = np.asarray(point, dtype=float)
    out = func(point)
    J = np.zeros((out.size, point.size))
    for j in range(point.size):
        plus = point.copy()
        minus = point.copy()
        plus[j] += step
        minus[j] -= step
        J[:, j] = (func(plus) - func(minus)) / (2 * step)
    return J

J_numeric = numerical_jacobian(P_array, [2.0, 3.0, 1.0])
J_formula = np.array([[3.0, 2.0, 1.0], [0.0, 1.0, 6.0]])
print("shape:", J_numeric.shape)
print(np.round(J_numeric, 6))
print("largest difference from the formula:", f"{np.max(np.abs(J_numeric - J_formula)):.1e}")
```
<!-- out:045-04 -->
```text
P(a) = ['7', '3']
nudge input 1: column 1 = ['3', '0']
nudge input 2: column 2 = ['2', '1']
nudge input 3: column 3 = ['1', '6003/1000']
as rows (outputs) by columns (inputs):
   ['3', '2', '1']
   ['0', '1', '6003/1000']
shape: (2, 3)
[[3. 2. 1.]
 [0. 1. 6.]]
largest difference from the formula: 2.8e-10
```

The plain-Python half:

- `def P(x, y, z)` returns a tuple of the two outputs.
- `a = [Fraction(2), Fraction(3), Fraction(1)]` is the point as a list of exact fractions. `P(*a)` unpacks the list into the three arguments; the star means "spread this list out".
- `for j in range(3):` visits the inputs in turn: `j = 0, 1, 2`. Python counts from zero, so "input `j+1`" is printed.
- `moved = list(a)` makes a new list with the same entries, so changing `moved` does not change `a`. `moved[j] = moved[j] + t` nudges one input.
- `column = [(new - old) / t for new, old in zip(changed, base)]` pairs each changed output with its base output, subtracts, and divides by `t`. One nudge produces two numbers: one whole column.
- `rows = [[... for j in range(3)] for i in range(2)]` rearranges the three columns into two rows for printing. The outer loop runs over outputs `i`, the inner over inputs `j`.

The NumPy half:

- `P_array(v)` is the same function, taking one array and returning one array.
- `numerical_jacobian(func, point, step=1e-6)` is general. `out.size` is the number of outputs `m`; `point.size` is the number of inputs `n`. `np.zeros((out.size, point.size))` creates the empty table with shape **outputs by inputs**.
- `plus[j] += step` and `minus[j] -= step` move input `j` up and down. The quotient `(func(plus) - func(minus)) / (2 * step)` is the **central difference** from lesson 040: it uses a step on both sides of the point. If each one-variable slice has three continuous derivatives near the point, its **truncation error** (the error with exact arithmetic) is bounded by a constant times `step²`. Floating-point rounding adds a separate error. Here every slice of `P` is at most quadratic, so the central difference has zero truncation error: the quadratic terms cancel in the subtraction. The printed mismatch comes from floating-point arithmetic.
- `J[:, j] = ...` writes into column `j`. The colon means "every row". Say: "all rows, column j."

Why the smoothness condition matters: take `q(x)=x|x|`. Its derivative is `2|x|`, including the value 0 at the origin, so the derivative is continuous. For `t>0`, the central quotient at zero is `[t²−(−t²)]/(2t) = t`. Its error is `1/10` at `t=1/10` and `1/100` at `t=1/100`: a tenfold reduction, not a hundredfold one. A continuous first derivative alone does not give the quadratic error bound.

What to notice: with exact fractions and a one-sided step, column 3 comes out as `6003/1000`, which is the `6+3t` of the hand calculation with `t=1/1000`. The other entries are exact because those outputs are straight lines in the nudged input. The NumPy version with a two-sided step agrees with the formula to nine decimal places (the largest difference printed is about 3 parts in ten billion). The printed shape is `(2, 3)`: two outputs, three inputs.

**Picture.** Look first at the grid in the middle: it is the Jacobian `J_P(2,3,1)` drawn as a table, one cell per entry. The labels on the left name the outputs (rows). The labels on top name the inputs (columns). Each column has its own hatch pattern and a caption below it saying which single nudge produces that column. Conclude: to fill the table by experiment you need as many nudges as there are inputs, and each nudge fills one column from top to bottom.

![A two-row, three-column grid holding 3, 2, 1 in the first row and 0, 1, 6 in the second, rows labelled by outputs P1 and P2, columns labelled by inputs x, y, z, each column captioned with the nudge that produces it](../../figures/045_jacobian_grid.png)

**Common mistake.** Storing the table the other way round (inputs by outputs) and then multiplying by an input change. NumPy refuses, and the message names the mismatched sizes.

<!-- run:045-05 -->
```python
import numpy as np

J = np.array([[3.0, 2.0, 1.0], [0.0, 1.0, 6.0]])
h = np.array([0.1, 0.0, -0.1])
print("J has shape", J.shape, "and h has shape", h.shape)
print("J @ h =", J @ h)

J_wrong = J.T
print("the transposed table has shape", J_wrong.shape)
try:
    print(J_wrong @ h)
except ValueError as e:
    print(type(e).__name__ + ":", e)

h2 = np.array([1.0, 2.0])
print("the transposed table accepts a 2-vector:", J_wrong @ h2)
```
<!-- out:045-05 -->
```text
J has shape (2, 3) and h has shape (3,)
J @ h = [ 0.2 -0.6]
the transposed table has shape (3, 2)
ValueError: matmul: Input operand 1 has a mismatch in its core dimension 0, with gufunc signature (n?,k),(k,m?)->(n?,m?) (size 3 is different from 2)
the transposed table accepts a 2-vector: [ 3.  4. 13.]
```

`J @ h` works: a (2,3) table times a 3-vector gives a 2-vector, the predicted change of the two outputs. `J_wrong @ h` fails with a `ValueError` that says the core dimension has size 3 where 2 was needed. The last line is the dangerous case: the transposed table does accept a vector with two components and returns three numbers without complaint. That product is meaningful (lesson 046 uses it to carry sensitivities backward), but it is not "the output change for an input change". How to notice: before every product, say the shapes aloud, "outputs by inputs, times inputs, gives outputs". A square Jacobian (`m=n`) gives no shape error either way, so saying the shapes cannot detect its transpose. Check each column against the output change from nudging its input. For `Q(x,y)=(x²+y,xy)` at `(2,3)`, both `J=[[4,1],[3,2]]` and `Jᵀ` are 2-by-2. A change `(t,0)` produces `(4t+t²,3t)`, whereas `Jᵀ(t,0)=(4t,t)`. The second component exposes the error. Problem 3 runs this check.

**Why a researcher cares.** The gradient check used throughout the main tutorial is this column-by-column experiment. [code/09_transformer_numpy_backprop.py](../../../code/09_transformer_numpy_backprop.py), lines 457 to 470, define `numerical_gradient(loss_fn, x, eps=1e-5)`: it visits every entry of an array, moves it up and down by `eps`, and stores `(fp - fm) / (2 * eps)`, the same central difference as `numerical_jacobian` above with one output. [Chapter 15, section 15.10](../../../tutorial/15_backprop_by_hand.md) explains why the step is `1e-5` and why the check is done in 64-bit floats. [Line by line part 8, section 8.4](../../../tutorial/00_transformer_line_by_line_8_backward_pass_part_1.md) teaches the shape rule for the scalar case: the gradient of a loss with respect to a weight array has the weight array's shape. In research, a transposed Jacobian in a square layer raises no error and trains badly; the column-by-column check is how it is caught.

## A total derivative controls all small perturbations

F is **differentiable at a** when there is a linear map A such that:

```text
F(a+h) = F(a) + Ah + r(h),
‖r(h)‖/‖h‖ → 0 as h→0, h≠0.
```

The remainder is smaller than the input change to first order, uniformly over directions in the meaning of that limit. This is the multivariable version of the local linear model from lesson 039. The linear map A is called the **total derivative**, written DF(a). It is not simply a list of slopes with no approximation guarantee.

If such a map exists, taking h=t e_j shows its j-th column must be the vector of partial derivatives with respect to x_j. Thus A is the Jacobian. This also proves uniqueness: the action on all coordinate unit vectors determines a linear map. But merely assembling existing partial derivatives does not prove that their matrix satisfies the remainder condition.

Differentiability implies continuity. For sufficiently small h, the remainder norm is at most ‖h‖, and `‖Ah‖≤C‖h‖` for a fixed matrix-dependent constant C. For example, C can be the Frobenius norm of A by applying Cauchy–Schwarz to each row. Then `‖F(a+h)−F(a)‖≤(C+1)‖h‖→0`.

### Step by step: the total derivative

This part takes the section above one idea at a time: the local linear model with its remainder, the remainder computed in full for one function, why the columns of the linear map must be the partial derivatives, why the map is unique, and why a differentiable function is continuous.

#### Idea 1: the local model `F(a+h) = F(a) + Ah + r(h)`

**Say it aloud.** Read `F(a+h) = F(a) + Ah + r(h)` as "F at a plus h equals F at a, plus A times h, plus r of h". By meaning: "the new output equals the old output, plus a linear prediction of the change, plus whatever the prediction missed." Read `‖r(h)‖/‖h‖ → 0 as h→0, h≠0` as "the norm of r of h, divided by the norm of h, tends to zero as h tends to zero, with h not equal to zero". By meaning: "the miss is small even when compared with the already small input change." The standard phrase for this is "the remainder is smaller than first order". Read `DF(a)` as "D F at a" or "the total derivative of F at a".

How not to say it: do not say "the remainder goes to zero" and stop. For any continuous function the remainder goes to zero. The condition is stronger: the remainder **divided by the length of `h`** goes to zero.

**How to think about it.**

1. *What kind of object is `A`?* A linear map, written as a matrix with shape outputs by inputs. It does not depend on `h`. It depends on the point `a`.
2. *What kind of object is `Ah`?* A vector with one component per output: the predicted output change.
3. *What kind of object is `r(h)`?* A vector with one component per output: the actual change minus the predicted change. It is defined by the equation: `r(h) = F(a+h) − F(a) − Ah`. So the equation itself is always true, for any matrix `A` at all. The content is in the second line, the limit.
4. *What is fixed and what varies?* `a` and `A` are fixed. `h` varies, in every direction, and shrinks.
5. *What would break it?* A matrix `A` whose prediction is wrong by an amount proportional to `‖h‖`. Then the ratio would tend to a nonzero number, not to zero.
6. *What is the smallest example?* One input, one output. Lesson 039: `f(a+h) = f(a) + f′(a)h + r(h)` with `r(h)/h → 0`. The matrix `A` is the 1-by-1 matrix `[f′(a)]`.
7. *What is it not saying?* It does not say the prediction is good for large `h`. It is a statement about the limit of small changes.

**By hand, every step.** Take the scalar function `f(x,y)=x²y+3y` at `a=(2,1)` and a general change `h=(h₁,h₂)`. Find the linear part and the remainder exactly.

1. Write the changed input: `a+h = (2+h₁, 1+h₂)`. (Component-wise addition.)
2. Substitute: `f(2+h₁,1+h₂) = (2+h₁)²(1+h₂) + 3(1+h₂)`. (Substitution.)
3. Expand the square: `(2+h₁)² = 4+4h₁+h₁²`. (Square of a sum.)
4. Multiply by `(1+h₂)`, term by term: `(4+4h₁+h₁²)(1+h₂) = 4 + 4h₁ + h₁² + 4h₂ + 4h₁h₂ + h₁²h₂`. (Distributive law: each of three terms times 1, then each times `h₂`.)
5. Expand the last part: `3(1+h₂) = 3+3h₂`. (Distributive law.)
6. Add everything: `f(a+h) = 4 + 4h₁ + h₁² + 4h₂ + 4h₁h₂ + h₁²h₂ + 3 + 3h₂`.
7. Sort the terms by how many factors of `h` they contain. No factor: `4+3 = 7`. One factor: `4h₁ + 4h₂ + 3h₂ = 4h₁+7h₂`. Two or more factors: `h₁² + 4h₁h₂ + h₁²h₂`.
8. So `f(a+h) = 7 + (4h₁+7h₂) + (h₁²+4h₁h₂+h₁²h₂)`.

Read the three groups against the model. `7` is `f(a)`. `4h₁+7h₂` is `Ah` with the 1-by-2 matrix `A=[4 7]`: the two partial derivatives found earlier. The last group is the remainder: `r(h) = h₁²+4h₁h₂+h₁²h₂`.

Now show the remainder is smaller than first order.

9. Each component is no longer than the whole vector: `|h₁| ≤ ‖h‖` and `|h₂| ≤ ‖h‖`. (Because `h₁² ≤ h₁²+h₂²`, and square roots keep order for nonnegative numbers.)
10. Bound the first term: `|h₁²| ≤ ‖h‖²`. (Step 9, squared.)
11. Bound the second: `|4h₁h₂| ≤ 4‖h‖²`. (Step 9 for each factor.)
12. Bound the third: `|h₁²h₂| ≤ ‖h‖³`. (Step 9 for each of three factors.)
13. Add the bounds: `|r(h)| ≤ 5‖h‖² + ‖h‖³`. (Triangle inequality: the absolute value of a sum is at most the sum of the absolute values.)
14. Divide by `‖h‖`, which is positive: `|r(h)|/‖h‖ ≤ 5‖h‖ + ‖h‖²`. (Dividing by a positive number keeps the inequality.)
15. Let `h→0`: the right side tends to 0, and the left side is nonnegative, so the left side tends to 0. (Squeeze argument from lesson 038.)

So `f` is differentiable at `(2,1)` with total derivative `A=[4 7]`. Notice that step 9 holds for every direction of `h` at once. That is how one argument covers infinitely many directions.

Check by a different route, with numbers. Take `h=(1/10,1/10)`. Direct: `f(2.1,1.1) = 4.41·1.1 + 3.3 = 4.851+3.3 = 8.151`. Model: `7 + (0.4+0.7) + (0.01+0.04+0.001) = 7+1.1+0.051 = 8.151`. The check agrees.

**In Python, line by line.** The snippet measures the ratio `|r(h)|/‖h‖` along four directions while the length of `h` shrinks by a factor of ten each time.

<!-- run:045-06 -->
```python
import math
from fractions import Fraction

def f(x, y):
    return x * x * y + 3 * y

a = (Fraction(2), Fraction(1))
A = (4, 7)
directions = {"along x": (1, 0), "along y": (0, 1), "diagonal": (1, 1), "down-right": (2, -1)}

print("t           " + "".join(f"{name:>13s}" for name in directions))
for k in range(1, 6):
    t = Fraction(1, 10 ** k)
    cells = []
    for v in directions.values():
        h = (t * v[0], t * v[1])
        actual = f(a[0] + h[0], a[1] + h[1]) - f(a[0], a[1])
        predicted = A[0] * h[0] + A[1] * h[1]
        remainder = actual - predicted
        length = float(t) * math.hypot(v[0], v[1])
        cells.append(float(abs(remainder)) / length)
    print(f"{str(t):12s}" + "".join(f"{c:13.2e}" for c in cells))
```
<!-- out:045-06 -->
```text
t                 along x      along y     diagonal   down-right
1/10             1.00e-01     0.00e+00     3.61e-01     1.97e-01
1/100            1.00e-02     0.00e+00     3.54e-02     1.81e-02
1/1000           1.00e-03     0.00e+00     3.54e-03     1.79e-03
1/10000          1.00e-04     0.00e+00     3.54e-04     1.79e-04
1/100000         1.00e-05     0.00e+00     3.54e-05     1.79e-05
```

- `a` is the point, as exact fractions, and `A` holds the two entries of the 1-by-2 matrix `[4 7]`.
- `directions` is a dictionary from a name to a direction vector with whole-number components. The directions are not unit vectors; the snippet divides by the true length of `h` below, so that does not matter.
- `t = Fraction(1, 10 ** k)` is `1/10`, `1/100`, down to `1/100000`.
- `h = (t * v[0], t * v[1])` is the change: the direction scaled by `t`. Its length is `t` times the length of `v`.
- `actual` is the true change of the output, exact. `predicted` is `Ah`, written out as a dot product. `remainder` is their difference, by the definition of `r(h)`. All three are exact fractions.
- `length = float(t) * math.hypot(v[0], v[1])` is `‖h‖`. A square root is usually not a fraction, so this one value is a float.
- `float(abs(remainder)) / length` is the ratio in the definition. `f"{c:13.2e}"` prints it in scientific notation: `3.61e-01` means `3.61 × 10⁻¹`.

What to notice: read down any column. Each time `t` is divided by ten, the ratio is divided by about ten. So the remainder itself is divided by about a hundred: write it as a product of two factors, `|r(h)| = (|r(h)|/‖h‖)·‖h‖`; the first factor is the ratio in the table, divided by about ten, and the second is `‖h‖`, divided by exactly ten, so their product is divided by about ten times ten, a hundred. It behaves like `‖h‖²`. Read across a row: the ratio differs by direction. Along `y` it is exactly zero, because the y-slice is a straight line and a line has no remainder. Every column heads to zero, and that is the claim of the definition: all directions, one limit.

**Picture.** Look first at the two nearly straight lines. Both axes are logarithmic. On the horizontal axis each labelled gridline is ten times the one to its left (`10⁻⁶`, `10⁻⁵`, …, `10⁻¹`). On the vertical axis the labels skip every other power: each labelled gridline is one hundred times the one below it (`10⁻¹⁰`, `10⁻⁸`, …, `10⁰`). The horizontal axis is the length of the change, `‖h‖`, growing from left to right. The vertical axis is a size of output change. The upper line (circles) is the size of the linear prediction `|Ah|`; read from left to right it rises with slope 1, so read from right to left, as `‖h‖` shrinks, it means "ten times smaller input change, ten times smaller prediction". The lower line (squares) is the size of the remainder `|r(h)|`; its slope approaches 2 as `‖h‖` shrinks. Read from right to left, this means "ten times smaller input change, approximately a hundred times smaller miss". Along this diagonal `h=(t,t)` with `t>0`, the exact remainder is `5t²+t³`; the cubic term prevents exact quadratic scaling. (Slope 2 on a log-log plot: one step of ten along the horizontal axis is two steps of ten, one labelled gridline, up the vertical axis.) Conclude: the gap between the lines widens as `‖h‖` shrinks, and that widening gap is the meaning of "the remainder is smaller than first order".

![Log-log plot of the linear prediction and the remainder against the length of h along the diagonal direction; read from left to right the prediction rises with slope 1 and the remainder has slope approaching 2 as h shrinks](../../figures/045_remainder_orders.png)

#### Idea 2: the columns of `A` must be the partial derivatives, and `A` is unique

**Say it aloud.** "If a total derivative exists, its j-th column is the vector of partial derivatives with respect to x sub j." And: "there is at most one total derivative at a point."

**How to think about it.** The definition of differentiability does not mention partial derivatives. It asks for some linear map. The claim is that the definition leaves no freedom: test the map on a change along one axis and the answer is forced.

**By hand, every step.** This is a proof, slowed down.

*To show:* if `F(a+h) = F(a) + Ah + r(h)` with `‖r(h)‖/‖h‖→0`, then column `j` of `A` equals the vector of partial derivatives `(∂F₁/∂x_j(a), …, ∂F_m/∂x_j(a))`.

*May assume:* only the definition of differentiability at `a`.

1. Choose the particular change `h = t e_j`, with `t` a nonzero real number. This is allowed because the definition holds for every small `h`. (Specialising a statement about all `h` to one family of `h`.)
2. Its length is `‖t e_j‖ = |t|`. (`e_j` has length one; scaling a vector by `t` scales its length by `|t|`, lesson 022.)
3. Substitute into the model: `F(a+t e_j) = F(a) + A(t e_j) + r(t e_j)`.
4. `A(t e_j) = t·(A e_j)`. (Linearity of matrix multiplication: a scalar factor moves outside.)
5. `A e_j` is column `j` of `A`. (Lesson 023: multiplying a matrix by the j-th unit vector picks out its j-th column.) Call that column `A_j`.
6. Rearrange: `[F(a+t e_j) − F(a)]/t = A_j + r(t e_j)/t`. (Subtract `F(a)`, divide by the nonzero number `t`.)
7. The last term has length `‖r(t e_j)‖/|t| = ‖r(h)‖/‖h‖`, which tends to 0 as `t→0`. (Step 2 and the hypothesis. This is the only place the hypothesis is used.)
8. So the left side of step 6 tends to `A_j`. Component `i` of the left side is the difference quotient that defines `∂F_i/∂x_j(a)`. So that partial derivative exists and equals component `i` of `A_j`.

That proves the claim. Uniqueness follows: every column of `A` is forced, so two total derivatives at the same point have the same columns and are the same matrix.

Now read the last sentence of the original paragraph again: "merely assembling existing partial derivatives does not prove that their matrix satisfies the remainder condition." The proof above runs in one direction only: *differentiable* implies *the matrix is the Jacobian*. It does not run backward. The next section gives functions whose partial derivatives exist while no total derivative does.

#### Idea 3: a differentiable function is continuous

**Say it aloud.** Read `‖Ah‖ ≤ C‖h‖` as "the norm of A h is at most C times the norm of h". By meaning: "a fixed matrix cannot stretch any vector by more than a fixed factor." Read `‖F(a+h)−F(a)‖ ≤ (C+1)‖h‖` as "the output moves at most C plus one times as far as the input moves".

**How to think about it.** Continuity at `a` means: the output change tends to zero when the input change tends to zero. The model splits the output change into `Ah` and `r(h)`. So it is enough to show each part tends to zero. The remainder part is given by the hypothesis. The linear part needs one fact about matrices.

**By hand, every step.** First the matrix fact, with the numbers of the matrix `A=[[4,1],[3,2],[1,−2]]` used later in this lesson.

1. Row `i` of `Ah` is the dot product of row `i` of `A` with `h`. (Definition of a matrix-vector product, lesson 023.)
2. The **Cauchy–Schwarz inequality** (lesson 022) says `|u·h| ≤ ‖u‖‖h‖` for any two vectors. Apply it to each row: `|(Ah)_i| ≤ ‖row_i‖‖h‖`.
3. Square and add over the rows: `‖Ah‖² = Σ_i (Ah)_i² ≤ (Σ_i ‖row_i‖²)‖h‖²`. (Squares of nonnegative numbers keep order; a common factor moves outside the sum.)
4. `Σ_i ‖row_i‖²` is the sum of the squares of all entries of `A`. Its square root is called the **Frobenius norm** of `A` (lesson 028), written `‖A‖_F`. So `‖Ah‖ ≤ ‖A‖_F‖h‖`, and `C=‖A‖_F` works.
5. For this matrix: `4²+1²+3²+2²+1²+(−2)² = 16+1+9+4+1+4 = 35`. So `C = sqrt(35) ≈ 5.916`.

Then the continuity argument.

6. From the model, `F(a+h) − F(a) = Ah + r(h)`. (Subtract `F(a)`.)
7. `‖F(a+h) − F(a)‖ ≤ ‖Ah‖ + ‖r(h)‖`. (Triangle inequality for vectors.)
8. Because `‖r(h)‖/‖h‖ → 0`, there is a radius within which `‖r(h)‖/‖h‖ ≤ 1`, that is `‖r(h)‖ ≤ ‖h‖`. (Definition of a limit with the tolerance 1. This is where differentiability is used.)
9. Combine steps 4, 7 and 8: `‖F(a+h) − F(a)‖ ≤ C‖h‖ + ‖h‖ = (C+1)‖h‖`.
10. As `h→0`, the right side tends to 0, so the left side does. That is continuity at `a`.

The **contrapositive** (the same statement read backward: "if not Q then not P" for "if P then Q") is the form used most: *a function that is not continuous at a point is not differentiable there.* The next section uses it.

**In Python, line by line.** The snippet tests the bound `‖Ah‖ ≤ ‖A‖_F‖h‖` on random vectors with NumPy, and shows how close to the bound the stretch can get.

<!-- run:045-07 -->
```python
import numpy as np

A = np.array([[4.0, 1.0], [3.0, 2.0], [1.0, -2.0]])
frobenius = np.sqrt((A * A).sum())
print("sum of squared entries:", (A * A).sum())
print("Frobenius norm:", round(float(frobenius), 4))

rng = np.random.default_rng(0)
largest = 0.0
for _ in range(10000):
    h = rng.normal(size=2)
    stretch = np.linalg.norm(A @ h) / np.linalg.norm(h)
    largest = max(largest, stretch)
print("largest stretch seen in 10000 random directions:", round(float(largest), 4))
print("bound holds:", bool(largest <= frobenius))
```
<!-- out:045-07 -->
```text
sum of squared entries: 35.0
Frobenius norm: 5.9161
largest stretch seen in 10000 random directions: 5.4012
bound holds: True
```

- `A * A` multiplies entry by entry (not a matrix product), so `(A * A).sum()` is the sum of squared entries: 35.
- `rng = np.random.default_rng(0)` creates a random generator with the fixed seed 0, so every run prints the same numbers.
- `h = rng.normal(size=2)` draws a random 2-vector. `A @ h` is the matrix-vector product. `np.linalg.norm` is the Euclidean norm.
- `stretch` is `‖Ah‖/‖h‖`: how much this matrix lengthened this vector.

What to notice: the largest stretch seen is below the Frobenius norm `5.9161`. The bound is safe but not tight: the true largest stretch of a matrix is its largest singular value (lesson 028), and the Frobenius norm is never smaller than that. For a continuity proof, any finite constant is enough.

**Common mistake.** Reading "differentiable" as "the partial derivatives exist". The definition asks for more: one linear map that predicts the change in every direction with a miss smaller than first order. A program that only nudges one coordinate at a time tests the columns of the map and never tests the claim itself. The next section's snippets show functions that pass every one-coordinate test and still have no total derivative.

**Why a researcher cares.** Backpropagation computes exactly the entries of `A` for the loss as a function of the parameters. A training step then trusts the prediction `Ah` for a step `h` that is small but not infinitely small. When the remainder is not small at the step size in use (a learning rate that is too large), the loss goes up although the gradient said down. [Chapter 15, section 15.10](../../../tutorial/15_backprop_by_hand.md) uses the same remainder idea to explain the accuracy of a gradient check: for slices with three continuous derivatives, the central difference has a truncation error bounded by a constant times the squared step. Rounding adds a separate error. A useful check needs a step where both errors are small; agreement is evidence about the tested inputs, not a proof that every derivative is correct.

## Existing partials do not guarantee continuity

Define `f(x,y)=xy/(x²+y²)` away from (0,0), and f(0,0)=0. Along either coordinate axis the function is identically zero, so both partial derivatives at the origin exist and equal zero. Along the diagonal x=y=t≠0, however, f(t,t)=1/2. The function is not continuous at the origin and therefore cannot be differentiable there.

There is a subtler failure. A **directional derivative** along v at a is the limit `[g(a+tv)−g(a)]/t` as t→0, when it exists. Define `g(x,y)=x³/(x²+y²)` away from zero, with g(0,0)=0. Since `|g(x,y)|≤|x|≤sqrt(x²+y²)`, this function is continuous at the origin. Along a fixed nonzero direction v=(v₁,v₂), its directional derivative there is `v₁³/(v₁²+v₂²)`. This exists for every direction but is not a linear function of v. The axis partials are one and zero, whereas direction (1,1) gives 1/2 instead of their linear prediction one. Thus even all directional derivatives plus continuity need not provide one total derivative.

These examples matter because an implementation can check only coordinate perturbations while a claim concerns arbitrary perturbations. Derivative formulas for smooth model components avoid this pathology through stronger hypotheses; the hypotheses should be named rather than inferred from a few passing differences.

### Step by step: two functions whose partial derivatives mislead

This part takes the section above one idea at a time: a function with both partial derivatives at the origin that is not even continuous there, and a function that is continuous and has a slope in every direction and still has no total derivative.

#### Idea 1: `xy/(x²+y²)`: zero along both axes, one half along the diagonal

**Say it aloud.** "f of x and y equals x times y, divided by x squared plus y squared, away from the origin; and f of zero, zero is defined to be zero." The phrase "extended by zero" means that the formula has no value at `(0,0)` (it would be `0/0`), so a value is assigned there by a separate rule.

**How to think about it.**

1. *What kind of object is this?* A scalar function of two inputs, defined by two rules: a formula away from the origin and a chosen value at the origin.
2. *What do I test?* Three things, in order: the two partial derivatives at the origin; the values along a line that is not an axis; continuity.
3. *What would a total derivative have to be?* By the previous part, its matrix would have to be the row of partial derivatives.

**By hand, every step.**

1. On the x-axis, `y=0` and `x=t≠0`: `f(t,0) = (t·0)/(t²+0²) = 0/t² = 0`. (Substitution; zero divided by a nonzero number is zero.)
2. The difference quotient for `∂f/∂x(0,0)` is `[f(t,0) − f(0,0)]/t = (0−0)/t = 0` for every `t≠0`. Its limit is 0. So `∂f/∂x(0,0) = 0`.
3. On the y-axis, `x=0` and `y=t≠0`: `f(0,t) = (0·t)/(0²+t²) = 0`. In the same way `∂f/∂y(0,0) = 0`.
4. On the diagonal, `x=y=t≠0`: `f(t,t) = (t·t)/(t²+t²) = t²/(2t²)`. (Substitution.)
5. Cancel the nonzero factor `t²`: `f(t,t) = 1/2`. This holds for every nonzero `t`, however small.
6. So there are points as close to the origin as you like where `f=1/2`, while `f(0,0)=0`. The output does not approach `f(0,0)` as the input approaches the origin along the diagonal. `f` is not continuous at the origin. (Definition of continuity, lesson 038.)
7. A function that is not continuous at a point is not differentiable there. (Contrapositive from the previous part.) So `f` has no total derivative at the origin, although both of its partial derivatives exist there.

Check by a different route: test the candidate matrix directly. The only candidate is `A=[0 0]`, so the prediction is `Ah=0` for every `h`, and the remainder is `r(h) = f(h) − 0 − 0 = f(h)`. Along the diagonal `h=(t,t)`: `|r(h)|/‖h‖ = (1/2)/(|t|·sqrt(2))`. As `t→0` this ratio grows without bound. It does not tend to 0.

#### Idea 2: `x³/(x²+y²)`: continuous, a slope in every direction, and still no total derivative

**Say it aloud.** Read `D_v g(a)` as "the directional derivative of g along v at a". By meaning: "the rate at which g changes per unit of the parameter t as the input moves along the line a+tv." Its definition is `lim_{t→0} [g(a+tv) − g(a)]/t`. A partial derivative is the special case `v=e_j`. One unit of `t` moves the input a distance `‖v‖`, so `D_v g(a)` is a slope per unit distance only when `‖v‖=1`; for a longer `v` the number is that slope multiplied by `‖v‖` (the gradient section below returns to this). Below, "slope along `v`" is used for `D_v g` with the direction as written, and the unit case is said explicitly.

**How to think about it.** The first example failed loudly: it was not continuous. This one is a harder test of understanding. It is continuous. Every straight slice through the origin has a slope. The failure is that those slopes do not fit together into one linear map. Linear means: the slope along `u+v` must be the slope along `u` plus the slope along `v`. Here it is not.

**By hand, every step.** First, continuity at the origin.

1. For `(x,y)≠(0,0)`: `|g(x,y)| = |x|·x²/(x²+y²)`. (Factor `|x³| = |x|·x²`.)
2. The fraction `x²/(x²+y²)` is at most 1, because the numerator is one part of the denominator and `y²≥0`. So `|g(x,y)| ≤ |x|`.
3. `|x| ≤ sqrt(x²+y²)`, the distance to the origin. So `|g(x,y)|` is at most the distance to the origin, and tends to `0=g(0,0)`. `g` is continuous at the origin.

Second, the directional derivative at the origin along a nonzero `v=(v₁,v₂)`.

4. `g(tv) = g(tv₁,tv₂) = (tv₁)³/((tv₁)²+(tv₂)²)`. (Substitution, for `t≠0`.)
5. `= t³v₁³/(t²(v₁²+v₂²))`. (Powers of a product; factor `t²` out of the denominator.)
6. `= t·v₁³/(v₁²+v₂²)`. (Cancel the nonzero factor `t²`.)
7. The quotient: `[g(tv) − g(0,0)]/t = v₁³/(v₁²+v₂²)`. (Subtract 0, divide by nonzero `t`.) It does not depend on `t`, so the limit is the same value.

So `D_v g(0,0) = v₁³/(v₁²+v₂²)` for every nonzero direction.

Third, test linearity with three directions.

8. `v=(1,0)`: `1³/(1+0) = 1`. This is `∂g/∂x(0,0)`.
9. `v=(0,1)`: `0³/(0+1) = 0`. This is `∂g/∂y(0,0)`.
10. `v=(1,1)`: `1³/(1+1) = 1/2`.
11. If a total derivative existed, its matrix would be `[1 0]` (the partial derivatives), and it would predict `D_v g(0,0)` along `(1,1)` to be `1·1+0·1 = 1`. The true value is `1/2`, per unit of `t` (the direction `(1,1)` has length `sqrt(2)`, not 1). The prediction is wrong, and not by a vanishing amount: the miss along the diagonal is `(1−1/2)t`, proportional to `t`. So no total derivative exists.

Check by a different route: write the direction as an angle, `v=(cos θ, sin θ)`. Then `v₁²+v₂²=1` and the slope is `cos³θ`. A linear map `[1 0]` would give `cos θ`. The two agree only where `cos³θ = cos θ`, that is where `cos θ` is `0`, `1` or `−1`: exactly the four axis directions. Everywhere else they differ.

The two routes use different direction vectors for the same 45-degree line, so their numbers differ, and they fit together as follows.

1. `(1,1) = sqrt(2)·(cos 45°, sin 45°)`, because `cos 45° = sin 45° = 1/sqrt(2)`. (The length of `(1,1)` is `sqrt(1+1) = sqrt(2)`.)
2. Unit direction: the slope per unit distance is `cos³45° = (1/sqrt(2))³ = 1/(2·sqrt(2)) ≈ 0.3536`, and the linear map `[1 0]` gives `cos 45° = 1/sqrt(2) ≈ 0.7071`. These are the values of the two curves at 45 degrees in the right panel of the picture below.
3. Moving along `(1,1)` covers `sqrt(2)` units of distance per unit of `t`, so each number is multiplied by `sqrt(2)`: `sqrt(2)·1/(2·sqrt(2)) = 1/2` and `sqrt(2)·(1/sqrt(2)) = 1`. These are the values of step 10 and step 11.

Either way the true value is half of the linear prediction: the scale of `v` changes both numbers by the same factor and cannot repair the failure of linearity.

**In Python, line by line.** The snippet runs both examples with exact fractions.

<!-- run:045-08 -->
```python
from fractions import Fraction

def f(x, y):
    if x == 0 and y == 0:
        return Fraction(0)
    return Fraction(x * y) / (x * x + y * y)

def g(x, y):
    if x == 0 and y == 0:
        return Fraction(0)
    return Fraction(x ** 3) / (x * x + y * y)

print("first function, xy/(x^2+y^2):")
for k in (1, 3, 6):
    t = Fraction(1, 10 ** k)
    print(f"  t = {str(t):10s} on x-axis: {f(t, 0)}   on y-axis: {f(0, t)}   on diagonal: {f(t, t)}")

print("second function, x^3/(x^2+y^2): slope of the slice through the origin")
t = Fraction(1, 1000)
slopes = {}
for v in [(1, 0), (0, 1), (1, 1), (1, 2), (-1, 1)]:
    slopes[v] = (g(t * v[0], t * v[1]) - g(0, 0)) / t
    linear = 1 * v[0] + 0 * v[1]
    print(f"  direction {str(v):8s} slope {str(slopes[v]):5s} the row [1 0] predicts {linear}")
print("slope along (1,0) plus slope along (0,1):", slopes[(1, 0)] + slopes[(0, 1)])
print("slope along their sum (1,1):             ", slopes[(1, 1)])
```
<!-- out:045-08 -->
```text
first function, xy/(x^2+y^2):
  t = 1/10       on x-axis: 0   on y-axis: 0   on diagonal: 1/2
  t = 1/1000     on x-axis: 0   on y-axis: 0   on diagonal: 1/2
  t = 1/1000000  on x-axis: 0   on y-axis: 0   on diagonal: 1/2
second function, x^3/(x^2+y^2): slope of the slice through the origin
  direction (1, 0)   slope 1     the row [1 0] predicts 1
  direction (0, 1)   slope 0     the row [1 0] predicts 0
  direction (1, 1)   slope 1/2   the row [1 0] predicts 1
  direction (1, 2)   slope 1/5   the row [1 0] predicts 1
  direction (-1, 1)  slope -1/2  the row [1 0] predicts -1
slope along (1,0) plus slope along (0,1): 1
slope along their sum (1,1):              1/2
```

- Each function begins with an `if` that handles the origin by the separate rule, then applies the formula. `Fraction(x * y) / (...)` forces exact division.
- The first loop takes `t = 1/10, 1/1000, 1/1000000` and prints `f` at one point on each axis and one point on the diagonal.
- `slopes = {}` is an empty dictionary. For each direction `v` (a tuple), the loop stores the difference quotient at the origin with step `t`.
- `linear = 1 * v[0] + 0 * v[1]` is the prediction of the row `[1 0]`, written as a dot product.
- The word "slope" in the printed lines means change per unit of `t` along the direction as written. None of these directions except `(1,0)` and `(0,1)` has length 1, so for the others it is not the slope per unit distance; to get that, divide by the length of the direction (for `(1,1)`, `(1/2)/sqrt(2) ≈ 0.3536`).

What to notice: for the first function the diagonal value is `1/2` at every `t`, and the axis values are `0`. For the second, the slope along `(1,1)` is `1/2` while the sum of the slopes along `(1,0)` and `(0,1)` is `1`. The direction `(−1,1)` gives `−1/2` where the row predicts `−1`. A program that tested only `(1,0)` and `(0,1)` would have reported complete agreement.

**Picture.** Look at the left panel first. It is a map of `xy/(x²+y²)` near the origin: lighter means larger output, darker means smaller, and the printed numbers give the value along each marked line. The two axes (solid lines) carry the value 0. The diagonal (dashed) carries `1/2` all the way in to the origin, and the other diagonal (dotted) carries `−1/2`. The four values meet at one point, so no single value at the origin can make the function continuous. Then look at the right panel. The horizontal axis is the direction angle in degrees. The solid curve is the true slope of `x³/(x²+y²)` in that direction, per unit distance (the unit direction `(cos θ, sin θ)`), `cos³θ`. The dashed curve is what a linear map built from the two partial derivatives would give, `cos θ`. The two curves touch only at 0, 90, 180, 270 and 360 degrees: the axis directions, marked with dots. Conclude: tests along the axes land exactly on the points where a wrong linear model looks right.

![Left: shaded map of xy/(x²+y²) with the axes labelled 0 and the two diagonals labelled one half and minus one half. Right: the curves cos cubed and cos against direction angle, touching only at the axis directions](../../figures/045_counterexamples.png)

**Common mistake.** Concluding "the derivative is correct" from a check that perturbs one coordinate at a time. The snippet above is that wrong move for `g` at the origin: the one-coordinate slopes are 1 and 0, the table `[1 0]` is assembled, and the prediction for the direction `(1,1)` is off by a factor of two. To notice it, add at least one check along a direction that is not an axis: compare `[g(a+tv) − g(a)]/t` with the row of partial derivatives applied to `v`, `[∂g/∂x(a) ∂g/∂y(a)]·v = ∂g/∂x(a)·v₁ + ∂g/∂y(a)·v₂`, for a random `v`. (That row, stood up as a column, is the **gradient**; it gets its own symbol `∇g` in a later section of this lesson.) The repair in mathematics is to name the hypothesis that rules the pathology out (the next section: continuous partial derivatives). The repair in code is a directional check in addition to the coordinate check.

**Why a researcher cares.** Real networks contain points like these. `ReLU(x)=max(0,x)` has a kink at zero, `|x|` has one, and `max` over independent input coordinates has one where two or more coordinates tie for the largest value. A tie below the maximum causes no kink. At `(0,0,1)`, for example, every point within distance `1/3` has its third coordinate greater than `2/3` and its other coordinates less than `1/3`. The maximum is therefore the third coordinate throughout that ball, with derivative `[0 0 1]`. At such points the partial-derivative formulas used by a framework return some chosen value, and a finite-difference check that straddles the kink reports a mismatch that is not a bug. [Chapter 15, section 15.10](../../../tutorial/15_backprop_by_hand.md), in its table under "What bugs look like", lists "a ReLU input within ε of 0" as a typical cause of a gradient-check error between `1e-4` and `1e-2`: the step crosses the kink, and the two sides of the difference quotient lie on two different straight pieces. The research habit that follows: state where a function is differentiable before you rely on its derivative, and test more than the coordinate directions.

## Continuous partial derivatives give a usable sufficient condition

Suppose a scalar f has partial derivatives throughout a neighborhood of a and those partial derivatives are continuous at a. We can prove differentiability by changing one coordinate at a time. Let z₀=a and let z_j have its first j coordinates changed by h, leaving the remaining coordinates at a. Then:

```text
f(a+h)−f(a) = Σ_{j=1}^n [f(z_j)−f(z_{j−1})].
```

Apply the one-variable mean-value theorem to the j-th coordinate segment. If h_j=0 the difference is zero and choose c_j=z_j. Otherwise it is `h_j ∂f/∂x_j(c_j)` for some point c_j on that segment. All c_j approach a when h does. Subtract `Σ_j h_j ∂f/∂x_j(a)` and bound the remainder by:

```text
max_j |∂f/∂x_j(c_j)−∂f/∂x_j(a)| × Σ_j |h_j|
 ≤ sqrt(n) × max_j |partial difference| × ‖h‖.
```

The finite maximum tends to zero by continuity, proving the required remainder condition. A sufficiently small ball around a keeps every segment within the domain. For vector-valued F, apply the argument to each of its finitely many components and combine their remainder norms. Thus continuous partials are sufficient for differentiability, although not necessary at every isolated point.

### Step by step: why continuous partial derivatives are enough

This part slows the proof in the section above. It first states what is to be shown and what may be assumed, then walks the proof with numbers beside the symbols, and ends by showing where each hypothesis is used and what fails without it.

**Say it aloud.** The theorem: "if the partial derivatives of f exist throughout a neighborhood of a, and they are continuous at a, then f is differentiable at a." A **neighborhood** of `a` is an open ball around `a` (any positive radius). Read `f(a+h)−f(a) = Σ_{j=1}^n [f(z_j)−f(z_{j−1})]` as "f at a plus h, minus f at a, equals the sum, for j from one to n, of f at z sub j minus f at z sub j minus one". By meaning: "the total change equals the sum of the changes along a staircase path that alters one coordinate per step." Read `c_j` as "c sub j": a point somewhere on step `j` of the staircase.

**How to think about it.**

1. *What kind of statement is this?* A sufficient condition: "if (something checkable), then differentiable". It is the practical tool. Checking the definition directly, as was done for `x²y+3y`, needs an exact expansion; checking that partial-derivative formulas are continuous is usually quick.
2. *What is the plan of the proof?* Travel from `a` to `a+h` by changing one coordinate at a time. Each leg changes one coordinate only, so each leg is a single-variable problem, and single-variable calculus has a theorem for it: the mean-value theorem.
3. *What does the mean-value theorem say?* Lesson 042: if a function `p` is continuous on `[u,v]` and differentiable between `u` and `v`, then `p(v)−p(u) = p′(c)(v−u)` for at least one `c` strictly between `u` and `v`. In words: over an interval, the average slope is attained as an actual slope at some inner point.
4. *What is the difficulty?* The slopes that appear are evaluated at the inner points `c_j`, not at `a`. The linear model needs the slopes at `a`. Continuity of the partial derivatives is exactly what makes the slope at `c_j` close to the slope at `a`.
5. *What is it not saying?* It is not saying continuous partial derivatives are necessary. Some differentiable functions have discontinuous partial derivatives. The theorem goes one way.

**By hand, every step.** The proof for two inputs, with numbers. Use `f(x,y)=x²y+3y`, `a=(2,1)`, and the deliberately large change `h=(1/2,1/4)` so that the fractions are easy to see.

*To show:* `f(a+h) − f(a) − [∂f/∂x(a)h₁ + ∂f/∂y(a)h₂]`, divided by `‖h‖`, tends to 0 as `h→0`.

*May assume:* both partial derivatives exist at every point of some ball around `a`; both are continuous at `a`.

1. Build the staircase. `z₀ = a = (2,1)`. `z₁` has its first coordinate changed: `z₁ = (2+1/2, 1) = (5/2, 1)`. `z₂` has both changed: `z₂ = (5/2, 1+1/4) = (5/2, 5/4) = a+h`. (Definition of the points `z_j`.)
2. Evaluate `f` at the three corners. `f(z₀) = 7`. `f(z₁) = (25/4)·1 + 3 = 37/4`. `f(z₂) = (25/4)(5/4) + 3(5/4) = 125/16 + 60/16 = 185/16`.
3. Write the total change as a **telescoping sum**: `f(z₂)−f(z₀) = [f(z₁)−f(z₀)] + [f(z₂)−f(z₁)]`. (Add and subtract `f(z₁)`. "Telescoping" means the middle terms cancel in pairs, as in lesson 015.)
4. In numbers: first leg `37/4 − 7 = 9/4`. Second leg `185/16 − 148/16 = 37/16`. Sum: `36/16 + 37/16 = 73/16`. Direct: `185/16 − 112/16 = 73/16`. They agree.
5. First leg: only `x` changes, from 2 to 5/2, with `y=1`. This is the x-slice `p(x)=x²+3`. The mean-value theorem gives a `c` between 2 and 5/2 with `p(5/2)−p(2) = p′(c)·(1/2)`. (Hypothesis used: the partial derivative in `x` exists throughout the surrounding open ball. The slice therefore has a one-variable derivative at every point of the leg, including both endpoints, and in an interval around each endpoint. Differentiability implies continuity, so the slice is continuous on the closed segment and differentiable in its interior. These are both hypotheses of the mean-value theorem.)
6. Find that `c` for this example: `9/4 = 2c·(1/2) = c`. So `c=9/4`, which does lie between 2 and 5/2. The point is `c₁ = (9/4, 1)` and `∂f/∂x(c₁) = 2·(9/4)·1 = 9/2`.
7. Second leg: only `y` changes, from 1 to 5/4, with `x=5/2`. The slice is `(25/4)y+3y = (37/4)y`, a line with slope `37/4` everywhere. So any point of the leg serves as `c₂`; take its midpoint `c₂ = (5/2, 9/8)`. `∂f/∂y(c₂) = (5/2)²+3 = 37/4`. Check: `(37/4)·(1/4) = 37/16`, the second leg.
8. So the total change is `h₁·∂f/∂x(c₁) + h₂·∂f/∂y(c₂) = (1/2)(9/2) + (1/4)(37/4) = 9/4+37/16 = 73/16`. This equation is exact, not an approximation.
9. The linear model uses the slopes at `a` instead: `h₁·∂f/∂x(a) + h₂·∂f/∂y(a) = (1/2)(4)+(1/4)(7) = 2+7/4 = 15/4 = 60/16`.
10. Subtract step 9 from step 8 to get the remainder: `r(h) = h₁[∂f/∂x(c₁)−∂f/∂x(a)] + h₂[∂f/∂y(c₂)−∂f/∂y(a)] = (1/2)(9/2−4) + (1/4)(37/4−7) = (1/2)(1/2)+(1/4)(9/4) = 1/4+9/16 = 13/16`. Direct check: `73/16−60/16 = 13/16`.
11. Bound the remainder. Let `M` be the larger of the two slope differences: `M = max(1/2, 9/4) = 9/4`. Then `|r(h)| ≤ M·(|h₁|+|h₂|)`. (Triangle inequality, then replace each difference by the largest.) In numbers: `(9/4)(3/4) = 27/16`, and indeed `13/16 ≤ 27/16`.
12. Compare `|h₁|+|h₂|` with `‖h‖`: `|h₁|+|h₂| ≤ sqrt(2)·‖h‖` for two inputs, and `sqrt(n)·‖h‖` for `n` inputs. (Cauchy–Schwarz applied to the vector `(|h₁|,…,|h_n|)` and the all-ones vector, whose length is `sqrt(n)`.) In numbers: `3/4 = 0.75` and `sqrt(2)·sqrt(1/4+1/16) = sqrt(2)·sqrt(5)/4 ≈ 0.7906`.
13. So `|r(h)|/‖h‖ ≤ sqrt(n)·M`. (Divide step 11 by the positive number `‖h‖` and use step 12.)
14. Now let `h→0`. Each `c_j` lies on the staircase between `a` and `a+h`, so its distance from `a` is at most `‖h‖`, and `c_j→a`. (The staircase path itself is longer than `‖h‖`, so this needs a line of algebra. On leg `j` the first `j−1` coordinates have already changed by their full amounts, coordinate `j` has changed by `θh_j` for some `θ` between 0 and 1, and the rest have not changed. So `c_j − a = (h₁, …, h_{j−1}, θh_j, 0, …, 0)` and `‖c_j − a‖² = h₁² + ⋯ + h_{j−1}² + θ²h_j² ≤ h₁² + ⋯ + h_n² = ‖h‖²`, because `θ² ≤ 1` and the added squares are nonnegative. In the example, `c₁ − a = (1/4, 0)` and `c₂ − a = (1/2, 1/8)`, with lengths `1/4` and `sqrt(17)/8 ≈ 0.515`, both at most `‖h‖ = sqrt(5)/4 ≈ 0.559`.) Because the partial derivatives are continuous at `a`, each difference `∂f/∂x_j(c_j) − ∂f/∂x_j(a)` tends to 0. (Hypothesis used: continuity of the partial derivatives at `a`.) There are finitely many of them, so their maximum `M` tends to 0.
15. Therefore `|r(h)|/‖h‖ → 0`. That is the definition of differentiability at `a`, with the row of partial derivatives as the matrix.

Where each hypothesis was used: existence of the partial derivatives in a neighborhood, at step 5 (the mean-value theorem needs a derivative along the whole leg, and the legs do not start at `a`); continuity at `a`, at step 14; the open domain, to guarantee that the staircase stays inside the domain when `h` is small.

What fails without continuity: for `xy/(x²+y²)` extended by zero, the quotient rule (lesson 040) gives `∂f/∂x = y(y²−x²)/(x²+y²)²` away from the origin. The steps, with `y` held constant: the numerator is `u = xy`, with `u′ = y`; the denominator is `v = x²+y²`, with `v′ = 2x`. The quotient rule `(u/v)′ = (u′v − uv′)/v²` gives `[y(x²+y²) − xy·2x]/(x²+y²)²`. Expand the numerator: `x²y + y³ − 2x²y`. Combine the `x²y` terms: `y³ − x²y`. Factor out `y`: `y(y²−x²)`. On the y-axis, `x=0`, this is `y³/y⁴ = 1/y`, which grows without bound as `y→0`, while `∂f/∂x(0,0)=0`. The partial derivative exists everywhere and is not continuous at the origin. Step 14 fails, and the conclusion fails too, as the previous part showed.

**In Python, line by line.** The snippet rebuilds the staircase for a shrinking `h` and prints the quantities of steps 8 to 13 exactly.

<!-- run:045-09 -->
```python
from fractions import Fraction

def f(x, y):
    return x * x * y + 3 * y

def fx(x, y):
    return 2 * x * y

def fy(x, y):
    return x * x + 3

a = (Fraction(2), Fraction(1))
print("scale  total change   linear model   remainder      M        M*(|h1|+|h2|)")
for scale in (1, Fraction(1, 10), Fraction(1, 100), Fraction(1, 1000)):
    h1, h2 = scale * Fraction(1, 2), scale * Fraction(1, 4)
    z0 = a
    z1 = (a[0] + h1, a[1])
    z2 = (a[0] + h1, a[1] + h2)
    leg1 = f(*z1) - f(*z0)
    leg2 = f(*z2) - f(*z1)
    assert leg1 + leg2 == f(*z2) - f(*z0)
    c1 = (leg1 / h1 / (2 * a[1]), a[1])
    c2 = (z1[0], a[1] + h2 / 2)
    assert h1 * fx(*c1) == leg1 and h2 * fy(*c2) == leg2
    linear = h1 * fx(*a) + h2 * fy(*a)
    remainder = leg1 + leg2 - linear
    M = max(abs(fx(*c1) - fx(*a)), abs(fy(*c2) - fy(*a)))
    bound = M * (abs(h1) + abs(h2))
    print(f"{str(scale):6s} {float(leg1 + leg2):<14.8f} {float(linear):<14.8f} "
          f"{float(remainder):<14.3e} {float(M):<8.5f} {float(bound):.3e}")
    if scale == 1:
        print("       exact at scale 1:", leg1, "+", leg2, "=", leg1 + leg2, "; c1 =", c1[0],
              "; remainder", remainder, "; bound", bound)
```
<!-- out:045-09 -->
```text
scale  total change   linear model   remainder      M        M*(|h1|+|h2|)
1      4.56250000     3.75000000     8.125e-01      2.25000  1.688e+00
       exact at scale 1: 9/4 + 37/16 = 73/16 ; c1 = 9/4 ; remainder 13/16 ; bound 27/16
1/10   0.38256250     0.37500000     7.562e-03      0.20250  1.519e-02
1/100  0.03757506     0.03750000     7.506e-05      0.02003  1.502e-04
1/1000 0.00375075     0.00375000     7.501e-07      0.00200  1.500e-06
```

- `fx` and `fy` are the two partial-derivative formulas `2xy` and `x²+3`.
- `for scale in (...)` shrinks the change: `h = scale·(1/2, 1/4)`.
- `z0`, `z1`, `z2` are the staircase corners. `leg1` and `leg2` are the two legs of the telescoping sum. The `assert` line stops the program if the legs do not add up to the total change; it passes silently when they do.
- `c1 = (leg1 / h1 / (2 * a[1]), a[1])` solves `leg1 = h1·2·c·y` for `c`, the mean-value point of the first leg. `c2` is the midpoint of the second leg. The second `assert` confirms that both mean-value equations hold exactly.
- `linear` is the model with slopes at `a`. `remainder` is the total change minus the model.
- `M` is the largest slope difference and `bound` is the right side of step 11.

What to notice: at scale 1 the exact line repeats the hand numbers `9/4 + 37/16 = 73/16`, `c1 = 9/4`, remainder `13/16`, bound `27/16`. Going down the table, `M` is approximately proportional to the scale for small scales. Writing the scale as `s>0`, the exact formulas are `M=2s+s²/4`, `r=3s²/4+s³/16`, and `bound=3s²/2+3s³/16`. Both the remainder and the bound shrink by factors approaching a hundred when `s` shrinks tenfold. From `s=1` to `s=1/10`, their factors are `13000/121` and `1000/9`, respectively, not exactly 100. The bound remains above the remainder. The fact needed for the proof is `M→0`; exact proportionality is not needed.

**Picture.** Look first at the black dot `a=(2,1)` and the open circle `a+h`. The axes are the two inputs. The thick path is the staircase: first a horizontal leg (only `x` changes), then a vertical leg (only `y` changes). The square marker on each leg is the mean-value point `c₁` or `c₂` where the leg's average slope is attained. The thin dashed arrow is the direct change `h`. Conclude: the function's total change along the direct arrow equals the sum of two one-variable changes along the legs, and the only approximation in the linear model is the use of slopes at the dot instead of slopes at the squares.

![The plane of inputs with a horizontal then vertical staircase path from (2,1) to (2.5,1.25), a mean-value point marked on each leg, and a dashed straight arrow for the direct change](../../figures/045_staircase.png)

**Common mistake.** Using the theorem with a hypothesis missing: "the partial derivatives exist at the point, so the function is differentiable." The function `xy/(x²+y²)` refutes it. To notice the mistake, ask of every use: "exist *where*, and continuous *where*?" The answer must be "exist in a ball around the point; continuous at the point". For functions built from polynomials, `exp`, `tanh`, sums and products, the partial-derivative formulas are continuous wherever they are defined, so the theorem applies everywhere. For `max`, `abs`, division and square roots, find the points where the formulas break and treat those separately.

## Calculate a Jacobian and inspect its actual error

Let `F(x,y)=(x²+y, xy, x−2y)`. Then:

```text
J_F(x,y) = [2x  1]
           [ y  x]
           [ 1 −2].
```

At a=(2,3), the output is (7,6,−4) and the Jacobian is [[4,1],[3,2],[1,−2]]. For h=(h₁,h₂), expansion gives the exact remainder `(h₁²,h₁h₂,0)`. Each nonzero term is bounded in magnitude by ‖h‖², so its norm is at most sqrt(2)‖h‖². Dividing by ‖h‖ leaves a bound tending to zero. Here we verify differentiability directly, as well as through continuous partial derivatives.

Take h=(1/100,−1/50). The linear prediction is `(1/50,−1/100,1/20)`. The actual output change differs by `(1/10000,−1/5000,0)`. Predict the three lists below before executing the exact rational calculation.

```python
from fractions import Fraction as F

def mapping(x, y):
    return (x*x + y, x*y, x - 2*y)

x, y = F(2), F(3)
hx, hy = F(1, 100), F(-1, 50)
base = mapping(x, y)
changed = mapping(x + hx, y + hy)
actual = [new - old for new, old in zip(changed, base)]
linear = [4*hx + hy, 3*hx + 2*hy, hx - 2*hy]
remainder = [a - b for a, b in zip(actual, linear)]
print([str(value) for value in linear])
print([str(value) for value in actual])
print([str(value) for value in remainder])
```

Expect `['1/50', '-1/100', '1/20']`, `['201/10000', '-51/5000', '1/20']`, and `['1/10000', '-1/5000', '0']`. The remainder is a mathematical approximation error, not floating-point error: every displayed quantity is exact. Scaling h by t scales the linear term by t and this particular remainder by t².

### Step by step: a Jacobian and its actual error

This part takes the section above one idea at a time: all six entries of the Jacobian of the displayed `F`, the value at the point, the exact expansion that produces the remainder, the numbers for one small change, and the scaling law of the error.

**Say it aloud.** Read `F(x,y)=(x²+y, xy, x−2y)` as "F of x and y is the triple x squared plus y, x y, x minus two y". Read the matrix row by row: "two x, one; y, x; one, minus two". By meaning, for the entry in row 2, column 1: "the second output, xy, changes at rate y per unit of x." Read `J_F(a)h` as "the Jacobian of F at a, applied to h".

**How to think about it.**

1. *How many outputs and inputs?* Three outputs, two inputs. So the Jacobian is 3-by-2, outputs by inputs. Decide the shape before computing any entry.
2. *In what order do I fill it?* Row by row is natural with formulas (one output at a time). Column by column is natural with experiments (one nudge at a time). Do both and compare.
3. *What does the product `J h` mean?* Each row of `J` dotted with `h` predicts the change of one output.
4. *What is the remainder here?* The terms of the exact expansion that contain two or more factors of `h`.

**By hand, every step.** The six entries.

1. Row 1, `F₁=x²+y`. `∂F₁/∂x = 2x` (power rule; `y` is constant). `∂F₁/∂y = 1` (`x²` is constant; derivative of `y` is 1).
2. Row 2, `F₂=xy`. `∂F₂/∂x = y` (`y` is a constant multiplier). `∂F₂/∂y = x` (`x` is a constant multiplier).
3. Row 3, `F₃=x−2y`. `∂F₃/∂x = 1`. `∂F₃/∂y = −2` (constant multiple).
4. At `a=(2,3)`: row 1 is `[2·2, 1] = [4, 1]`; row 2 is `[3, 2]`; row 3 is `[1, −2]`.
5. The output at `a`: `F(2,3) = (4+3, 2·3, 2−6) = (7, 6, −4)`.

The exact expansion at `a+h=(2+h₁,3+h₂)`.

6. `F₁ = (2+h₁)²+(3+h₂) = 4+4h₁+h₁²+3+h₂ = 7 + (4h₁+h₂) + h₁²`. (Square of a sum; collect by number of `h` factors.)
7. `F₂ = (2+h₁)(3+h₂) = 6+2h₂+3h₁+h₁h₂ = 6 + (3h₁+2h₂) + h₁h₂`. (Distributive law, four products.)
8. `F₃ = (2+h₁)−2(3+h₂) = 2+h₁−6−2h₂ = −4 + (h₁−2h₂) + 0`. (Distributive law; this output is linear, so nothing is left over.)
9. Read off: the linear parts are the rows `[4 1]`, `[3 2]`, `[1 −2]` applied to `h`, which is `J_F(a)h`. The remainder is `r(h) = (h₁², h₁h₂, 0)`.
10. Size of the remainder: `|h₁²| ≤ ‖h‖²` and `|h₁h₂| ≤ ‖h‖²`, so `‖r(h)‖ = sqrt(h₁⁴+h₁²h₂²) ≤ sqrt(2‖h‖⁴) = sqrt(2)‖h‖²`. Dividing by `‖h‖` leaves `sqrt(2)‖h‖→0`.

The numbers for `h=(1/100, −1/50)`.

11. Row 1: `4·(1/100) + 1·(−1/50) = 4/100 − 2/100 = 2/100 = 1/50`.
12. Row 2: `3·(1/100) + 2·(−1/50) = 3/100 − 4/100 = −1/100`.
13. Row 3: `1·(1/100) − 2·(−1/50) = 1/100 + 4/100 = 5/100 = 1/20`.
14. Remainder: `h₁² = 1/10000`; `h₁h₂ = (1/100)(−1/50) = −1/5000`; third component 0.
15. Actual change is linear part plus remainder: `1/50+1/10000 = 200/10000+1/10000 = 201/10000`; `−1/100−1/5000 = −50/5000−1/5000 = −51/5000`; `1/20`.

These are the three lists the original code block prints. Check by a different route: compute `F(2.01, 2.98)` directly. `2.01² = 4.0401`, plus `2.98` is `7.0201`; minus 7 gives `0.0201 = 201/10000`. The first component agrees.

**In Python, line by line.** The original block above runs the one case. This snippet adds the two checks a researcher would add: the Jacobian found column by column from differences, and the error law when `h` is scaled by `t`.

<!-- run:045-10 -->
```python
from fractions import Fraction as F

def mapping(x, y):
    return (x * x + y, x * y, x - 2 * y)

x, y = F(2), F(3)
base = mapping(x, y)
J = [[4, 1], [3, 2], [1, -2]]

t = F(1, 10 ** 6)
col_x = [(new - old) / t for new, old in zip(mapping(x + t, y), base)]
col_y = [(new - old) / t for new, old in zip(mapping(x, y + t), base)]
print("column for x from a nudge:", [str(v) for v in col_x])
print("column for y from a nudge:", [str(v) for v in col_y])

print("scale t    remainder                       largest |remainder| / t^2")
for k in range(4):
    t = F(1, 10 ** k)
    hx, hy = t * F(1, 100), t * F(-1, 50)
    changed = mapping(x + hx, y + hy)
    actual = [new - old for new, old in zip(changed, base)]
    linear = [row[0] * hx + row[1] * hy for row in J]
    remainder = [p - q for p, q in zip(actual, linear)]
    worst = max(abs(v) for v in remainder)
    print(f"{str(t):10s} {', '.join(str(v) for v in remainder):31s} {worst / t ** 2}")
```
<!-- out:045-10 -->
```text
column for x from a nudge: ['4000001/1000000', '3', '1']
column for y from a nudge: ['1', '2', '-2']
scale t    remainder                       largest |remainder| / t^2
1          1/10000, -1/5000, 0             1/5000
1/10       1/1000000, -1/500000, 0         1/5000
1/100      1/100000000, -1/50000000, 0     1/5000
1/1000     1/10000000000, -1/5000000000, 0 1/5000
```

- `J` is the Jacobian at `(2,3)` as a list of three rows.
- `col_x` nudges `x` only and divides each output's change by `t`: the first column. `col_y` does the same for `y`.
- In the loop, `hx, hy = t * F(1, 100), t * F(-1, 50)` is the lesson's `h` scaled by `t`.
- `linear = [row[0] * hx + row[1] * hy for row in J]` is `J h` written out: for each row, first entry times `hx` plus second entry times `hy`.
- `worst / t ** 2` divides the largest remainder component by `t²`.

What to notice: the nudged columns are `4000001/1000000, 3, 1` and `1, 2, −2`. Five of the six entries are exact. The first is `4+t`, because `F₁` is curved in `x`, and it tends to 4. In the table, the last column is the same number, `1/5000`, at every scale: the remainder is exactly proportional to `t²`. Halving the step divides the error by four.

**In Python, line by line.** The same calculation in NumPy, where the Jacobian is an array and the prediction is one matrix product. This version uses floats, so tiny rounding differences appear.

<!-- run:045-11 -->
```python
import numpy as np

def mapping(v):
    x, y = v
    return np.array([x * x + y, x * y, x - 2 * y])

def jacobian(v):
    x, y = v
    return np.array([[2 * x, 1.0], [y, x], [1.0, -2.0]])

a = np.array([2.0, 3.0])
h = np.array([0.01, -0.02])
J = jacobian(a)
print("J.shape =", J.shape, " h.shape =", h.shape, " (J @ h).shape =", (J @ h).shape)
linear = J @ h
actual = mapping(a + h) - mapping(a)
print("linear   :", linear)
print("actual   :", actual)
print("remainder:", actual - linear)
print("ratio |remainder| / |h|:", round(float(np.linalg.norm(actual - linear) / np.linalg.norm(h)), 6))
```
<!-- out:045-11 -->
```text
J.shape = (3, 2)  h.shape = (2,)  (J @ h).shape = (3,)
linear   : [ 0.02 -0.01  0.05]
actual   : [ 0.0201 -0.0102  0.05  ]
remainder: [ 1.00000000e-04 -2.00000000e-04 -1.80411242e-16]
ratio |remainder| / |h|: 0.01
```

- `mapping(v)` unpacks a 2-vector into `x` and `y` and returns a 3-vector. `jacobian(v)` returns the 3-by-2 array of formulas evaluated at `v`.
- `a + h` adds two arrays component by component (NumPy arrays do add like vectors, unlike tuples).
- `J @ h` is the matrix-vector product. The printed shapes read "three by two, times two, gives three": outputs by inputs, times inputs, gives outputs.
- `np.linalg.norm` is the Euclidean norm.

What to notice: the first two remainder components print as `1.00000000e-04` and `-2.00000000e-04`, the exact `1/10000` and `−1/5000` to the digits shown. The third prints as about `-1.8e-16` where the exact value is 0. That tiny number is floating-point rounding: `0.01`, `0.02` and `2.98` are not stored exactly in binary (lesson 005's step-by-step part shows why), and the subtraction exposes the last stored bit. The exact-fraction version is the one to trust for the mathematics; the NumPy version is the one that scales to large arrays. The ratio `‖r‖/‖h‖` is 0.01: the miss is one percent of the size of the change at this `h`.

**Picture.** Look at the left panel first. It shows the first two outputs, `F₁` on the horizontal axis and `F₂` on the vertical axis. The black dot is `F(a)`. The dashed curve is where the linear model `F(a)+J h` sends a circle of input changes of radius 0.5: an ellipse. The solid curve is where the true `F` sends the same circle. They differ visibly. The right panel repeats this for radius 0.1, drawn at a larger magnification. The two curves are now hard to tell apart. Conclude: a Jacobian turns a small circle of input changes into an ellipse of output changes, and the true map does almost the same thing once the circle is small. "Almost" is the remainder.

![Two panels in the plane of outputs F1 and F2. In each, a dashed ellipse from the linear model and a solid curve from the true map, around the point F(a). For radius 0.5 the curves differ; for radius 0.1 they nearly coincide](../../figures/045_circle_to_ellipse.png)

**Common mistake.** Evaluating the Jacobian formulas at the wrong point, usually at `a+h` or at the origin instead of at `a`. With `F` above, using `J_F(0,0) = [[0,1],[0,0],[1,−2]]` in place of `J_F(2,3)` predicts `(−1/50, 0, 1/20)` instead of `(1/50, −1/100, 1/20)`: the first output has the wrong sign and the second is lost. No error is raised, because the shapes are right. To notice it, say the full phrase "the Jacobian *at a*" and check that the numbers in the matrix are the formulas with `a` substituted.

**Why a researcher cares.** Each layer of a network is a map with a Jacobian, and backpropagation multiplies by those Jacobians without ever storing them. The softmax layer shows why: [Chapter 15, section 15.6](../../../tutorial/15_backprop_by_hand.md) writes its Jacobian as `diag(p) − p pᵀ`, an `n`-by-`n` table, and then never builds it; [code/09_transformer_numpy_backprop.py](../../../code/09_transformer_numpy_backprop.py), line 217, applies it to a vector with one multiply and one sum per row. To read or write such a line you must know what the full Jacobian would be, its shape, and at which point it is evaluated (the cached forward value `self.p`). A Jacobian evaluated at stale values is one of the commonest silent bugs in a hand-written backward pass.

## Gradients represent scalar derivatives through an inner product

For scalar f, the **gradient** is the column vector `∇f=(∂f/∂x₁,...,∂f/∂x_n)`. The symbol ∇ is pronounced “nabla” or read as “gradient.” Its transpose is the one-row Jacobian. When f is differentiable, `Df(a)[h]=∇f(a)ᵀh`, the dot product of the gradient and perturbation.

For a direction v, define `D_v f(a)=lim_{t→0}[f(a+tv)−f(a)]/t` if it exists. Differentiability gives `D_v f(a)=∇f(a)ᵀv`: substitute h=tv into the local model and divide by t. If v=0 the difference is identically zero. To interpret the value as change per unit distance, require ‖v‖=1. Otherwise its scale also includes how fast the parameter t moves through the input coordinates.

Cauchy–Schwarz gives `|∇fᵀv|≤‖∇f‖` for unit v. If ∇f≠0, the maximum directional derivative occurs at `v=∇f/‖∇f‖`, and the minimum at its negative. The minimum value is −‖∇f‖. This is **steepest local descent** in the chosen Euclidean coordinates. It is a first-order statement at one point, not a guarantee that an arbitrarily large step decreases the objective.

For `f(x,y)=(x−1)²+2(y+2)²`, the gradient is `(2(x−1),4(y+2))`. At (3,−1), it is (4,4). The unit steepest-descent direction is `(−1,−1)/sqrt(2)` and its directional derivative is −4sqrt(2). If the gradient is zero, all first-order directional predictions vanish; this alone does not distinguish a minimum, maximum, or saddle. The Hessian and optimization lessons will address second-order behavior.

### Step by step: the gradient, directional derivatives and steepest descent

This part takes the section above one idea at a time: the gradient as a vector, the derivative of a scalar function as a dot product, the directional derivative derived two ways, the steepest direction from the Cauchy–Schwarz inequality, why the gradient is perpendicular to a contour line, and why "steepest descent" is a statement about small steps only.

#### Idea 1: the gradient is the Jacobian of a scalar function, stood up as a column

**Say it aloud.** Read `∇f` as "grad f" or "the gradient of f"; the symbol `∇` is called "nabla" (some say "del"). Read `∇f=(∂f/∂x₁,…,∂f/∂x_n)` as "the gradient of f is the vector of its partial derivatives, in the order of the inputs". Read `Df(a)[h]=∇f(a)ᵀh` as "the derivative of f at a, applied to h, equals the gradient at a, transposed, times h". By meaning: "the predicted change of the output is the dot product of the gradient with the input change." The small raised `ᵀ` means transpose (lesson 023): a column turned into a row.

**How to think about it.**

1. *What kind of object is `∇f(a)`?* A vector with one component per input. It has the same shape as the input.
2. *How does it relate to the Jacobian?* A scalar function has one output, so its Jacobian is 1-by-`n`: one row. The gradient holds the same `n` numbers, written as a column. Row times column vector is the dot product (lesson 022), so `J h` and `∇fᵀh` are the same number.
3. *Why bother with a column?* Because a column can be drawn as an arrow in the space of inputs, and can be added to an input. A training step is "parameters minus a small multiple of the gradient", which only makes sense if the gradient has the parameters' shape.
4. *What are its units?* Component `j` has units of output per unit of input `j`. If the inputs have different units, the components have different units. The last section of this lesson returns to this.
5. *What is it not?* It is not a point, not a list of new parameter values, and not a direction of unit length. It is a list of rates.

**By hand, every step.** The gradient of `f(x,y)=(x−1)²+2(y+2)²` at `(3,−1)`.

1. `∂f/∂x`: hold `y`. The term `2(y+2)²` is constant, derivative 0. For `(x−1)²`, the chain rule (lesson 040) gives `2(x−1)·1`. So `∂f/∂x = 2(x−1)`.
2. `∂f/∂y`: hold `x`. The term `(x−1)²` is constant. For `2(y+2)²`: `2·2(y+2)·1 = 4(y+2)`. So `∂f/∂y = 4(y+2)`.
3. At `(3,−1)`: `2(3−1) = 4` and `4(−1+2) = 4`. So `∇f(3,−1) = (4,4)`.
4. The value there: `f(3,−1) = (2)²+2(1)² = 4+2 = 6`.

Check by a different route: one difference quotient per coordinate. `f(3+t,−1) = (2+t)²+2 = 6+4t+t²`, quotient `4+t→4`. `f(3,−1+t) = 4+2(1+t)² = 6+4t+2t²`, quotient `4+2t→4`. Both agree.

#### Idea 2: the directional derivative is the gradient dotted with the direction

**Say it aloud.** Read `D_v f(a) = ∇f(a)ᵀv` as "the directional derivative of f along v at a equals the gradient at a dotted with v". By meaning: "to get the slope in any direction, you do not need a new limit; take the dot product of the gradient with that direction." Read `‖v‖=1` as "v is a unit vector".

**How to think about it.**

1. *What kind of object is `D_v f(a)`?* A number: the slope of the slice of `f` through `a` along `v`.
2. *What is the role of `t`?* It is the position along the line `a+tv`. If `‖v‖=1`, one unit of `t` is one unit of distance, and the slope is "output per unit distance". If `‖v‖=2`, one unit of `t` covers two units of distance and the number doubles.
3. *What hypothesis makes the formula true?* Differentiability at `a`. The function `x³/(x²+y²)` from the earlier section has directional derivatives that are not `∇g·v`.

**By hand, every step.** Derive `D_v f(a) = ∇f(a)ᵀv` from the local model. This is a proof.

*To show:* if `f` is differentiable at `a`, then `[f(a+tv)−f(a)]/t → ∇f(a)ᵀv` as `t→0`.

1. If `v=0`, then `f(a+tv)−f(a) = 0` for every `t`, the quotient is 0, and `∇f(a)ᵀ0 = 0`. Done. From here on `v≠0`.
2. Put `h=tv` in the local model: `f(a+tv) = f(a) + ∇f(a)ᵀ(tv) + r(tv)`. (Differentiability, with `A=∇f(a)ᵀ`.)
3. `∇f(a)ᵀ(tv) = t·∇f(a)ᵀv`. (A scalar factor moves out of a dot product.)
4. Subtract `f(a)` and divide by nonzero `t`: `[f(a+tv)−f(a)]/t = ∇f(a)ᵀv + r(tv)/t`.
5. Size of the last term: `|r(tv)|/|t| = (|r(tv)|/‖tv‖)·‖v‖`, because `‖tv‖=|t|‖v‖`. (Multiply and divide by `‖v‖`.)
6. As `t→0`, `tv→0`, so `|r(tv)|/‖tv‖→0` by differentiability, and `‖v‖` is a fixed number. The last term tends to 0.
7. So the quotient tends to `∇f(a)ᵀv`.

Now the same for the example, directly, with a general direction `v=(v₁,v₂)` at `a=(3,−1)`.

8. `f(3+tv₁, −1+tv₂) = (2+tv₁)² + 2(1+tv₂)²`. (Substitution: `x−1 = 2+tv₁`, `y+2 = 1+tv₂`.)
9. Expand: `4+4tv₁+t²v₁² + 2+4tv₂+2t²v₂²`. (Square of a sum, twice.)
10. Subtract `f(a)=6`: `4tv₁+4tv₂ + t²(v₁²+2v₂²)`.
11. Divide by `t`: `4v₁+4v₂ + t(v₁²+2v₂²)`.
12. Let `t→0`: `4v₁+4v₂ = (4,4)·(v₁,v₂)`. This is `∇f(a)ᵀv`, as the proof says.

Three directions. `v=(1,0)`: `4`. `v=(0,1)`: `4`. `v=(−1,−1)/sqrt(2)`: `(−4−4)/sqrt(2) = −8/sqrt(2) = −4·sqrt(2) ≈ −5.657`. (Because `8/sqrt(2) = 8·sqrt(2)/2 = 4·sqrt(2)`.)

#### Idea 3: the steepest direction, from Cauchy–Schwarz

**Say it aloud.** Read `|∇fᵀv| ≤ ‖∇f‖` for unit `v` as "the absolute value of the gradient dotted with a unit vector is at most the length of the gradient". By meaning: "no direction has a slope steeper than the gradient's length, uphill or downhill." Read `v=∇f/‖∇f‖` as "v equals the gradient divided by its own length": the unit vector that points the way the gradient points.

**How to think about it.**

1. *What is being maximised?* The slope `∇f·v` over all unit vectors `v`. The gradient is fixed; the direction varies.
2. *What does lesson 022 say about a dot product?* `u·v = ‖u‖‖v‖cos θ`, where `θ` is the angle between them. With `‖v‖=1`: `∇f·v = ‖∇f‖cos θ`. Cosine is largest, 1, at `θ=0`: `v` along the gradient. It is smallest, −1, at `θ=180°`: `v` against the gradient. It is zero at `θ=90°`: `v` perpendicular to the gradient.
3. *What does that say about the gradient itself?* Its direction is the direction of fastest increase, and its length is the slope in that direction.
4. *What breaks it?* `∇f=0`. Then every directional slope is zero and no direction is singled out.
5. *What is it not saying?* It does not say that a long step against the gradient lowers `f`. It is a statement about slopes at one point.

**By hand, every step.** For `∇f(3,−1)=(4,4)`.

1. Length: `‖(4,4)‖ = sqrt(16+16) = sqrt(32) = 4·sqrt(2) ≈ 5.657`. (`32 = 16·2`.)
2. Unit vector along the gradient: `(4,4)/(4·sqrt(2)) = (1,1)/sqrt(2)`. (Divide each component by the length.)
3. Slope in that direction: `(4,4)·(1,1)/sqrt(2) = 8/sqrt(2) = 4·sqrt(2)`. It equals the length of the gradient, as step 2 of "How to think" predicts.
4. Steepest descent direction: the negative, `(−1,−1)/sqrt(2)`, with slope `−4·sqrt(2)`.
5. A direction of zero slope: `v` with `(4,4)·v=0`, for example `(1,−1)/sqrt(2)`: `(4−4)/sqrt(2)=0`.

Step 5 has a geometric meaning when a contour curve with a nonzero tangent passes through the point. A **contour curve** is a path `γ(s)` (say "gamma of s") on which `f(γ(s))` is constant. Its tangent vector at `s=0` is the component-wise derivative `v=γ′(0)`. Assume `γ(0)=a`, `v≠0`, and `f` is differentiable at `a`. The slope along that tangent direction is zero, as the argument below explains. If `∇f(a)≠0`, this says **the gradient is perpendicular to the contour's tangent** and points toward higher values.

The contour and its nonzero tangent must exist; differentiability at one point and a nonzero gradient do not guarantee them. For example, define `q(x,y)=y+x²` when `y≥0`, and `q(x,y)=y−x²` when `y<0`. At the origin the linear part is `h₂`, and the remainder has magnitude `h₁²≤‖h‖²`. Thus `q` is differentiable there with gradient `(0,1)`. But `q=0` is only the origin: in the upper branch two nonnegative terms can sum to zero only when both vanish, and in the lower branch `y−x²<0`. There is no contour curve with a nonzero tangent there. The zero-gradient case is another reason for care: at the minimum `(1,−2)` of our quadratic function, the gradient is `(0,0)`, which has no direction, and the contour `f=0` is a single point.

Why does a tangent direction have zero slope? Differentiability of the curve means `γ(s)=a+sv+e(s)`, where `‖e(s)‖/|s|→0`: the curve and its tangent agree to first order. Put this change into the local model for `f`. The term `∇f(a)·e(s)` divided by `s` tends to zero by Cauchy–Schwarz. The function's remainder divided by `s` tends to zero too, because `‖γ(s)−a‖/|s|` stays bounded and its remainder divided by `‖γ(s)−a‖` tends to zero. Therefore `[f(γ(s))−f(a)]/s→∇f(a)·v`. The numerator is zero along the contour, so `∇f(a)·v=0`.

Agreement to first order does not promise a quadratic departure. For `q(x,y)=y−|x|^(3/2)`, the zero contour is `γ(s)=(s,|s|^(3/2))`, with tangent `(s,0)` at the origin. The separation is `|s|^(3/2)`. Dividing by `|s|` gives `sqrt(|s|)→0`, but dividing by `s²` gives `1/sqrt(|s|)`, which grows without bound. So this departure is smaller than first order without being bounded by a constant times `s²`.

For our quadratic function, the change in function value along the tangent line is exactly second order. Check it at `(3,−1)`, where the tangent direction is `(1,−1)/sqrt(2)`:

1. Move a distance `s` along the tangent line: the point is `(3 + s/sqrt(2), −1 − s/sqrt(2))`. (Point plus `s` times the unit direction.)
2. Substitute: `x−1 = 2 + s/sqrt(2)` and `y+2 = 1 − s/sqrt(2)`, so `f = (2 + s/sqrt(2))² + 2(1 − s/sqrt(2))²`.
3. Expand the first square: `4 + 2·sqrt(2)·s + s²/2`. (Square of a sum; `2·2·(1/sqrt(2)) = 2·sqrt(2)`.)
4. Expand the second and double it: `2(1 − sqrt(2)·s + s²/2) = 2 − 2·sqrt(2)·s + s²`.
5. Add: `6 + 0·s + (3/2)s²`. The terms in `s` cancel.
6. So `f` changes by `(3/2)s²` along the tangent line: not zero, because the line leaves the contour `f=6`, but second order. The slope is the limit of `(3/2)s²/s = (3/2)s` as `s→0`, which is 0.

This quadratic calculation is one example. The local-model argument above proves the zero-slope claim without assuming quadratic departure. Lesson 046 packages that argument as the multivariable chain rule.

Check by a different route: a table of slopes for directions every 45 degrees, in the snippet below. The largest must be at 45 degrees (the direction `(1,1)/sqrt(2)`) and equal `5.657`.

**In Python, line by line.** The snippet scans unit directions around the circle, prints the slope from the definition and from the dot product, and finds the steepest.

<!-- run:045-12 -->
```python
import math

def f(x, y):
    return (x - 1) ** 2 + 2 * (y + 2) ** 2

a = (3.0, -1.0)
grad = (2 * (a[0] - 1), 4 * (a[1] + 2))
print("gradient at (3, -1):", grad, " length:", round(math.hypot(*grad), 4))

t = 1e-6
print("angle   direction            slope by difference   gradient . v")
best_angle, best_slope = None, -math.inf
for degrees in range(0, 360, 45):
    theta = math.radians(degrees)
    v = (math.cos(theta), math.sin(theta))
    by_difference = (f(a[0] + t * v[0], a[1] + t * v[1]) - f(a[0] - t * v[0], a[1] - t * v[1])) / (2 * t)
    by_dot = grad[0] * v[0] + grad[1] * v[1]
    print(f"{degrees:5d}   ({v[0]:6.3f}, {v[1]:6.3f})   {by_difference:19.4f}   {by_dot:12.4f}")
    if by_dot > best_slope:
        best_angle, best_slope = degrees, by_dot
print("steepest ascent at", best_angle, "degrees with slope", round(best_slope, 4))
print("angle of the gradient itself:", round(math.degrees(math.atan2(grad[1], grad[0])), 1), "degrees")
```
<!-- out:045-12 -->
```text
gradient at (3, -1): (4.0, 4.0)  length: 5.6569
angle   direction            slope by difference   gradient . v
    0   ( 1.000,  0.000)                4.0000         4.0000
   45   ( 0.707,  0.707)                5.6569         5.6569
   90   ( 0.000,  1.000)                4.0000         4.0000
  135   (-0.707,  0.707)                0.0000         0.0000
  180   (-1.000,  0.000)               -4.0000        -4.0000
  225   (-0.707, -0.707)               -5.6569        -5.6569
  270   (-0.000, -1.000)               -4.0000        -4.0000
  315   ( 0.707, -0.707)                0.0000        -0.0000
steepest ascent at 45 degrees with slope 5.6569
angle of the gradient itself: 45.0 degrees
```

- `grad = (2 * (a[0] - 1), 4 * (a[1] + 2))` evaluates the two formulas from the hand derivation. `math.hypot(*grad)` is its length; the star unpacks the tuple into two arguments.
- `for degrees in range(0, 360, 45):` takes the angles 0, 45, 90, up to 315. `math.radians` converts to radians (lesson 017), which `math.cos` and `math.sin` require.
- `v = (math.cos(theta), math.sin(theta))` is a unit vector at that angle, since `cos²+sin²=1`.
- `by_difference` is a central difference along the line through `a` in direction `v`: move forward `t`, move back `t`, subtract, divide by `2t`.
- `by_dot` is `∇f·v`.
- `math.atan2(grad[1], grad[0])` returns the angle of the gradient vector in radians. The enclosing `math.degrees(...)` converts it to degrees for printing.

What to notice: the two slope columns agree at every angle. The largest slope is at 45 degrees and equals the gradient's length. The slopes at 135 and 315 degrees are zero: those are the two directions tangent to the contour line at the point. Opposite directions have opposite slopes. (The `-0.000` and `-0.0000` in the table are numbers of rounding size, such as `-7e-16`, printed to a few decimal places; a float keeps its sign even when it rounds to zero for display.)

**Picture.** Look at the left panel first. The axes are the inputs `x` and `y`. The ovals are contour lines of `f`; the cross at `(1,−2)` is the minimum, where `f=0`. The black dot is the point `(3,−1)`, on the contour `f=6`, which is drawn thicker. The solid arrow is the gradient `(4,4)`, drawn at one quarter of its length so that it fits. It crosses the thick contour at a right angle and points toward larger values. The dashed arrow is the steepest-descent direction, the exact opposite. The dotted line through the dot is tangent to the contour: the direction of zero slope. Now the right panel: the horizontal axis is the direction angle and the vertical axis is the slope in that direction. The curve is a cosine wave, `‖∇f‖cos(θ−45°)`: highest at 45 degrees, zero at 135 and 315, lowest at 225. Conclude: one arrow, the gradient, encodes the slope in every direction, and that is why a scalar function's derivative can be stored as one vector. Notice also that the dashed arrow does not point at the cross: the steepest way down is not the direct way to the minimum.

![Left: oval contour lines with a point on the contour f=6, a gradient arrow perpendicular to the contour, an opposite dashed arrow, and a dotted tangent line. Right: slope against direction angle, a cosine wave peaking at 45 degrees](../../figures/045_gradient_contours.png)

#### Idea 4: "steepest descent" is a first-order statement

**Say it aloud.** "The negative gradient is the direction of fastest decrease *at this point, for a small enough step*."

**How to think about it.** The slope `−4·sqrt(2)` predicts the change for a tiny step. Along a straight line the function keeps curving, and after the lowest point of that line it rises again. The gradient at `a` knows nothing about where that turn is.

**By hand, every step.** Step from `(3,−1)` by `−s·∇f = (−4s,−4s)` for a step size `s>0`.

1. New point: `(3−4s, −1−4s)`.
2. `f` there: `(3−4s−1)² + 2(−1−4s+2)² = (2−4s)² + 2(1−4s)²`.
3. Expand: `4−16s+16s² + 2−16s+32s² = 6 − 32s + 48s²`.
4. The linear prediction is `6−32s` (the gradient's squared length is `16+16=32`). The remainder is `48s²`.
5. `s=0.1`: `6−3.2+0.48 = 3.28`. Lower than 6.
6. `s=0.5`: `6−16+12 = 2`. Lower than 6.
7. `s=1`: `6−32+48 = 22`. Higher than 6: the step overshot.
8. The step leaves the value unchanged when `−32s+48s²=0`, that is `s=32/48=2/3`. Any `s` above `2/3` increases `f`.

**In Python, line by line.**

<!-- run:045-13 -->
```python
from fractions import Fraction

def f(x, y):
    return (x - 1) ** 2 + 2 * (y + 2) ** 2

a = (Fraction(3), Fraction(-1))
grad = (2 * (a[0] - 1), 4 * (a[1] + 2))
start = f(*a)
print("start value:", start, " gradient:", [str(g) for g in grad])
print("step s   new value   linear prediction   decreased?")
for s in (Fraction(1, 100), Fraction(1, 10), Fraction(1, 3), Fraction(1, 2), Fraction(2, 3), Fraction(1)):
    new_point = (a[0] - s * grad[0], a[1] - s * grad[1])
    value = f(*new_point)
    predicted = start - s * (grad[0] ** 2 + grad[1] ** 2)
    print(f"{str(s):8s} {str(value):11s} {str(predicted):19s} {value < start}")
```
<!-- out:045-13 -->
```text
start value: 6  gradient: ['4', '4']
step s   new value   linear prediction   decreased?
1/100    3553/625    142/25              True
1/10     82/25       14/5                True
1/3      2/3         -14/3               True
1/2      2           -10                 True
2/3      6           -46/3               False
1        22          -26                 False
```

- `new_point = (a[0] - s * grad[0], a[1] - s * grad[1])` is the update "point minus step size times gradient", written per component.
- `predicted = start - s * (grad[0] ** 2 + grad[1] ** 2)` is the first-order model: the change for the step `h=−s∇f` is `∇f·h = −s‖∇f‖²`.
- `value < start` reports whether the step lowered the function.

What to notice: for `s=1/100` the true value and the prediction nearly agree. As `s` grows the prediction keeps falling (it even becomes negative, which is impossible for a sum of squares) while the true value turns around. At `s=2/3` the value is back at 6, and at `s=1` it is 22. The gradient gave a correct direction and no information about a safe step length.

**Common mistake.** Using a direction that is not a unit vector and reading the result as "slope per unit distance".

<!-- run:045-14 -->
```python
import math

grad = (4.0, 4.0)
v_raw = (1.0, 1.0)
v_unit = (1.0 / math.sqrt(2), 1.0 / math.sqrt(2))
raw = grad[0] * v_raw[0] + grad[1] * v_raw[1]
unit = grad[0] * v_unit[0] + grad[1] * v_unit[1]
print("with v = (1, 1):         ", raw)
print("with v = (1, 1)/sqrt(2): ", round(unit, 4))
print("length of the gradient:  ", round(math.hypot(*grad), 4))
print("ratio of the two answers:", round(raw / unit, 4), "= length of (1, 1)")
```
<!-- out:045-14 -->
```text
with v = (1, 1):          8.0
with v = (1, 1)/sqrt(2):  5.6569
length of the gradient:   5.6569
ratio of the two answers: 1.4142 = length of (1, 1)
```

The raw direction gives 8, which is larger than the gradient's length 5.6569. That is the signal: Cauchy–Schwarz says no unit direction can exceed `‖∇f‖`, so a "slope" above it means the direction was not normalised. The repair: divide the direction by its length first, or report the number as "change per unit of the parameter `t`" and not as a slope per unit distance.

**Why a researcher cares.** Plain gradient descent moves against the current gradient of the loss. Adam instead uses a moving average of gradients and rescales each component separately. Its direction need not oppose the current gradient or even predict a decrease of the current loss. In [code/09_transformer_numpy_backprop.py](../../../code/09_transformer_numpy_backprop.py) the update is line 449, `p -= lr * m_hat / (np.sqrt(v_hat) + self.eps)`: the parameters `p` change in place using `m_hat`, the bias-corrected moving average, divided component by component by a positive denominator. For one parameter, take a previous first moment of 1, current gradient `g=−1`, and averaging coefficient `β₁=0.9`. The new moment is `0.9·1+0.1·(−1)=0.8`. Bias correction keeps that sign, so a positive learning rate gives `Δw<0` and `g·Δw>0`: the local model predicts an increase. This can happen even with a small step. [Chapter 15, section 15.11](../../../tutorial/15_backprop_by_hand.md) trains the whole model with gradients computed by hand. The learning rate `lr` scales Adam's update, while `s` above scales the raw negative gradient. A large step can also make the first-order model inaccurate and raise the loss, even when the chosen direction predicts descent. The zero-gradient case matters as well: a zero gradient does not tell a minimum from a maximum or a saddle point (a point where the function rises in some directions and falls in others, such as `x²−y²` at the origin); lesson 047 handles that with second derivatives.

## Coordinates and units affect gradient geometry

The partial derivative with respect to a distance measured in meters differs numerically from the derivative with respect to the same distance measured in centimeters. The two models must still predict the same physical first-order output change when derivative and perturbation are transformed consistently. Summing squared parameter changes also chooses a scale for comparing coordinates.

Thus “steepest” is not independent of the chosen norm or parameterization. Combining a temperature coordinate and a length coordinate in an unqualified Euclidean distance may be inappropriate for the application. Later preconditioning and natural-gradient methods change this geometry explicitly. For now, state the coordinates and norm before interpreting a gradient's magnitude or direction.

### Step by step: coordinates, units and the meaning of "steepest"

This part takes the section above one idea at a time: what happens to a partial derivative when an input's unit changes, why the predicted change stays the same, and why the steepest direction does not.

**Say it aloud.** "The derivative per centimetre is one hundredth of the derivative per metre." "The prediction is unchanged; the gradient's components are not." "Steepest is always steepest with respect to a chosen way of measuring distance."

**How to think about it.**

1. *What kind of change is a change of units?* A change of the variable used to describe the same physical quantity. A length `x` in metres and the same length `u` in centimetres are related by `u=100x`, or `x=u/100`.
2. *What stays the same?* The physical situation, and so the output and the predicted output change for a given physical move.
3. *What changes?* The number that describes the input, and therefore the number that describes "output per unit of input".
4. *Why does steepest change?* Steepest means "largest decrease per unit length of step". Length is computed by squaring and adding components. Rescale one component and the lengths of all slanted steps change, so the winner of the comparison changes.
5. *What is it not saying?* It is not saying the gradient is meaningless. It says that a gradient comes with coordinates, and that its direction is a property of the function and the coordinates together.

**By hand, every step.** Suppose `f(x,y)=(x−1)²+2(y+2)²` with `x` a length in metres and `y` some other quantity. Describe the same length in centimetres: `u=100x`. The same objective as a function of `(u,y)` is `f̃(u,y) = f(u/100, y) = (u/100−1)²+2(y+2)²`. (Read `f̃` as "f tilde": a new name for the function in the new coordinates.)

1. The point `x=3` metres is `u=300` centimetres. So `a=(3,−1)` becomes `ã=(300,−1)`.
2. `∂f̃/∂u = 2(u/100−1)·(1/100)`. (Chain rule, lesson 040: the inner function `u/100−1` has derivative `1/100`.)
3. At `u=300`: `2(3−1)/100 = 4/100 = 0.04`. This is `∂f/∂x` divided by 100. (One centimetre is a hundredth of a metre, so moving one centimetre changes the output a hundredth as much as moving one metre.)
4. `∂f̃/∂y = 4(y+2) = 4`, unchanged, since `y` was not rescaled.
5. So `∇f̃(300,−1) = (0.04, 4)`, where the gradient in metres was `(4,4)`.
6. Predicted change for one physical move, 2 centimetres in length and nothing in `y`. In metres: `Δx=0.02`, prediction `4·0.02 = 0.08`. In centimetres: `Δu=2`, prediction `0.04·2 = 0.08`. The same. (The derivative shrank by 100 and the displacement number grew by 100.)
7. Steepest descent in metre coordinates: direction `−(4,4)`. In the `(x,y)` plane that is the direction `(−1,−1)`: equal parts length and `y`.
8. Steepest descent in centimetre coordinates: direction `−(0.04,4)` in the `(u,y)` plane. Convert that step back to metres by dividing its first component by 100: `−(0.0004, 4)`. In the `(x,y)` plane that is almost exactly straight down in `y`.
9. The two "steepest" directions, drawn in the same plane, are `(−1,−1)` and `(−0.0001,−1)`. (The second is step 8's `−(0.0004, 4)` with both components divided by 4. Dividing both components by the same positive number changes the length of a vector and not its direction, and it puts the two vectors on the same vertical scale, `−1`.) They are almost 45 degrees apart, `44.99` degrees to two decimals (the angle of `(−0.0001,−1)` is `−90° − arctan(0.0001) ≈ −90.0057°`, and `−90.0057° − (−135°) = 44.9943°`), for the same function at the same physical point.

Check by a different route: the rule behind steps 3 and 8. If new coordinates are `u=cx`, the partial derivative is divided by `c` (step 3). Mapping a step in `u` back to `x` divides by `c` again (step 8). So the first component of the mapped-back steepest direction is the original divided by `c²`: `4/100² = 0.0004`. It matches.

**In Python, line by line.**

<!-- run:045-15 -->
```python
import math

def f(x, y):
    return (x - 1) ** 2 + 2 * (y + 2) ** 2

def f_cm(u, y):
    return f(u / 100, y)

step = 1e-6
grad_m = ((f(3 + step, -1) - f(3 - step, -1)) / (2 * step),
          (f(3, -1 + step) - f(3, -1 - step)) / (2 * step))
grad_cm = ((f_cm(300 + step, -1) - f_cm(300 - step, -1)) / (2 * step),
           (f_cm(300, -1 + step) - f_cm(300, -1 - step)) / (2 * step))
print("gradient with x in metres:     ", tuple(round(g, 4) for g in grad_m))
print("gradient with x in centimetres:", tuple(round(g, 4) for g in grad_cm))

print("predicted change for a 2 cm move, metres:     ", round(grad_m[0] * 0.02, 6))
print("predicted change for a 2 cm move, centimetres:", round(grad_cm[0] * 2.0, 6))

descent_m = (-grad_m[0], -grad_m[1])
descent_cm_in_metres = (-grad_cm[0] / 100, -grad_cm[1])
angle_m = math.degrees(math.atan2(descent_m[1], descent_m[0]))
angle_cm = math.degrees(math.atan2(descent_cm_in_metres[1], descent_cm_in_metres[0]))
print("steepest descent, metre coordinates, angle in the (x, y) plane:     ", round(angle_m, 2))
print("steepest descent, centimetre coordinates, angle in the (x, y) plane:", round(angle_cm, 2))
```
<!-- out:045-15 -->
```text
gradient with x in metres:      (4.0, 4.0)
gradient with x in centimetres: (0.04, 4.0)
predicted change for a 2 cm move, metres:      0.08
predicted change for a 2 cm move, centimetres: 0.08
steepest descent, metre coordinates, angle in the (x, y) plane:      -135.0
steepest descent, centimetre coordinates, angle in the (x, y) plane: -90.01
```

- `f_cm(u, y)` is `f̃`: it converts centimetres to metres and calls `f`.
- `grad_m` and `grad_cm` are gradients by central differences in the two coordinate systems, each a tuple of two numbers.
- The two "predicted change" lines multiply the first gradient component by the same physical move described in each unit.
- `descent_cm_in_metres` divides the first component by 100 to express the centimetre-coordinate step in metres.
- `math.atan2(y, x)` gives the direction angle in radians and uses both input signs to choose the quadrant. For `(−4,−4)`, `math.atan2(-4, -4)` returns `−3π/4` radians, approximately `−2.356194490192345`. `math.degrees` multiplies by `180/π`, converting that angle to `−135` degrees: down-left. `math.atan(1)` instead returns `π/4` radians, approximately `0.7853981633974483`; after conversion this is `+45` degrees, the opposite direction. The snippet converts both of its `atan2` results to degrees before printing.

What to notice: the gradients are `(4, 4)` and `(0.04, 4)`. The predictions agree: `0.08` both times. The steepest-descent directions do not: `−135` degrees against about `−90.01` degrees.

**Picture.** Look first at the left panel: the contours of `f` with `x` in metres, and the steepest-descent arrow at the dot, perpendicular to the contour. The middle panel shows the same function with the horizontal axis in centimetres, plotted with equal scales on both axes as the Euclidean norm requires. The ovals have become extremely flat in the vertical direction when compared with their width, so near the dot the contours are almost horizontal lines, and the arrow perpendicular to them points almost straight down. The right panel puts both arrows back in the metre plane: solid for the metre-coordinate direction, dashed for the centimetre-coordinate direction. Conclude: each arrow is perpendicular to the contours in its own coordinates, and the two choices disagree about which way is steepest.

![Three panels: contours and a descent arrow with x in metres; the same with x in centimetres, where the contours near the point are nearly horizontal and the arrow points down; both arrows drawn together in the metre plane, almost 45 degrees apart](../../figures/045_units_change_direction.png)

**Common mistake.** Comparing gradient components across parameters with different scales and concluding that the parameter with the largest component "matters most". In the snippet, the first component is 4 in metres and 0.04 in centimetres for the same physical dependence. The repair: compare predicted changes for stated, comparable moves, or state the coordinates and the norm before speaking of magnitude or direction.

**Why a researcher cares.** This is why input features are normalised before training, why initialisation scales are chosen with care, and why Adam rescales each parameter's moving average of gradients by a running estimate based on squared gradients: line 449 of [code/09_transformer_numpy_backprop.py](../../../code/09_transformer_numpy_backprop.py) divides by `np.sqrt(v_hat) + self.eps`, a per-parameter rescaling of the coordinates. [Line by line part 8, section 8.14](../../../tutorial/00_transformer_line_by_line_8_backward_pass_part_1.md) walks through that optimiser one line at a time. A researcher who believes "the gradient is the best direction" without the words "in these coordinates" cannot explain why plain gradient descent and Adam move differently from the same gradient.

## Mental model

The total derivative is a small linear model of a possibly nonlinear function near one point. Partials reveal how that model acts on coordinate directions; a Jacobian stores the entire linear map. A gradient is the Euclidean vector representing a scalar-output derivative. Existing numbers in a table do not by themselves prove a reliable local model.

## Speaking the language

Read `J_F(a)h` as “the Jacobian at a applied to input perturbation h.” Read `∂F_i/∂x_j` as “output component i's partial derivative with respect to input coordinate j.” Say “output rows and input columns,” “remainder smaller than first order,” and “unit directional derivative.”

## Translation practice

“Predict the output change when all parameters move together” becomes `ΔF≈J_F(a)h`, under differentiability. “Vary one parameter while holding the rest fixed” becomes a partial derivative. Repair “the gradient is a vector of proposed new parameter values”: it represents local rates of change; an update rule must still choose a sign, scale, and policy.

## Exercises

1. Find both partial derivatives of `f(x,y)=3x²y+y³` at (1,2).
2. A map has five inputs and two outputs. What is its Jacobian shape? What are the shapes of its input and output perturbations?
3. For the displayed F at (2,3), apply its Jacobian to h=(1,−1). Compute the exact nonlinear output change and the remainder.
4. Explain why zero partials at the origin do not prove differentiability for xy/(x²+y²), extended by zero.
5. For g=x³/(x²+y²), calculate the origin's directional derivatives along (1,0), (0,1), and (1,1). Why can no linear map represent all three?
6. For the quadratic objective at (3,−1), calculate directional derivatives along (1,0), (0,1), and (−1,−1)/sqrt(2).
7. Give a differentiable scalar function with zero gradient at the origin that has a minimum, and another that has a maximum.
8. If the remainder satisfies `‖r(h)‖≤7‖h‖²` near zero, prove differentiability with the proposed linear map.
9. What additional condition on nearby partial derivatives supplies the sufficient differentiability theorem proved in this lesson?
10. If a position parameter changes from meters to centimeters, explain why an unchanged numerical gradient would generally predict the wrong physical effect.

## Worked solutions

1. The derivatives are 6xy and 3x²+3y², giving twelve and fifteen. The other variable remains fixed in each derivative.
2. Two-by-five. Input perturbations have five components and predicted output perturbations two.
3. The linear change is (3,1,3). At (3,2), F=(11,6,−1), so the actual change from (7,6,−4) is (4,0,3). The remainder is (1,−1,0), matching (h₁²,h₁h₂,0). This large h has no promise of a small relative error.
4. Along x=y≠0 the value is 1/2, whereas its origin value is zero. It is not continuous there, contradicting a necessary consequence of differentiability.
5. The values are one, zero, and 1/2. A linear map taking the first two directions to one and zero must take their sum to one, not 1/2.
6. The dot products with (4,4) are four, four, and −4sqrt(2). The last direction has unit length and is steepest descent in this norm.
7. x²+y² has a minimum; −x²−y² has a maximum. Both have zero gradient at the origin, so the gradient alone cannot decide the type.
8. For h≠0, `‖r(h)‖/‖h‖≤7‖h‖→0`. This is exactly the total-differentiability remainder criterion.
9. The partials must exist throughout a neighborhood and be continuous at the point. Merely existing at the point does not supply control over the coordinate-segment remainders.
10. One centimeter is 1/100 of a meter. The derivative per centimeter is 1/100 of the derivative per meter, so multiplying by the corresponding numeric displacement preserves the physical output change.

## Checkpoint

Write a two-input, three-output map, derive its Jacobian, and check a local linear prediction with an exact remainder. Then explain a counterexample where partial derivatives mislead. For a scalar objective, state the norm and parameter units before describing its gradient as the steepest direction.

## Thinking like a researcher

### Questions to ask every time

Use this list, in this order, whenever a derivative of a function with several inputs appears in a paper, a code review or your own derivation.

1. **How many inputs and how many outputs?** Say the shape of the Jacobian before anything else: outputs by inputs.
2. **At which point is the derivative taken?** A Jacobian is a table of formulas until a point is substituted. "The Jacobian" with no point is incomplete.
3. **Which object is meant: a partial derivative, a directional derivative, a gradient, a Jacobian or the total derivative?** A partial derivative is one number (one input moves). A directional derivative is one number (the input moves along one direction). A gradient is a vector (scalar output only). A Jacobian is a matrix. The total derivative is the linear map the matrix represents, together with the guarantee about the remainder.
4. **Is the function differentiable at this point, and by which argument?** Continuous partial derivatives in a neighborhood is the usual argument. Look for `max`, `abs`, division by something that can be zero, and square roots at zero.
5. **What is the remainder, and how does it scale?** If the function has continuous second derivatives near the point, the linear-prediction error is bounded by a constant times `‖h‖²` for small `h`. Along a fixed direction with a nonzero quadratic term, halving the step reduces the error by a factor approaching four; the factor need not be at least four. For this lesson's `x²y+3y` at `(2,1)`, take `h=(−t,−t)`: the remainder is `5t²−t³`. At `t=1/10` and `t=1/20`, it is `49/1000` and `99/8000`, so the reduction factor is `392/99<4`. If the quadratic term vanishes, inspect what remains. For `x−2y` the remainder is zero, and for `x³+y³` at the origin it is `h₁³+h₂³`, which is divided by 8 when the step is halved.
6. **In which coordinates and units?** The numbers in a gradient change when an input is rescaled. So does the "steepest" direction.
7. **Was the derivative checked in a direction that is not a coordinate axis?** Coordinate checks test the columns of the matrix. A random-direction check tests the claim that the matrix predicts every small change.
8. **Does a second route agree?** Exact fractions against formulas; finite differences against formulas; a hand expansion against both.

### Where this lives in real systems

Each pointer below was checked by opening the file.

- **Column-by-column finite differences.** [code/09_transformer_numpy_backprop.py](../../../code/09_transformer_numpy_backprop.py), lines 457 to 470: `numerical_gradient` perturbs one entry at a time, up and down by `eps=1e-5`, and stores `(fp - fm) / (2 * eps)`.
- **The discipline around that check.** [Chapter 15, section 15.10](../../../tutorial/15_backprop_by_hand.md): central differences, 64-bit floats, relative error, and the table of what each kind of mismatch means.
- **A Jacobian that is never built.** The same file, line 217: the softmax backward pass `p * (dp - (dp * p).sum(axis=-1, keepdims=True))` applies the Jacobian `diag(p) − p pᵀ` to a vector. [Chapter 15, section 15.6](../../../tutorial/15_backprop_by_hand.md) derives it.
- **A gradient has the shape of its parameter.** [Line by line part 8, section 8.4](../../../tutorial/00_transformer_line_by_line_8_backward_pass_part_1.md).
- **"Nudge one input, watch the output".** [Line by line part 8, section 8.2](../../../tutorial/00_transformer_line_by_line_8_backward_pass_part_1.md) introduces the derivative with that sentence; it is the partial derivative of this lesson.
- **A step against a moving average of gradients, rescaled per parameter.** [code/09_transformer_numpy_backprop.py](../../../code/09_transformer_numpy_backprop.py), line 449, inside the Adam optimiser.

### A small investigation

**Question.** A finite-difference gradient uses a step `t`. Is a smaller step always better?

**Prediction, written before running.** There are two sources of error. The first is the remainder of the local model (the mathematics): for the one-sided quotient `[f(a+t e_j)−f(a)]/t` it is proportional to `t`; for the central quotient `[f(a+t e_j)−f(a−t e_j)]/(2t)` it is proportional to `t²` (lesson 040). The second is floating-point rounding: the two function values agree in most of their digits, the subtraction cancels those digits, and the division by a small `t` magnifies what is left. Rounding error should grow as `t` shrinks. So the total error should fall, reach a lowest point, then rise. The central difference should reach its lowest point at a larger `t` than the one-sided difference and reach a lower error there.

**Method.** Use `f(x,y)=exp(x)·sin(y)+x²y` at `(1,2)`. Its exact partial derivative in `x` is `exp(x)·sin(y)+2xy` (lesson 041 for `exp`; `sin(y)` is a constant multiplier). Compute both quotients for `t=10⁻¹` down to `10⁻¹²` and print the absolute error of each.

**Criterion, decided before running.** The prediction is supported if (a) for the larger steps, the one-sided error falls by about 10 per row and the central error by about 100 per row; (b) both columns have an interior minimum; (c) the central minimum occurs at a larger `t` and is at least a hundred times smaller.

<!-- run:045-16 -->
```python
import math

def f(x, y):
    return math.exp(x) * math.sin(y) + x * x * y

a = (1.0, 2.0)
exact = math.exp(a[0]) * math.sin(a[1]) + 2 * a[0] * a[1]
print("exact partial derivative in x:", round(exact, 12))
print("step      one-sided error   central error")
best_one, best_central = (None, math.inf), (None, math.inf)
for k in range(1, 13):
    t = 10.0 ** (-k)
    one_sided = (f(a[0] + t, a[1]) - f(a[0], a[1])) / t
    central = (f(a[0] + t, a[1]) - f(a[0] - t, a[1])) / (2 * t)
    e_one, e_central = abs(one_sided - exact), abs(central - exact)
    print(f"1e-{k:02d}     {e_one:15.3e}   {e_central:13.3e}")
    if e_one < best_one[1]:
        best_one = (k, e_one)
    if e_central < best_central[1]:
        best_central = (k, e_central)
print(f"smallest one-sided error at step 1e-{best_one[0]:02d}")
print(f"smallest central error at step 1e-{best_central[0]:02d}")
print("central minimum is smaller by a factor of at least 100:", best_central[1] * 100 <= best_one[1])
```
<!-- out:045-16 -->
```text
exact partial derivative in x: 6.471726672005
step      one-sided error   central error
1e-01           3.278e-01       4.122e-03
1e-02           3.240e-02       4.120e-05
1e-03           3.236e-03       4.120e-07
1e-04           3.236e-04       4.120e-09
1e-05           3.236e-05       7.003e-11
1e-06           3.236e-06       5.517e-10
1e-07           3.401e-07       2.557e-09
1e-08           3.808e-08       6.325e-09
1e-09           1.370e-06       4.822e-07
1e-10           3.147e-06       1.294e-06
1e-11           7.420e-05       1.462e-05
1e-12           1.318e-03       4.295e-04
smallest one-sided error at step 1e-08
smallest central error at step 1e-05
central minimum is smaller by a factor of at least 100: True
```

**Result.** Read the table. In the first rows the one-sided error falls by a factor of about 10 per row and the central error by about 100 per row: criterion (a). Both columns then stop falling and rise, with errors that jump about irregularly: criterion (b). The last three lines report where each minimum is and that the central minimum is the smaller by more than the factor asked for: criterion (c). The prediction is supported. The practical reading: a step near `1e-5` or `1e-6` with a central difference in 64-bit floats, which is the choice made in the main tutorial's gradient checks.

**What would have changed my mind.** An error that kept falling down to `1e-12` would have refuted the rounding part of the prediction. A central error falling by only 10 per row would have meant the function was not as smooth as assumed, or the quotient was coded one-sided by mistake. The irregular numbers in the rising part depend on the machine's rounding and should not be read digit by digit; only their growth is the finding.

### Say it in one minute

"A function of several inputs can change in many directions, so one slope is not enough. A partial derivative is the slope when one input moves and the rest are held at their values. Put every output's partial derivative with respect to every input into a table, outputs by inputs, and you have the Jacobian. The function is differentiable at a point when that table, used as a linear map, predicts the output change for every small input change with an error that shrinks faster than the change itself. Partial derivatives existing is not enough for that; partial derivatives being continuous near the point is enough. For one output, the table is one row; stood up as a column it is the gradient. The slope in any direction is the gradient dotted with that direction, so the gradient points the steepest way up, its length is the steepest slope, and, wherever it is not zero and a differentiable contour curve with a nonzero tangent exists, it is perpendicular to that tangent. All of that is first-order, at one point, in the chosen coordinates: change the units of an input and the steepest direction changes. To check any of it, nudge one input at a time for the columns, then nudge along a random direction for the claim as a whole."

## More practice, fully worked

Work each problem on paper before reading its solution.

### Problem 1 (routine, by hand)

For `f(x,y)=x³y²−2x`, find `∂f/∂x`, `∂f/∂y` and the gradient at `(1,−1)`. Confirm `∂f/∂y(1,−1)` from the limit definition.

**Solution.**

1. `∂f/∂x`: hold `y`. In `x³y²`, `y²` is a constant multiplier and the power rule gives `3x²`. So that term gives `3x²y²`. The term `−2x` gives `−2`. `∂f/∂x = 3x²y²−2`.
2. `∂f/∂y`: hold `x`. In `x³y²`, `x³` is a constant multiplier and the power rule gives `2y`. So that term gives `2x³y`. The term `−2x` has no `y`: 0. `∂f/∂y = 2x³y`.
3. At `(1,−1)`: `3·1·1−2 = 1` and `2·1·(−1) = −2`. `∇f(1,−1) = (1,−2)`.
4. Limit definition for `y`: `f(1,−1+t) = 1·(−1+t)²−2 = 1−2t+t²−2 = −1−2t+t²`.
5. `f(1,−1) = 1·1−2 = −1`.
6. Difference: `−2t+t²`. Divide by `t≠0`: `−2+t`. Limit as `t→0`: `−2`. It matches step 3.

### Problem 2 (by hand, a Jacobian and a prediction)

Let `G(x,y)=(xy², x+y, x²)`. Find `J_G(1,2)`. Use it to predict `G(1.1,1.9)−G(1,2)`, then compute the true change and the remainder.

**Solution.**

1. Shape first: three outputs, two inputs, so 3-by-2.
2. Row 1, `G₁=xy²`: `∂/∂x = y²`; `∂/∂y = 2xy`.
3. Row 2, `G₂=x+y`: `∂/∂x = 1`; `∂/∂y = 1`.
4. Row 3, `G₃=x²`: `∂/∂x = 2x`; `∂/∂y = 0`.
5. At `(1,2)`: `[[4,4],[1,1],[2,0]]`.
6. The change is `h=(0.1,−0.1)`. Prediction `J h`: row 1, `4(0.1)+4(−0.1) = 0`; row 2, `0.1−0.1 = 0`; row 3, `2(0.1)+0 = 0.2`. So `(0, 0, 0.2)`.
7. True values: `G(1,2) = (4, 3, 1)`. `G(1.1,1.9) = (1.1·3.61, 3.0, 1.21) = (3.971, 3, 1.21)`.
8. True change: `(−0.029, 0, 0.21)`.
9. Remainder: true minus predicted, `(−0.029, 0, 0.01)`.
10. Check by expansion. `G₁ = (1+h₁)(2+h₂)² = (1+h₁)(4+4h₂+h₂²)`, whose terms with two or more factors of `h` are `h₂²+4h₁h₂+h₁h₂²`. With `h=(0.1,−0.1)`: `0.01−0.04+0.001 = −0.029`. And `G₃ = (1+h₁)² = 1+2h₁+h₁²`, remainder `h₁²=0.01`. Both match step 9.

Notice in step 6 that the predicted change of the first output is zero although the true change is not: the direction `(1,−1)` is tangent to the contour line `xy² = 4` of `G₁` at `(1,2)` (the row of `G₁`'s partial derivatives there is `(4,4)`, and `(4,4)·(1,−1) = 0`), so the first-order change vanishes and only the remainder is left. The straight line does leave the curved contour: `G₁(1.1,1.9) = 3.971`, not 4, and that departure is the remainder `−0.029`.

### Problem 3 (find and repair the error)

A colleague writes this numerical Jacobian and tests it on `Q(x,y)=(x²+y, xy)` at `(2,3)`. The true Jacobian is `[[2x,1],[y,x]] = [[4,1],[3,2]]`. Find the error from the output, and repair it.

<!-- run:045-17 -->
```python
import numpy as np

def Q(v):
    x, y = v
    return np.array([x * x + y, x * y])

def jacobian_buggy(func, point, step=1e-6):
    point = np.asarray(point, dtype=float)
    n = point.size
    m = func(point).size
    J = np.zeros((n, m))
    for j in range(n):
        plus, minus = point.copy(), point.copy()
        plus[j] += step
        minus[j] -= step
        J[j] = (func(plus) - func(minus)) / (2 * step)
    return J

def jacobian_repaired(func, point, step=1e-6):
    point = np.asarray(point, dtype=float)
    n = point.size
    m = func(point).size
    J = np.zeros((m, n))
    for j in range(n):
        plus, minus = point.copy(), point.copy()
        plus[j] += step
        minus[j] -= step
        J[:, j] = (func(plus) - func(minus)) / (2 * step)
    return J

a = np.array([2.0, 3.0])
h = np.array([0.001, 0.0])
actual = Q(a + h) - Q(a)
for name, maker in [("buggy", jacobian_buggy), ("repaired", jacobian_repaired)]:
    J = maker(Q, a)
    print(name)
    print(np.round(J, 6))
    print("  prediction J @ h:", np.round(J @ h, 6), " actual change:", np.round(actual, 6))
```
<!-- out:045-17 -->
```text
buggy
[[4. 3.]
 [1. 2.]]
  prediction J @ h: [0.004 0.001]  actual change: [0.004001 0.003   ]
repaired
[[4. 1.]
 [3. 2.]]
  prediction J @ h: [0.004 0.003]  actual change: [0.004001 0.003   ]
```

**Solution.** The buggy table is `[[4,3],[1,2]]`: the transpose of the true Jacobian. The cause is two lines. `J = np.zeros((n, m))` shapes the table inputs by outputs, and `J[j] = ...` writes the result of nudging input `j` into **row** `j`. One nudge produces one **column** of the Jacobian. No error is raised, because here `m=n=2` and every shape fits. The symptom is in the prediction: nudging only `x` by 0.001 changes the outputs by about `(0.004, 0.003)`, and the buggy table predicts `(0.004, 0.001)`. The repair is `np.zeros((m, n))` and `J[:, j] = ...`. The habit that catches it early: test on a function with different numbers of inputs and outputs, where the wrong shape raises an error at once.

### Problem 4 (explain aloud)

Explain to a colleague, in under a minute and without writing anything, the difference between "the partial derivatives of f exist at a" and "f is differentiable at a". Give one example.

**Model answer.** "The partial derivatives existing means: if I move one input at a time, along each coordinate axis, the output has a slope. That is a statement about a few straight lines through the point. Differentiable means much more: there is one linear map that predicts the output change for every small move, in any direction, with an error that goes to zero faster than the size of the move. If the function is differentiable, the linear map's matrix is made of the partial derivatives, so the partial derivatives exist. The converse is false. Take x y over x squared plus y squared, set to zero at the origin. Along both axes it is zero, so both partial derivatives at the origin are zero. Along the diagonal it equals one half, however close to the origin you go. It is not even continuous there, so it cannot be differentiable. What makes the converse true is an extra hypothesis: the partial derivatives exist near the point and are continuous at it."

### Problem 5 (coding)

Write a function `directional_check(func, grad, point, trials, seed)` that draws random unit directions `v` and returns the largest difference between the central-difference slope along `v` and the prediction `grad·v`. Apply it to (a) `f(x,y)=x²y+3y` at `(2,1)` with gradient `(4,7)`, and (b) `g(x,y)=x³/(x²+y²)` at the origin with the "gradient" `(1,0)` assembled from its partial derivatives. Also run a coordinate-only check on both.

<!-- run:045-18 -->
```python
import numpy as np

def f(v):
    x, y = v
    return x * x * y + 3 * y

def g(v):
    x, y = v
    if x == 0.0 and y == 0.0:
        return 0.0
    return x ** 3 / (x * x + y * y)

def slope(func, point, v, step=1e-6):
    return (func(point + step * v) - func(point - step * v)) / (2 * step)

def coordinate_check(func, grad, point):
    worst = 0.0
    for j in range(point.size):
        e = np.zeros(point.size)
        e[j] = 1.0
        worst = max(worst, abs(slope(func, point, e) - grad[j]))
    return worst

def directional_check(func, grad, point, trials=5, seed=0):
    rng = np.random.default_rng(seed)
    worst = 0.0
    for _ in range(trials):
        v = rng.normal(size=point.size)
        v = v / np.linalg.norm(v)
        worst = max(worst, abs(slope(func, point, v) - grad @ v))
    return worst

cases = [("x^2 y + 3y at (2, 1)", f, np.array([4.0, 7.0]), np.array([2.0, 1.0])),
         ("x^3/(x^2+y^2) at (0, 0)", g, np.array([1.0, 0.0]), np.array([0.0, 0.0]))]
for name, func, grad, point in cases:
    print(name)
    print(f"  coordinate check, largest mismatch:  {coordinate_check(func, grad, point):.2e}")
    print(f"  directional check, largest mismatch: {directional_check(func, grad, point):.2e}")
```
<!-- out:045-18 -->
```text
x^2 y + 3y at (2, 1)
  coordinate check, largest mismatch:  3.54e-10
  directional check, largest mismatch: 1.17e-09
x^3/(x^2+y^2) at (0, 0)
  coordinate check, largest mismatch:  0.00e+00
  directional check, largest mismatch: 3.71e-01
```

**Solution.** `slope` is a central difference along a direction. `coordinate_check` uses the unit vectors `e_j`. `directional_check` draws a random vector with `rng.normal`, divides it by its norm to make a unit vector, and compares the slope with `grad @ v`, the dot product. For the smooth function both checks report a mismatch near the rounding level (about `1e-9` or smaller). For `g` at the origin the coordinate check reports a mismatch of exactly zero, and the directional check reports a mismatch of about `0.37`: the table `(1,0)` is not a derivative, and only the directional check sees it. Five random directions are enough here because the failure is not confined to special directions.

### Problem 6 (connects to machine learning)

A linear model with two weights predicts `ŷ = w₁x₁+w₂x₂` (read `ŷ` as "y hat": the model's prediction for an example whose inputs are `x₁` and `x₂`). There are two training examples: inputs `(1,2)` with target 1, and inputs `(3,1)` with target 2. The **residual** of an example is its prediction minus its target, `r_i = ŷ_i − y_i`, where `y_i` is the target of example `i`. (Some books use target minus prediction; that flips the sign of every residual and of the Jacobian in (b), and leaves the loss and its gradient unchanged.) The loss is half the sum of squared errors, `L = ½(r₁²+r₂²)`. At `w=(1,1)`: (a) compute the residuals and the loss; (b) write the Jacobian of the residual map `w ↦ (r₁, r₂)` and state its shape rule (read `w ↦ (r₁, r₂)` as "w maps to r one, r two": the function that takes the weights and returns the two residuals); (c) compute the gradient of the loss with respect to `w` by hand; (d) check it in Python.

**Solution.**

1. Residual of example 1: prediction `1·1+1·2 = 3`, minus target 1, gives `2`.
2. Residual of example 2: prediction `1·3+1·1 = 4`, minus target 2, gives `2`.
3. Loss: `½(2²+2²) = ½·8 = 4`.
4. The residual map is `r(w) = (w₁·1+w₂·2−1, w₁·3+w₂·1−2)`. Two outputs (one per example), two inputs (one per weight). Its Jacobian has rows for examples and columns for weights: `∂r₁/∂w₁=1`, `∂r₁/∂w₂=2`, `∂r₂/∂w₁=3`, `∂r₂/∂w₂=1`. So `J_r = [[1,2],[3,1]]`, which is the data matrix `X` itself. Shape rule: examples by weights, that is outputs by inputs.
5. The loss is `L = ½(r₁²+r₂²)`. Hold `w₂` fixed and differentiate with respect to `w₁`. By the single-variable chain rule on each term, the derivative of `r₁²` is `2r₁·∂r₁/∂w₁`, and likewise for `r₂²`. So `∂L/∂w₁ = ½·(2r₁·∂r₁/∂w₁ + 2r₂·∂r₂/∂w₁)`. The `½` cancels the `2`: `∂L/∂w₁ = r₁·∂r₁/∂w₁ + r₂·∂r₂/∂w₁ = 2·1+2·3 = 8`.
6. `∂L/∂w₂ = r₁·∂r₁/∂w₂ + r₂·∂r₂/∂w₂ = 2·2+2·1 = 6`.
7. So `∇L(1,1) = (8,6)`. In matrix form steps 5 and 6 read `∇L = Xᵀr`: the **transpose** of the Jacobian applied to the residuals. Lesson 046 explains why the transpose appears whenever a sensitivity is carried backward.

<!-- run:045-19 -->
```python
import numpy as np

X = np.array([[1.0, 2.0], [3.0, 1.0]])
y = np.array([1.0, 2.0])

def loss(w):
    r = X @ w - y
    return 0.5 * (r @ r)

w = np.array([1.0, 1.0])
r = X @ w - y
print("residuals:", r, " loss:", loss(w))
grad_formula = X.T @ r
print("gradient by the formula X^T r:", grad_formula)

step = 1e-6
grad_numeric = np.zeros(2)
for j in range(2):
    e = np.zeros(2)
    e[j] = 1.0
    grad_numeric[j] = (loss(w + step * e) - loss(w - step * e)) / (2 * step)
print("gradient by central differences:", np.round(grad_numeric, 6))

for rate in (0.01, 0.1, 0.2):
    print(f"step size {rate}: loss after one step against the gradient = {loss(w - rate * grad_formula):.4f}")
```
<!-- out:045-19 -->
```text
residuals: [2. 2.]  loss: 4.0
gradient by the formula X^T r: [8. 6.]
gradient by central differences: [8. 6.]
step size 0.01: loss after one step against the gradient = 3.0650
step size 0.1: loss after one step against the gradient = 0.5000
step size 0.2: loss after one step against the gradient = 10.0000
```

The formula and the finite differences agree on `(8, 6)`. The last three lines repeat this lesson's warning in a machine-learning setting: one small step against the gradient lowers the loss from 4, and a step that is too large raises it. This two-weight model is the whole of [Line by line part 8, section 8.10](../../../tutorial/00_transformer_line_by_line_8_backward_pass_part_1.md) in miniature, where `dW` for a `Linear` layer is derived from single entries.

### Problem 7 (hard: a proof from the definition, and a function that fails it)

(a) Prove from the definition that `f(x,y)=xy` is differentiable at every point `(a,b)`, and give a bound on the remainder. (b) Show that `k(x,y)=sqrt(|xy|)` has both partial derivatives at the origin and is not differentiable there.

**Solution.**

(a)

1. Expand: `f(a+h₁,b+h₂) = (a+h₁)(b+h₂) = ab + bh₁ + ah₂ + h₁h₂`. (Distributive law.)
2. Compare with the model: `f(a,b)=ab`; the linear part is `bh₁+ah₂`, that is the row `[b a]` applied to `h`; the remainder is `r(h)=h₁h₂`.
3. Bound the remainder: `(|h₁|−|h₂|)² ≥ 0`, because a square is never negative. Expanding, `h₁²−2|h₁h₂|+h₂² ≥ 0`, so `2|h₁h₂| ≤ h₁²+h₂² = ‖h‖²`. Hence `|r(h)| ≤ ½‖h‖²`.
4. Divide by `‖h‖>0`: `|r(h)|/‖h‖ ≤ ½‖h‖ → 0`.
5. So `f` is differentiable at `(a,b)`, with gradient `(b,a)`. This is the product rule in two variables: each input's partial derivative is the other input.

(b)

1. On the x-axis: `k(t,0) = sqrt(|t·0|) = 0`. Quotient `(0−0)/t=0`. So `∂k/∂x(0,0)=0`. In the same way `∂k/∂y(0,0)=0`.
2. If `k` were differentiable at the origin, its matrix would be `[0 0]`, the prediction would be 0 for every `h`, and the remainder would be `r(h)=k(h)`.
3. Take `h=(t,t)` with `t>0`: `k(t,t) = sqrt(t²) = t`, and `‖h‖ = t·sqrt(2)`.
4. The ratio `|r(h)|/‖h‖ = t/(t·sqrt(2)) = 1/sqrt(2) ≈ 0.707` for every `t>0`.
5. The ratio does not tend to 0 along the diagonal. So `k` is not differentiable at the origin. (It is continuous there. Write the input as `h = (x, y)`, so `h₁ = x` and `h₂ = y`. Step 3 of part (a) gives `|h₁h₂| ≤ ½‖h‖²`; both sides are nonnegative, so taking square roots keeps the order: `k(h) = sqrt(|xy|) ≤ sqrt(½‖h‖²) = ‖h‖/sqrt(2)`. As `h→0` the right side tends to 0, so `k(h)` tends to `0 = k(0,0)`. So this is a failure of the second kind: continuous, with partial derivatives, and still no total derivative.)

## Notebook

The companion notebook is [pq045_multivariable_derivatives_and_jacobians.ipynb](../../../notebooks/prereq_steps/pq045_multivariable_derivatives_and_jacobians.ipynb). It follows this lesson in order. Each code cell is preceded by what it does, a "Say it aloud" line and a "Predict first" prompt, and is followed by "What to notice". Values you can change are marked `# <- edit me`: the base point, the perturbation, the step of a difference quotient, the direction of a slice, and the factor of a unit change. The notebook draws this lesson's figures live from your numbers, adds a plot of slope against direction that you can move to any point, and ends with five "Try it" exercises with worked answers that run. Its source of truth is the paired file `notebooks/prereq_steps/pq045_multivariable_derivatives_and_jacobians.py`.

## Sources

Every URL below was opened on 2026-12-08, and the cited statement was read on the page.

**Primary sources**

1. OpenStax, *Calculus Volume 3*, section 4.3 "Partial Derivatives", <https://openstax.org/books/calculus-volume-3/pages/4-3-partial-derivatives>, accessed 2026-12-08. Gives the limit definitions of the two partial derivatives of a function of two variables and the rule to "treat all independent variables, other than the variable with respect to which we are differentiating, as constants". Used in "Step by step: partial derivatives and the Jacobian".
2. OpenStax, *Calculus Volume 3*, section 4.4 "Tangent Planes and Linear Approximations", <https://openstax.org/books/calculus-volume-3/pages/4-4-tangent-planes-and-linear-approximations>, accessed 2026-12-08. States the definition of differentiability with an error term whose ratio to the distance tends to zero, Theorem 4.6 ("Differentiability Implies Continuity"), Theorem 4.7 ("Continuity of First Partials Implies Differentiability"), and the example `xy/(x²+y²)` extended by zero, whose partial derivatives at the origin are zero while the function is not differentiable there. Used in the step-by-step parts on the total derivative, on the two misleading functions and on continuous partial derivatives.
3. OpenStax, *Calculus Volume 3*, section 4.6 "Directional Derivatives and the Gradient", <https://openstax.org/books/calculus-volume-3/pages/4-6-directional-derivatives-and-the-gradient>, accessed 2026-12-08. States the directional derivative as a dot product with the gradient, Theorem 4.13 (the directional derivative is maximised in the direction of the gradient, with maximum value the gradient's norm, and minimised in the opposite direction) and Theorem 4.14 (the gradient is normal to the level curve). Used in "Step by step: the gradient, directional derivatives and steepest descent".
4. NumPy Developers, "`numpy.matmul`", NumPy v2.5 Manual, <https://numpy.org/doc/stable/reference/generated/numpy.matmul.html>, accessed 2026-12-08. States that a 1-D second argument is promoted to a matrix by appending a 1 to its dimensions, that `ValueError` is raised "if the last dimension of x1 is not the same size as the second-to-last dimension of x2", and that "the `@` operator can be used as a shorthand for `np.matmul` on ndarrays". Used for the error shown in snippet 045-05 and every `@` in the lesson.
5. NumPy Developers, "`numpy.linalg.norm`", NumPy v2.5 Manual, <https://numpy.org/doc/stable/reference/generated/numpy.linalg.norm.html>, accessed 2026-12-08. States that with `ord=None` the result is the 2-norm for vectors and the Frobenius norm for matrices. Used in snippets 045-07, 045-11 and 045-18.
6. NumPy Developers, "Random Generator", NumPy v2.5 Manual, <https://numpy.org/doc/stable/reference/random/generator.html>, accessed 2026-12-08. Describes `numpy.random.default_rng` ("Construct a new Generator with the default BitGenerator (PCG64)") and its `seed` argument. Used for the fixed seeds in snippets 045-07 and 045-18.
7. Python Software Foundation, "`math` — Mathematical functions", Python 3.13 documentation, <https://docs.python.org/3.13/library/math.html>, accessed 2026-12-08. Documents `math.hypot` as the Euclidean norm. Both `math.atan` and `math.atan2` return radians; `atan2` uses both coordinate signs to select the quadrant. `math.degrees` converts radians to degrees, while `math.radians` converts degrees to radians. Snippet 045-15 converts `atan2` to degrees before printing `−135`; an `atan(1)` result would convert to `+45`. Used in snippets 045-01, 045-06, 045-12, 045-14 and 045-15.
8. Python Software Foundation, "`fractions` — Rational numbers", Python 3.13 documentation, <https://docs.python.org/3.13/library/fractions.html>, accessed 2026-12-08. States that `Fraction(numerator, denominator)` returns an exact rational value. Used in every snippet that computes with exact fractions.
9. Andrej Karpathy and co-authors, "CS231n: Neural Networks Part 3: Learning and Evaluation", Stanford University course notes, <https://cs231n.github.io/neural-networks-3/>, accessed 2026-12-08. States that the centered difference formula has error of order `h²` against order `h` for the one-sided formula, warns against single precision in a gradient check, and describes "kinks" (non-differentiable parts of an objective, introduced by functions such as ReLU) as a source of inaccuracy in gradient checking. Used in "A small investigation" and in the researcher's note on the two misleading functions.
10. Diederik P. Kingma and Jimmy Ba, "Adam: A Method for Stochastic Optimization", arXiv:1412.6980, <https://arxiv.org/abs/1412.6980>, accessed 2026-12-08. The abstract states that the method is based on adaptive estimates of lower-order moments and "is invariant to diagonal rescaling of the gradients". Used in "Step by step: coordinates, units and the meaning of steepest".

**Secondary sources to expand with**

- Wikipedia, "Jacobian matrix and determinant", <https://en.wikipedia.org/wiki/Jacobian_matrix_and_determinant>: the `m×n` convention used in this lesson, the statement that "the Jacobian matrix represents the total derivative of f at every point where f is differentiable", and the remark that a function need not be differentiable for its Jacobian matrix to be defined.
- OpenStax, *Calculus Volume 3*, chapter 4 as a whole (the three sections above and their exercises): several hundred practice problems on partial derivatives, tangent planes and gradients with answers to the odd-numbered ones.
- The main tutorial's own treatment: [Mathematics foundations 3A, from change to gradient](../../../tutorial/00_math_foundations_3a_change_to_gradient.md), which reaches the gradient by a slower single-variable route and can be read beside this lesson.

**Unverified**

- Nothing in this lesson's added text rests on an unopened source. The words "nabla" and "del" for the symbol `∇`, and the pronunciation given for "Jacobian", are common usage and were not checked against a dictionary.

[Previous lesson](044_fundamental_theorem_and_integration_methods.md) · [Next lesson](046_multivariable_chain_rule_and_reverse_mode.md) · [Course map](../../COURSE_MAP.md)
