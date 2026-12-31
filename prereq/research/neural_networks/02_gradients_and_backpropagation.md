# 02 Gradients and backpropagation from scalar equations

<!-- steps-layer: 2026-12-08 -->

This chapter has a step-by-step layer added on 2026-12-08. The original text is unchanged. After each section there is a "Step by step" part that slows the section down: how to say each formula aloud, which questions to ask, the arithmetic by hand with one operation per step, the same calculation in Python explained line by line, and a picture. Run every snippet yourself and write down your prediction first. One network runs through the whole layer: two inputs, two tanh hidden units, one sigmoid output, the shape of chapter 01's hand-chosen network, here with starting parameters that are not yet good. Its loss on one example is computed by hand, every local derivative is written down, backpropagation fills a table of adjoints one node at a time, and the nine gradient entries are then compared digit by digit with central differences and with `torch` autograd. One gradient-descent step is done by hand, and the loss is checked to fall.

The network and the example, fixed for the whole chapter:

```text
inputs  x = (2, −1)        target  y = 0
W = [[ 0.5, 0.2],          b = (0.1, −0.2)        v = (0.6, −0.5)        c = 0.3
     [−0.3, 0.4]]
a_j = b_j + W_(j,1)x₁ + W_(j,2)x₂      h_j = tanh(a_j)      z = c + v₁h₁ + v₂h₂      p = σ(z)      ℓ = −y ln p − (1−y) ln(1−p)
```

The input `(2,−1)` is the first hand input of chapter 01. Its two entries differ and neither is zero, and the two rows of W differ, so no two of the nine gradient entries are equal by accident and an index mistake cannot hide.

## Prerequisites

Read [chapter 01](01_neurons_and_representations.md) and algebra lessons 013–015. You need squared objectives, sums, exponentials, logarithms, and indexed quantities. This chapter gives a focused introduction to derivatives for the laboratory. The main calculus sequence will later justify the general rules and cover limits, continuity, multivariable analysis, and convergence in full.

## Learning goals

Explain a derivative as a local rate of change. Derive a gradient for a squared loss and for binary classification. Trace every parameter's contribution through a hidden layer. Distinguish differentiation from optimization, calculate a parameter update, and verify a derivative numerically without using that numerical approximation as the training method.

## A derivative describes a local change

For a real-valued function f, the quotient `[f(x+ε)−f(x)]/ε` measures output change per input change over a nonzero step ε. If this quotient approaches a unique finite value as ε approaches zero from either side, that value is the **derivative**, written f′(x) or df/dx. A derivative depends on the point x; it need not be constant.

For `f(x)=x²`, expansion gives:

```text
[(x+ε)²−x²]/ε = [2xε+ε²]/ε = 2x+ε.
```

As ε approaches zero, the final expression approaches 2x. Thus f′(x)=2x. At x=3, an input change of 0.01 produces the exact output change 0.0601; the local linear prediction is `6×0.01=0.06`. The difference is the squared step 0.0001. The derivative describes first-order behavior, not necessarily an exact finite-step change.

For multiple parameters, a **partial derivative** changes one while holding the others fixed. If `L(w,b)=(wx+b−y)²` with fixed observed x,y, then `∂L/∂w` is the rate for changing w alone. The **gradient** ∇L is the ordered collection of all parameter partial derivatives. Its order must match the parameter layout used by the code.

The derivative rules needed here are: derivatives distribute over finite sums; a constant times a function multiplies its derivative by that constant; `d(e^u)/du=e^u` for real u and `d(ln u)/du=1/u` for positive u; and the **chain rule** multiplies local rates through a composition. The **quotient rule** is `(A/B)′=(A′B−AB′)/B²`, where A and B are differentiable functions of the same variable and B is nonzero. These are mathematical facts about the standard real functions, not definitions supplied by the Python library. The full calculus sequence will derive them from limits. We now unpack how they apply in this small graph.

### Step by step: a derivative describes a local change

This part slows down the difference quotient, the limit that defines the derivative, the worked case `f(x)=x²`, the partial derivative, and the gradient as an ordered list. The main course treats the same ideas in full in [lesson 039](../../lessons/05_calculus/039_derivatives_as_local_linear_maps.md) (derivatives) and [lesson 045](../../lessons/05_calculus/045_multivariable_derivatives_and_jacobians.md) (partial derivatives and gradients). Nothing from those lessons is assumed here.

**Say it aloud.**

- `[f(x+ε)−f(x)]/ε` is "f of x plus epsilon, minus f of x, all over epsilon": "the change in the output divided by the change in the input". Its name is the **difference quotient**. ε is the Greek letter epsilon, used for a small step.
- `f′(x)` is "f prime of x". `df/dx` is "d f d x". Both mean "the derivative of f at x": "the rate at which the output changes per unit change of the input, at the input x".
- Do not read `df/dx` as "d f divided by d x" with the idea that d is a number that could be cancelled. It is one symbol for the limit of the quotient.
- `∂L/∂w` is "partial L partial w", or "the partial derivative of L with respect to w": "the rate of change of L when only w moves and every other variable is held". The curly ∂ is said "partial" (some say "del" or "dee").
- `∇L` is "grad L" or "the gradient of L": "the list of all the partial derivatives, in the order of the parameters". ∇ is called "nabla" or "del".
- "As ε approaches zero" is the right phrase. Not "when ε equals zero": at `ε=0` the quotient is `0/0`, which has no value.

**How to think about it.**

1. What kind of object is the difference quotient? A number, once x and ε are chosen. Its unit is "output units per input unit".
2. What kind of object is the derivative at x? A number too: the value that the quotients approach. As x varies it becomes a new function, `f′`.
3. What is fixed and what varies? In the limit, x is fixed and ε varies. In a partial derivative, one variable is the "x" and all others are held fixed.
4. What is the derivative for? Prediction of small changes: `f(x+ε)≈f(x)+f′(x)·ε`. The symbol ≈ means "approximately equal". The approximation is good for small ε and may be poor for large ε.
5. What would break it? A corner or a jump. The standard corner is the **ReLU** ("rectified linear unit"), the function `ReLU(a)=max(0,a)`: it returns a when a is positive and 0 otherwise, and its graph bends at 0. At 0 the quotient is 1 from the right and 0 from the left, so there is no single value. The functions of this chapter (squares, exp, ln, tanh, sigmoid) have neither.
6. What is the smallest example? `f(x)=3x`: the quotient is `[3(x+ε)−3x]/ε=3` for every ε. The derivative is 3, the slope.
7. What is it not saying? The derivative does not say how far you can move before the prediction fails. That depends on how fast the slope itself changes.

**By hand, every step.**

Task A: the derivative of `f(x)=x²` from the quotient.

1. Write the quotient: `[(x+ε)²−x²]/ε`. (Definition, with `f(x)=x²`.)
2. Expand the square: `(x+ε)²=x²+2xε+ε²`. (Rule `(u+v)²=u²+2uv+v²`.)
3. Subtract `x²`: `x²+2xε+ε²−x²=2xε+ε²`.
4. Take the common factor ε out: `2xε+ε²=ε(2x+ε)`. (Distributive law.)
5. Divide by ε, allowed because `ε≠0`: `ε(2x+ε)/ε=2x+ε`.
6. Let ε approach zero: `2x+ε` approaches `2x`. So `f′(x)=2x`.
7. Where "ε≠0" was used: only in step 5. The limit in step 6 asks what the values approach and never sets ε to zero.

Task B: the numbers at `x=3`.

1. `f(3)=9`. With `ε=0.01`: `f(3.01)=3.01²=9.0601`.
2. Exact change of the output: `9.0601−9=0.0601`.
3. Quotient: `0.0601/0.01=6.01`. The formula of Task A gives `2·3+0.01=6.01`. Agreed.
4. Derivative: `f′(3)=2·3=6`. Prediction of the change: `6·0.01=0.06`.
5. Error of the prediction: `0.0601−0.06=0.0001`, which is `ε²=0.01²`.
6. With a ten times smaller step, `ε=0.001`: exact change `3.001²−9=0.006001`, prediction `0.006`, error `0.000001=ε²`. The step shrank by 10 and the error by 100. That is what "first-order" means: the error shrinks faster than the step.
7. From the other side, `ε=−0.01`: `2.99²=8.9401`, change `−0.0599`, quotient `−0.0599/(−0.01)=5.99=6+(−0.01)`. Below 6 by the same amount.

Task C: a partial derivative from the quotient. `L(w,b)=(wx+b−y)²` with the data `x=2`, `y=5` held, at the point `w=1`, `b=0`.

1. At the point: `wx+b−y=1·2+0−5=−3`, so `L=(−3)²=9`.
2. Move only w, to `1+ε`: `(1+ε)·2+0−5=−3+2ε`.
3. New loss: `(−3+2ε)²=9−12ε+4ε²`.
4. Change: `9−12ε+4ε²−9=−12ε+4ε²`.
5. Quotient: `(−12ε+4ε²)/ε=−12+4ε`.
6. As ε approaches zero: `∂L/∂w=−12`.
7. Now move only b, to `0+ε`, with w back at 1: `2+ε−5=−3+ε`; loss `9−6ε+ε²`; quotient `−6+ε`; so `∂L/∂b=−6`.
8. The gradient at this point, in the order (w, b): `∇L=(−12,−6)`. In the order (b, w) it would be `(−6,−12)`. The numbers are the same and the positions are not, which is why the order must match the code's parameter list.

**In Python, line by line.** Plain Python with exact fractions, so that the quotients are exact.

<!-- run:NN02-01 -->
```python
from fractions import Fraction as F


def f(x):
    return x * x


x = F(3)
print("eps        exact change    quotient    prediction 6*eps   error")
for eps in (F(1), F(1, 10), F(1, 100), F(1, 1000), F(-1, 100)):
    change = f(x + eps) - f(x)
    quotient = change / eps
    prediction = 6 * eps
    print(f"{float(eps):8.3f}   {float(change):12.6f}   {float(quotient):9.3f}   {float(prediction):12.6f}   {float(change - prediction):.6f}")


def L(w, b, x=F(2), y=F(5)):
    return (w * x + b - y) ** 2


w, b = F(1), F(0)
print("L at (1, 0):", L(w, b))
for eps in (F(1, 10), F(1, 1000)):
    dw = (L(w + eps, b) - L(w, b)) / eps
    db = (L(w, b + eps) - L(w, b)) / eps
    print("eps =", eps, "  quotient in w:", dw, "=", float(dw), "  quotient in b:", db, "=", float(db))
```

<!-- out:NN02-01 -->
```text
eps        exact change    quotient    prediction 6*eps   error
   1.000       7.000000       7.000       6.000000   1.000000
   0.100       0.610000       6.100       0.600000   0.010000
   0.010       0.060100       6.010       0.060000   0.000100
   0.001       0.006001       6.001       0.006000   0.000001
  -0.010      -0.059900       5.990      -0.060000   0.000100
L at (1, 0): 9
eps = 1/10   quotient in w: -58/5 = -11.6   quotient in b: -59/10 = -5.9
eps = 1/1000   quotient in w: -2999/250 = -11.996   quotient in b: -5999/1000 = -5.999
```

- `F(3)` is the exact number 3 as a `Fraction`. All arithmetic below stays exact; `float(...)` is used only to print decimals.
- `change = f(x + eps) - f(x)` is the numerator of the quotient: "f of x plus eps, minus f of x".
- `quotient = change / eps` is the difference quotient. The column shows `7, 6.1, 6.01, 6.001` and, for the negative step, `5.99`: the values `6+ε`.
- `prediction = 6 * eps` is derivative times step. The last column, change minus prediction, is `ε²` in each row: `1, 0.01, 0.0001, 0.000001, 0.0001`.
- `def L(w, b, x=F(2), y=F(5))` gives the data default values, so that `L(w, b)` is a function of the two parameters only.
- `dw` moves w and holds b. `db` moves b and holds w. The printed quotients are `−12+4ε` and `−6+ε`: for `ε=1/10` they are `−58/5=−11.6` and `−59/10=−5.9`; for `ε=1/1000` they are `−11.996` and `−5.999`. They approach −12 and −6.

**Picture.** Look first at the left panel: the blue curve is `f(x)=x²`, the black dot is the point `(3,9)`, and the black line is the tangent there, slope 6. The two dashed lines are secants: lines through `(3,9)` and a second point of the curve, at `x=4` and at `x=3.5`. Their slopes are 7 and 6.5. As the second point slides toward the first, the secant turns toward the tangent. Then the right panel: the horizontal axis is the step ε, the vertical axis is the quotient. Each dot is one quotient `6+ε`. The open circle at `ε=0` marks the value 6 that the dots approach from both sides and that no dot has. Conclude: the derivative is the value the secant slopes approach, and it is defined by what happens near `ε=0`, not at it.

![Left: the parabola x² with the tangent at x=3 (slope 6) and two secant lines of slopes 7 and 6.5. Right: the difference quotient 6+ε plotted against the step ε, with an open circle at ε=0, value 6](../../figures/NN02_secant_tangent.png)

**Common mistake.** Checking a derivative with steps of one sign only. At a corner the two sides disagree, and a one-sided check reports a derivative that does not exist.

<!-- run:NN02-02 -->
```python
def relu(a):
    return max(0.0, a)


for point in (0.0, 0.5):
    for eps in (0.001, -0.001):
        quotient = (relu(point + eps) - relu(point)) / eps
        print("point", point, " eps", eps, " quotient", quotient)
    central = (relu(point + 0.001) - relu(point - 0.001)) / 0.002
    print("point", point, " central difference", central)
```

<!-- out:NN02-02 -->
```text
point 0.0  eps 0.001  quotient 1.0
point 0.0  eps -0.001  quotient -0.0
point 0.0  central difference 0.5
point 0.5  eps 0.001  quotient 1.0000000000000009
point 0.5  eps -0.001  quotient 1.0000000000000009
point 0.5  central difference 1.0000000000000009
```

At the point 0 the quotient is 1.0 from the right and 0 from the left (printed as `-0.0`: zero divided by a negative step, which floating point stores as zero with a minus sign). The two sides disagree, so there is no derivative at the corner. The central difference, which the section on checking derivatives introduces, reports 0.5 there, a number that is neither side's slope. At the point 0.5 all three agree on 1 to fifteen digits. The trailing `9` does not come from the subtraction: subtracting two floats that are this close together (within a factor of two of each other) is exact in 64-bit arithmetic. It comes from storing `0.5+0.001` (and `0.5−0.001`): the sum is rounded to the nearest 64-bit float, which lies `2⁻⁶⁰≈8.7·10⁻¹⁹` above `0.5` plus the stored `0.001`. Dividing by `0.001` makes that excess about `8.7·10⁻¹⁶` relative to 1, and the division rounds the quotient to the nearest float, `1+4·2⁻⁵²≈1+8.9·10⁻¹⁶`, which prints as `1.0000000000000009`. How to notice it: always try a positive and a negative step. The repair for gradient checks: keep test points away from corners, which is one reason the laboratory uses tanh.

**Why a researcher cares.** Training is nothing but the repeated use of the prediction `f(x+ε)≈f(x)+f′(x)ε`, with the parameters in the role of x. The main tutorial starts from the same statement in [NN Foundations 1, section 2](../../../tutorial/00_nn_foundations_1_from_neuron_to_deep_mlp.md#2-learning-what-the-derivative-says). Two facts from this section carry through all later work. First, the prediction is local. The second derivative is the derivative of the slope itself. For the smooth functions used here, a second derivative bounded near the point bounds the prediction error by a constant times the square of the step. Differentiability alone says less: the error divided by the absolute step tends to zero. For example, `f(x)=|x|^(3/2)` has derivative 0 at 0: its difference quotient is `√ε` for positive ε and `−√|ε|` for negative ε, so both tend to 0. Its linear prediction is 0, but its error is `|ε|^(3/2)`. Dividing that error by `ε²` gives `1/√|ε|`, which grows without bound. A quadratic error bound therefore needs the extra smoothness assumption. Second, the order of the gradient must match the order of the parameters. [from_scratch/network.py](from_scratch/network.py) fixes that order in its first lines (input weights, hidden biases, output weights, output bias), and every gradient list in that file follows it.

## The chain rule follows a path through a computation

Let a=wx+b and L=(a−y)². The dependence is `w→a→L`. The derivative of L with respect to a is `2(a−y)`; the derivative of a with respect to w is x. The chain rule gives:

```text
∂L/∂w = (∂L/∂a)(∂a/∂w) = 2(a−y)x
∂L/∂b = (∂L/∂a)(∂a/∂b) = 2(a−y).
```

For x=2,y=5,w=1,b=0, a=2, error a−y=−3, and loss is nine. The derivatives are −12 and −6. A negative derivative means increasing that parameter a little decreases L locally, with other parameters fixed.

**Gradient descent** updates parameters by subtracting a positive learning rate η times the gradient. For η=0.05, `w_new=1−0.05(−12)=1.6` and `b_new=0−0.05(−6)=0.3`. The new output is 3.5, giving loss 2.25. This finite step decreased the loss. A larger step can overshoot and increase it; a local derivative is not a guarantee for every step size.

Both gradients must be computed at the same old parameter state before either parameter is updated. Recomputing the bias gradient after changing w describes a different algorithm. The implementation collects all derivatives, then constructs an entirely updated parameter list.

### Step by step: the chain rule follows a path through a computation

This part slows down the chain rule on the path `w→a→L`, one gradient-descent step with every number, the step that is too large, and the rule that all gradients are computed at the old parameters. The main course proves the chain rule in [lesson 040](../../lessons/05_calculus/040_product_quotient_and_chain_rules.md).

**Say it aloud.**

- `w→a→L` is "w feeds a, a feeds L": "w affects L only through a".
- `∂L/∂w = (∂L/∂a)(∂a/∂w)` is "partial L partial w equals partial L partial a times partial a partial w": "the rate of L per unit of w is the rate of L per unit of a, times the rate of a per unit of w".
- Each factor is a **local derivative**: the derivative of one step of the computation with respect to one of its direct inputs.
- `w_new = w − η·∂L/∂w` is "w new equals w minus eta times partial L partial w" (or "…times the partial derivative of L with respect to w"). η is the Greek letter eta, the **learning rate**. `∂L/∂w` is one entry of the gradient, the one that belongs to w; the whole gradient `∇L=(∂L/∂w, ∂L/∂b)` updates both parameters at once.
- Say "the gradient at the old parameters". Do not say "the gradient is the update": the update is minus η times the gradient.

**How to think about it.**

1. What is the path? List the steps from the parameter to the loss. Here: w and x make a; a and y make L.
2. What is the local derivative of each step? `a=wx+b` changes by x per unit of w and by 1 per unit of b. `L=(a−y)²` changes by `2(a−y)` per unit of a.
3. Why multiply? Units. If a rises 2 units per unit of w, and L falls 6 units per unit of a, then L falls 12 units per unit of w.
4. What does the sign say? A negative derivative: raising the parameter lowers the loss, so the update, which subtracts η times the derivative, raises the parameter.
5. What does the size say? How strongly the loss reacts. Not how far to move: that is the job of η.
6. What would break the reasoning? Using a for the derivative that was computed at different parameter values than the ones being updated.
7. What is it not saying? That the loss will fall for any η. The derivative describes an arbitrarily small step.

**By hand, every step.** `x=2`, `y=5`, `w=1`, `b=0`.

Task A: forward.

1. `a=wx+b=1·2+0=2`.
2. Error: `a−y=2−5=−3`.
3. Loss: `L=(−3)²=9`.

Task B: the local derivatives.

1. `∂L/∂a`: L is `u²` with `u=a−y`. The derivative of `u²` with respect to u is `2u` (the first section, Task A). u changes by 1 per unit of a. So `∂L/∂a=2(a−y)=2·(−3)=−6`.
2. `∂a/∂w`: `a=wx+b`. Moving w by ε moves a by `εx`. So `∂a/∂w=x=2`.
3. `∂a/∂b`: moving b by ε moves a by ε. So `∂a/∂b=1`.

Task C: multiply along each path.

1. `∂L/∂w=(∂L/∂a)(∂a/∂w)=(−6)·2=−12`.
2. `∂L/∂b=(∂L/∂a)(∂a/∂b)=(−6)·1=−6`.
3. Check by a different route: the first section's Task C found `−12` and `−6` directly from the quotient. Agreed.

Task D: one gradient-descent step with `η=0.05`.

1. `w_new=w−η·∂L/∂w=1−0.05·(−12)=1+0.6=1.6`.
2. `b_new=b−η·∂L/∂b=0−0.05·(−6)=0+0.3=0.3`.
3. New output: `a=1.6·2+0.3=3.5`.
4. New loss: `(3.5−5)²=(−1.5)²=2.25`. It fell from 9 to 2.25.
5. What did the derivative predict? Write `Δw` ("delta w", capital Greek delta) for the change in w, `Δw=w_new−w=1.6−1=0.6`, and `Δb=b_new−b=0.3−0=0.3`. With one parameter the prediction was `change in f ≈ f′·step` (the first section). With two parameters that both move, the first-order prediction adds one such term per parameter: change in L ≈ `∂L/∂w·Δw+∂L/∂b·Δb`. (Why adding is right: the change in w alone moves L by about `∂L/∂w·Δw`, then the change in b moves it by about `∂L/∂b·Δb`; for this polynomial loss, changing w changes the b derivative by an amount proportional to Δw. Multiplying by Δb makes this correction proportional to Δw·Δb, which first order ignores. Lesson 045 proves this.) Here: `(−12)(0.6)+(−6)(0.3)=−7.2−1.8=−9`. Predicted new loss `9−9=0`. The real new loss is 2.25. The prediction has the right direction and is too optimistic, because the step is not small.

Task E: all step sizes at once. After a step of size η: `w=1+12η`, `b=6η`, output `2(1+12η)+6η=2+30η`, loss `(2+30η−5)²=(30η−3)²`. The first-order prediction for the same step is Task D's formula with `Δw=12η` and `Δb=6η`: `9+(−12)(12η)+(−6)(6η)=9−144η−36η=9−180η`. Check by expanding the exact loss: `(30η−3)²=900η²−180η+9`. The constant and the η term are the prediction; the `900η²` term is what first order leaves out, and it is why the prediction becomes too optimistic as η grows.

1. `η=0.05`: `(1.5−3)²=2.25`. As in Task D.
2. `η=0.1`: `(3−3)²=0`. The best step for this problem.
3. `η=0.2`: `(6−3)²=9`. Back at the starting loss: the step went past the minimum and as far beyond it.
4. `η=0.5`: `(15−3)²=144`. Sixteen times the starting loss. Check with the original text: `w=7`, `b=3`, output 17, loss `12²=144`.
5. So the loss falls for `0<η<0.2` and rises for `η>0.2`. The derivative was the same correct number in every case.

Task F: why both gradients are taken at the old parameters. Suppose w is updated first and the b-gradient is then recomputed (with `η=0.05`).

1. After updating w only: `w=1.6`, `b=0`, output `3.2`, error `−1.8`.
2. Recomputed b-gradient: `2·(−1.8)=−3.6`, where the simultaneous rule used `−6`.
3. `b_new=0−0.05·(−3.6)=0.18`, where the simultaneous rule gave `0.3`.
4. Final output `1.6·2+0.18=3.38`, loss `(−1.62)²=2.6244`, where the simultaneous rule gave `2.25`.
5. The two procedures are different algorithms with different results. Gradient descent means the first one: every derivative at the same old point, then all parameters moved together.

**In Python, line by line.** Plain Python.

<!-- run:NN02-03 -->
```python
x, y = 2.0, 5.0
w, b = 1.0, 0.0

a = w * x + b
dL_da = 2 * (a - y)
da_dw, da_db = x, 1.0
grad_w = dL_da * da_dw
grad_b = dL_da * da_db
print("a =", a, " loss =", (a - y) ** 2)
print("local derivatives: dL/da =", dL_da, " da/dw =", da_dw, " da/db =", da_db)
print("gradient: dL/dw =", grad_w, " dL/db =", grad_b)

for eta in (0.05, 0.1, 0.2, 0.5):
    w_new = w - eta * grad_w
    b_new = b - eta * grad_b
    loss_new = (w_new * x + b_new - y) ** 2
    print(f"eta = {eta}: w = {w_new:.2f}, b = {b_new:.2f}, new loss = {loss_new:.4f}, formula (30 eta - 3)^2 = {(30 * eta - 3) ** 2:.4f}")

eta = 0.05
w_seq = w - eta * grad_w
grad_b_late = 2 * (w_seq * x + b - y)
b_seq = b - eta * grad_b_late
print(f"sequential (a different algorithm): b-gradient = {grad_b_late:.2f}, b = {b_seq:.2f}, loss = {(w_seq * x + b_seq - y) ** 2:.4f}")
```

<!-- out:NN02-03 -->
```text
a = 2.0  loss = 9.0
local derivatives: dL/da = -6.0  da/dw = 2.0  da/db = 1.0
gradient: dL/dw = -12.0  dL/db = -6.0
eta = 0.05: w = 1.60, b = 0.30, new loss = 2.2500, formula (30 eta - 3)^2 = 2.2500
eta = 0.1: w = 2.20, b = 0.60, new loss = 0.0000, formula (30 eta - 3)^2 = 0.0000
eta = 0.2: w = 3.40, b = 1.20, new loss = 9.0000, formula (30 eta - 3)^2 = 9.0000
eta = 0.5: w = 7.00, b = 3.00, new loss = 144.0000, formula (30 eta - 3)^2 = 144.0000
sequential (a different algorithm): b-gradient = -3.60, b = 0.18, loss = 2.6244
```

- `a = w * x + b` is the forward step. `dL_da = 2 * (a - y)` is the local derivative of the loss step, evaluated at the forward value of a. A backward calculation always needs the forward values.
- `da_dw, da_db = x, 1.0` are the two local derivatives of the step `a=wx+b`.
- `grad_w = dL_da * da_dw` is the chain rule on the path `w→a→L`. Say: "grad w equals d L d a times d a d w."
- The loop applies the update with four learning rates. Both new parameters use `grad_w` and `grad_b`, which were computed before the loop at the old point. The last column is the formula of Task E.
- The final block updates w first and then recomputes the b-gradient at the half-updated point. Its loss, 2.6244, differs from 2.25.

**Picture.** Look first at the left panel: the horizontal axis is the learning rate η and the vertical axis is the loss after one step, `(30η−3)²`, for the one-weight model. The dots mark `η=0` (the start, loss 9), Task E's `η=0.05`, `0.1` and `0.2`, and one extra point, `η=0.25` (loss 20.25). Task E's fourth rate, `η=0.5`, gives loss 144, far above the top of the frame, as the panel's title says. The dashed line is the first-order prediction `9−180η` (Task E), which touches the curve at `η=0` and then leaves it. Then the right panel: the same experiment for this chapter's network (its gradient is computed in the sections below). The dotted line is the starting loss. Conclude: for small η the loss follows the straight-line prediction downward; for larger η the curve bends away, and beyond some η the loss after the step is higher than before it.

![Left: loss after one gradient step against the learning rate for the one-weight model, a parabola with minimum at η=0.1 and equal to the starting loss again at η=0.2. Right: the same for the 2-2-1 network, falling until about η=1.5 and rising above the starting loss beyond η≈5](../../figures/NN02_step_size.png)

**Common mistake.** Reading the size of the gradient as the size of the move. The gradient here is `(−12,−6)`. A move of `(+12,+6)`, which is `η=1`, gives output `2+30=32` and loss `27²=729`. How to notice it: the loss jumps up after the first update, or grows without limit over a few updates. The repair: a smaller η, chosen by trying a few values and keeping the choice separate from the gradient code, which was correct all along.

**Why a researcher cares.** The update rule here is the one line that every optimizer in the main tutorial refines: [Chapter 3, section 3.7](../../../tutorial/03_neural_networks_from_zero.md#37-the-training-loop-memorize-this-its-universal) gives the loop, and `code/00_neural_net_numpy.py` lines 59 and 60 apply `W1 -= lr * dW1` and `b1 -= lr * db1` after all four gradients were computed on lines 51 to 56. That ordering is Task F. When a training run diverges, the first two questions are the ones this section separates: is the gradient wrong (check it, as the section on checking derivatives does), or is the gradient right and the step too large (lower η and look again)?

## A binary output defines a loss through its logit

For target y in {0,1}, the network outputs logit z and `p=σ(z)=1/(1+e^(−z))`, with σ read “sigma.” Interpret p as the model's assigned probability of class one and 1−p as that of class zero. The probability assigned to the observed target is p if y=1 and 1−p if y=0, compactly `p^y(1−p)^(1−y)`.

The negative natural logarithm of that assigned probability is **binary cross-entropy**, BCE:

```text
ℓ(p,y) = −y ln p − (1−y) ln(1−p).
```

For exact finite real z, 0<p<1, so both logarithms are defined. At p=1/2 the loss is ln 2, approximately 0.693147, for either label. At p=0.9 and y=1 the loss is approximately 0.105361; at p=0.9 and y=0 it is approximately 2.302585. Confident wrong predictions are penalized more strongly than uncertain predictions.

For m≥1 examples our objective is their mean loss `L=(1/m)Σ_i ℓ_i`. Interpreting the sum as the negative log of a joint likelihood additionally assumes the targets factor conditionally as modeled. Defining an average training loss itself does not prove that data independence assumption, nor does a low loss establish that the resulting probabilities are calibrated.

Different objectives express different preferences. Squared error is suitable for some real-valued prediction problems; BCE is the chosen binary classification objective here. A **metric** is a reported measure such as fraction correctly classified at a threshold. A loss is the quantity optimized. Classification accuracy can remain unchanged while BCE improves because probabilities move farther onto the correct side of the threshold.

### Step by step: a binary output defines a loss through its logit

This part slows down the probability assigned to the observed target, the binary cross-entropy formula with its three quoted values, the mean over examples, and then computes the complete forward pass and the loss of this chapter's network by hand.

**Say it aloud.**

- `p=σ(z)=1/(1+e^(−z))` is "p equals sigma of z equals one over one plus e to the minus z."
- `p^y(1−p)^(1−y)` is "p to the y, times one minus p to the one minus y": "the probability the model assigns to the target that was observed". For `y=1` it is p. For `y=0` it is `1−p`.
- `ℓ(p,y) = −y ln p − (1−y) ln(1−p)` is "ell of p and y equals minus y times the natural log of p, minus one minus y times the natural log of one minus p." By meaning: "minus the log of the probability assigned to the observed target".
- `ln` is "the natural log" or "ell en": the logarithm with base e, from lesson 015. In Python it is `math.log`.
- BCE is said "B C E" or "binary cross-entropy". Another name for the same number is "negative log-likelihood of one binary observation", and for one example also "log loss".
- `L=(1/m)Σ_i ℓ_i` is "L equals one over m times the sum over i of ell sub i": "the mean loss over the m examples".
- Say "loss" for the number being minimized and "metric" for a number that is reported. Do not say "the accuracy went down" when you mean the loss.

**How to think about it.**

1. What kind of object is ℓ? A non-negative number for one example. It depends on the prediction p and the target y.
2. Why a logarithm of a probability? A probability near 1 for the observed target should cost almost nothing: `−ln 1=0`. A probability near 0 should cost a great deal: `−ln p` grows without limit as p approaches 0.
3. Which term is active? y is 0 or 1, so one of the two terms is multiplied by zero. For `y=1`: `ℓ=−ln p`. For `y=0`: `ℓ=−ln(1−p)`. The formula is a way to write both cases in one line.
4. What is fixed and what varies? For a given example, y is fixed. p varies with the parameters through z.
5. What would break it? `p=0` or `p=1` exactly, where a logarithm of zero appears. In exact arithmetic the sigmoid never gives those values. In floating point it can, and the section on floating point repairs that.
6. What is it not saying? A low loss does not say the probabilities are calibrated, and a falling loss does not say the accuracy is rising.

**Joint likelihood, one step at a time.** The joint likelihood is the model's probability of all observed targets together, with the inputs held fixed, viewed as a function of the parameters. “The targets factor conditionally” means that the model assumes this probability is the product of the separate target probabilities once the inputs and parameters are fixed. Write `q_i=p_i^y_i(1−p_i)^(1−y_i)` for the probability assigned to target i. Under this assumption, the joint likelihood is `q₁···q_m`. The logarithm rule for a product gives `−ln(q₁···q_m)=−ln q₁−···−ln q_m=Σ_i ℓ_i`. Dividing by m gives the mean loss L. Say: “multiply the assigned probabilities, then take minus the log; this equals adding the individual losses.” Defining an average does not establish the factorization assumption.

For example, with assigned probabilities `q₁=0.9` and `q₂=0.8`, their product is `0.72`; `−ln(0.72)≈0.328504`, the same as `−ln(0.9)−ln(0.8)`. The next snippet checks the product and the logarithm identity.

**By hand, every step.**

Task A: the three quoted values. Logarithms from a calculator or from Python, to six decimals.

1. `p=1/2`, either target: the assigned probability is `1/2`. `ℓ=−ln(1/2)=ln 2≈0.693147`. (`−ln(1/u)=ln u`.)
2. `p=0.9`, `y=1`: assigned probability 0.9. `ℓ=−ln 0.9≈0.105361`.
3. `p=0.9`, `y=0`: assigned probability `1−0.9=0.1`. `ℓ=−ln 0.1≈2.302585`.
4. Check 2 with the full formula: `−1·ln 0.9−(1−1)·ln 0.1≈0.105361−0=0.105361`. Check 3: `−0·ln 0.9−(1−0)·ln 0.1≈0+2.302585`.
5. Compare: being confidently wrong costs about 22 times as much as being confidently right (`2.302585/0.105361≈21.9`).

Task B: the forward pass of this chapter's network on its example, `x=(2,−1)`. Exponentials to six decimals: `e^0.9≈2.459603`, `e^(−0.9)≈0.406570`, `e^1.2≈3.320117`, `e^(−1.2)≈0.301194`. Unless a line explicitly recalculates the displayed operands, each result from here onward uses the unrounded earlier values and is then rounded to six decimals. The sign ≈ marks a rounded substitution or result; = retains its meaning of exact equality. Recomputing a line from the six-decimal numbers shown can change the last digit; where it does, the line says so.

1. `W_(1,1)x₁=0.5·2=1.0`.
2. `W_(1,2)x₂=0.2·(−1)=−0.2`.
3. `a₁=b₁+1.0+(−0.2)=0.1+1.0−0.2=0.9`.
4. `W_(2,1)x₁=(−0.3)·2=−0.6`.
5. `W_(2,2)x₂=0.4·(−1)=−0.4`.
6. `a₂=b₂+(−0.6)+(−0.4)=−0.2−0.6−0.4=−1.2`.
7. `h₁=tanh(0.9)≈(2.459603−0.406570)/(2.459603+0.406570)=2.053033/2.866173≈0.716298`.
8. `h₂=tanh(−1.2)=−tanh(1.2)≈−(3.320117−0.301194)/(3.320117+0.301194)=−3.018923/3.621311≈−0.833655`.
9. `v₁h₁≈0.6·0.716298≈0.429779`.
10. `v₂h₂≈(−0.5)·(−0.833655)≈0.416827`. (Negative times negative is positive. From h₂ before rounding (about `−0.83365461`); the rounded factors give exactly `0.4168275`, halfway between two six-decimal numbers.)
11. `z=c+v₁h₁+v₂h₂≈0.3+0.429779+0.416827=1.146606`.
12. `e^(−z)≈e^(−1.146606)≈0.317713`. `1+0.317713=1.317713`. `p≈1/1.317713≈0.758890`. (From the denominator before rounding (about `1.31771325`); dividing 1 by the rounded `1.317713` gives `0.758891`.)
13. The target is `y=0`, so the assigned probability is `1−p≈0.241110`.
14. `ℓ=−ln(1−p)≈1.422504`. (From `1−p` before rounding (about `0.24110955`); the rounded `−ln(0.241110)` gives `1.422502`, the value snippet NN02-05 prints.)

The table of forward values. Keep it at hand: the backward pass reads every row.

| Node | Formula | Value |
| --- | --- | --- |
| x₁ | data | 2 |
| x₂ | data | −1 |
| a₁ | b₁ + W₁₁x₁ + W₁₂x₂ | 0.9 |
| a₂ | b₂ + W₂₁x₁ + W₂₂x₂ | −1.2 |
| h₁ | tanh(a₁) | 0.716298 |
| h₂ | tanh(a₂) | −0.833655 |
| z | c + v₁h₁ + v₂h₂ | 1.146606 |
| p | σ(z) | 0.758890 |
| ℓ | −ln(1 − p), since y = 0 | 1.422504 |

Reading the result: the network assigns probability 0.76 to class one, and the target is class zero. The prediction is on the wrong side of 1/2, and the loss 1.42 is about twice the loss `ln 2≈0.69` of an undecided prediction.

Task C: a mean over two examples. Add a second example, `x=(1,1)` with `y=1`. The same steps give `a₁=0.8`, `a₂=−0.1`, `z≈0.748256`, `p≈0.678799`, and `ℓ=−ln(p)≈0.387431`. This uses p before rounding (about `0.678798584584`), which gives `ℓ≈0.387430830797`. Using the displayed probability instead gives `−ln(0.678799)≈0.387430218811`, or `0.387430` to six decimals.

1. Sum of the two losses: `1.422504+0.387431=1.809935`.
2. Mean: `1.809935/2≈0.904968` (from the unrounded values, 0.904967).
3. The mean is one number that depends on all nine parameters and on both examples.

**In Python, line by line.** Plain Python. The function `forward` returns every intermediate value in a dictionary, so that nothing is hidden.

<!-- run:NN02-04 -->
```python
import math

for p, y in ((0.5, 1), (0.5, 0), (0.9, 1), (0.9, 0)):
    assigned = p ** y * (1 - p) ** (1 - y)
    loss = -y * math.log(p) - (1 - y) * math.log(1 - p)
    print(f"p = {p}, y = {y}: assigned probability = {assigned:.1f}, loss = {loss:.6f}, -ln(assigned) = {-math.log(assigned):.6f}")

q1, q2 = 0.9, 0.8
print(f"joint assigned probability: {q1 * q2:.2f}")
print(f"negative log of product: {-math.log(q1 * q2):.6f}; sum of losses: {-math.log(q1) - math.log(q2):.6f}")

W = [[0.5, 0.2], [-0.3, 0.4]]
b = [0.1, -0.2]
v = [0.6, -0.5]
c = 0.3


def forward(x, y):
    a = [b[j] + W[j][0] * x[0] + W[j][1] * x[1] for j in range(2)]
    h = [math.tanh(a_j) for a_j in a]
    z = c + v[0] * h[0] + v[1] * h[1]
    p = 1.0 / (1.0 + math.exp(-z))
    loss = -y * math.log(p) - (1 - y) * math.log(1 - p)
    return {"a1": a[0], "a2": a[1], "h1": h[0], "h2": h[1], "z": z, "p": p, "loss": loss}


first = forward((2.0, -1.0), 0)
for name, value in first.items():
    print(f"{name:5s} {value: .6f}")

second = forward((1.0, 1.0), 1)
print(f"second example: z = {second['z']:.6f}, p = {second['p']:.6f}, loss = {second['loss']:.6f}")
print(f"mean loss over the two examples: {(first['loss'] + second['loss']) / 2:.6f}")
```

<!-- out:NN02-04 -->
```text
p = 0.5, y = 1: assigned probability = 0.5, loss = 0.693147, -ln(assigned) = 0.693147
p = 0.5, y = 0: assigned probability = 0.5, loss = 0.693147, -ln(assigned) = 0.693147
p = 0.9, y = 1: assigned probability = 0.9, loss = 0.105361, -ln(assigned) = 0.105361
p = 0.9, y = 0: assigned probability = 0.1, loss = 2.302585, -ln(assigned) = 2.302585
joint assigned probability: 0.72
negative log of product: 0.328504; sum of losses: 0.328504
a1     0.900000
a2    -1.200000
h1     0.716298
h2    -0.833655
z      1.146606
p      0.758890
loss   1.422504
second example: z = 0.748256, p = 0.678799, loss = 0.387431
mean loss over the two examples: 0.904967
```

- `assigned = p ** y * (1 - p) ** (1 - y)` is `p^y(1−p)^(1−y)`. `**` is Python's power operator. With `y=1` the second factor is `(1−p)^0=1`. With `y=0` the first factor is `p^0=1`.
- `loss = -y * math.log(p) - (1 - y) * math.log(1 - p)` is the BCE formula. `math.log` is the natural logarithm. The last printed column, `−ln(assigned)`, equals the loss in each row: the two descriptions are the same number.
- `q1` and `q2` hold assigned probabilities. `q1 * q2` forms their product under the factorization assumption. The next print compares minus the log of that product with the sum of the two losses.
- `W`, `b`, `v`, `c` are the nine parameters of the chapter's network.
- In `forward`, the list `a` holds the two preactivations, `h` the two hidden values. Each line is one row of the hand table.
- The function returns a dictionary. `first.items()` gives its (name, value) pairs in the order they were written, and the loop prints the forward table.
- The last two lines repeat Task C: the second example's loss and the mean of the two.

**Picture.** Look first at the two curves: the solid blue one is the loss when the target is 1, `−ln p`, and the dashed orange one is the loss when the target is 0, `−ln(1−p)`. The horizontal axis is the model's probability for class one. The curves cross at `p=1/2`, height 0.693. The square and the triangle are the two cases with `p=0.9`. The diamond is this chapter's example. Conclude: each curve is near zero on its own side and climbs without limit on the other side, so a confident wrong answer is penalized heavily.

![The two binary cross-entropy curves −ln p and −ln(1−p) against p, crossing at p=0.5, with the values at p=0.9 for both targets and the chapter's example p=0.759, y=0 marked](../../figures/NN02_bce_curves.png)

**Common mistake.** Exchanging the two terms, that is, taking the log of p when the target is 0.

<!-- run:NN02-05 -->
```python
import math

p, y = 0.758890, 0
correct = -y * math.log(p) - (1 - y) * math.log(1 - p)
swapped = -(1 - y) * math.log(p) - y * math.log(1 - p)
print(f"correct loss: {correct:.6f}   with the terms exchanged: {swapped:.6f}")
for p in (0.6, 0.9, 0.99):
    correct = -math.log(1 - p)
    swapped = -math.log(p)
    print(f"target 0, p = {p}: correct loss {correct:.6f} (rises as p rises), exchanged {swapped:.6f} (falls as p rises)")
```

<!-- out:NN02-05 -->
```text
correct loss: 1.422502   with the terms exchanged: 0.275898
target 0, p = 0.6: correct loss 0.916291 (rises as p rises), exchanged 0.510826 (falls as p rises)
target 0, p = 0.9: correct loss 2.302585 (rises as p rises), exchanged 0.105361 (falls as p rises)
target 0, p = 0.99: correct loss 4.605170 (rises as p rises), exchanged 0.010050 (falls as p rises)
```

The exchanged formula gives 0.275898 where the correct loss is 1.422502 (the last digit differs from the hand table because p was typed here rounded to six decimals). Worse, it rewards the wrong direction: with target 0, it falls as p rises toward 1. A model trained on it learns to predict the opposite class. How to notice it: evaluate the loss by hand on one example where the prediction is confidently wrong, and check that the number is large. The repair: write the loss as "minus the log of the probability assigned to the observed target" and test both targets.

**Why a researcher cares.** The loss used to train language models is this loss with many classes in place of two: minus the log of the probability assigned to the observed next token. The main tutorial introduces it in [Chapter 3, section 3.6](../../../tutorial/03_neural_networks_from_zero.md#36-measuring-wrongness-the-loss), and `code/00_neural_net_numpy.py` line 43 computes it as `-np.log(p[np.arange(4), y]).mean()`: pick the probability of the observed class, take the log, negate, average. The distinction between loss and metric matters every time a result is reported. Loss can fall while accuracy stays flat (chapter 01's practice problem 6 showed the mechanism), and a table that reports one of them supports no claim about the other.

## Derive the output error signal

Differentiate sigmoid using the exponential and quotient or reciprocal rules to obtain `dp/dz=p(1−p)`. One direct rearrangement writes p as `e^z/(1+e^z)`; the quotient rule gives numerator `e^z(1+e^z)−e^z e^z=e^z` over denominator `(1+e^z)²`. The resulting `e^z/(1+e^z)²` equals p(1−p).

For 0<p<1, differentiation of the log terms gives `∂ℓ/∂p=−y/p+(1−y)/(1−p)`. Multiplying along the path through p simplifies:

```text
∂ℓ/∂z = [−y/p+(1−y)/(1−p)]p(1−p)
        = −y(1−p)+(1−y)p
        = p−y.
```

Call this scalar δ, read “delta.” If p=0.8 but y=1, δ=−0.2, so increasing z locally lowers loss. If p=0.8 and y=0, δ=0.8, so decreasing z is the useful local direction. This derivative is specific to sigmoid combined with BCE, not a universal formula for every output and loss.

### Step by step: derive the output error signal

This part slows down the derivative of the sigmoid, the derivative of the loss with respect to p, and the simplification of their product to `p−y`. It then checks each of them with the numbers of the chapter's example.

**Say it aloud.**

- `dp/dz=p(1−p)` is "d p d z equals p times one minus p": "the slope of the sigmoid at z, written in terms of its own output".
- `∂ℓ/∂p=−y/p+(1−y)/(1−p)` is "partial ell partial p equals minus y over p, plus one minus y over one minus p."
- `∂ℓ/∂z=p−y` is "partial ell partial z equals p minus y": "the prediction minus the target".
- `δ` is "delta". Here it names `∂ℓ/∂z`, the derivative of the loss with respect to the logit. It is called the **output error signal**.
- Do not say "delta is the error" without "signal" or "of the logit". It is a derivative, and it happens to equal prediction minus target for this pairing of sigmoid and BCE only.

**How to think about it.**

1. What is the path? `z→p→ℓ`. Two steps, so two local derivatives, multiplied.
2. Which rules are needed? For the sigmoid: the derivative of `e^z` and the quotient rule. For the loss: the derivative of `ln u`, which is `1/u`, and the chain rule for `ln(1−p)`.
3. What is the sign of δ? If the target is 1, `δ=p−1<0`: raising z lowers the loss. If the target is 0, `δ=p>0`: lowering z lowers the loss.
4. What is its size? Between 0 and 1 in size. It is small when the prediction is nearly right and near 1 when the prediction is confidently wrong.
5. What is fixed? y. What varies? z, and p with it.
6. What is it not saying? That `p−y` is the gradient for every output and loss. Practice problem 7 at the end shows a different pairing with a different formula.

**By hand, every step.**

Task A: the derivative of the sigmoid. Write `p=e^z/(1+e^z)`. (Multiply the numerator and the denominator of `1/(1+e^(−z))` by `e^z`: the numerator becomes `e^z`, the denominator `e^z+e^z·e^(−z)=e^z+1`.)

1. Name the parts: numerator `A=e^z`, denominator `B=1+e^z`.
2. Their derivatives: `A′=e^z` (the exponential is its own derivative). `B′=0+e^z=e^z` (a constant has derivative 0).
3. Quotient rule: `p′=(A′B−AB′)/B²`.
4. Substitute: `p′=[e^z(1+e^z)−e^z·e^z]/(1+e^z)²`.
5. Expand the numerator: `e^z+e^z·e^z−e^z·e^z=e^z`. The two products cancel.
6. So `p′=e^z/(1+e^z)²`.
7. Split it into two factors: `[e^z/(1+e^z)]·[1/(1+e^z)]`.
8. The first factor is p. The second is `1−p`, because `1−p=(1+e^z)/(1+e^z)−e^z/(1+e^z)=1/(1+e^z)`.
9. Therefore `dp/dz=p(1−p)`.
10. Check with the example, `z≈1.146606`, `p≈0.758890`: `p(1−p)≈0.758890·0.241110≈0.182976`. A direct quotient with `ε=0.001`: `σ(1.147606)≈0.759073` and `σ(1.145606)≈0.758707`; `(0.759073−0.758707)/0.002=0.183`. Agreed to the digits kept.

Task B: the derivative of the loss with respect to p.

1. `ℓ=−y ln p−(1−y) ln(1−p)`. y is a constant here.
2. First term: the derivative of `ln p` is `1/p`. So the derivative of `−y ln p` is `−y/p`.
3. Second term: `ln(1−p)` is `ln u` with `u=1−p`. Its derivative is `(1/u)·(du/dp)=(1/(1−p))·(−1)=−1/(1−p)`. (Chain rule: u falls by 1 per unit of p.)
4. So the derivative of `−(1−y)ln(1−p)` is `−(1−y)·(−1/(1−p))=(1−y)/(1−p)`. (Two minus signs make a plus.)
5. Add: `∂ℓ/∂p=−y/p+(1−y)/(1−p)`.
6. With the example, `y=0`: the first term is 0 and the second is `1/(1−p)≈4.147492` (from `1−p` before rounding (about `0.24110955`); `1/0.241110` gives `4.147485`).

Task C: multiply along the path and simplify.

1. `∂ℓ/∂z=(∂ℓ/∂p)(dp/dz)=[−y/p+(1−y)/(1−p)]·p(1−p)`.
2. Distribute `p(1−p)` over the first term: `(−y/p)·p(1−p)=−y(1−p)`. The p cancels.
3. Distribute over the second term: `[(1−y)/(1−p)]·p(1−p)=(1−y)p`. The `(1−p)` cancels.
4. Sum: `−y(1−p)+(1−y)p`.
5. Expand: `−y+yp+p−yp`.
6. The terms `+yp` and `−yp` cancel: `p−y`.
7. So `δ=∂ℓ/∂z=p−y`.
8. Check with the example: `(∂ℓ/∂p)(dp/dz)≈4.147492·0.182976≈0.758890`, and `p−y≈0.758890−0=0.758890`. Agreed. (The product is from the unrounded factors; the six-decimal factors give exactly `4.147492·0.182976=0.758891496192`, which rounds directly to `0.758891` at six decimals. Rounding first to seven decimals gives `0.7588915`; rounding that halfway value again gives `0.758892` under both ties-to-even and half-up rounding. Keep the full product until the final rounding.)
9. Where `0<p<1` was used: in steps 2 and 3, to cancel p and `1−p`, and in Task B, for the logarithms to exist.

The two cases of the original text, checked: `p=0.8`, `y=1` gives `δ=0.8−1=−0.2`. `p=0.8`, `y=0` gives `δ=0.8`.

**In Python, line by line.** Plain Python for the numbers, then SymPy (a library for symbolic algebra) to confirm the simplification for all p and both targets.

<!-- run:NN02-06 -->
```python
import math

import sympy as sp


def sigmoid(z):
    return 1.0 / (1.0 + math.exp(-z))


z, y = 1.1466060256254924, 0
p = sigmoid(z)
dp_dz = p * (1 - p)
dl_dp = -y / p + (1 - y) / (1 - p)
print(f"p = {p:.6f}   dp/dz = p(1-p) = {dp_dz:.6f}   dl/dp = {dl_dp:.6f}")
print(f"product = {dl_dp * dp_dz:.6f}   p - y = {p - y:.6f}")

eps = 1e-3
print(f"quotient check of dp/dz: {(sigmoid(z + eps) - sigmoid(z - eps)) / (2 * eps):.6f}")

zs, ys = sp.symbols("z y", real=True)
ps = 1 / (1 + sp.exp(-zs))
loss = -ys * sp.log(ps) - (1 - ys) * sp.log(1 - ps)
derivative = sp.diff(loss, zs)
print("symbolic check, d loss / d z minus (p - y) simplifies to:", sp.simplify(derivative - (ps - ys)))
print("symbolic check, d p / d z minus p (1 - p) simplifies to:", sp.simplify(sp.diff(ps, zs) - ps * (1 - ps)))
```

<!-- out:NN02-06 -->
```text
p = 0.758890   dp/dz = p(1-p) = 0.182976   dl/dp = 4.147492
product = 0.758890   p - y = 0.758890
quotient check of dp/dz: 0.182976
symbolic check, d loss / d z minus (p - y) simplifies to: 0
symbolic check, d p / d z minus p (1 - p) simplifies to: 0
```

- `z` is the logit of the example with all its digits (from the forward pass), so that the printed six decimals are not affected by earlier rounding.
- `dp_dz = p * (1 - p)` and `dl_dp = ...` are the two local derivatives. Their product is printed beside `p - y`: the same number.
- The quotient check estimates `dp/dz` from two sigmoid values a small step apart. It agrees with `p(1−p)` to six decimals.
- `sp.symbols("z y", real=True)` creates symbols, not numbers. `ps` and `loss` are formulas built from them.
- `sp.diff(loss, zs)` differentiates the formula with respect to z. `sp.simplify(derivative - (ps - ys))` subtracts the claimed answer and simplifies. It prints 0: the identity `∂ℓ/∂z=p−y` holds for every z and every y.
- The last line does the same for `dp/dz=p(1−p)`.

**Picture.** Look first at the left panel: the solid curve is the sigmoid and the dashed curve is its slope `p(1−p)`. The slope is largest, 1/4, at `z=0` and falls toward 0 on both sides. The two dots mark this chapter's example: `p=0.759`, slope 0.183. The right panel shows the same pair for tanh, with the two hidden preactivations of the example marked; the next section uses it. Conclude: where the sigmoid is flat, a change of z barely changes p. The loss's own derivative `1/(1−p)` grows by exactly the factor that the slope loses, which is why the product `p−y` does not vanish for a confident wrong prediction.

![Left: the sigmoid and its slope p(1−p), which peaks at 1/4 at z=0, with the example z=1.147 marked. Right: tanh and its slope 1−tanh², which peaks at 1 at a=0, with the example's two hidden preactivations 0.9 and −1.2 marked](../../figures/NN02_slopes.png)

**Common mistake.** Using `p−y` as the output signal with a different loss. With the squared loss `(p−y)²` on a sigmoid output the signal is `2(p−y)·p(1−p)`.

<!-- run:NN02-07 -->
```python
import math


def sigmoid(z):
    return 1.0 / (1.0 + math.exp(-z))


y = 0
print("z       p         BCE signal p-y   squared-loss signal 2(p-y)p(1-p)   numerical check of the latter")
for z in (1.1466060256254924, 5.0, 10.0):
    p = sigmoid(z)
    squared_signal = 2 * (p - y) * p * (1 - p)
    eps = 1e-5
    numeric = ((sigmoid(z + eps) - y) ** 2 - (sigmoid(z - eps) - y) ** 2) / (2 * eps)
    print(f"{z:6.3f}  {p:.6f}  {p - y:14.6f}   {squared_signal:28.6f}   {numeric:.6f}")
```

<!-- out:NN02-07 -->
```text
z       p         BCE signal p-y   squared-loss signal 2(p-y)p(1-p)   numerical check of the latter
 1.147  0.758890        0.758890                       0.277717   0.277717
 5.000  0.993307        0.993307                       0.013207   0.013207
10.000  0.999955        0.999955                       0.000091   0.000091
```

For the example the two signals are 0.758890 and 0.277717: using the first with the squared loss would be wrong by a factor of almost three. The rows for `z=5` and `z=10` show a second effect: for a confident wrong prediction the BCE signal stays near 1, and the squared-loss signal falls toward 0 (0.000091 at `z=10`), so a network with a sigmoid output and squared loss learns very slowly from its worst mistakes. How to notice the mistake: a gradient check fails at the output bias. The repair: derive δ for the loss and output function in use, as this section did.

**Why a researcher cares.** The same cancellation happens with many classes: for softmax followed by cross-entropy, the derivative with respect to the logits is "probabilities minus one-hot target". A **one-hot target** is a vector with one entry per class: 1 at the observed class and 0 elsewhere. For three classes in order A, B, C, a target of B is `(0,1,0)`. With probabilities `(0.2,0.3,0.5)`, subtract entry by entry: `(0.2−0,0.3−1,0.5−0)=(0.2,−0.7,0.5)`. Say: “subtract one from the observed class's probability; keep the other entries.” The main tutorial states it in [Chapter 3, section 3.8](../../../tutorial/03_neural_networks_from_zero.md#38-backpropagation-by-hand-really-every-number), `code/00_neural_net_numpy.py` lines 48 and 49 implement it (`dlogits = p.copy()` then `dlogits[np.arange(4), y] -= 1`), and [from_scratch/network.py](from_scratch/network.py) has `delta = sigmoid(z) - y` in `loss_and_gradients`. Every gradient in a language model starts from this vector at the output. Knowing that it is specific to the pairing protects you when an architecture changes the output function or the loss: the first line of the backward pass must be derived again.

## Propagate the signal through hidden neurons

For one example the lab computes `a_j=b_j+Σ_k W_(j,k)x_k`, `h_j=tanh(a_j)`, and `z=c+Σ_j v_jh_j`. The derivative of tanh is `1−tanh²(a)`. To verify it, use `tanh(a)=(e^(2a)−1)/(e^(2a)+1)`: differentiation gives `4e^(2a)/(e^(2a)+1)²`. Expanding `1−[(e^(2a)−1)/(e^(2a)+1)]²` yields the same expression.

Now every parameter derivative can be written as a path product:

| Parameter | Derivative of one-example loss | Reason |
| --- | --- | --- |
| c | δ | Adding c changes z at rate one |
| v_j | δ h_j | z changes with v_j at rate h_j |
| b_j | δ v_j(1−h_j²) | Through output weight and tanh to hidden offset |
| W_(j,k) | δ v_j(1−h_j²)x_k | Same hidden path, then the weighted input |

The hidden signal is `δ_j=δ v_j(1−h_j²)`. Cache h_j during the forward pass so the backward pass can reuse it. This **backpropagation** applies the chain rule in reverse dependency order, accumulating contributions where paths meet. It computes derivatives efficiently; it does not itself choose a learning rate or update a parameter. The optimizer consumes the resulting gradient.

Across m examples, add each parameter's contributions and divide by m exactly once. The bias gradient is also averaged. Forgetting the division changes the gradient scale with batch size; dividing twice makes it too small. Our laboratory uses the whole four-example dataset in each update, called **full-batch gradient descent**. It has no shuffling, momentum, dropout, or stochastic batch selection.

### Step by step: propagate the signal through hidden neurons

This is the central part of the chapter. It derives the tanh derivative, writes down every local derivative of the network, and then does backpropagation by hand on the chapter's example: a table of adjoints filled one node at a time, in reverse order. It then shows the sum over paths at a shared node and the average over examples. The main course gives the general theory in [lesson 046](../../lessons/05_calculus/046_multivariable_chain_rule_and_reverse_mode.md).

**Say it aloud.**

- `1−tanh²(a)` is "one minus tanch squared of a". Since `h=tanh(a)`, it is also "one minus h squared".
- The **adjoint** of a node is the derivative of the final loss with respect to that node's value. Write `bar_z` and say "z bar" or "the adjoint of z": "how much the loss changes per unit change of z". This is the notation of lesson 046. Other names in papers and code: "the gradient at z", "the upstream gradient", "dz" (as a variable name), "the sensitivity", "the error signal".
- `bar_z=δ` and `bar_a_j=δ_j`: the original text's δ and `δ_j` are the adjoints of the logit and of the hidden preactivations.
- `δ_j=δ v_j(1−h_j²)` is "delta j equals delta times v j times one minus h j squared."
- `∂ℓ/∂W_(j,k)=δ_j x_k` is "the derivative with respect to the weight from input k to hidden unit j is delta j times x k."
- "Backpropagation" is said as written, or "backprop". Say "backprop computes the gradient". Do not say "backprop trains the network": the update is a separate step.

**How to think about it.**

1. What is the computation as a graph? Nodes hold values. An arrow from u to w means "u is a direct input of the step that computes w". The picture below draws it.
2. What does each arrow carry? One number: the local derivative of the head with respect to the tail, evaluated at the forward values.
3. What is wanted? The adjoint of every parameter: nine numbers.
4. In what order? Start at the loss, whose adjoint is 1 (the loss changes by 1 per unit of itself). Then visit each node only after every node it feeds has been visited. That is reverse order of the forward pass.
5. What is the rule at one node? adjoint of a tail = sum, over the arrows that leave it, of (adjoint of the head) × (local derivative on the arrow).
6. Why is this efficient? Each adjoint is computed once and reused. In Task C below, `bar_z` is used five times (lines 4 to 8, for c, v₁, v₂, h₁, h₂) and `bar_a₁` three times (lines 11 to 13, for b₁, W₁₁, W₁₂); Task D uses `bar_a₁` twice more, for the input adjoints of x₁ and x₂.
7. What must be stored from the forward pass? Every value that appears in a local derivative: `x_k`, `h_j`, p. This storage is the **forward cache**.
8. What is it not doing? It does not change any parameter, and it does not try nearby parameter values. It is exact differentiation of the formulas at one point.

**By hand, every step.**

Task A: the derivative of tanh. Write `tanh(a)=A/B` with `A=e^a−e^(−a)` and `B=e^a+e^(−a)`.

1. The derivative of `e^a` is `e^a`.
2. The derivative of `e^(−a)` is `−e^(−a)`. (Chain rule: the exponent `−a` changes by −1 per unit of a.)
3. So `A′=e^a−(−e^(−a))=e^a+e^(−a)=B`.
4. And `B′=e^a+(−e^(−a))=e^a−e^(−a)=A`.
5. Quotient rule: `(A/B)′=(A′B−AB′)/B²=(B·B−A·A)/B²`.
6. Split the fraction: `B²/B²−A²/B²=1−(A/B)²`.
7. `A/B` is `tanh(a)`. So the derivative of tanh is `1−tanh²(a)`.
8. Check with a number, `a=0.9`: `1−0.716298²≈1−0.513083=0.486917`. Quotient with `ε=0.001`: `[tanh(0.901)−tanh(0.899)]/0.002≈(0.716784−0.715811)/0.002=0.000973/0.002=0.4865`. It differs from `0.486917` by `0.0004`, as it may: each tanh value was rounded to six decimals, so each can be off by up to `5·10⁻⁷`, and dividing their difference by `0.002` can magnify that to `2·5·10⁻⁷/0.002=5·10⁻⁴`. The two agree within that bound; more digits of tanh would be needed to check more digits of the slope.

Task B: every local derivative of the network. One line per arrow, from the formula of the step.

| Step | Formula | Local derivatives | Value at the example |
| --- | --- | --- | --- |
| a₁ | b₁ + W₁₁x₁ + W₁₂x₂ | ∂a₁/∂b₁ = 1, ∂a₁/∂W₁₁ = x₁, ∂a₁/∂W₁₂ = x₂, ∂a₁/∂x₁ = W₁₁, ∂a₁/∂x₂ = W₁₂ | 1, 2, −1, 0.5, 0.2 |
| a₂ | b₂ + W₂₁x₁ + W₂₂x₂ | ∂a₂/∂b₂ = 1, ∂a₂/∂W₂₁ = x₁, ∂a₂/∂W₂₂ = x₂, ∂a₂/∂x₁ = W₂₁, ∂a₂/∂x₂ = W₂₂ | 1, 2, −1, −0.3, 0.4 |
| h₁ | tanh(a₁) | ∂h₁/∂a₁ = 1 − h₁² | 1 − 0.513083 = 0.486917 |
| h₂ | tanh(a₂) | ∂h₂/∂a₂ = 1 − h₂² | 1 − 0.694980 = 0.305020 |
| z | c + v₁h₁ + v₂h₂ | ∂z/∂c = 1, ∂z/∂v₁ = h₁, ∂z/∂v₂ = h₂, ∂z/∂h₁ = v₁, ∂z/∂h₂ = v₂ | 1, 0.716298, −0.833655, 0.6, −0.5 |
| p | σ(z) | ∂p/∂z = p(1 − p) | 0.182976 |
| ℓ | −ln(1 − p), y = 0 | ∂ℓ/∂p = 1/(1 − p) | 4.147492 |

Each entry comes from one rule. For a sum of products such as `a₁`, the derivative with respect to one factor is the other factor of its product, and every other term is a constant with derivative 0. The last three rows are Task A and the previous section.

Task C: backpropagation. Fill the adjoints from the loss backward. Each line uses one adjoint that is already known and one local derivative from the table.

1. `bar_ℓ=1`. (The loss with respect to itself.)
2. `bar_p=bar_ℓ·∂ℓ/∂p≈1·4.147492=4.147492`.
3. `bar_z=bar_p·∂p/∂z≈4.147492·0.182976≈0.758890`. (Unrounded factors; the six-decimal ones give `0.758891`.) This is δ. Check: `p−y≈0.758890−0`. Agreed with the last section.
4. `bar_c=bar_z·∂z/∂c≈0.758890·1=0.758890`.
5. `bar_v₁=bar_z·∂z/∂v₁≈0.758890·0.716298≈0.543592`. (Unrounded; the rounded factors give `0.543591`.)
6. `bar_v₂=bar_z·∂z/∂v₂≈0.758890·(−0.833655)≈−0.632653`. (Unrounded; the rounded factors give `−0.632652`.)
7. `bar_h₁=bar_z·∂z/∂h₁≈0.758890·0.6=0.455334`.
8. `bar_h₂=bar_z·∂z/∂h₂≈0.758890·(−0.5)=−0.379445`.
9. `bar_a₁=bar_h₁·∂h₁/∂a₁≈0.455334·0.486917≈0.221710`. This is `δ₁`.
10. `bar_a₂=bar_h₂·∂h₂/∂a₂≈(−0.379445)·0.305020≈−0.115738`. This is `δ₂`.
11. `bar_b₁=bar_a₁·1≈0.221710`.
12. `bar_W₁₁=bar_a₁·x₁≈0.221710·2=0.443420`.
13. `bar_W₁₂=bar_a₁·x₂≈0.221710·(−1)=−0.221710`.
14. `bar_b₂=bar_a₂·1≈−0.115738`.
15. `bar_W₂₁=bar_a₂·x₁≈(−0.115738)·2≈−0.231477`. (From the unrounded adjoint. The rounded one gives −0.231476.)
16. `bar_W₂₂=bar_a₂·x₂≈(−0.115738)·(−1)=0.115738`.

The finished table of adjoints, beside the forward values:

| Node | Forward value | Adjoint ∂ℓ/∂(node) | Computed from |
| --- | --- | --- | --- |
| ℓ | 1.422504 | 1 | start |
| p | 0.758890 | 4.147492 | bar_ℓ · 1/(1 − p) |
| z | 1.146606 | 0.758890 | bar_p · p(1 − p) |
| h₁ | 0.716298 | 0.455334 | bar_z · v₁ |
| h₂ | −0.833655 | −0.379445 | bar_z · v₂ |
| a₁ | 0.9 | 0.221710 | bar_h₁ · (1 − h₁²) |
| a₂ | −1.2 | −0.115738 | bar_h₂ · (1 − h₂²) |

And the gradient, which is the adjoints of the nine parameters in the laboratory's order:

| Parameter | Value | ∂ℓ/∂(parameter) | Computed from |
| --- | --- | --- | --- |
| W₁₁ | 0.5 | 0.443420 | bar_a₁ · x₁ |
| W₁₂ | 0.2 | −0.221710 | bar_a₁ · x₂ |
| W₂₁ | −0.3 | −0.231477 | bar_a₂ · x₁ |
| W₂₂ | 0.4 | 0.115738 | bar_a₂ · x₂ |
| b₁ | 0.1 | 0.221710 | bar_a₁ |
| b₂ | −0.2 | −0.115738 | bar_a₂ |
| v₁ | 0.6 | 0.543592 | bar_z · h₁ |
| v₂ | −0.5 | −0.632653 | bar_z · h₂ |
| c | 0.3 | 0.758890 | bar_z |

Compare with the four rows of the original table: c gets δ; `v_j` gets `δh_j`; `b_j` gets `δv_j(1−h_j²)`; `W_(j,k)` gets `δv_j(1−h_j²)x_k`. Lines 4 to 16 are those four formulas with numbers.

Read the signs. The target is 0 and the prediction is 0.76, so z should fall. `bar_c>0`: lowering c lowers the loss. `bar_v₁>0` because `h₁>0`: lowering `v₁` lowers z. `bar_v₂<0` because `h₂<0`: raising `v₂` makes the product `v₂h₂` smaller. Every sign can be explained this way, and doing so is a check.

Task D: a shared node, and the sum over paths. The input `x₁` feeds both hidden units, so two arrows leave it. Compute `bar_x₁=∂ℓ/∂x₁`.

1. Through `a₁`: `bar_a₁·∂a₁/∂x₁≈0.221710·0.5=0.110855`.
2. Through `a₂`: `bar_a₂·∂a₂/∂x₁≈(−0.115738)·(−0.3)≈0.034722`. (Unrounded. The rounded factors give 0.034721.)
3. Add the two contributions: `bar_x₁≈0.110855+0.034722=0.145577`.
4. The same for `x₂`: `0.221710·0.2+(−0.115738)·0.4≈0.044342−0.046295=−0.001953`. Here the two paths nearly cancel.
5. Written as paths: there are two routes from `x₁` to ℓ, `x₁→a₁→h₁→z→p→ℓ` and `x₁→a₂→h₂→z→p→ℓ`. The product of the local derivatives along the first is `0.5·0.486917·0.6·0.182976·4.147492≈0.110855`. Along the second, `(−0.3)·0.305020·(−0.5)·0.182976·4.147492≈0.034722`. The derivative is the sum of the path products.
6. Each parameter of this network has exactly one path to the loss, so its derivative is a single product. A value used in two places always needs the sum. Training does not update `x₁`, and the derivative with respect to it exists all the same. In a deeper network the hidden values of one layer are the "inputs" of the next, and they are shared in exactly this way.

Task E: the mean over examples. Take the two examples of the last section: `x=(2,−1)`, `y=0` with `δ≈0.758890`, and `x=(1,1)`, `y=1` with `p≈0.678799`, so `δ≈0.678799−1=−0.321201`.

1. The gradient of the mean loss is the mean of the per-example gradients, because the derivative of a sum is the sum of the derivatives and the constant `1/m` passes through.
2. For c: per-example gradients `0.758890` and `−0.321201`. Sum: `0.437689`. Divide by `m=2` once: `0.437689/2=0.2188445` exactly, halfway between two six-decimal numbers; the unrounded values give `0.21884452`, so the six-decimal result is `0.218845`.
3. Forgetting the division gives `0.437689`, twice too large. Dividing twice gives `0.109422`, twice too small.
4. The two examples pull c in opposite directions (one target is 0, the other 1), and the mean is the net pull.

**Picture.** Look first at the right end: the box ℓ has adjoint 1. Read leftward, against the arrows. Each box shows its forward value in blue and its adjoint in orange. Each arrow carries the local derivative from Task B. Take any box, multiply the adjoint of the box it points to by the number on the arrow, and you get its own adjoint; for the two boxes `x₁` and `x₂`, which have two outgoing arrows, add the two products. The grey notes say how each parameter reads its derivative from the adjoint of the node it enters. Conclude: the forward pass fills the blue numbers left to right, the backward pass fills the orange numbers right to left, and every orange number is one multiplication (or one sum of two) away from numbers already present.

![The 2-2-1 network drawn as a graph of nine boxes x₁, x₂, a₁, a₂, h₁, h₂, z, p, ℓ, each with its forward value and its adjoint, and each arrow labelled with its local derivative](../../figures/NN02_graph.png)

**Moving picture.** [Backpropagation, one local product at a time](../../viz/pages/NN02_backprop_by_hand.html) It fills the forward cache of the network at x = (2, −1), y = 0, then computes its gradient one local product at a time. It also shows why the single-unit example with h = 0 has a zero output-weight gradient but ∂ℓ/∂W = −3. Open the file in a browser (double-click it; it needs no server and no internet). It has 8 steps with a line to say aloud at each, a calculation slider and an example choice, 2 questions to answer before you look, and a Python program that prints the same numbers. First compute δ and the input-weight gradient for the single-unit example by hand.

**In Python, line by line.** Plain Python, written to follow the sixteen hand lines. It mirrors the inner loop of `loss_and_gradients` in [from_scratch/network.py](from_scratch/network.py), which uses the names `delta` for `bar_z` and `hidden_delta` for `bar_a_j`.

<!-- run:NN02-08 -->
```python
import math

x = [2.0, -1.0]
y = 0.0
W = [[0.5, 0.2], [-0.3, 0.4]]
b = [0.1, -0.2]
v = [0.6, -0.5]
c = 0.3

# forward pass, keeping every value (the forward cache)
a = [b[j] + W[j][0] * x[0] + W[j][1] * x[1] for j in range(2)]
h = [math.tanh(a[j]) for j in range(2)]
z = c + v[0] * h[0] + v[1] * h[1]
p = 1.0 / (1.0 + math.exp(-z))
loss = -y * math.log(p) - (1 - y) * math.log(1 - p)
print(f"forward: a = [{a[0]:.6f}, {a[1]:.6f}]  h = [{h[0]:.6f}, {h[1]:.6f}]  z = {z:.6f}  p = {p:.6f}  loss = {loss:.6f}")

# backward pass, one adjoint per line
bar_loss = 1.0
bar_p = bar_loss * (-y / p + (1 - y) / (1 - p))
bar_z = bar_p * p * (1 - p)
print(f"bar_p = {bar_p:.6f}   bar_z = {bar_z:.6f}   p - y = {p - y:.6f}")
bar_c = bar_z * 1.0
bar_v = [bar_z * h[j] for j in range(2)]
bar_h = [bar_z * v[j] for j in range(2)]
bar_a = [bar_h[j] * (1 - h[j] ** 2) for j in range(2)]
bar_b = [bar_a[j] * 1.0 for j in range(2)]
bar_W = [[bar_a[j] * x[k] for k in range(2)] for j in range(2)]
print(f"bar_h = [{bar_h[0]:.6f}, {bar_h[1]:.6f}]   local 1 - h^2 = [{1 - h[0] ** 2:.6f}, {1 - h[1] ** 2:.6f}]")
print(f"bar_a = [{bar_a[0]:.6f}, {bar_a[1]:.6f}]")

gradient = bar_W[0] + bar_W[1] + bar_b + bar_v + [bar_c]
names = ["W11", "W12", "W21", "W22", "b1", "b2", "v1", "v2", "c"]
for name, g in zip(names, gradient):
    print(f"d loss / d {name:3s} = {g: .6f}")

bar_x = [0.0, 0.0]
for k in range(2):
    for j in range(2):
        contribution = bar_a[j] * W[j][k]
        bar_x[k] += contribution
        print(f"x{k + 1} through a{j + 1}: {contribution: .6f}   running sum {bar_x[k]: .6f}")
```

<!-- out:NN02-08 -->
```text
forward: a = [0.900000, -1.200000]  h = [0.716298, -0.833655]  z = 1.146606  p = 0.758890  loss = 1.422504
bar_p = 4.147492   bar_z = 0.758890   p - y = 0.758890
bar_h = [0.455334, -0.379445]   local 1 - h^2 = [0.486917, 0.305020]
bar_a = [0.221710, -0.115738]
d loss / d W11 =  0.443420
d loss / d W12 = -0.221710
d loss / d W21 = -0.231477
d loss / d W22 =  0.115738
d loss / d b1  =  0.221710
d loss / d b2  = -0.115738
d loss / d v1  =  0.543592
d loss / d v2  = -0.632653
d loss / d c   =  0.758890
x1 through a1:  0.110855   running sum  0.110855
x1 through a2:  0.034722   running sum  0.145577
x2 through a1:  0.044342   running sum  0.044342
x2 through a2: -0.046295   running sum -0.001953
```

- The forward block is the forward table. The lists `a` and `h` and the numbers `z`, `p` stay in memory: they are the forward cache.
- `bar_loss = 1.0` is the start of the backward pass. Say: "loss bar is one."
- `bar_p = bar_loss * (-y / p + (1 - y) / (1 - p))` multiplies the known adjoint by the local derivative of the loss step. `bar_z = bar_p * p * (1 - p)` continues through the sigmoid. The print shows that `bar_z` equals `p - y`, so real code skips `bar_p` and writes `p - y` at once. That is also safer, as the section on floating point explains.
- `bar_v = [bar_z * h[j] for j in range(2)]` is hand lines 5 and 6: one product per output weight. `bar_h` is lines 7 and 8.
- `bar_a = [bar_h[j] * (1 - h[j] ** 2) for j in range(2)]` is lines 9 and 10. It uses `h[j]` from the cache: the local derivative of tanh is written with its output.
- `bar_W` is a list of two rows. Entry `[j][k]` is `bar_a[j] * x[k]`: hand lines 12, 13, 15, 16.
- `gradient = bar_W[0] + bar_W[1] + bar_b + bar_v + [bar_c]` joins the lists with `+` in the laboratory's parameter order. The loop prints the nine entries. They are the hand table.
- The last loop is Task D. `bar_x[k] += contribution` adds each path's contribution to a running sum. The `+=` is the sum over paths. Written as `=`, the second path would overwrite the first.

**Common mistake.** Two slips in a backward pass that still produce plausible numbers: overwriting in place of accumulating at a shared node, and leaving out the tanh factor. Each is compared here with a central difference (explained in the section on checking derivatives).

<!-- run:NN02-09 -->
```python
import math

W = [[0.5, 0.2], [-0.3, 0.4]]
b = [0.1, -0.2]
v = [0.6, -0.5]
c = 0.3
y = 0.0


def loss_at(x, b_values=b):
    h = [math.tanh(b_values[j] + W[j][0] * x[0] + W[j][1] * x[1]) for j in range(2)]
    z = c + v[0] * h[0] + v[1] * h[1]
    p = 1.0 / (1.0 + math.exp(-z))
    return -math.log(1 - p), h, p


x = [2.0, -1.0]
_, h, p = loss_at(x)
delta = p - y
bar_a = [delta * v[j] * (1 - h[j] ** 2) for j in range(2)]
eps = 1e-6

correct = 0.0
overwritten = 0.0
for j in range(2):
    correct += bar_a[j] * W[j][0]
    overwritten = bar_a[j] * W[j][0]
numeric = (loss_at([x[0] + eps, x[1]])[0] - loss_at([x[0] - eps, x[1]])[0]) / (2 * eps)
print(f"d loss / d x1:  accumulate (+=) {correct:.6f}   overwrite (=) {overwritten:.6f}   central difference {numeric:.6f}")

no_tanh_factor = delta * v[0]
numeric_b1 = (loss_at(x, [b[0] + eps, b[1]])[0] - loss_at(x, [b[0] - eps, b[1]])[0]) / (2 * eps)
print(f"d loss / d b1:  correct {bar_a[0]:.6f}   without (1 - h^2) {no_tanh_factor:.6f}   central difference {numeric_b1:.6f}")
```

<!-- out:NN02-09 -->
```text
d loss / d x1:  accumulate (+=) 0.145577   overwrite (=) 0.034722   central difference 0.145577
d loss / d b1:  correct 0.221710   without (1 - h^2) 0.455334   central difference 0.221710
```

The overwrite keeps only the last path, 0.034722, where the true derivative is 0.145577. Leaving out `1−h²` gives 0.455334 where the true value is 0.221710. Both wrong numbers have the right sign and a believable size, so looking at them does not reveal the error. The central difference agrees with the correct lines to six decimals and with neither wrong one. How to notice such slips: a numerical check of every entry, on a test case where no value is 0 or 1 by accident. The repair: `+=` wherever a value has more than one use, and one local derivative for every arrow on the path.

**Why a researcher cares.** Automatic differentiation in `torch` is this procedure, applied to whatever graph your program builds: record local derivatives going forward, then accumulate adjoints going backward. The main tutorial does it by hand for a whole Transformer in [Chapter 15](../../../tutorial/15_backprop_by_hand.md), where each layer supplies one `backward` rule ([section 15.2](../../../tutorial/15_backprop_by_hand.md#152-the-module-contract) states the contract), and for a scalar network in [Chapter 3, section 3.8](../../../tutorial/03_neural_networks_from_zero.md#38-backpropagation-by-hand-really-every-number). Three research-level facts are already visible in the small table. The gradient of a weight is (adjoint of what it feeds) × (value it multiplies), so a weight whose input is zero gets no signal from that example. The factor `1−h²` multiplies everything upstream of a tanh unit, so a saturated unit (h near ±1) passes almost no signal: with many layers these factors multiply, which is the vanishing-gradient problem that chapter 08 of this part studies. And the cost of the backward pass is about the cost of the forward pass, whatever the number of parameters, because each arrow is used once.

## A complete hand gradient

Use one input x=2, one hidden neuron with W=0, hidden bias b=0, output weight v=3, output bias c=0, and target y=1. Then a=0, h=tanh(0)=0, z=0, p=1/2, and ℓ=ln 2. The derivatives are:

```text
δ = −1/2
∂ℓ/∂c = −1/2
∂ℓ/∂v = (−1/2)·0 = 0
δ_hidden = (−1/2)·3·(1−0²) = −3/2
∂ℓ/∂b = −3/2
∂ℓ/∂W = (−3/2)·2 = −3.
```

The zero activation makes the output-weight derivative zero, but it does not make the input-weight derivative zero: changing the hidden preactivation can change h, and v is nonzero. Distinguish a current activation value from its sensitivity.

With η=0.1, the simultaneous update gives W=0.3,b=0.15,v=3,c=0.05. The new a=0.75, h≈0.635149, z≈1.955447, and p≈0.876039. The loss is much lower than ln 2. Reproduce the forward calculation before trusting the direction argument.

### Step by step: a complete hand gradient

This part redoes the original one-hidden-unit example with no step skipped, confirms its update numbers, and then does one gradient-descent step by hand on this chapter's two-hidden-unit network and checks that the loss falls.

**Say it aloud.**

- "The gradient at these parameters is the list: W gets minus three, b gets minus three halves, v gets zero, c gets minus one half."
- "The simultaneous update": every parameter moves using derivatives taken at the old parameters.
- `θ_new=θ−η·∇ℓ(θ)` is "theta new equals theta minus eta times the gradient at theta." θ stands for the whole parameter list.
- Say "one step lowered the loss from 1.42 to 0.76 on this example". Do not say "the network learned the example": the prediction is still on the wrong side of 1/2.

**How to think about it.**

1. What is the order of work? Forward (values), backward (adjoints), update (new parameters), forward again (did the loss fall?).
2. Why can an activation of zero give a zero gradient for one parameter and not for another? `∂ℓ/∂v=δh` contains the value h. `∂ℓ/∂W=δv(1−h²)x` contains the slope `1−h²`. At `h=0` the value is 0 and the slope is 1, its largest.
3. What does the gradient predict for the loss after a step? Change ≈ sum over parameters of (derivative × change of that parameter), the same first-order rule as Task D of the section on the chain rule. Gradient descent moves each parameter by `change=−η×derivative`, so each term is `derivative×(−η×derivative)=−η×derivative²`, and the sum is `−η` times the sum of squared derivatives. With `η>0` and at least one derivative not zero, this is negative: a decrease, to first order. If every derivative is zero (a stationary point, such as the all-zero start of practice problem 6), the predicted change is zero, not a decrease.
4. What can go wrong? The step can be too large for the first-order prediction to hold (the section on the chain rule).
5. What is it not showing? One step on one example shows the mechanics. It does not show that training converges or that other examples improve.

**By hand, every step.**

Task A: the original example. One input `x=2`, one hidden unit, `W=0`, `b=0`, `v=3`, `c=0`, `y=1`.

1. `a=b+Wx=0+0·2=0`.
2. `h=tanh(0)=0`. (`e^0−e^0=0` in the numerator.)
3. `z=c+vh=0+3·0=0`.
4. `p=σ(0)=1/(1+1)=1/2`.
5. `ℓ=−ln(1/2)=ln 2≈0.693147`. (Target 1, assigned probability 1/2.)
6. `δ=p−y=1/2−1=−1/2`.
7. `∂ℓ/∂c=δ=−1/2`.
8. `∂ℓ/∂v=δ·h=(−1/2)·0=0`.
9. `δ_hidden=δ·v·(1−h²)=(−1/2)·3·(1−0)=−3/2`.
10. `∂ℓ/∂b=δ_hidden=−3/2`.
11. `∂ℓ/∂W=δ_hidden·x=(−3/2)·2=−3`.

The update with `η=0.1`:

12. `W=0−0.1·(−3)=0.3`.
13. `b=0−0.1·(−3/2)=0.15`.
14. `v=3−0.1·0=3`.
15. `c=0−0.1·(−1/2)=0.05`.
16. New forward pass: `a=0.15+0.3·2=0.75`; `h=tanh(0.75)≈0.635149`; `z≈0.05+3·0.635149=1.955447`; `p≈0.876039`; `ℓ=−ln(p)≈0.132344` (from p before rounding (about `0.87603935`); `−ln(0.876039)` gives `0.132345`).
17. The loss fell from 0.693147 to 0.132344. The numbers `a, h, z, p` are those of the original text.

Task B: one step on this chapter's network, `η=0.5`. The gradient is the table of the last section. For each parameter: new = old − 0.5 × derivative.

| Parameter | Old | Derivative | 0.5 × derivative | New = old − (0.5 × derivative) |
| --- | --- | --- | --- | --- |
| W₁₁ | 0.5 | 0.443420 | 0.221710 | 0.278290 |
| W₁₂ | 0.2 | −0.221710 | −0.110855 | 0.310855 |
| W₂₁ | −0.3 | −0.231477 | −0.115738 | −0.184262 |
| W₂₂ | 0.4 | 0.115738 | 0.057869 | 0.342131 |
| b₁ | 0.1 | 0.221710 | 0.110855 | −0.010855 |
| b₂ | −0.2 | −0.115738 | −0.057869 | −0.142131 |
| v₁ | 0.6 | 0.543592 | 0.271796 | 0.328204 |
| v₂ | −0.5 | −0.632653 | −0.316326 | −0.183674 |
| c | 0.3 | 0.758890 | 0.379445 | −0.079445 |

One row in full, `W₁₂`: `0.2−0.5·(−0.221710)=0.2+0.110855=0.310855`. Subtracting a negative number adds.

The new forward pass with the new parameters:

1. `a₁≈−0.010855+0.278290·2+0.310855·(−1)=−0.010855+0.556580−0.310855=0.234870`.
2. `a₂≈−0.142131+(−0.184262)·2+0.342131·(−1)=−0.142131−0.368524−0.342131=−0.852786`. (Unrounded: −0.852785.)
3. `h₁≈tanh(0.234870)≈0.230644`. `h₂≈tanh(−0.852785)≈−0.692522`.
4. From the unrounded updated parameters and hidden values, `z≈0.123451119378`, or `0.123451` to six decimals. The displayed operands instead give exactly `−0.079445+0.328204·0.230644+(−0.183674)·(−0.692522)=−0.079445+0.075698283376+0.127198285828=0.123451569204`, which rounds to `0.123452`. Rounding the two products before adding would lose the digits that distinguish these results.
5. `p≈σ(0.123451)≈0.530824`.
6. `ℓ≈−ln(1−0.530824)=−ln(0.469176)≈0.756777`.
7. The loss fell from 1.422504 to 0.756777. The probability of class one fell from 0.759 to 0.531, toward the target 0, and it is still above 1/2.

Task C: compare with the first-order prediction.

1. Sum of the squared derivatives: `0.443420²+0.221710²+0.231477²+0.115738²+0.221710²+0.115738²+0.543592²+0.632653²+0.758890²≈1.646960`.
2. Predicted change: `−η·1.646960≈−0.5·1.646960=−0.823480`.
3. Predicted new loss: `1.422504−0.823480=0.599024`.
4. Actual new loss: `0.756777`. The loss fell, by less than predicted (`0.665727` in place of `0.823480`), because a step of 0.5 is not small and the loss curves upward along this direction. The right panel of the step-size picture, in the section on the chain rule, is this comparison for every η.

**In Python, line by line.** Plain Python. The first block is Task A, the second is Tasks B and C.

<!-- run:NN02-10 -->
```python
import math


def sigmoid(z):
    return 1.0 / (1.0 + math.exp(-z))


# Task A: the original one-hidden-unit example
x, y = 2.0, 1.0
W, b, v, c = 0.0, 0.0, 3.0, 0.0
h = math.tanh(b + W * x)
p = sigmoid(c + v * h)
delta = p - y
hidden_delta = delta * v * (1 - h ** 2)
grads = {"W": hidden_delta * x, "b": hidden_delta, "v": delta * h, "c": delta}
print("loss:", round(-math.log(p), 6), " gradient:", grads)
eta = 0.1
W, b, v, c = W - eta * grads["W"], b - eta * grads["b"], v - eta * grads["v"], c - eta * grads["c"]
a = b + W * x
h = math.tanh(a)
z = c + v * h
p = sigmoid(z)
print(f"after the step: W = {W:.2f}, b = {b:.2f}, v = {v:.2f}, c = {c:.2f}")
print(f"a = {a:.6f}, h = {h:.6f}, z = {z:.6f}, p = {p:.6f}, loss = {-math.log(p):.6f}")


# Tasks B and C: the chapter's network, parameters in the laboratory's flat order
def loss_and_gradient(params, x, y):
    w11, w12, w21, w22, b1, b2, v1, v2, c = params
    h1 = math.tanh(b1 + w11 * x[0] + w12 * x[1])
    h2 = math.tanh(b2 + w21 * x[0] + w22 * x[1])
    z = c + v1 * h1 + v2 * h2
    p = sigmoid(z)
    loss = -y * math.log(p) - (1 - y) * math.log(1 - p)
    delta = p - y
    d1 = delta * v1 * (1 - h1 ** 2)
    d2 = delta * v2 * (1 - h2 ** 2)
    return loss, [d1 * x[0], d1 * x[1], d2 * x[0], d2 * x[1], d1, d2, delta * h1, delta * h2, delta]


old = [0.5, 0.2, -0.3, 0.4, 0.1, -0.2, 0.6, -0.5, 0.3]
x, y = (2.0, -1.0), 0.0
loss_old, grad = loss_and_gradient(old, x, y)
eta = 0.5
new = [param - eta * g for param, g in zip(old, grad)]
loss_new, _ = loss_and_gradient(new, x, y)
print("new parameters:", [round(value, 6) for value in new])
squared = sum(g * g for g in grad)
print(f"old loss {loss_old:.6f}   new loss {loss_new:.6f}   actual change {loss_new - loss_old:.6f}")
print(f"sum of squared derivatives {squared:.6f}   first-order prediction of the change {-eta * squared:.6f}")
loss_20, _ = loss_and_gradient([param - 20.0 * g for param, g in zip(old, grad)], x, y)
print(f"the same gradient with eta = 20: new loss {loss_20:.6f}")
```

<!-- out:NN02-10 -->
```text
loss: 0.693147  gradient: {'W': -3.0, 'b': -1.5, 'v': -0.0, 'c': -0.5}
after the step: W = 0.30, b = 0.15, v = 3.00, c = 0.05
a = 0.750000, h = 0.635149, z = 1.955447, p = 0.876039, loss = 0.132344
new parameters: [0.27829, 0.310855, -0.184262, 0.342131, -0.010855, -0.142131, 0.328204, -0.183674, -0.079445]
old loss 1.422504   new loss 0.756777   actual change -0.665727
sum of squared derivatives 1.646960   first-order prediction of the change -0.823480
the same gradient with eta = 20: new loss 7.547601
```

- The first block follows Task A line for line. `grads` is a dictionary from parameter name to derivative. Python prints `-0.0` for the v entry: `(−0.5)·0` in floating point is zero with a minus sign, equal to 0.
- `W, b, v, c = W - eta * grads["W"], ...` evaluates the whole right side first and then assigns all four names. That is the simultaneous update: no new value is used while computing another.
- `loss_and_gradient(params, x, y)` unpacks the flat list into nine names, runs the forward pass, and returns the loss and the nine derivatives in the same order as the parameters. It is a compact form of the sixteen hand lines.
- `new = [param - eta * g for param, g in zip(old, grad)]` is the update for all nine parameters: "each new parameter is the old one minus eta times its derivative". `zip` pairs each parameter with its derivative, which is why the two lists must be in the same order.
- The last lines print the new parameters (the last column of the hand table), the old and new loss, and the first-order prediction.

**Picture.** The picture for this part is the right panel of the step-size figure in the section on the chain rule: find the dot at `η=0.5`, height 0.7568, and the dashed first-order line that passes below it.

**Common mistake.** Updating the parameters one at a time and recomputing the gradient in between, while believing that this is the same algorithm. The section on the chain rule showed the effect for two parameters (2.6244 in place of 2.25). In code the usual cause is updating a list in place while still reading gradients from it. How to notice it: the loss after one step differs from a hand calculation. The repair: compute the whole gradient, then build the whole new parameter list, as `step` in [from_scratch/network.py](from_scratch/network.py) does.

**Why a researcher cares.** The loop "forward, backward, update, forward again" on one tiny example is the standard first test of any training code: at a point with a nonzero gradient, a sufficiently small positive learning rate lowers a differentiable loss in exact arithmetic. A numerical test also needs an update and a loss change large enough to resolve in floating point. Check these conditions before treating a failure to lower the loss as a bug. At the all-zero XOR start in practice problem 6, every mean derivative is zero and a correct update leaves the loss unchanged. The main tutorial does the same check on its scalar network ([Chapter 3, section 3.8](../../../tutorial/03_neural_networks_from_zero.md#38-backpropagation-by-hand-really-every-number), "Did it help?"), and the laboratory's test suite includes "a small descent step" among its checks ([EXPERIMENT_REPORT.md](EXPERIMENT_REPORT.md)). The comparison in Task C, actual change against first-order prediction, is also a research tool: when the two differ greatly, the step is in a region where the local linear picture has failed, and the learning rate is the first thing to look at.

## Preserve the mathematics under floating-point arithmetic

Computing `log(sigmoid(z))` directly can fail when a large finite z produces a stored probability rounded to zero or one. Algebra gives the equivalent loss `ln(1+e^z)−yz`. To avoid overflowing e^z, evaluate:

```text
ℓ(z,y)=max(z,0)−yz+ln(1+e^(−|z|)).
```

For z≥0, factor e^z out of 1+e^z to derive the expression. For z<0, max(z,0)=0 and the expression is unchanged. The Python implementation uses `math.log1p(t)` for ln(1+t) and only exponentiates nonpositive values. Sigmoid uses `1/(1+exp(−z))` for z≥0 and `exp(z)/(1+exp(z))` otherwise. Neither branch exponentiates a large positive input.

At z=1000,y=0, the stable floating-point loss is 1000; at z=−1000,y=1 it is also 1000. The mathematical loss differs by a positive term too small to affect these stored values. Stability avoids an avoidable overflow, but floating-point saturation and underflow still limit precision. Training validates finite inputs, loss, gradients, and proposed parameters; this is not a proof against every possible scale-related accuracy loss.

### Step by step: preserve the mathematics under floating-point arithmetic

This part derives the loss as a function of the logit, `ln(1+e^z)−yz`, derives the stable form step by step, evaluates it by hand on the chapter's example, and shows with real runs where the direct formula loses digits, fails, or overflows.

**Say it aloud.**

- `ℓ(z,y)=ln(1+e^z)−yz` is "ell equals the natural log of one plus e to the z, minus y times z". The function `ln(1+e^z)` has a name, **softplus**.
- `ℓ(z,y)=max(z,0)−yz+ln(1+e^(−|z|))` is "ell equals the larger of z and zero, minus y z, plus the log of one plus e to the minus absolute value of z."
- `log1p(t)` is said "log one p of t": it computes `ln(1+t)` accurately when t is tiny.
- "Overflow": a result too large to store. "Underflow": a tiny result whose magnitude falls below the normal floating-point range. It may survive as a nonzero **subnormal** number, stored with reduced relative precision, or round to zero. "Saturation": a stored value that has reached the end of its range, such as a stored probability of exactly 1.0.
- Say "the two formulas are equal as mathematics and different as computations."

**How to think about it.**

1. What kind of statement is this section making? Not new mathematics. Two formulas that give the same real number can give different floating-point results.
2. What does a float hold? About 15 to 16 significant decimal digits, and a largest value near `1.8·10³⁰⁸`. `e^710` is larger than that.
3. Where is the danger in `log(sigmoid(z))`? For large z, `e^(−z)` is so small that `1+e^(−z)` is stored as exactly 1, so p is stored as 1 and `1−p` as 0. Then `ln(1−p)` is `ln 0`. For very negative z, `e^(−z)` overflows.
4. What is the strategy of the stable form? Never compute a quantity that is then cancelled. Only exponentiate numbers that are zero or negative, so the result is between 0 and 1.
5. What stays imperfect? Nothing can store a probability between 1 and the next float below 1. Stable formulas avoid avoidable failures, and they do not add digits.
6. What is it not saying? That the direct formula is wrong for ordinary z. For the chapter's example both give the same digits.

**By hand, every step.**

Task A: the loss in terms of the logit. Start from `p=1/(1+e^(−z))`.

1. `−ln p=−ln[1/(1+e^(−z))]=ln(1+e^(−z))`. (`−ln(1/u)=ln u`.)
2. `1−p=(1+e^(−z))/(1+e^(−z))−1/(1+e^(−z))=e^(−z)/(1+e^(−z))`.
3. `−ln(1−p)=−ln(e^(−z))+ln(1+e^(−z))=z+ln(1+e^(−z))`. (`ln(u/w)=ln u−ln w`, and `ln(e^(−z))=−z`.)
4. Put both into `ℓ=y·(−ln p)+(1−y)·(−ln(1−p))`: `ℓ=y·ln(1+e^(−z))+(1−y)·[z+ln(1+e^(−z))]`.
5. Collect the log terms: `y+(1−y)=1`, so `ℓ=ln(1+e^(−z))+(1−y)z`.
6. Rewrite the log: `1+e^(−z)=(e^z+1)/e^z`, so `ln(1+e^(−z))=ln(1+e^z)−z`.
7. Substitute: `ℓ=ln(1+e^z)−z+z−yz=ln(1+e^z)−yz`. This is the form in the original text.

Task B: the stable form, in two cases.

1. Case `z≥0`. Factor `e^z` out: `1+e^z=e^z(e^(−z)+1)`. So `ln(1+e^z)=z+ln(1+e^(−z))`. Then `ℓ=z−yz+ln(1+e^(−z))`. Here `max(z,0)=z` and `|z|=z`, so this is `max(z,0)−yz+ln(1+e^(−|z|))`.
2. Case `z<0`. Leave `ln(1+e^z)` as it is. Here `max(z,0)=0` and `−|z|=z`, so `max(z,0)−yz+ln(1+e^(−|z|))=0−yz+ln(1+e^z)`. The same.
3. In both cases the exponent `−|z|` is zero or negative, so `e^(−|z|)` lies between 0 and 1 and cannot overflow.

Task C: the chapter's example, `z≈1.146606`, `y=0`.

1. `max(z,0)≈1.146606`.
2. `−yz=0`.
3. `e^(−|z|)≈e^(−1.146606)≈0.317713`.
4. `ln(1+0.317713)=ln(1.317713)≈0.275898`.
5. `ℓ≈1.146606−0+0.275898=1.422504`. The same value as `−ln(1−p)` in the forward table.

Task D: the two extreme values in the original text.

1. `z=1000`, `y=0`: `max=1000`; `−yz=0`; `e^(−1000)` underflows to 0 and `ln(1+0)=0`. `ℓ=1000`. The true value is `1000+e^(−1000)` to first order, and `e^(−1000)` is far below what a float near 1000 can resolve.
2. `z=−1000`, `y=1`: `max=0`; `−yz=−1·(−1000)=1000`; the log term is 0 again. `ℓ=1000`.

**In Python, line by line.** Plain Python. Each row tries the direct formula and the stable one.

<!-- run:NN02-11 -->
```python
import math
import sys


def naive_loss(z, y):
    p = 1.0 / (1.0 + math.exp(-z))
    return -y * math.log(p) - (1 - y) * math.log(1 - p)


def stable_loss(z, y):
    return max(z, 0.0) - z * y + math.log1p(math.exp(-abs(z)))


def stable_sigmoid(z):
    if z >= 0:
        return 1.0 / (1.0 + math.exp(-z))
    e = math.exp(z)
    return e / (1.0 + e)


for z, y in ((1.1466060256254924, 0), (30.0, 0), (40.0, 0), (-40.0, 1), (-800.0, 1), (1000.0, 0)):
    try:
        direct = f"{naive_loss(z, y):.10f}"
    except (ValueError, OverflowError) as e:
        direct = f"{type(e).__name__}: {e}"
    print(f"z = {z:10.4f}, y = {y}:  direct {direct:32s} stable {stable_loss(z, y):.10f}")

print("stored sigmoid(40) == 1.0:", 1.0 / (1.0 + math.exp(-40.0)) == 1.0)
print("stable sigmoid at -800:", stable_sigmoid(-800.0), "  at 800:", stable_sigmoid(800.0))
print("math.log(1 + 1e-17) =", math.log(1 + 1e-17), "  math.log1p(1e-17) =", math.log1p(1e-17))
print("smallest positive normal float:", sys.float_info.min)
for exponent in (-740, -800):
    value = math.exp(exponent)
    print(f"exp({exponent}) = {value}; nonzero subnormal: {0 < value < sys.float_info.min}")
```

<!-- out:NN02-11 -->
```text
z =     1.1466, y = 0:  direct 1.4225038752                     stable 1.4225038752
z =    30.0000, y = 0:  direct 30.0010205554                    stable 30.0000000000
z =    40.0000, y = 0:  direct ValueError: math domain error    stable 40.0000000000
z =   -40.0000, y = 1:  direct 40.0000000000                    stable 40.0000000000
z =  -800.0000, y = 1:  direct OverflowError: math range error  stable 800.0000000000
z =  1000.0000, y = 0:  direct ValueError: math domain error    stable 1000.0000000000
stored sigmoid(40) == 1.0: True
stable sigmoid at -800: 0.0   at 800: 1.0
math.log(1 + 1e-17) = 0.0   math.log1p(1e-17) = 1e-17
smallest positive normal float: 2.2250738585072014e-308
exp(-740) = 4.2e-322; nonzero subnormal: True
exp(-800) = 0.0; nonzero subnormal: False
```

- `naive_loss` is the textbook route: sigmoid first, then the logarithms. `stable_loss` is the formula of Task B. It mirrors `binary_loss` in [from_scratch/network.py](from_scratch/network.py).
- `stable_sigmoid` has two branches so that `math.exp` only ever receives a non-positive number. It mirrors `sigmoid` in the same file.
- The loop catches `ValueError` and `OverflowError` and prints the error's name and message in the "direct" column.
- Row 1 is the chapter's example: both routes print 1.4225038752.
- Row 2, `z=30`: the direct route prints 30.0010205554 and the stable one 30.0000000000. No error was raised, and the direct result is first wrong in the third decimal place: `1−p` was formed by subtracting two nearly equal numbers, and most of its digits were lost.
- Row 3, `z=40`: the stored p is exactly 1.0, so `1−p=0` and `math.log(0)` raises `ValueError: math domain error`.
- Row 5, `z=−800`: `math.exp(800)` raises `OverflowError`.
- The `log1p` comparison shows why that function exists: `1+1e-17` is stored as exactly 1, so `math.log` returns 0, and `math.log1p` returns the right answer `1e-17`.

- `sys.float_info.min` is the smallest positive normal float. The final loop prints a nonzero subnormal result at `−740` and zero at `−800`: underflow does not always mean zero.

**Picture.** Read the snippet's output as the picture for this part: one column per route, one row per logit, and look for the row where the two columns differ without any error message (`z=30`). That silent row is the dangerous one.

**Common mistake.** Computing the gradient through `bar_p` in code, that is, `(1/(1−p))·p(1−p)`, in place of writing `p−y`. For `z=40`, `y=0` the first factor is a division by zero and the second factor is zero. The simplified `p−y` gives 1.0 with no difficulty. This is why the previous sections simplified to δ on paper before coding, and why libraries offer one function that takes logits and returns the loss.

**Why a researcher cares.** Every deep-learning library provides the loss "from logits" for this reason, and using a separate sigmoid or softmax followed by a logarithm is a known source of `nan` losses in training runs. The original text's laboratory guards its training with finite-value checks, and its report records "finite losses at logits ±1000" among the tests ([EXPERIMENT_REPORT.md](EXPERIMENT_REPORT.md)). The row `z=30` teaches the research habit: a numerical error does not always announce itself. A loss that is first wrong in the third decimal place is enough to make a gradient check fail or to make two "identical" runs differ. The next chapters of this part study such failures directly ([chapter 04](04_gradient_audits_and_numerical_failures.md)).

## Check derivatives independently

For parameter θ_r, a **central difference** estimates its derivative using loss evaluations at θ_r+ε and θ_r−ε while holding all others fixed:

```text
g_numeric = [L(θ+ε e_r)−L(θ−ε e_r)]/(2ε).
```

The vector e_r means “one in coordinate r, zero elsewhere”; it selects which parameter to perturb. The lab compares this estimate with the analytical derivative for every parameter. An intermediate ε balances finite-step approximation and floating-point subtraction error; making ε arbitrarily tiny can make the check worse. The standard fixture uses ε=10^−6 and small, smooth, nonsaturated networks.

Test nontrivial inputs and multiple parameter settings so a symmetry does not make every gradient accidentally zero. An absolute threshold is meaningful for our stated, moderate-scale fixtures; relative errors and directional checks become necessary when scales vary widely. A passing finite-difference comparison is local numerical evidence, not a proof for all states. [Stanford CS231n's gradient-check discussion](https://cs231n.github.io/neural-networks-3/) describes these practical limitations.

### Step by step: check derivatives independently

This part computes one central difference by hand, explains the two sources of error and chooses the step size with numbers, and then compares the whole gradient three ways, digit by digit: the hand backpropagation, central differences, and `torch` autograd.

Two terms in the original paragraph need unpacking. A **relative error** compares the absolute difference to the size of the derivatives. For an analytical entry g and numerical entry n, one convention is `|g−n|/max(|g|,|n|)` when the denominator is nonzero. Say: “the discrepancy divided by the larger magnitude.” Near zero, use an absolute allowance too; [chapter 04's tolerance section](04_gradient_audits_and_numerical_failures.md#tolerances-need-both-a-scale-and-a-near-zero-policy) gives a combined rule. A **directional check** moves along a chosen vector v instead of one coordinate. It compares `[L(θ+εv)−L(θ−εv)]/(2ε)` with `Σ_r g_r v_r`, the gradient's dot product with that direction. Say: “the rate along v equals the sum of gradient entries times the direction entries.” One direction can hide errors that cancel, so it does not replace checking every entry in this tiny network.

**Say it aloud.**

- `g_numeric = [L(θ+ε e_r)−L(θ−ε e_r)]/(2ε)` is "g numeric equals L at theta plus epsilon e r, minus L at theta minus epsilon e r, all over two epsilon": "nudge parameter r up, nudge it down, and divide the difference of the two losses by the distance between the two nudged values".
- `e_r` is "e sub r": the list with a one in position r and zeros elsewhere. `θ+ε e_r` is "theta with epsilon added to its r-th entry and nothing else changed".
- "Central difference" for the two-sided formula. "Forward difference" for the one-sided `[L(θ+ε e_r)−L(θ)]/ε`, which also nudges entry r alone.
- "Truncation error": the error of the formula itself, from using a nonzero ε. "Rounding error": the error from finite-precision arithmetic.
- "Autograd" is `torch`'s automatic differentiation: "auto grad".
- Say "the check passed at this point with this tolerance". Do not say "the gradient is proven correct".

**How to think about it.**

1. What is being compared? Two independent routes to the same nine numbers: formulas derived by hand, and loss evaluations that use no derivative formula at all.
2. Why is the numerical route trusted as a referee? It needs only the forward pass. If the forward pass is right, a disagreement points at the backward pass.
3. Why not train with it? It needs two forward passes per parameter. A model with a million parameters would need two million forward passes for one gradient. Backpropagation needs one forward and one backward pass.
4. Why central and not forward? The third derivative is the derivative of the second derivative. For this smooth loss, a bounded third derivative along the checked coordinate gives a central truncation error bounded by a constant times `ε²`; a bounded second derivative gives a forward error bounded by a constant times `|ε|`. These are error bounds, not promises of a nonzero leading error; for a quadratic the central difference is exact in exact arithmetic. The by-hand task shows the difference with numbers.
5. Why not make ε as small as possible? The numerator subtracts two nearly equal losses. Each is stored with a relative error near `10⁻¹⁶`. Dividing that small absolute error by a tiny ε makes it large.
6. What can make the check lie? A test point where gradients are zero by symmetry (a wrong formula can also give zero), a corner such as ReLU's, 32-bit floats, and forgetting to restore the parameter after nudging it.

**By hand, every step.**

Task A: one central difference, for the output bias c, with the large step `ε=0.1` so that the arithmetic is visible. Changing c by ε changes z by ε and nothing else, and for `y=0` the loss is `ln(1+e^z)`.

1. `z≈1.146606`. Nudged up: `z+0.1≈1.246606`. Loss: `ln(1+e^1.246606)≈1.499292`.
2. Nudged down: `z−0.1≈1.046606`. Loss: `ln(1+e^1.046606)≈1.347545`.
3. Difference: `1.499292−1.347545=0.151747`.
4. Divide by `2ε=0.2`: `0.151747/0.2=0.758735`. (From unrounded losses: 0.758733.)
5. Backpropagation gave `∂ℓ/∂c≈0.758890`. The central difference with this large step is off by about `0.00016`.
6. The forward difference with the same step: `(1.499292−1.422504)/0.1=0.767880`. Off by about `0.009`, more than fifty times worse.
7. With `ε=0.01`: central `0.758889`, off by about `0.000001`; forward `0.759804`, off by about `0.0009`. The step shrank by 10. The central error shrank by about 100 and the forward error by about 10.

Task B: choosing ε. Estimate both errors of the central difference for this network.

1. Truncation error: it is about `K·ε²` for some constant K that depends on the function. From Task A, `0.00016≈K·0.1²`, so K is of the order `0.02` for this parameter. Over all nine parameters the largest K is about `0.3` (the snippet below prints the largest error at `ε=10⁻²` in its last line, `3.06e-05`, and `3.06·10⁻⁵/10⁻⁴≈0.3`; its table shows only the power of ten, `about 1e-05`).
2. Rounding error: **machine epsilon** is the gap between `1.0` and the next larger 64-bit float, `2⁻⁵²≈2.2·10⁻¹⁶` (Python's `sys.float_info.epsilon`, lesson 063). Rounding a result to the nearest float changes it by at most half that gap relative to its size, so a computed number near L carries an error of the order of `(machine epsilon)·|L|`. Each loss is therefore stored with an absolute error of about `(machine epsilon)·|L|≈2.2·10⁻¹⁶·1.4≈3·10⁻¹⁶`. The difference of two losses carries an error of that size, and it is divided by `2ε`. So the rounding error is about `3·10⁻¹⁶/ε`, give or take a small factor.
3. At `ε=10⁻⁶`: truncation `0.3·10⁻¹²=3·10⁻¹³`; rounding `3·10⁻¹⁶/10⁻⁶=3·10⁻¹⁰`. Total: about `3·10⁻¹⁰`, dominated by rounding.
4. At `ε=10⁻⁵`: truncation `0.3·10⁻¹⁰=3·10⁻¹¹`; rounding `3·10⁻¹¹`. The two are balanced. This is near the best step.
5. At `ε=10⁻²`: truncation `3·10⁻⁵`. At `ε=10⁻¹⁰`: rounding `3·10⁻⁶`. Both are far worse.
6. The choice. The laboratory's standard step is `ε=10⁻⁶` and this layer uses it: the predicted error `3·10⁻¹⁰` is thirty times below a tolerance of `10⁻⁸`, and a wrong formula differs from the right one in the first few digits (the common-mistake snippet of the backpropagation section: 0.455 against 0.222). `ε=10⁻⁵` is slightly better for this network and is the primary step of the laboratory's audit ([GRADIENT_AUDIT_REPORT.md](GRADIENT_AUDIT_REPORT.md)). Among the powers of ten tested below, `ε=10⁻⁴`, `10⁻⁵`, `10⁻⁶` and `10⁻⁷` pass the same tolerance here. This sweep does not locate the exact boundaries of the passing range. Some steps outside it also pass; the very large and very small sampled steps fail because the numerical check is inaccurate.
7. The general pattern behind step 4: the best ε for a central difference is of the order of the cube root of machine epsilon, `(2.2·10⁻¹⁶)^(1/3)≈6·10⁻⁶`, times the scale of the parameter. The investigation at the end of the chapter tests this.

**In Python, line by line.** First the sweep over step sizes for all nine parameters, in plain Python.

<!-- run:NN02-12 -->
```python
import math


def loss(params, x=(2.0, -1.0), y=0.0):
    w11, w12, w21, w22, b1, b2, v1, v2, c = params
    h1 = math.tanh(b1 + w11 * x[0] + w12 * x[1])
    h2 = math.tanh(b2 + w21 * x[0] + w22 * x[1])
    z = c + v1 * h1 + v2 * h2
    return max(z, 0.0) - z * y + math.log1p(math.exp(-abs(z)))


def backprop(params, x=(2.0, -1.0), y=0.0):
    w11, w12, w21, w22, b1, b2, v1, v2, c = params
    h1 = math.tanh(b1 + w11 * x[0] + w12 * x[1])
    h2 = math.tanh(b2 + w21 * x[0] + w22 * x[1])
    z = c + v1 * h1 + v2 * h2
    delta = 1.0 / (1.0 + math.exp(-z)) - y
    d1 = delta * v1 * (1 - h1 ** 2)
    d2 = delta * v2 * (1 - h2 ** 2)
    return [d1 * x[0], d1 * x[1], d2 * x[0], d2 * x[1], d1, d2, delta * h1, delta * h2, delta]


theta = [0.5, 0.2, -0.3, 0.4, 0.1, -0.2, 0.6, -0.5, 0.3]
exact = backprop(theta)
base = loss(theta)

print("step     largest error, central    largest error, forward    (powers of ten)")
for k in range(1, 14):
    eps = 10.0 ** (-k)
    worst_central = worst_forward = 0.0
    for r in range(len(theta)):
        up, down = list(theta), list(theta)
        up[r] += eps
        down[r] -= eps
        central = (loss(up) - loss(down)) / (2 * eps)
        forward = (loss(up) - base) / eps
        worst_central = max(worst_central, abs(central - exact[r]))
        worst_forward = max(worst_forward, abs(forward - exact[r]))
    print(f"1e-{k:02d}    about 1e{math.floor(math.log10(worst_central)):+03d}               about 1e{math.floor(math.log10(worst_forward)):+03d}")
    if k == 2:
        central_at_1e_2 = worst_central
print("theta unchanged after the sweep:", theta == [0.5, 0.2, -0.3, 0.4, 0.1, -0.2, 0.6, -0.5, 0.3])
print(f"largest central error at eps = 1e-02, three significant digits: {central_at_1e_2:.3g}")
```

<!-- out:NN02-12 -->
```text
step     largest error, central    largest error, forward    (powers of ten)
1e-01    about 1e-03               about 1e-02
1e-02    about 1e-05               about 1e-03
1e-03    about 1e-07               about 1e-04
1e-04    about 1e-09               about 1e-05
1e-05    about 1e-11               about 1e-06
1e-06    about 1e-10               about 1e-07
1e-07    about 1e-09               about 1e-08
1e-08    about 1e-08               about 1e-08
1e-09    about 1e-07               about 1e-07
1e-10    about 1e-06               about 1e-06
1e-11    about 1e-05               about 1e-05
1e-12    about 1e-04               about 1e-04
1e-13    about 1e-03               about 1e-03
theta unchanged after the sweep: True
largest central error at eps = 1e-02, three significant digits: 3.06e-05
```

- `loss(params)` is the forward pass with the stable loss, as a function of the flat parameter list. It contains no derivative.
- `backprop(params)` is the hand-derived gradient. `exact` holds its nine numbers. The name says what it is being used as here, the reference; whether it deserves the name is what the check decides.
- For each step size `eps = 10.0 ** (-k)` and each parameter index r, `up, down = list(theta), list(theta)` makes two fresh copies. `up[r] += eps` nudges one entry of the copy. The original `theta` is never modified, which the last line confirms. In code that nudges the parameter in place, the value must be restored afterward, as `gradient_check` in [from_scratch/network.py](from_scratch/network.py) does in a `finally` block.
- `central` and `forward` are the two formulas. `worst_central` keeps the largest absolute error over the nine parameters.
- The print shows only the power of ten of each error, `math.floor(math.log10(...))`, because the leading digits of a rounding error differ from machine to machine and the order of magnitude does not.
- Read the central column downward: the error falls by two powers of ten per row (`ε²`) until `1e-05`, where it reaches about `10⁻¹¹`, and then rises by one power per row (`1/ε`). The forward column falls by one power per row and turns at `1e-08`, with a best error near `10⁻⁸`: a thousand times worse than the central difference's best.

Now the three-way comparison at `ε=10⁻⁶`: backpropagation in plain Python, central differences, and `torch` autograd in 64-bit floats.

<!-- run:NN02-13 -->
```python
import math

import torch

names = ["W11", "W12", "W21", "W22", "b1", "b2", "v1", "v2", "c"]
theta = [0.5, 0.2, -0.3, 0.4, 0.1, -0.2, 0.6, -0.5, 0.3]
x, y = (2.0, -1.0), 0.0


def loss(params):
    w11, w12, w21, w22, b1, b2, v1, v2, c = params
    h1 = math.tanh(b1 + w11 * x[0] + w12 * x[1])
    h2 = math.tanh(b2 + w21 * x[0] + w22 * x[1])
    z = c + v1 * h1 + v2 * h2
    return max(z, 0.0) - z * y + math.log1p(math.exp(-abs(z)))


# 1. backpropagation by the hand formulas
w11, w12, w21, w22, b1, b2, v1, v2, c = theta
h1 = math.tanh(b1 + w11 * x[0] + w12 * x[1])
h2 = math.tanh(b2 + w21 * x[0] + w22 * x[1])
delta = 1.0 / (1.0 + math.exp(-(c + v1 * h1 + v2 * h2))) - y
d1, d2 = delta * v1 * (1 - h1 ** 2), delta * v2 * (1 - h2 ** 2)
by_hand = [d1 * x[0], d1 * x[1], d2 * x[0], d2 * x[1], d1, d2, delta * h1, delta * h2, delta]

# 2. central differences, eps = 1e-6
eps = 1e-6
numeric = []
for r in range(9):
    up, down = list(theta), list(theta)
    up[r] += eps
    down[r] -= eps
    numeric.append((loss(up) - loss(down)) / (2 * eps))

# 3. torch autograd, 64-bit
t = torch.tensor(theta, dtype=torch.float64, requires_grad=True)
xt = torch.tensor(x, dtype=torch.float64)
hidden = torch.tanh(t[0:4].reshape(2, 2) @ xt + t[4:6])
z = t[8] + t[6:8] @ hidden
loss_t = torch.nn.functional.binary_cross_entropy_with_logits(z, torch.tensor(y, dtype=torch.float64))
loss_t.backward()
autograd = t.grad.tolist()

print(f"loss: plain Python {loss(theta):.12f}   torch {loss_t.item():.12f}")
print("param  backprop by hand   central difference   torch autograd     hand-numeric<1e-8  hand-torch<1e-12")
for name, g, n, a in zip(names, by_hand, numeric, autograd):
    print(f"{name:5s}  {g: .12f}    {n: .8f}          {a: .12f}    {str(abs(g - n) < 1e-8):17s}  {abs(g - a) < 1e-12}")
```

<!-- out:NN02-13 -->
```text
loss: plain Python 1.422503875217   torch 1.422503875217
param  backprop by hand   central difference   torch autograd     hand-numeric<1e-8  hand-torch<1e-12
W11     0.443420321076     0.44342032           0.443420321076    True               True
W12    -0.221710160538    -0.22171016          -0.221710160538    True               True
W21    -0.231476761501    -0.23147676          -0.231476761501    True               True
W22     0.115738380751     0.11573838           0.115738380751    True               True
b1      0.221710160538     0.22171016           0.221710160538    True               True
b2     -0.115738380751    -0.11573838          -0.115738380751    True               True
v1      0.543591611453     0.54359161           0.543591611453    True               True
v2     -0.632652518002    -0.63265252          -0.632652518002    True               True
c       0.758890447772     0.75889045           0.758890447772    True               True
```

- Block 1 is the hand backpropagation of the previous sections in nine lines. `by_hand` is the gradient in the laboratory's order.
- Block 2 loops over the nine parameter positions. For each, it makes two copies of `theta`, nudges entry r up in one and down in the other, and applies the central formula. `numeric` uses only the function `loss`.
- Block 3 builds the same computation from `torch` tensors. `requires_grad=True` tells `torch` to record every operation that uses `t`. `t[0:4].reshape(2, 2)` is the first four entries arranged as the 2-by-2 array W. `@ xt` is the product with the input, `t[4:6]` the hidden biases, `t[6:8] @ hidden` the output weights times the hidden values.
- `binary_cross_entropy_with_logits(z, target)` is the library's stable loss from a logit. `loss_t.backward()` runs backpropagation through the recorded operations and stores the result in `t.grad`. Say: "loss dot backward; then read t dot grad."
- The table has one row per parameter. The first and third columns are printed to 12 decimals and agree in every printed digit. The central-difference column is printed to 8 decimals, because its own error is near `10⁻¹⁰`, and it agrees with the others in all 8. The last two columns state the two tolerances as tests: both are `True` in all nine rows.
- Compare the first column with the hand table of the backpropagation section: `0.443420`, `−0.221710`, `−0.231477`, `0.115738`, `0.221710`, `−0.115738`, `0.543592`, `−0.632653`, `0.758890` are these numbers rounded to six decimals.

**Picture.** Look first at the solid blue curve with round markers: the largest error of the central difference over the nine parameters, against the step size ε. Both axes are logarithmic: each grid line is a factor of 100 vertically and of 100 horizontally, and ε grows from left to right. A slope on a log-log plot is read left to right, as always: the truncation branch on the right has slope +2 (error ∝ `ε²`) and the rounding branch on the left has slope −1 (error ∝ `1/ε`). Read the curve from the right, the direction in which ε shrinks: it falls steeply along the slope-2 branch (each step of 10 to the left lowers the error by 100), reaches its lowest point near `ε=10⁻⁵`, and then rises along the slope −1 branch. The dashed orange curve with square markers is the forward difference: shallower descent, a later turn as ε shrinks (near `10⁻⁸` on this grid), and a higher minimum. The dotted vertical line is the laboratory's step. Conclude: there is a best step, it is not the smallest one, and the central formula is the better instrument.

![Log-log plot of the largest finite-difference error against step size from 1e-13 to 1e-1 for central and forward differences on the chapter's network; the central curve is lowest near 1e-5 and the forward curve near 1e-8](../../figures/NN02_fd_error.png)

**Common mistake.** Checking only at a special point can hide a wrong derivative formula even when some gradient entries are nonzero. In the example below, all parameters are zero, but the target is 0 on one example, so the output-bias derivative is `p−y=0.5`. The bug is hidden in the hidden-layer derivatives.

<!-- run:NN02-14 -->
```python
import math


def loss(params, x, y):
    w11, w12, w21, w22, b1, b2, v1, v2, c = params
    h1 = math.tanh(b1 + w11 * x[0] + w12 * x[1])
    h2 = math.tanh(b2 + w21 * x[0] + w22 * x[1])
    z = c + v1 * h1 + v2 * h2
    return max(z, 0.0) - z * y + math.log1p(math.exp(-abs(z)))


def gradient(params, x, y, forget_tanh_factor):
    w11, w12, w21, w22, b1, b2, v1, v2, c = params
    h1 = math.tanh(b1 + w11 * x[0] + w12 * x[1])
    h2 = math.tanh(b2 + w21 * x[0] + w22 * x[1])
    delta = 1.0 / (1.0 + math.exp(-(c + v1 * h1 + v2 * h2))) - y
    s1 = 1.0 if forget_tanh_factor else 1 - h1 ** 2
    s2 = 1.0 if forget_tanh_factor else 1 - h2 ** 2
    d1, d2 = delta * v1 * s1, delta * v2 * s2
    return [d1 * x[0], d1 * x[1], d2 * x[0], d2 * x[1], d1, d2, delta * h1, delta * h2, delta]


def worst_error(params, x, y, forget_tanh_factor, eps=1e-6):
    claimed = gradient(params, x, y, forget_tanh_factor)
    worst = 0.0
    for r in range(9):
        up, down = list(params), list(params)
        up[r] += eps
        down[r] -= eps
        worst = max(worst, abs((loss(up, x, y) - loss(down, x, y)) / (2 * eps) - claimed[r]))
    return worst


zeros = [0.0] * 9
chapter = [0.5, 0.2, -0.3, 0.4, 0.1, -0.2, 0.6, -0.5, 0.3]
for label, params in (("all parameters zero", zeros), ("the chapter's parameters", chapter)):
    for buggy in (False, True):
        err = worst_error(params, (2.0, -1.0), 0.0, buggy)
        print(f"{label:26s} tanh factor forgotten: {str(buggy):5s}  check passes (error < 1e-8): {err < 1e-8}")
```

<!-- out:NN02-14 -->
```text
all parameters zero        tanh factor forgotten: False  check passes (error < 1e-8): True
all parameters zero        tanh factor forgotten: True   check passes (error < 1e-8): True
the chapter's parameters   tanh factor forgotten: False  check passes (error < 1e-8): True
the chapter's parameters   tanh factor forgotten: True   check passes (error < 1e-8): False
```

With all parameters zero, the buggy gradient passes the check: the hidden values are 0, so `1−h²=1` and the forgotten factor makes no difference, and the output weights are 0, so the hidden adjoints vanish in any case. Both formulas give `(0,0,0,0,0,0,0,0,0.5)` in the declared parameter order. Only averaging over the balanced XOR targets, as in practice problem 6, cancels the output-bias derivative too. At the chapter's parameters the same bug is caught. How to notice the risk: before trusting a passed check, look at the test point. If many values are 0 or many entries are equal, the point is too special. The repair: test at several points with no symmetry, as the original text says and as the laboratory's audit does with three declared cases.

**Why a researcher cares.** A gradient check is the standard evidence that a hand-written backward pass, a new layer, or a custom autograd function is right. The main tutorial treats it as a discipline of its own in [Chapter 15, section 15.10](../../../tutorial/15_backprop_by_hand.md#1510-gradient-checking-as-a-discipline) (central differences, 64-bit floats, relative error, and the same trade-off in ε), runs one check in `code/00_neural_net_numpy.py` (lines 82 to 86, with `eps = 1e-5`), and compares with `torch` autograd in [section 15.12](../../../tutorial/15_backprop_by_hand.md#1512-the-proof-our-gradients-equal-pytorch-autograds). The practical notes the original text cites, Stanford CS231n, give the same advice: centred formula, double precision, relative error, care at kinks. What a check shows is limited, and stating the limit is part of the result: agreement at these points, with this ε, to this tolerance.

## Python hand calculation

Predict the initial derivatives, then compare the finite-step loss. This block uses the single-example squared model from earlier, keeping the derivative and update arithmetic visible.

```python
x, y = 2.0, 5.0
w, b = 1.0, 0.0
prediction = w * x + b
error = prediction - y
grad_w = 2 * error * x
grad_b = 2 * error
print(error**2)
print(grad_w, grad_b)
w_new = w - 0.05 * grad_w
b_new = b - 0.05 * grad_b
print(round(w_new, 6), round(b_new, 6))
print(round((w_new * x + b_new - y)**2, 6))
```

Expect `9.0`, `-12.0 -6.0`, `1.6 0.3`, `2.25`. Increase the rate to 0.5 and predict first: new w=7,b=3, prediction 17, loss 144. The derivative was correct in both cases; the large update was unsuitable.

### Step by step: the Python hand calculation

This part walks through the original block line by line, runs it with the suggested larger rate, and then states the general rules that all the hand work of this chapter used, each tied to numbers from above.

**Say it aloud.**

- `error = prediction - y` is "error becomes prediction minus y."
- `grad_w = 2 * error * x` is "grad w becomes two times error times x": `∂L/∂w=2(a−y)x`.
- `w_new = w - 0.05 * grad_w` is "w new becomes w minus zero point zero five times grad w."
- "The chain rule along a path": multiply the local derivatives on the arrows of the path.
- "The sum over paths at a shared node": when a value is used in more than one place, add the products of all the paths that leave it.

**How to think about it.**

1. Which lines are the forward pass? `prediction` and `error`.
2. Which lines are the backward pass? `grad_w` and `grad_b`. They use `error` and `x`, values from the forward pass.
3. Which lines are the update? `w_new` and `b_new`. They read the old `w`, `b` and both gradients.
4. Which line checks the result? The last, which recomputes the loss with the new parameters.
5. What do I predict? `9.0`; `-12.0 -6.0`; `1.6 0.3`; `2.25`. Then, with the rate 0.5: `7.0 3.0` and `144.0`.

**By hand, every step.** Trace the block, writing each name's value after its line.

1. `x, y = 2.0, 5.0`: x is 2.0, y is 5.0.
2. `w, b = 1.0, 0.0`: w is 1.0, b is 0.0.
3. `prediction = w * x + b`: `1.0·2.0+0.0=2.0`.
4. `error = prediction - y`: `2.0−5.0=−3.0`.
5. `grad_w = 2 * error * x`: `2·(−3.0)·2.0=−12.0`.
6. `grad_b = 2 * error`: `2·(−3.0)=−6.0`.
7. `print(error**2)`: `(−3.0)²=9.0`.
8. `print(grad_w, grad_b)`: `-12.0 -6.0`.
9. `w_new = w - 0.05 * grad_w`: `1.0−0.05·(−12.0)=1.0+0.6=1.6`.
10. `b_new = b - 0.05 * grad_b`: `0.0−0.05·(−6.0)=0.3`.
11. `print(round(w_new, 6), round(b_new, 6))`: `1.6 0.3`. The `round` removes floating-point residue such as `0.30000000000000004`.
12. Last line: `1.6·2.0+0.3−5.0=−1.5`; squared, `2.25`.

**In Python, line by line.** The original block as a function of the rate, run for both rates.

<!-- run:NN02-15 -->
```python
def one_step(rate):
    x, y = 2.0, 5.0
    w, b = 1.0, 0.0
    prediction = w * x + b
    error = prediction - y
    grad_w = 2 * error * x
    grad_b = 2 * error
    print(error**2)
    print(grad_w, grad_b)
    w_new = w - rate * grad_w
    b_new = b - rate * grad_b
    print(round(w_new, 6), round(b_new, 6))
    print(round((w_new * x + b_new - y)**2, 6))


one_step(0.05)
print("--- rate 0.5 ---")
one_step(0.5)
print("unrounded 0.0 - 0.05 * (-6.0) =", 0.0 - 0.05 * (-6.0))
```

<!-- out:NN02-15 -->
```text
9.0
-12.0 -6.0
1.6 0.3
2.25
--- rate 0.5 ---
9.0
-12.0 -6.0
7.0 3.0
144.0
unrounded 0.0 - 0.05 * (-6.0) = 0.30000000000000004
```

The first four lines are the expected `9.0`, `-12.0 -6.0`, `1.6 0.3`, `2.25`. With the rate 0.5 the gradient lines are identical, the parameters become `7.0 3.0`, and the loss becomes `144.0`. The last line shows what `round` hides: the unrounded `b_new`.

**The general rules the hand work used.** Everything computed in this chapter came from four rules. Each is stated once in general and tied to a number above.

1. **Local derivatives.** Each step of this smooth network has local derivatives with respect to its direct inputs at the forward values. Ordinary chain-rule backpropagation requires those derivatives to exist. ReLU at zero, checked in the first section, has no derivative; a program's chosen backward value there is a convention. Example: the step `z=c+v₁h₁+v₂h₂` has `∂z/∂h₁=v₁=0.6` and `∂z/∂v₁=h₁≈0.716298`.
2. **The chain rule along a path.** The effect of an input on the loss through one path is the product of the local derivatives along that path. Example: the path `b₁→a₁→h₁→z→p→ℓ` has the product `1·0.486917·0.6·0.182976·4.147492≈0.221710`, which is `∂ℓ/∂b₁`. In the original text's table this is the row `δv_j(1−h_j²)`.
3. **The sum over paths at a shared node.** When a value has several uses, its derivative is the sum of the path products over all paths from it to the loss. Example: `∂ℓ/∂x₁≈0.110855+0.034722=0.145577`, one term through each hidden unit. With a mean over examples the same rule gives "add the per-example contributions": each parameter is used once per example.
4. **Reverse order with reuse.** Computing adjoints from the loss backward gives each node's total (rule 3) from the adjoints of the nodes it feeds, so that each arrow is used once. Example: `bar_z≈0.758890` was computed once and used for `c`, `v₁`, `v₂`, `h₁`, `h₂`. Writing out all path products separately would repeat the factor `0.182976·4.147492` in every one of the nine derivatives.

And two rules about using the result:

5. **The update is separate.** Gradient descent subtracts η times the gradient, all parameters at once, from values taken at the old point. Example: `η=0.5` took the loss from 1.422504 to 0.756777, and the same gradient with `η=20` takes it to 7.547601 (the last line of snippet NN02-10).
6. **The check is separate too.** A central difference with a justified step, and a second implementation, each confirm the gradient without sharing its derivation. Example: nine entries agreed to `10⁻⁸` with central differences and to `10⁻¹²` with `torch`.

**Common mistake.** Reading the block's `round(..., 6)` as part of the mathematics. Rounding is for display. If the rounded `w_new` were fed back into further steps, each step would carry an extra error of up to `5·10⁻⁷`. Keep full precision in the variables and round only inside `print`.

**Why a researcher cares.** These four lines of forward pass, two of backward pass and two of update are the smallest complete training step, and the main tutorial's "one prediction and one update" lesson builds the same thing without derivatives first ([NN1A](../../../tutorial/00_nn_foundations_1a_prediction_and_update.md)). The six rules above are what remains when the model grows to a Transformer: [Chapter 15](../../../tutorial/15_backprop_by_hand.md) applies rules 1 to 4 to every layer, with rule 6 as its test, and the calculus lessons [040](../../lessons/05_calculus/040_product_quotient_and_chain_rules.md) and [046](../../lessons/05_calculus/046_multivariable_chain_rule_and_reverse_mode.md) prove rules 2 to 4 in general.

## Mental model

Each intermediate value has a local sensitivity. Backpropagation carries a loss sensitivity backward through those dependencies, multiplying along a path and adding across contributing paths. Gradient descent uses those derivatives to propose a small move. The “downhill” picture is local and parameterization-dependent; it does not guarantee that a fixed finite step lowers loss or finds a global optimum.

## Speaking the language

Read `∂L/∂W_(j,k)` as “the partial derivative of L with respect to the weight from input k to hidden unit j, holding the other parameters fixed.” Say “forward cache,” “local derivative,” “chain rule,” “accumulate,” “average over examples,” “learning rate,” and “gradient descent.” Backpropagation, numerical differentiation, and optimization are three different operations.

## Translation practice

“Accumulate this example's contribution to output weight j” becomes `g_vj ← g_vj+δh_j`, or Python `gradient[output_index] += delta * hidden_values[j]`. The arrow expresses an algorithmic update, not an algebraic identity. Repair “the gradient is the new weight”: it is a derivative used by an update rule. Repair “my numerical check trains the model”: in this lab it diagnoses derivatives; training uses explicit analytic gradients.

## Exercises

1. Derive the derivative of `(t−4)²` using the difference quotient.
2. For x=3,y=1,w=0,b=0, compute squared loss and both parameter derivatives. Apply rate 0.01.
3. For p=0.25, compute δ for y=0 and y=1. Which sign of logit change lowers loss locally?
4. With hidden value h_j=0.6, v_j=2, δ=−0.1, and input x_k=3, find derivatives for v_j,b_j,W_(j,k),c.
5. If two examples give a parameter gradients two and six, what is the gradient of their mean loss? What error results from dividing by two twice?
6. Explain why setting every parameter to zero stalls this tanh network on the balanced XOR dataset.
7. What must remain fixed when a finite-difference check perturbs one parameter? Why must it restore the parameter afterward?

## Worked solutions

1. Expanding `(t+ε−4)²−(t−4)²` gives `2(t−4)ε+ε²`; divide by nonzero ε and let it approach zero to obtain `2(t−4)`.
2. Prediction zero, error −1, loss one. Gradients −6 and −2. New w=0.06,b=0.02; prediction 0.2 and new loss 0.64.
3. δ=0.25 for y=0, favoring a decrease; δ=−0.75 for y=1, favoring an increase. The sign describes the local loss response.
4. Output-weight gradient −0.06. Hidden signal `−0.1×2×(1−0.36)=−0.128`; hidden-bias gradient −0.128, input-weight gradient −0.384, output-bias gradient −0.1.
5. The average is four. Dividing again gives two, an incorrect scale for the chosen objective.
6. All hidden activations are zero; output weights are zero, blocking hidden derivatives. Every probability is 1/2. The mean output-bias derivative is zero because half the labels are one. All parameter gradients vanish, so deterministic full-batch descent cannot move.
7. Data, other parameters, objective definition, and any randomness must match between the plus and minus evaluations. Otherwise the difference includes unrelated changes. Restore the parameter to avoid changing the subsequent check or training state.

## Checkpoint

Derive all four gradient rows without copying the table, identifying each chain-rule factor. Explain why gradients are averaged once and updates use the same old state. Then proceed to [building, testing, and training](03_building_testing_and_training.md), where those equations map directly to source code.

[Previous chapter](01_neurons_and_representations.md) · [Research index](README.md)

## Thinking like a researcher

### Questions to ask every time

When you derive, implement or debug a gradient, ask these in order.

1. What is the scalar being differentiated? One example's loss, or the mean over a batch? With respect to which list of parameters, in which order?
2. What is the computation as a graph? Which values feed which steps? Which values are used more than once?
3. What is the local derivative of each step, and at which forward values is it evaluated? Are those values cached?
4. Starting from adjoint 1 at the loss, in which order are the adjoints filled? Does every shared value accumulate with a sum?
5. Does each sign make sense? If the prediction is too high, which parameters should fall?
6. Is the output signal derived for this output function and this loss, or copied from another pairing?
7. Is the loss computed from the logit in a stable form?
8. Has every gradient entry been checked against central differences in 64-bit floats, at a point with no symmetry, with a step size that was justified, and against a second implementation?
9. Is the gradient nonzero, and is the proposed loss change large enough to resolve in floating point? If so, after a sufficiently small positive step with all parameters updated together, does the loss on the same data fall by roughly the first-order prediction?
10. Which of the three operations is under discussion: differentiation, numerical checking, or optimization?

### Where this lives in real systems

Each pointer below was opened and checked on 2026-12-08.

- A scalar network backpropagated by hand with a table, at tutorial pace: [tutorial Chapter 3, section 3.8](../../../tutorial/03_neural_networks_from_zero.md#38-backpropagation-by-hand-really-every-number). Its code, `code/00_neural_net_numpy.py`: forward pass on lines 39 to 43, backward pass on lines 48 to 56, update from line 59, gradient check on lines 82 to 86.
- Backpropagation through every layer of a Transformer, each with a gradient check, and the comparison with `torch` autograd: [tutorial Chapter 15](../../../tutorial/15_backprop_by_hand.md), sections [15.10](../../../tutorial/15_backprop_by_hand.md#1510-gradient-checking-as-a-discipline) and [15.12](../../../tutorial/15_backprop_by_hand.md#1512-the-proof-our-gradients-equal-pytorch-autograds).
- Losses, their gradients and backpropagation in vector form: [NN Foundations 1, section 2](../../../tutorial/00_nn_foundations_1_from_neuron_to_deep_mlp.md#2-learning-what-the-derivative-says).
- The laboratory's implementation of this chapter's formulas: [from_scratch/network.py](from_scratch/network.py). `binary_loss` is the stable loss, `loss_and_gradients` is the backward pass with `delta` and `hidden_delta`, `step` is the simultaneous update, `gradient_check` is the central-difference check with `epsilon=1e-6`. The audit with its declared step sizes and tolerances is [GRADIENT_AUDIT_REPORT.md](GRADIENT_AUDIT_REPORT.md).
- The calculus behind each rule, in the main course: the derivative as a limit and as a local linear prediction in [lesson 039](../../lessons/05_calculus/039_derivatives_as_local_linear_maps.md); the quotient and chain rules in [lesson 040](../../lessons/05_calculus/040_product_quotient_and_chain_rules.md); partial derivatives and gradients in [lesson 045](../../lessons/05_calculus/045_multivariable_derivatives_and_jacobians.md); the graph, the adjoints and reverse order in [lesson 046](../../lessons/05_calculus/046_multivariable_chain_rule_and_reverse_mode.md), whose one-neuron hand check uses the same formulas as this chapter's original example.
- What comes next in this part: the same equations as source code with tests ([chapter 03](03_building_testing_and_training.md)), and an engine that builds the graph and runs the backward pass automatically ([chapter 05](05_building_a_scalar_autodiff_engine.md)).

### A small investigation

Question: which step size gives the most accurate finite-difference gradient for this chapter's network, for the central formula and for the forward formula?

Prediction, written before running. Balance the two errors of each formula. Central: truncation about `Kε²`, rounding about `u/ε` with `u` the machine epsilon `2.2·10⁻¹⁶` (taking the loss and K to be of order 1). They are equal when `ε³≈u`, so the best ε is near `u^(1/3)≈6·10⁻⁶`. Forward: truncation about `Kε`, rounding about `u/ε`, equal when `ε²≈u`, so the best ε is near `u^(1/2)≈1.5·10⁻⁸`. The best error should be near `u^(2/3)≈4·10⁻¹¹` for central and near `u^(1/2)≈1.5·10⁻⁸` for forward.

Method: sweep ε over half powers of ten from `10⁻²` to `10⁻¹⁰` and record, for each formula, the largest absolute error over the nine parameters against the backpropagated gradient.

Criterion, decided before running: the prediction for a formula is confirmed if the best ε on the grid is within one grid step (a factor of `√10≈3.2`) of the predicted value.

<!-- run:NN02-16 -->
```python
import math
import sys


def loss(params, x=(2.0, -1.0), y=0.0):
    w11, w12, w21, w22, b1, b2, v1, v2, c = params
    h1 = math.tanh(b1 + w11 * x[0] + w12 * x[1])
    h2 = math.tanh(b2 + w21 * x[0] + w22 * x[1])
    z = c + v1 * h1 + v2 * h2
    return max(z, 0.0) - z * y + math.log1p(math.exp(-abs(z)))


def backprop(params, x=(2.0, -1.0), y=0.0):
    w11, w12, w21, w22, b1, b2, v1, v2, c = params
    h1 = math.tanh(b1 + w11 * x[0] + w12 * x[1])
    h2 = math.tanh(b2 + w21 * x[0] + w22 * x[1])
    delta = 1.0 / (1.0 + math.exp(-(c + v1 * h1 + v2 * h2))) - y
    d1, d2 = delta * v1 * (1 - h1 ** 2), delta * v2 * (1 - h2 ** 2)
    return [d1 * x[0], d1 * x[1], d2 * x[0], d2 * x[1], d1, d2, delta * h1, delta * h2, delta]


theta = [0.5, 0.2, -0.3, 0.4, 0.1, -0.2, 0.6, -0.5, 0.3]
exact, base = backprop(theta), loss(theta)
u = sys.float_info.epsilon
print(f"machine epsilon u = {u:.3e}   u^(1/3) = {u ** (1 / 3):.1e}   u^(1/2) = {u ** 0.5:.1e}   u^(2/3) = {u ** (2 / 3):.1e}")

best = {"central": (None, 1.0), "forward": (None, 1.0)}
for half in range(4, 21):
    eps = 10.0 ** (-half / 2)
    worst = {"central": 0.0, "forward": 0.0}
    for r in range(9):
        up, down = list(theta), list(theta)
        up[r] += eps
        down[r] -= eps
        worst["central"] = max(worst["central"], abs((loss(up) - loss(down)) / (2 * eps) - exact[r]))
        worst["forward"] = max(worst["forward"], abs((loss(up) - base) / eps - exact[r]))
    for kind in best:
        if worst[kind] < best[kind][1]:
            best[kind] = (half, worst[kind])

for kind, predicted in (("central", u ** (1 / 3)), ("forward", u ** 0.5)):
    half, err = best[kind]
    eps = 10.0 ** (-half / 2)
    ratio = max(eps / predicted, predicted / eps)
    print(f"{kind}: best eps on the grid = 10^(-{half / 2}), best error about 1e{math.floor(math.log10(err)):+03d}, "
          f"within a factor sqrt(10) of the prediction: {ratio < 10 ** 0.5}")
```

<!-- out:NN02-16 -->
```text
machine epsilon u = 2.220e-16   u^(1/3) = 6.1e-06   u^(1/2) = 1.5e-08   u^(2/3) = 3.7e-11
central: best eps on the grid = 10^(-5.5), best error about 1e-11, within a factor sqrt(10) of the prediction: True
forward: best eps on the grid = 10^(-8.0), best error about 1e-08, within a factor sqrt(10) of the prediction: True
```

Result: both predictions are confirmed by the stated criterion. The central difference is most accurate at `ε=10^(−5.5)≈3·10⁻⁶`, within a factor of two of the predicted `6·10⁻⁶`, with a best error of order `10⁻¹¹`. The forward difference is most accurate at `ε=10⁻⁸`, beside the predicted `1.5·10⁻⁸`, with a best error of order `10⁻⁸`.

What would have changed the conclusion: a best ε more than a factor `√10` from the prediction. That would happen for a network whose loss or parameters are far from order 1 (the rule scales with the size of the parameter and with the third derivative), or in 32-bit floats, where `u≈1.2·10⁻⁷` and the best central step is near `5·10⁻³` with a best error near `2·10⁻⁵`. The second case is a prediction of the same model that this run did not test. What the run does not show: that `10⁻⁵·⁵` is best for other networks. It supports the scaling rule on one small, smooth, well-scaled example.

### Say it in one minute

"A derivative is the rate at which an output changes per unit change of an input, at one point; it predicts small changes. With a bounded second derivative nearby, the prediction error is bounded by a constant times the square of the step. This smooth network's loss is computed in steps with local derivatives at the forward values. The derivative of the loss with respect to any value is the product of the local derivatives along a path to the loss, summed over all paths. Backpropagation computes all of these at once: start with one at the loss and move backward, giving each node the sum, over the steps it feeds, of that step's adjoint times the local derivative. For a sigmoid output with cross-entropy the first backward value is p minus y. For a tanh hidden unit the local derivative is one minus h squared. A weight's gradient is the adjoint of the node it feeds times the value it multiplies. Backpropagation only computes the gradient. Gradient descent then subtracts the learning rate times the gradient from all parameters together, and a step that is too large can raise the loss even though the gradient is right. I check a hand-written gradient against central differences with a step near ten to the minus six in double precision, at a point with no symmetry, and against autograd."

## More practice, fully worked

**Problem 1 (by hand, routine).** For the model `a=wx+b` with loss `L=(a−y)²`, take `x=3`, `y=1`, `w=0.5`, `b=−1`. Compute the loss, both derivatives, and the result of one step with `η=0.1` and with `η=0.05`.

Solution.

1. Forward: `a=0.5·3+(−1)=0.5`. Error `a−y=−0.5`. Loss `0.25`.
2. `∂L/∂a=2·(−0.5)=−1`.
3. `∂L/∂w=(∂L/∂a)·x=(−1)·3=−3`. `∂L/∂b=(∂L/∂a)·1=−1`.
4. `η=0.1`: `w=0.5−0.1·(−3)=0.8`; `b=−1−0.1·(−1)=−0.9`. New `a=0.8·3−0.9=1.5`. Error `+0.5`. Loss `0.25`.
5. The loss did not change: the step went past the target by exactly the amount it started short. The derivative was right. The step was twice the best step.
6. `η=0.05`: `w=0.65`; `b=−0.95`. New `a=0.65·3−0.95=1.0`. Error 0. Loss 0.
7. Check with a formula for all η: after the step, `a=0.5+η·(3·3+1)=0.5+10η`, so the loss is `(10η−0.5)²`: 0.25 at `η=0.1` and 0 at `η=0.05`. Agreed. The loss falls for `0<η<0.1`.

**Problem 2 (by hand, the full table).** Backpropagate through chapter 01's hand-chosen XOR network, `W=[[1,1],[1,1]]`, `b=(−0.5,−1.5)`, `v=(4,−4)`, `c=−2.7`, on the example `x=(1,1)`, `y=0`. Give all nine derivatives.

Solution. Forward values from chapter 01: `a=(1.5,0.5)`, `h≈(0.905148,0.462117)`, `z≈−0.927876`, `p≈0.283356`. Loss: `−ln(1−0.283356)=−ln(0.716644)≈0.333176`.

1. `bar_z=δ=p−y≈0.283356`.
2. `bar_c≈0.283356`.
3. `bar_v₁=δh₁≈0.283356·0.905148≈0.256479`. `bar_v₂=δh₂≈0.283356·0.462117≈0.130944`.
4. `bar_h₁=δv₁≈0.283356·4=1.133424`. `bar_h₂=δv₂≈0.283356·(−4)=−1.133424`.
5. Local tanh derivatives: `1−h₁²≈1−0.819293=0.180707`. `1−h₂²≈1−0.213552=0.786448`.
6. `bar_a₁≈1.133424·0.180707≈0.204817`. `bar_a₂≈(−1.133424)·0.786448≈−0.891378`. (From the unrounded factors, as everywhere in this chapter; the six-decimal factors give `0.204818` and `−0.891379`.)
7. `bar_b₁≈0.204817`. `bar_b₂≈−0.891378`.
8. Both inputs are 1, so `bar_W₁₁=bar_W₁₂≈0.204817·1=0.204817` and `bar_W₂₁=bar_W₂₂≈−0.891378`.
9. Gradient in the laboratory's order: `(0.204817, 0.204817, −0.891378, −0.891378, 0.204817, −0.891378, 0.256479, 0.130944, 0.283356)`.
10. Reading it: the label is already right (`p<1/2`), and the gradient is not zero, because the loss rewards a smaller p. The largest entries belong to hidden unit 2, whose tanh is in its steep part (`a₂=0.5`). Hidden unit 1 is closer to saturation (`a₁=1.5`, slope 0.18) and passes less signal. Notice also that equal inputs make the two weights of each hidden unit get equal derivatives: this example could not reveal a swap of the input index, which is why the chapter's main example uses `x=(2,−1)`.

The snippet under problem 6 prints this gradient as a check.

**Problem 3 (find and repair the error).** A solution for the chapter's main example reads: "`δ=0.758890`. Then `∂ℓ/∂v₂=δ·v₂=0.758890·(−0.5)=−0.379445` and `∂ℓ/∂W₂₁=δ₁·x₁=0.221710·2=0.443420`. For two examples with gradients 2 and 6 the mean-loss gradient is `(2/2+6/2)/2=2`." Find the three errors.

Solution.

1. First error: `δ·v₂` is the adjoint of `h₂` (how the loss reacts to the hidden value), not the derivative with respect to the weight `v₂`. A weight's derivative is the adjoint of the node it feeds times the value it multiplies: `∂ℓ/∂v₂=δ·h₂≈0.758890·(−0.833655)≈−0.632653` (unrounded; the rounded factors give `−0.632652`).
2. Second error: `W₂₁` feeds hidden unit 2, so it needs `δ₂`, not `δ₁`: `∂ℓ/∂W₂₁=δ₂·x₁≈(−0.115738)·2≈−0.231477` (unrounded; the rounded factor gives `−0.231476`). The written value 0.443420 is `∂ℓ/∂W₁₁`. The first index of W names the hidden unit.
3. Third error: the division by `m=2` was done twice. The gradient of the mean loss is `(2+6)/2=4`.
4. How each would be caught: errors 1 and 2 by the gradient check (the claimed values differ from central differences in the first digit; the three-way table shows `v₂: −0.632653` and `W₂₁: −0.231477`). Error 3 by a test that compares the batch gradient with the mean of single-example gradients, which the laboratory's test suite contains.
5. A habit that prevents errors 1 and 2: for each parameter, say aloud "it enters node __, and it multiplies __". For `v₂`: enters z, multiplies `h₂`. For `W₂₁`: enters `a₂`, multiplies `x₁`.

**Problem 4 (explain aloud).** A colleague says: "Backprop is how networks learn, and gradient checking is a slower kind of backprop." Correct both statements in under a minute.

Model answer. "Three different operations are being mixed. Backpropagation is differentiation: given the parameters and the data, it computes the exact derivative of the loss with respect to every parameter, by applying the chain rule from the loss backward and reusing shared factors. It changes nothing. Learning is done by an optimizer, for example gradient descent, which takes that gradient and a learning rate and moves the parameters. The same gradient with a bad learning rate makes the loss go up, so the two must be judged separately. A gradient check is a third thing: numerical differentiation. It nudges one parameter up by ε and down by ε, runs the forward pass at both points, and divides the loss difference by `2ε`, the distance between the two evaluation points. It is approximate, it costs two forward passes per parameter, and it shares no formulas with backprop, which is exactly why it is useful as a referee. We do not train with it. We use it once, on a small case, to find mistakes in the backward pass."

Points the answer must contain: backprop computes and does not update; the optimizer updates; numerical differentiation is approximate, expensive and independent.

**Problem 5 (coding).** Write a function `gradient_check(loss_fn, claimed, theta, eps)` that returns the largest absolute difference between a claimed gradient and central differences, and the list of all nine differences, without leaving `theta` modified. Use it on the chapter's network to accept the correct gradient and to reject one in which the two input indices are exchanged in the weight derivatives.

Solution.

<!-- run:NN02-17 -->
```python
import math

X, Y = (2.0, -1.0), 0.0
NAMES = ["W11", "W12", "W21", "W22", "b1", "b2", "v1", "v2", "c"]


def loss_fn(params):
    w11, w12, w21, w22, b1, b2, v1, v2, c = params
    h1 = math.tanh(b1 + w11 * X[0] + w12 * X[1])
    h2 = math.tanh(b2 + w21 * X[0] + w22 * X[1])
    z = c + v1 * h1 + v2 * h2
    return max(z, 0.0) - z * Y + math.log1p(math.exp(-abs(z)))


def gradient(params, swap_inputs=False):
    w11, w12, w21, w22, b1, b2, v1, v2, c = params
    h1 = math.tanh(b1 + w11 * X[0] + w12 * X[1])
    h2 = math.tanh(b2 + w21 * X[0] + w22 * X[1])
    delta = 1.0 / (1.0 + math.exp(-(c + v1 * h1 + v2 * h2))) - Y
    d1, d2 = delta * v1 * (1 - h1 ** 2), delta * v2 * (1 - h2 ** 2)
    first, second = (X[1], X[0]) if swap_inputs else (X[0], X[1])
    return [d1 * first, d1 * second, d2 * first, d2 * second, d1, d2, delta * h1, delta * h2, delta]


def gradient_check(loss_fn, claimed, theta, eps=1e-6):
    errors = []
    for r in range(len(theta)):
        saved = theta[r]
        try:
            theta[r] = saved + eps
            plus = loss_fn(theta)
            theta[r] = saved - eps
            minus = loss_fn(theta)
        finally:
            theta[r] = saved
        errors.append(abs((plus - minus) / (2 * eps) - claimed[r]))
    return max(errors), errors


theta = [0.5, 0.2, -0.3, 0.4, 0.1, -0.2, 0.6, -0.5, 0.3]
before = list(theta)
for label, swap in (("correct gradient", False), ("input indices exchanged", True)):
    worst, errors = gradient_check(loss_fn, gradient(theta, swap), theta)
    failing = [name for name, error in zip(NAMES, errors) if error >= 1e-8]
    print(f"{label:24s} passes (worst error < 1e-8): {str(worst < 1e-8):5s}  failing entries: {failing}  worst error: {worst:.3f}")
print("theta restored exactly:", theta == before)
```

<!-- out:NN02-17 -->
```text
correct gradient         passes (worst error < 1e-8): True   failing entries: []  worst error: 0.000
input indices exchanged  passes (worst error < 1e-8): False  failing entries: ['W11', 'W12', 'W21', 'W22']  worst error: 0.665
theta restored exactly: True
```

Walk through it. `gradient_check` nudges one entry of `theta` in place, so it saves the entry first and restores it in a `finally` block, which runs even if the loss raises an error. This is the pattern of `gradient_check` in [from_scratch/network.py](from_scratch/network.py). The correct gradient passes. The gradient with the input indices exchanged fails in exactly the four input-weight entries, with a worst error of 0.665: for `W11` the claimed value there is `δ₁x₂≈−0.221710` and the true one is `δ₁x₁≈0.443420`. The last line confirms that the parameter list is unchanged after both checks. With the inputs `(1,1)` of problem 2, the same bug would pass, because exchanging two equal inputs changes nothing.

**Problem 6 (connects to machine learning).** (a) Show that with every parameter equal to zero, the mean gradient of the 2-2-1 tanh network over the four XOR examples is zero, so that full-batch gradient descent never moves (the original exercise 6). (b) Compute the mean gradient over the four XOR examples at chapter 01's hand-chosen parameters, where all four labels are already right. Is it zero?

Solution.

1. (a) With all parameters zero: every `a_j=0`, so every `h_j=tanh(0)=0`; `z=0`; `p=1/2` for every example.
2. `δ=p−y` is `+1/2` for the two examples with target 0 and `−1/2` for the two with target 1.
3. `∂ℓ/∂c=δ`: mean `(1/2−1/2−1/2+1/2)/4=0`.
4. `∂ℓ/∂v_j=δh_j=δ·0=0` for every example.
5. `δ_j=δv_j(1−h_j²)=δ·0·1=0` for every example, so all hidden-bias and input-weight derivatives are 0.
6. All nine mean derivatives are zero. The update subtracts η times zero. The parameters stay at zero for ever, although the loss `ln 2` is far from the best possible. A zero gradient is a statement about one point, not about being at a good solution. This is the reason networks are started from small random values, the subject of chapter 08 of this part.
7. (b) The snippet computes it.

<!-- run:NN02-18 -->
```python
import math

XOR = (((0.0, 0.0), 0.0), ((0.0, 1.0), 1.0), ((1.0, 0.0), 1.0), ((1.0, 1.0), 0.0))
NAMES = ["W11", "W12", "W21", "W22", "b1", "b2", "v1", "v2", "c"]


def loss_and_gradient(params, x, y):
    w11, w12, w21, w22, b1, b2, v1, v2, c = params
    h1 = math.tanh(b1 + w11 * x[0] + w12 * x[1])
    h2 = math.tanh(b2 + w21 * x[0] + w22 * x[1])
    z = c + v1 * h1 + v2 * h2
    loss = max(z, 0.0) - z * y + math.log1p(math.exp(-abs(z)))
    delta = 1.0 / (1.0 + math.exp(-z)) - y
    d1, d2 = delta * v1 * (1 - h1 ** 2), delta * v2 * (1 - h2 ** 2)
    return loss, [d1 * x[0], d1 * x[1], d2 * x[0], d2 * x[1], d1, d2, delta * h1, delta * h2, delta]


def mean_loss_and_gradient(params):
    total_loss, total = 0.0, [0.0] * 9
    for x, y in XOR:
        loss, grad = loss_and_gradient(params, x, y)
        total_loss += loss
        for r in range(9):
            total[r] += grad[r]
    return total_loss / len(XOR), [g / len(XOR) for g in total]


hand_chosen = [1.0, 1.0, 1.0, 1.0, -0.5, -1.5, 4.0, -4.0, -2.7]
loss, grad = loss_and_gradient(hand_chosen, (1.0, 1.0), 0.0)
print("problem 2, example (1, 1), y = 0: loss", round(loss, 6))
print("   ", [round(g, 6) for g in grad])

loss, grad = mean_loss_and_gradient([0.0] * 9)
print("all parameters zero: mean loss", round(loss, 6), " mean gradient:", [abs(g) for g in grad])

loss, grad = mean_loss_and_gradient(hand_chosen)
print("hand-chosen XOR parameters: mean loss", round(loss, 6))
for name, g in zip(NAMES, grad):
    print(f"   {name:3s} {g: .6f}")
eta = 0.5
after = [p - eta * g for p, g in zip(hand_chosen, grad)]
print("mean loss after one step with eta = 0.5:", round(mean_loss_and_gradient(after)[0], 6))
```

<!-- out:NN02-18 -->
```text
problem 2, example (1, 1), y = 0: loss 0.333176
    [0.204817, 0.204817, -0.891378, -0.891378, 0.204817, -0.891378, 0.256479, 0.130944, 0.283356]
all parameters zero: mean loss 0.693147  mean gradient: [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
hand-chosen XOR parameters: mean loss 0.323631
   W11 -0.160778
   W12 -0.160778
   W21 -0.010862
   W22 -0.010862
   b1  -0.149916
   b2   0.149916
   v1  -0.030897
   v2   0.030897
   c    0.006906
mean loss after one step with eta = 0.5: 0.304116
```

8. Reading the output. The first two lines confirm problem 2. With all parameters zero the mean loss is `ln 2≈0.693147` and every mean derivative is exactly 0.
9. At the hand-chosen parameters the mean loss is 0.323631 and the mean gradient is not zero, although every label is right. `v₁` has a negative derivative and `v₂` a positive one, so a step raises `v₁` above 4 and lowers `v₂` below −4: the output weights grow in size. That is the effect chapter 01's practice problem 6 predicted: a probability-based loss keeps improving after the labels are right. One step lowers the mean loss.
10. `accumulate, then divide once`: the function adds the four per-example gradients into `total` and divides by `len(XOR)` once at the end, as the original text requires.

**Problem 7 (hard).** (a) For a sigmoid output `p=σ(z)` with the squared loss `ℓ=(p−y)²`, derive `∂ℓ/∂z`. (b) In the chapter's network, add one shared shift t to two weights at once: `W₁₁=0.5+t` and `W₂₁=−0.3+t`. What is the derivative of the loss with respect to t at `t=0`? Verify both answers numerically.

Solution.

1. (a) Path `z→p→ℓ`. `∂ℓ/∂p=2(p−y)` (derivative of a square, as in the first section).
2. `∂p/∂z=p(1−p)` (derived in the section on the output error signal).
3. Chain rule: `∂ℓ/∂z=2(p−y)·p(1−p)`.
4. Compare with BCE's `p−y`: the extra factor `2p(1−p)` is at most `1/2` and goes to 0 when p is near 0 or 1. With `y=0` and `z=10` the signal is about `0.00009` although the prediction is as wrong as it can be. The cancellation that made BCE's signal `p−y` does not happen here.
5. At the chapter's example: `2·0.758890·0.182976≈0.277717`.
6. (b) The shift t enters the computation in two places: through `W₁₁` into `a₁`, and through `W₂₁` into `a₂`. Each place changes by 1 per unit of t.
7. Sum over the two paths: `∂ℓ/∂t=∂ℓ/∂W₁₁·1+∂ℓ/∂W₂₁·1`.
8. From the gradient table: `0.443420+(−0.231477)=0.211943`. (Unrounded: 0.211944.)
9. This is the rule for every shared parameter: its gradient is the sum of the gradients of all its uses. It is how one weight array used at every position of a sequence, as in a Transformer, receives its gradient.

<!-- run:NN02-19 -->
```python
import math


def sigmoid(z):
    return 1.0 / (1.0 + math.exp(-z))


z, y, eps = 1.1466060256254924, 0.0, 1e-6
p = sigmoid(z)
formula = 2 * (p - y) * p * (1 - p)
numeric = ((sigmoid(z + eps) - y) ** 2 - (sigmoid(z - eps) - y) ** 2) / (2 * eps)
print(f"(a) squared loss on a sigmoid: formula {formula:.6f}   central difference {numeric:.6f}")


def loss_with_shift(t):
    w11, w12, w21, w22, b1, b2, v1, v2, c = 0.5 + t, 0.2, -0.3 + t, 0.4, 0.1, -0.2, 0.6, -0.5, 0.3
    h1 = math.tanh(b1 + w11 * 2.0 + w12 * -1.0)
    h2 = math.tanh(b2 + w21 * 2.0 + w22 * -1.0)
    zz = c + v1 * h1 + v2 * h2
    return max(zz, 0.0) + math.log1p(math.exp(-abs(zz)))


numeric_t = (loss_with_shift(eps) - loss_with_shift(-eps)) / (2 * eps)
print(f"(b) shared shift: sum of the two weight gradients {0.443420321076 + -0.231476761501:.6f}   central difference {numeric_t:.6f}")
```

<!-- out:NN02-19 -->
```text
(a) squared loss on a sigmoid: formula 0.277717   central difference 0.277717
(b) shared shift: sum of the two weight gradients 0.211944   central difference 0.211944
```

Both answers agree with central differences to six decimals.

## Notebook

The companion notebook is the workbench for this chapter: [pqNN02_gradients_and_backpropagation.ipynb](../../../notebooks/prereq_steps/pqNN02_gradients_and_backpropagation.ipynb) (its source of truth is the paired file `pqNN02_gradients_and_backpropagation.py` in the same folder). It follows the chapter's order: difference quotients, the chain rule and the step size on the one-weight model, the binary cross-entropy, the forward table and the adjoint table of the 2-2-1 network, the sum over paths, one gradient-descent step, the stable loss, and the central-difference check with its error-against-step plot. Each code cell is preceded by a "Say it aloud" line and a "Predict first" prompt and followed by "What to notice". Values marked `# <- edit me` are meant to be changed: the point and step of the quotient, the learning rate, the nine parameters, the input and target, and the step size of the check. The loss-against-learning-rate plot and the error-against-step plot are redrawn from your values. It ends with five "Try it" exercises with worked answer cells. The notebook uses only the standard library, NumPy, Matplotlib and SymPy, so the `torch` autograd comparison stays in this chapter's snippet NN02-13.

## Sources

Accessed 2026-12-08. The original source-check record is `runs/prereq_steps_20261208/NN02_sources_checked.md`. Checks made for the second review, with supporting quotations and calculations, are in its disposition (local/historical artifact omitted).

**Primary sources**

1. D. E. Rumelhart, G. E. Hinton and R. J. Williams, "Learning representations by back-propagating errors", Nature 323, 533–536 (9 October 1986). Copy opened: <https://www.cs.toronto.edu/~hinton/absps/naturebp.pdf> (pages 533 and 534 read). Page 534 describes the forward pass and "the backward pass which propagates derivatives from the top layer back to the bottom one", and applies the chain rule in its equations 4 to 6: `∂E/∂y_j = y_j − d_j`, then `∂E/∂x_j = ∂E/∂y_j · y_j(1 − y_j)`, then `∂E/∂w_ji = ∂E/∂x_j · y_i`. Used in: the sections on the output signal, on propagation through hidden units and on the complete hand gradient. Note the difference: that paper uses half the summed squared error (equation 3 on page 534) with logistic units. For one output and one example, its loss in this chapter's notation is `½(p−y)²`, so its output signal is `(p−y)p(1−p)`. Practice problem 7 uses the unhalved loss `(p−y)²`, whose signal is twice that, `2(p−y)p(1−p)`. This chapter's `p−y` is for binary cross-entropy. The factor from the sigmoid and the normalization of the loss both matter.
2. Stanford CS231n course notes, "Neural Networks Part 3: Learning and Evaluation", section "Gradient Checks", <https://cs231n.github.io/neural-networks-3/> (the page the original text cites). Recommends the centred difference formula, relative error for the comparison, double precision, and care with kinks. Used in: the section on checking derivatives.
3. Python Software Foundation, "math — Mathematical functions", Python 3.13 documentation, <https://docs.python.org/3.13/library/math.html>. `math.log1p` "is calculated in a way which is accurate for x near zero"; `math.exp`; `OverflowError` for results that overflow. Used in: the section on floating point (snippet NN02-11).
4. Python Software Foundation, "sys — System-specific parameters and functions", <https://docs.python.org/3.13/library/sys.html>, entry `sys.float_info.epsilon`: the difference between 1.0 and the least value greater than 1.0 that is representable as a float. The same page describes `sys.float_info.min` as the smallest positive normalized float and points to smaller denormalized (subnormal) values; the floating-point section checks both subnormal and zero results. And "Floating-Point Arithmetic: Issues and Limitations", <https://docs.python.org/3.13/tutorial/floatingpoint.html>: 53 bits of precision on most machines. Used in: the choice of the step size and the investigation.
5. PyTorch Contributors, "torch.Tensor.backward", PyTorch 2.15 documentation, <https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.backward.html>. "Computes the gradient of current tensor wrt graph leaves"; the function accumulates gradients in the leaves, so `.grad` may need to be zeroed before a second call. Used in: snippet NN02-13.

**Secondary sources to expand with**

- The main tutorial of this repository: [Chapter 3, section 3.8](../../../tutorial/03_neural_networks_from_zero.md#38-backpropagation-by-hand-really-every-number) for a second hand example with ReLU and squared error, and [Chapter 15](../../../tutorial/15_backprop_by_hand.md) for the same method on a whole Transformer.
- Lessons [039](../../lessons/05_calculus/039_derivatives_as_local_linear_maps.md), [040](../../lessons/05_calculus/040_product_quotient_and_chain_rules.md), [045](../../lessons/05_calculus/045_multivariable_derivatives_and_jacobians.md) and [046](../../lessons/05_calculus/046_multivariable_chain_rule_and_reverse_mode.md) of this course, for the proofs that this chapter's focused introduction leaves out.
- Stanford CS231n notes, "Neural Networks Part 1", <https://cs231n.github.io/neural-networks-1/> (opened), for the activation functions and their saturation behaviour.

**Unverified**

- I. Goodfellow, Y. Bengio and A. Courville, "Deep Learning" (MIT Press, 2016), chapter 6, section 6.5 on back-propagation, <https://www.deeplearningbook.org/contents/mlp.html>. The page did not return readable text on 2026-12-08, so nothing here relies on it.
- The documentation page for `torch.nn.functional.binary_cross_entropy_with_logits` was not opened. Its behaviour as used here (a stable loss computed from a logit, equal to this chapter's formula) is confirmed by the run of snippet NN02-13, where its value equals the plain-Python loss to 12 decimals, and not by a citation.
- The rule "best central-difference step near the cube root of machine epsilon" is derived in this chapter from the two error estimates and tested in the investigation. No external reference for it was opened.
- The publisher's page for source 1, <https://www.nature.com/articles/323533a0>, redirected to a login page and was not read.
