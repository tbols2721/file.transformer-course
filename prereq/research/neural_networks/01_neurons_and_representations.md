# 01 Neurons functions and learned representations

<!-- steps-layer: 2026-12-08 -->

This chapter has a step-by-step layer added on 2026-12-08. The original text is unchanged. After each section there is a "Step by step" part that slows the section down: how to say each formula aloud, which questions to ask about it, the arithmetic by hand with one operation per step, the same calculation in Python explained line by line (plain Python first, then NumPy, then `torch`), and a picture. Run every snippet yourself and write down your prediction before you run it. Two examples run through the whole layer. The first is one neuron with weights `w=(3,4)` and bias `b=1`, the neuron of the original text. The second is the XOR table, first with one neuron (which fails), then with one hidden layer (which works). Chapter 02 then takes a network of the same shape and computes its gradient by hand.

## Prerequisites

You need arithmetic, equations, inequalities, and functions from the [foundation sequence](../../COURSE_MAP.md). Read lessons 011–013 for affine expressions and squared objectives, and lesson 014 for e and real exponentials before the tanh and sigmoid section. No biological knowledge or machine-learning vocabulary is assumed. The word neuron here names a small mathematical computation, not a detailed simulation of a brain cell.

## Learning goals

Calculate a neuron's output by hand. Distinguish inputs, parameters, hyperparameters, predictions, targets, loss, and training. Prove a limitation of an affine classifier and construct nonlinear features that overcome it. Describe the implemented network's dimensions and parameter count.

## A neuron computes a weighted sum and an activation

An **input feature** is one numerical measurement presented to a model. Let x₁ and x₂ be two features. A neuron first computes:

```text
a = w₁x₁+w₂x₂+b.
```

w₁ and w₂ are **weights**, and b is a **bias** or offset. Together they are adjustable **parameters**. a is the **preactivation**, the value before a further function is applied. An **activation function** φ produces the output `h=φ(a)`. The Greek letter φ is read “phi.”

For x=(2,−1), w=(3,4), and b=1, `a=3×2+4×(−1)+1=3`. If φ is the identity, h=3. If φ(a)=max(0,a), h is still three. This second activation is the **rectified linear unit**, ReLU. For the changed input x=(0,−1), a=−3 and ReLU gives zero. Nonlinear behavior means one fixed affine expression does not describe the activation everywhere.

A weight measures how that feature contributes with other inputs fixed. A positive weight does not mean a feature is morally good, causal, or always correlated with the target. The interpretation depends on the model, other features, activation, data scale, and parameterization. A bias allows the output to shift even when every feature is zero.

For d features, write `a=Σ_{k=1}^d w_k x_k+b`. A **vector** at this level is an ordered collection of numbers; x and w each have d components. The **dot product** `w·x` abbreviates the sum of componentwise products, so `a=w·x+b`. Later linear algebra explores its geometry and generalizations. Here the explicit sum is enough to calculate it.

### Step by step: a neuron computes a weighted sum and an activation

This part slows down four things: the formula `a = w₁x₁+w₂x₂+b`, the activation `h=φ(a)` for the identity and for ReLU, the meaning of a weight and of the bias, and the short form `a=w·x+b` for d features.

**Say it aloud.** Read `a = w₁x₁+w₂x₂+b` in two ways.

- Symbol by symbol: "a equals w one times x one, plus w two times x two, plus b."
- By meaning: "the preactivation is each input multiplied by its own weight, all added, plus the bias."
- Read `h=φ(a)` as "h equals phi of a": "the output is the activation function applied to the preactivation." Do not say "phi times a". The brackets here mean "apply the function", not "multiply".
- Read `φ(a)=max(0,a)` as "phi of a is the larger of zero and a." The name is "ReLU", said "ray-loo" or "rel-you".
- Read `a=Σ_{k=1}^d w_k x_k+b` as "a equals the sum, for k from one to d, of w sub k times x sub k, plus b." The bias is outside the sum: it is added once, not d times.
- Read `a=w·x+b` as "a equals w dot x plus b." Say "dot", not "times": `w·x` is one number made from two lists.
- Words that mean the same thing in papers: preactivation = "net input" = "weighted sum" = "score" (and "logit" when a sigmoid follows). Activation = "output of the unit". Bias = "offset" = "intercept".

**How to think about it.**

1. What kind of object is each symbol? `x₁`, `x₂` are numbers that come from the data. `w₁`, `w₂`, `b` are numbers that belong to the model. `a` and `h` are numbers that are computed. A neuron is a function: two numbers in, one number out.
2. What is fixed and what varies? During a forward calculation the parameters `w₁,w₂,b` are fixed and the input varies from example to example. During training (next section) the roles swap: the data are fixed and the parameters vary.
3. In what order is it computed? Products first, then the sum of the products, then the bias, then the activation. Four stages. The picture below shows them as boxes.
4. What is the smallest example? One input, weight 1, bias 0, identity activation: `h=x`. The neuron copies its input.
5. What would break it? An input list and a weight list of different lengths: then some input has no weight. Python does not always complain about this (see the common mistake below).
6. What is it not saying? It does not say that a large weight means an "important" feature. The product `w_k x_k` is what enters the sum, so the size of `x_k` (its units) matters as much as the size of `w_k`.
7. Why is ReLU "nonlinear"? A function of the form `h=ma+c` has one slope m everywhere. ReLU has slope 0 for negative a and slope 1 for positive a. No single m does both jobs, so no single formula `ma+c` describes it.

**By hand, every step.** The neuron is `w=(3,4)`, `b=1`. Five inputs are named A to E. Do input A in full.

Input A: `x=(2,−1)`.

1. First product: `w₁x₁=3·2=6`.
2. Second product: `w₂x₂=4·(−1)=−4`. (A positive number times a negative number is negative.)
3. Add the products: `6+(−4)=2`.
4. Add the bias: `2+1=3`. So `a=3`.
5. Identity activation: `h=a=3`.
6. ReLU activation: `h=max(0,3)=3`, because 3 is larger than 0.
7. Check by a different route: change the order of addition. `1+(−4)=−3`, then `−3+6=3`. The same value, because addition may be done in any order.

The other four inputs, same four stages each:

| Input | x | w₁x₁ | w₂x₂ | sum of products | a (after bias) | identity h | ReLU h |
| --- | --- | --- | --- | --- | --- | --- | --- |
| A | (2, −1) | 3·2 = 6 | 4·(−1) = −4 | 2 | 3 | 3 | 3 |
| B | (0, −1) | 3·0 = 0 | 4·(−1) = −4 | −4 | −3 | −3 | 0 |
| C | (1, 1) | 3·1 = 3 | 4·1 = 4 | 7 | 8 | 8 | 8 |
| D | (−1, 0.5) | 3·(−1) = −3 | 4·0.5 = 2 | −1 | 0 | 0 | 0 |
| E | (−2, 1) | 3·(−2) = −6 | 4·1 = 4 | −2 | −1 | −1 | 0 |

Read three things from the table.

- Input B is the "changed input" of the original text: `a=−3`, and ReLU gives `max(0,−3)=0`.
- Input D gives `a=0` exactly. Remember D: in the section on classification it lies on the decision boundary.
- For A, C and D the two activations agree. For B and E they differ. ReLU changes only the negative preactivations.

What a weight does, by hand. Keep input A and raise only `w₁` from 3 to 4:

1. New first product: `4·2=8`. It was 6. Change: `+2`.
2. Nothing else changes, so a goes from 3 to 5. Change: `+2`.
3. The change in a equals (change in w₁) × x₁ = `1·2=2`. The input value sets how strongly this example feels a change in the weight.
4. For input B, `x₁=0`. The same change in `w₁` changes a by `1·0=0`. This example does not feel `w₁` at all.

What the bias does, by hand. Raise only b from 1 to 2: every row of the column "a" goes up by exactly 1, whatever the input is. A weight acts through its input. The bias acts on every example equally.

The d-feature form, by hand, with `d=3`: `w=(3,4,−2)`, `x=(2,−1,5)`, `b=1`.

1. `k=1`: `3·2=6`.
2. `k=2`: `4·(−1)=−4`.
3. `k=3`: `(−2)·5=−10`.
4. Sum over k: `6+(−4)=2`, then `2+(−10)=−8`. This number is `w·x`.
5. Add the bias once: `−8+1=−7`. So `a=−7`, and ReLU gives 0.

**Picture.** Look first at the left panel and follow the arrows from left to right: blue boxes are the inputs (data), orange boxes are the two products, the green box is the preactivation (products plus bias), the purple box is the output. Each box holds the number from row A of the table. Then look at the right panel: the horizontal axis is the preactivation a and the vertical axis is the output h. The solid purple line is ReLU and the dashed grey line is the identity. The five dots are the five hand inputs. Conclude: to the right of zero the two lines coincide, to the left of zero ReLU lies flat on zero, and the bend at zero is the whole of the nonlinearity.

![Left: boxes and arrows for one neuron with input (2, −1): products 6 and −4, bias 1, preactivation 3, ReLU output 3. Right: the ReLU graph with the five hand inputs A to E marked at a = 3, −3, 8, 0, −1](../../figures/NN01_neuron_by_hand.png)

**In Python, line by line.** Plain Python: no library. The loop prints each product and the running total, so that every stage of the table above is visible.

<!-- run:NN01-01 -->
```python
w = (3, 4)
b = 1
inputs = {"A": (2, -1), "B": (0, -1), "C": (1, 1), "D": (-1, 0.5), "E": (-2, 1)}


def relu(a):
    return max(0, a)


for name, x in inputs.items():
    total = 0
    for k in range(len(w)):
        product = w[k] * x[k]
        total = total + product
        print(name, "k =", k, ":", w[k], "*", x[k], "=", product, "  running total =", total)
    a = total + b
    print(name, "preactivation a =", total, "+", b, "=", a, "  identity h =", a, "  ReLU h =", relu(a))
```

<!-- out:NN01-01 -->
```text
A k = 0 : 3 * 2 = 6   running total = 6
A k = 1 : 4 * -1 = -4   running total = 2
A preactivation a = 2 + 1 = 3   identity h = 3   ReLU h = 3
B k = 0 : 3 * 0 = 0   running total = 0
B k = 1 : 4 * -1 = -4   running total = -4
B preactivation a = -4 + 1 = -3   identity h = -3   ReLU h = 0
C k = 0 : 3 * 1 = 3   running total = 3
C k = 1 : 4 * 1 = 4   running total = 7
C preactivation a = 7 + 1 = 8   identity h = 8   ReLU h = 8
D k = 0 : 3 * -1 = -3   running total = -3
D k = 1 : 4 * 0.5 = 2.0   running total = -1.0
D preactivation a = -1.0 + 1 = 0.0   identity h = 0.0   ReLU h = 0
E k = 0 : 3 * -2 = -6   running total = -6
E k = 1 : 4 * 1 = 4   running total = -2
E preactivation a = -2 + 1 = -1   identity h = -1   ReLU h = 0
```

- `w = (3, 4)` makes a tuple, an ordered pair that cannot be changed. Say: "w is the tuple three, four." `w[0]` is 3 and `w[1]` is 4: Python counts positions from zero, so the mathematical `w₁` is `w[0]`.
- `inputs = {...}` makes a dictionary: each name ("A") is paired with an input tuple.
- `def relu(a): return max(0, a)` defines the function φ. `max(0, a)` returns the larger of its two arguments. Say: "relu of a returns the max of zero and a."
- `for name, x in inputs.items():` visits the five pairs in the order written. In each pass `name` holds a letter and `x` holds a tuple.
- `total = 0` starts the running sum. It must be inside the outer loop, so that each input starts from zero.
- `for k in range(len(w)):` runs `k=0`, then `k=1`. `len(w)` is 2.
- `product = w[k] * x[k]` is one product `w_k x_k`. `total = total + product` adds it to the sum. Say: "total becomes total plus product."
- `a = total + b` adds the bias once, after the loop. This is the line that people forget.
- The row for D prints `2.0` and `0.0` with a decimal point, because its input `0.5` is a `float` and arithmetic with a float gives a float. The value is the same number.

The same neuron with the built-in `sum` and `zip`, and then in NumPy, for the three-feature example:

<!-- run:NN01-02 -->
```python
import numpy as np

w = (3, 4, -2)
x = (2, -1, 5)
b = 1

pairs = list(zip(w, x))
print("pairs:", pairs)
products = [wk * xk for wk, xk in pairs]
print("products:", products)
a_plain = sum(products) + b
print("plain Python a =", a_plain)

w_np = np.array(w)
x_np = np.array(x)
print("shapes:", w_np.shape, x_np.shape)
print("elementwise product:", w_np * x_np)
a_np = w_np @ x_np + b
print("NumPy a =", a_np, "  type:", type(a_np).__name__)
print("ReLU:", max(0, a_plain), np.maximum(0, a_np))
```

<!-- out:NN01-02 -->
```text
pairs: [(3, 2), (4, -1), (-2, 5)]
products: [6, -4, -10]
plain Python a = -7
shapes: (3,) (3,)
elementwise product: [  6  -4 -10]
NumPy a = -7   type: int64
ReLU: 0 0
```

- `zip(w, x)` pairs position with position: `(3,2)`, `(4,−1)`, `(−2,5)`. `list(...)` makes the pairs visible.
- `[wk * xk for wk, xk in pairs]` is a list comprehension: "the list of wk times xk for each pair." It holds the three products of the hand calculation.
- `sum(products) + b` adds the products, then the bias. This is plain Python.
- `np.array(w)` makes a NumPy array. Its `shape` is `(3,)`: one axis of length 3. Say: "shape three comma": the comma shows that it is a tuple with one entry.
- `w_np * x_np` multiplies position by position and returns an array of three numbers. It is not the dot product.
- `w_np @ x_np` is the dot product: multiply position by position, then add. Say: "w at x" or "w dot x". The result is one number of NumPy's type `int64`.
- `np.maximum(0, a_np)` is NumPy's elementwise "larger of". It also works on whole arrays, which the plain `max` does not.

**Common mistake.** Giving a neuron an input of the wrong length. `zip` stops at the shorter list and says nothing, so the answer is a wrong number, not an error message.

<!-- run:NN01-03 -->
```python
import numpy as np

w = (3, 4, -2)
x_short = (2, -1)
b = 1

silent = sum(wk * xk for wk, xk in zip(w, x_short)) + b
print("zip gives a number with no warning:", silent)

try:
    checked = sum(wk * xk for wk, xk in zip(w, x_short, strict=True)) + b
except ValueError as e:
    print(type(e).__name__, ":", e)

try:
    np.array(w) @ np.array(x_short)
except ValueError as e:
    print(type(e).__name__, ":", str(e)[:60])

forgot_bias = sum(wk * xk for wk, xk in zip((3, 4), (2, -1)))
print("forgot the bias:", forgot_bias, " with the bias:", forgot_bias + 1)
```

<!-- out:NN01-03 -->
```text
zip gives a number with no warning: 3
ValueError : zip() argument 2 is shorter than argument 1
ValueError : matmul: Input operand 1 has a mismatch in its core dimension
forgot the bias: 2  with the bias: 3
```

How to notice it: the plain `zip` line printed 3, which is the answer for a different neuron (the two-feature one). The repair is `zip(..., strict=True)`, which raises `ValueError`, or NumPy's `@`, which refuses mismatched lengths. The last line shows the second classic slip, the missing bias: 2 in place of 3. Check one row by hand whenever you write a forward calculation.

**Why a researcher cares.** Every layer of a Transformer is built from this computation done many times at once. The main tutorial introduces the same neuron with other numbers in [Chapter 3, section 3.1](../../../tutorial/03_neural_networks_from_zero.md#31-the-neuron-a-weighted-vote), and `code/00_neural_net_numpy.py` line 39 computes a whole layer of neurons for four inputs in one statement, `z1 = X @ W1 + b1`, followed on line 40 by the ReLU `h = np.maximum(0, z1)`. A researcher who cannot expand that one line into products, sums and biases cannot debug it: a wrong axis in `X @ W1` or a bias of the wrong shape still returns numbers. The remark about units is also practical. If one feature is measured in thousands and another in thousandths, their weights are not comparable, and reading "importance" from the size of a weight alone is a mistake.

## Forward evaluation differs from training

A **forward pass** computes model outputs with fixed parameters. A **target** y is the desired output associated with an example. A **prediction** ŷ, read “y hat,” is the model's output. A **loss** measures disagreement according to a specified rule, for example `(ŷ−y)²`. Loss is a function of both a prediction and a target, not a universal measure of usefulness.

**Training** adjusts parameters to reduce an objective computed from training examples. The training algorithm's settings, such as learning rate and hidden-layer width, are **hyperparameters**. They are selected outside the parameter updates in this laboratory. Adjusting a hyperparameter based on evaluation results is still a form of model selection and must be accounted for in later validation protocols.

**Inference** applies the resulting model to an input using its current parameters. Forward evaluation occurs during both training and inference. A decreasing training loss establishes improvement on that chosen training objective; it does not alone establish accuracy on new examples, robustness, calibration, or a scientific explanation of the task.

Suppose a constant model predicts θ for observations two and six. Its total squared loss is `2(θ−4)²+8`, so θ=4 minimizes it, as lesson 013 derived. Learning can already be understood as selecting a parameter using an objective before introducing a complicated network. The next chapter develops derivatives as a systematic way to propose parameter changes.

### Step by step: forward evaluation differs from training

This part slows down the vocabulary (forward pass, target, prediction, loss, training, hyperparameter, inference) by attaching each word to a number, and then works the constant-model example `2(θ−4)²+8` with no algebra skipped. The **learning rate** controls the scale of a parameter update: with the proposed direction held fixed, doubling this rate doubles the proposed step. Chapter 02 derives the update rule. The **hidden-layer width** is the number of hidden units; the section on smooth hidden features counts them.

**Say it aloud.**

- `ŷ` is "y hat": the model's prediction. `y` is "y": the target. The hat always marks "what the model says", never "what is true".
- `(ŷ−y)²` is "y hat minus y, all squared": "the squared error, the squared distance between prediction and target."
- `θ` is "theta", the usual letter for a parameter when its role is not yet special.
- `2(θ−4)²+8` is "two times the square of the quantity theta minus four, plus eight."
- Say "the loss at θ equals three is ten." A loss is always a loss of some parameters on some data under some rule. Do not say "the loss is ten" without those three.
- Say "we train the parameters" and "we choose the hyperparameters". Do not say "the learning rate was learned": in this laboratory it is set by a person before training starts.

**How to think about it.** Sort every quantity into one of five drawers, and ask who or what sets it.

| Quantity | Example in this chapter | Set by |
| --- | --- | --- |
| Input | `x=(2,−1)` | the data |
| Target | `y=5` | the data |
| Parameter | `w=(3,4)`, `b=1`, later `θ` | training (or by hand, as here) |
| Hyperparameter | the learning rate, the number of hidden units | the person, outside the parameter updates |
| Computed value | `a=3`, `ŷ=3`, loss `4` | the forward calculation |

1. Forward pass: parameters fixed, compute outputs. Nothing is changed.
2. Loss: one number that scores the outputs against the targets. It needs both.
3. Training: use an objective on training examples to adjust the parameters, aiming to reduce it. A procedure can stop before the minimum or take a step that increases the loss.
4. Inference: compute an output using the current parameters without updating them. No target is required, but one may be available for evaluation. The neuron can predict 3 with or without a known target of 5; comparing them then gives squared loss 4.
5. What is it not saying? A low training loss does not say that the model is right on new inputs. The loss was computed on the training examples only.

**By hand, every step.**

Task A: one forward pass and one loss. Use the neuron of the last section with the identity activation, input A, and suppose the target is `y=5`.

1. Forward pass: `ŷ=a=3` (computed above).
2. Error: `ŷ−y=3−5=−2`. The prediction is 2 too low.
3. Squared loss: `(−2)²=4`.
4. No parameter changed in steps 1 to 3. That is the difference between evaluating and training.

Task B: the constant model. The model ignores its input and predicts the same number θ for every example. The two observed targets are 2 and 6. Show that the total squared loss is `2(θ−4)²+8`.

1. Loss on the first observation: `(θ−2)²`. Loss on the second: `(θ−6)²`. Total: `(θ−2)²+(θ−6)²`. (Definition of the total: add the losses.)
2. Expand the first square: `(θ−2)²=θ²−4θ+4`. (Rule `(u−v)²=u²−2uv+v²` with `u=θ`, `v=2`.)
3. Expand the second square: `(θ−6)²=θ²−12θ+36`. (Same rule with `v=6`.)
4. Add like terms: `θ²+θ²=2θ²`; `−4θ−12θ=−16θ`; `4+36=40`. Total: `2θ²−16θ+40`.
5. Take the factor 2 out of the first two terms: `2(θ²−8θ)+40`. (Distributive law, read backwards.)
6. Complete the square inside the bracket: `θ²−8θ=(θ−4)²−16`. (Half of 8 is 4; `(θ−4)²=θ²−8θ+16`, so subtract 16 to compensate. This is lesson 013.)
7. Substitute: `2((θ−4)²−16)+40=2(θ−4)²−32+40`. (Distributive law.)
8. Combine the constants: `−32+40=8`. Total: `2(θ−4)²+8`.
9. Read off the minimum: a square is never negative, so `2(θ−4)²≥0`, with equality only when `θ−4=0`. The smallest total loss is 8, reached at `θ=4` and nowhere else.
10. Check by a different route: put numbers into the unexpanded form. At `θ=4`: `(4−2)²+(4−6)²=4+4=8`. At `θ=3`: `1+9=10`. At `θ=5`: `9+1=10`. The formula `2(θ−4)²+8` gives 8, 10, 10. They agree.

Notice what θ=4 is: the mean of the two targets, `(2+6)/2`. Notice also that the smallest loss is 8, not 0. The best member of a model family can still be wrong on every example. "Trained" means that a training procedure has used the objective to adjust or select parameters. It does not guarantee a minimum: a procedure could move from `θ=2` (loss 16) to `θ=3` (loss 10) and stop before reaching `θ=4` (loss 8).

**In Python, line by line.** Plain Python. The loop is a very crude training procedure: try several values of θ and keep the best. The step between tried values is a hyperparameter of this procedure.

<!-- run:NN01-04 -->
```python
from fractions import Fraction

targets = (2, 6)


def total_loss(theta):
    return sum((theta - y) ** 2 for y in targets)


for theta in (2, 3, 4, 5, 6):
    print("theta =", theta, " losses:", [(theta - y) ** 2 for y in targets],
          " total:", total_loss(theta), " formula:", 2 * (theta - 4) ** 2 + 8)

step = Fraction(1, 2)          # a hyperparameter of this search
best_theta, best_loss = None, None
theta = Fraction(0)
while theta <= 8:
    loss = total_loss(theta)
    if best_loss is None or loss < best_loss:
        best_theta, best_loss = theta, loss
    theta = theta + step
print("best theta on the grid:", best_theta, " loss:", best_loss)

raw_error_sum = sum(4 - y for y in targets)
print("sum of unsquared errors at theta = 4:", raw_error_sum)
```

<!-- out:NN01-04 -->
```text
theta = 2  losses: [0, 16]  total: 16  formula: 16
theta = 3  losses: [1, 9]  total: 10  formula: 10
theta = 4  losses: [4, 4]  total: 8  formula: 8
theta = 5  losses: [9, 1]  total: 10  formula: 10
theta = 6  losses: [16, 0]  total: 16  formula: 16
best theta on the grid: 4  loss: 8
sum of unsquared errors at theta = 4: 0
```

- `def total_loss(theta):` is the objective: a function of the parameter, with the data `targets` fixed inside it. Say: "total loss of theta is the sum, over the targets y, of theta minus y, squared."
- The first loop is five forward evaluations. Its last two columns compare the unexpanded total with the hand formula. They agree in every row.
- `step = Fraction(1, 2)` is exact one half. Using `Fraction` keeps the search values exact (0, 1/2, 1, ...), so the comparison `loss < best_loss` has no rounding.
- The `while` loop is the training procedure: evaluate, compare, keep the better parameter. `best_theta` ends at 4.
- The last line shows why the errors are squared before they are added: at `θ=4` the two unsquared errors `+2` and `−2` cancel to 0, which would look like a perfect fit although both predictions are wrong by 2.

**Picture.** Look first at the orange dot: the lowest point of the solid blue curve, at `θ=4`, height 8. The horizontal axis is the parameter θ. The vertical axis is the loss. The dashed and dotted grey curves are the two single-example losses, each lowest at its own target (2 and 6). The solid curve is their sum. Conclude: the loss is a function of the parameter, training is a search along the horizontal axis for a low point, and the best θ is a compromise between the examples, which leaves each of them with loss 4.

![The total squared loss 2(θ−4)²+8 as a parabola in θ with its lowest point at θ=4, loss 8, and the two single-example losses as dashed and dotted parabolas lowest at 2 and at 6](../../figures/NN01_constant_model_loss.png)

**Common mistake.** Reporting a training loss as if it were a result on new data. The grid search above chose θ using the targets 2 and 6, so its loss of 8 on those same targets says nothing about a third observation. If a new target 10 arrives, the model with `θ=4` has squared loss `(4−10)²=36` on it. How to notice the mistake: ask "were these examples used to choose any parameter or hyperparameter?" If the examples fitted the parameters, this is a training result. If separate examples selected hyperparameters, their score is a **validation result**, used for model selection. Reserve a further **test set** for evaluating the final choice, without using its results to select that choice. Chapter 07 develops this separation; the scikit-learn cross-validation guide also distinguishes these three roles (Sources, item 7).

**Why a researcher cares.** Every training run in the main tutorial has exactly these parts: the forward pass, the loss, the update, repeated ([Chapter 3, section 3.7](../../../tutorial/03_neural_networks_from_zero.md#37-the-training-loop-memorize-this-its-universal)). The split between parameters and hyperparameters decides what a result means. If you try ten learning rates and report the best final loss, the choice among ten is itself a selection made with the evaluation data, and the reported number is optimistic. A careful reader of your result asks how many settings you tried and on which examples you compared them.

## Classification introduces a decision rule

In **binary classification**, targets take two values, represented here by zero and one. An affine score is `a=w₁x₁+w₂x₂+b`. A threshold rule predicts one when a≥0 and zero otherwise. Its **decision boundary** a=0 is a line in two dimensions when at least one weight is nonzero.

For an AND truth table, target one occurs only when both binary inputs are one. Choose weights one and one, bias −1.5. Scores at (0,0),(0,1),(1,0),(1,1) are −1.5,−0.5,−0.5,0.5, so a zero threshold classifies all four correctly. This is a hand-designed classifier, not a training run.

**XOR**, exclusive or, has target one when exactly one of the two binary inputs is one. Its targets in the same order are 0,1,1,0. A single affine threshold cannot classify all four correctly under the specified ≥0 decision rule. To prove it, correct outputs at (0,0) and (1,1) require:

```text
b<0
w₁+w₂+b<0.
```

Correct outputs at (1,0) and (0,1) require `w₁+b≥0` and `w₂+b≥0`. Adding the latter gives `w₁+w₂+2b≥0`. But adding the first two strict inequalities gives `w₁+w₂+2b<0`, a contradiction. No training algorithm can find parameters satisfying incompatible inequalities for this model class. The limitation is representational, not simply a poorly chosen learning rate.

### Step by step: classification introduces a decision rule

This part slows down five things: the threshold rule, the decision boundary derived as a line, the reason the weight vector is perpendicular to that line, what each parameter does to the line, and the proof that no single neuron computes XOR.

**Say it aloud.**

- "Predict one when a is at least zero, and zero otherwise." Write it `ŷ=1 if a≥0 else 0`. Say "at least zero" or "greater than or equal to zero". The case `a=0` belongs to class one under this chapter's rule. That is a convention, and it must be stated.
- "For nonzero w, the decision boundary is the set of inputs where a equals zero." It is a set of points in the input plane, not a number. The zero-weight case is handled below.
- `w₁x₁+w₂x₂+b=0` is "w one x one plus w two x two plus b equals zero": "the equation of the boundary line."
- "w is perpendicular to the boundary": "w makes a right angle with the line." Another word for perpendicular is **orthogonal**. Papers also say "w is the normal vector of the line".
- AND is said "and": target one only when both inputs are one. XOR is said "ex-or" or "exclusive or": target one when exactly one input is one.
- "Linearly separable" means "one straight line puts all the ones on one side and all the zeros on the other". AND is linearly separable. XOR is not.

**How to think about it.**

1. What kind of object is the classifier? A function from points of the plane to the labels 0 and 1. With nonzero w, it cuts the plane into two regions.
2. Where is the cut? For nonzero w, it is where the score changes sign, which is where `a=0`.
3. What shape is the cut? `a=0` is one linear equation in two unknowns `x₁,x₂`. Lesson 008 showed that such an equation describes a straight line (when at least one weight is not zero).
4. What decides the tilt of the line? Only the weights. What decides where the line sits? The bias, relative to the weights.
5. What would break it? `w₁=w₂=0`. Then `a=b` for every input, and every input gets the same label: 1 if `b≥0`, otherwise 0. There is no separating line. The equation `a=0` has no solutions when `b≠0`; when `b=0`, every point in the plane satisfies it. Thus the boundary-line description requires nonzero w.
6. What is it not saying? The score a is not a probability. Its magnitude grows with ordinary distance from the line; its sign identifies the side. For this neuron's `w=(3,4)`, ordinary distance is `|a|/5` and signed distance is `a/5`, as derived below. Input E has score −1 and ordinary distance `1/5=0.2`; input B has score −3 and ordinary distance `3/5=0.6`. The distance increased while the score decreased. The size of w sets the score's scale.
7. For a truth table, how many things must be checked? Four inputs, so four inequalities on three unknowns `w₁,w₂,b`. A classifier exists exactly when the four inequalities can all hold at once.

**By hand, every step.**

Task A: derive the boundary of the neuron `w=(3,4)`, `b=1` as a line.

1. The boundary is where `a=0`: `3x₁+4x₂+1=0`. (Definition of the decision boundary.)
2. Subtract `3x₁` from both sides: `4x₂+1=−3x₁`.
3. Subtract 1 from both sides: `4x₂=−3x₁−1`.
4. Divide both sides by 4, which is allowed because `4≠0`: `x₂=−(3/4)x₁−1/4`.
5. This is the form `x₂=m·x₁+q` of lesson 008, with slope `m=−3/4` and intercept `q=−1/4`. The line goes down 3 for every 4 it goes right, and it crosses the vertical axis at `−1/4`.
6. Find two points on it. Put `x₁=1`: `x₂=−3/4−1/4=−1`. Point `(1,−1)`. Put `x₁=−3`: `x₂=9/4−1/4=2`. Point `(−3,2)`.
7. Check each point in the original equation: `3·1+4·(−1)+1=3−4+1=0`. `3·(−3)+4·2+1=−9+8+1=0`. Both lie on the boundary.
8. Check against the first section: input D was `(−1,0.5)` with `a=0`. It is on the line too: `−(3/4)(−1)−1/4=3/4−1/4=1/2`.
9. In general, when `w₂≠0`: `x₂=−(w₁/w₂)x₁−b/w₂`. Slope `−w₁/w₂`, intercept `−b/w₂`. When `w₂=0` and `w₁≠0`, step 4 is not allowed (division by zero). Then the equation is `w₁x₁+b=0`, which is the vertical line `x₁=−b/w₁`.

Task B: which side is which? Test one point that is not on the line. The origin `(0,0)` gives `a=3·0+4·0+1=1≥0`. So the origin is on the side that predicts one. Every point on the same side as the origin gets the same label, because a can change sign only by crossing the line.

Task C: the weight vector is perpendicular to the boundary.

1. Take the two points of step 6: `P=(1,−1)` and `Q=(−3,2)`. The step from P to Q is `Q−P=(−3−1, 2−(−1))=(−4,3)`. This step points along the line.
2. Compute the weighted sum of that step with the weights: `w₁·(−4)+w₂·3=3·(−4)+4·3=−12+12=0`.
3. Why it must be zero: `a(Q)−a(P)=[w₁Q₁+w₂Q₂+b]−[w₁P₁+w₂P₂+b]=w₁(Q₁−P₁)+w₂(Q₂−P₂)`. The bias cancels. Both points have `a=0`, so the left side is `0−0=0`.
4. Meaning: a step along the line leaves the score unchanged. The dot product of w with any such step is zero.
5. Why "zero" means "right angle". A quarter turn (a turn through a right angle, anticlockwise) sends the arrow `(p,q)` to the arrow `(−q,p)`. Test it on the two simplest arrows: `(1,0)`, pointing right, goes to `(0,1)`, pointing up; `(0,1)`, pointing up, goes to `(−1,0)`, pointing left. Apply the quarter turn to `w=(3,4)`: the result is `(−4,3)`. That is exactly the step along the line found in step 1. So the line runs at a right angle to w. And the weighted sum of `(p,q)` with its own quarter turn is always `p·(−q)+q·p=0`, which is why step 2 gave zero. A second check, with slopes: the line has slope `−3/4`; the arrow `w=(3,4)` goes right 3 and up 4, slope `4/3`; the product of the two slopes is `(−3/4)(4/3)=−1`, which is how perpendicular lines show up in slope form. (The main course treats right angles in lesson 016 and proves the dot-product test in any dimension in lesson 022. Neither is needed beyond what this step shows.)
6. Which way does w point? Step from P in the direction of w: `P+w=(1+3,−1+4)=(4,3)`. Score there: `3·4+4·3+1=25`. Positive. So w points into the side where the score is positive.
7. How fast does the score grow in that direction? A step of `t·w` changes the score by `w₁(t·w₁)+w₂(t·w₂)=t(w₁²+w₂²)=t(9+16)=25t`. With `t=1` the score went from 0 to 25, as step 6 found.
8. Distance from the line. The length of the arrow w comes from the theorem of Pythagoras: in a triangle with a right angle, the square of the long side equals the sum of the squares of the two short sides. The arrow `(3,4)` is the long side of a right triangle whose short sides are 3 (across) and 4 (up), so its length is `√(3²+4²)=√25=5`. Starting at a boundary point P, a step `t·w` has length `5|t|` and score `25t` by step 7. Take the direction of w as positive: the signed distance is `5t=(25t)/5=a/5`. Thus input A has signed distance `3/5=0.6`; input C has `8/5=1.6`; B has `−3/5=−0.6` (the minus sign says "on the zero side").
9. To find the perpendicular foot of A, walk back along w until the score is zero. Because `a(A−t·w)=a(A)−t(w₁²+w₂²)`, solve `3−25t=0`: `t=3/25`. This is the quotient named `t_foot` below; its denominator is nonzero because w is nonzero. The foot is `(2−9/25,−1−12/25)=(41/25,−37/25)`. Check its score: `(123−148+25)/25=0`. The distance from A to the foot is `√((9/25)²+(12/25)²)=√(225/625)=3/5`. The snippet checks both the foot and the distance.

Task D: what each parameter does. Start from `w=(1,2)`, `b=−2`: the line `x₂=−(1/2)x₁+1`.

1. Raise `w₁` from 1 to 3: slope becomes `−3/2`, intercept stays `−b/w₂=1`. The line turns around the point `(0,1)` and gets steeper.
2. Flip `w₂` from 2 to −2: slope becomes `−1/(−2)=+1/2`, intercept becomes `−(−2)/(−2)=−1`. The line turns, and w now points down, so the side that predicts one is below the line.
3. Raise b from −2 to 0: slope unchanged, intercept `0`. The line slides, parallel to itself, to pass through the origin.
4. Lower b from −2 to −4: slope unchanged, intercept `2`. The line slides the other way.
5. Multiply all three by 3: `w=(3,6)`, `b=−6`. Slope `−3/6=−1/2`, intercept `6/6=1`. The same line. Every score is three times as large, and no label changes. The classifier `(w,b)` and the classifier `(3w,3b)` are the same classifier.

Task E: AND, checked row by row. `w=(1,1)`, `b=−1.5`, rule "predict one when `a≥0`".

| x | a = x₁ + x₂ − 1.5 | a ≥ 0 ? | prediction | AND target | correct |
| --- | --- | --- | --- | --- | --- |
| (0, 0) | 0 + 0 − 1.5 = −1.5 | no | 0 | 0 | yes |
| (0, 1) | 0 + 1 − 1.5 = −0.5 | no | 0 | 0 | yes |
| (1, 0) | 1 + 0 − 1.5 = −0.5 | no | 0 | 0 | yes |
| (1, 1) | 1 + 1 − 1.5 = 0.5 | yes | 1 | 1 | yes |

Task F: no single neuron computes XOR. A proof by contradiction, slowed down.

- What is to be shown: there are no real numbers `w₁,w₂,b` for which the rule "predict one when `w₁x₁+w₂x₂+b≥0`" gives the XOR targets on all four inputs.
- What may be assumed: the four inputs and targets, the rule, and the arithmetic of inequalities from lesson 007.
- Method: suppose such numbers exist, and derive two statements that cannot both be true.

1. Input `(0,0)` has target 0. The rule predicts 0 only when `a<0`. Here `a=w₁·0+w₂·0+b=b`. So: **(I)** `b<0`.
2. Input `(1,1)` has target 0. `a=w₁+w₂+b`. So: **(II)** `w₁+w₂+b<0`.
3. Input `(1,0)` has target 1. The rule predicts 1 only when `a≥0`. `a=w₁+b`. So: **(III)** `w₁+b≥0`.
4. Input `(0,1)` has target 1. `a=w₂+b`. So: **(IV)** `w₂+b≥0`.
5. Add (III) and (IV). Two numbers that are each at least zero have a sum that is at least zero: `(w₁+b)+(w₂+b)≥0`, that is, `w₁+w₂+2b≥0`.
6. Add (I) and (II). Two negative numbers have a negative sum: `b+(w₁+w₂+b)<0`, that is, `w₁+w₂+2b<0`.
7. Steps 5 and 6 are about the same number, `w₁+w₂+2b`. It cannot be both at least zero and less than zero. Contradiction.
8. So the assumption was false: no such `w₁,w₂,b` exist.

Where each hypothesis was used: the two zero targets in steps 1 and 2, the two one targets in steps 3 and 4, and the rule's convention in all four. The heart of the proof is one fact of arithmetic: the scores of the two diagonal pairs have the same sum, `a(0,0)+a(1,1)=a(1,0)+a(0,1)=w₁+w₂+2b`. XOR asks one of those sums to be negative and the other to be non-negative.

Does the proof depend on the convention at `a=0`? Try the other rule, "predict one when `a>0`". Then (I) and (II) become `b≤0` and `w₁+w₂+b≤0`, with sum `≤0`. (III) and (IV) become `w₁+b>0` and `w₂+b>0`, with sum `>0`. The same number cannot be `≤0` and `>0`. The contradiction remains. Exchanging the labels (target one on the diagonal) fails in the same way. The limit is a property of the family "one affine score and one threshold", not of one convention.

**In Python, line by line.** Plain Python with exact fractions. First the boundary and the perpendicular step, then the signed distance checked a second way.

<!-- run:NN01-05 -->
```python
from fractions import Fraction as F
import math

w1, w2, b = F(3), F(4), F(1)


def score(x1, x2):
    return w1 * x1 + w2 * x2 + b


slope, intercept = -w1 / w2, -b / w2
print("boundary: x2 =", slope, "* x1 +", intercept)

P = (F(1), slope * 1 + intercept)
Q = (F(-3), slope * (-3) + intercept)
print("P =", tuple(str(v) for v in P), " score:", score(*P))
print("Q =", tuple(str(v) for v in Q), " score:", score(*Q))

step = (Q[0] - P[0], Q[1] - P[1])
print("step along the line:", tuple(str(v) for v in step), "  w . step =", w1 * step[0] + w2 * step[1])
print("slope of line * slope of w =", slope * (w2 / w1))

for t in (F(1, 5), F(1, 2), F(1)):
    point = (P[0] + t * w1, P[1] + t * w2)
    print("t =", t, " point P + t w =", tuple(str(v) for v in point), " score:", score(*point), " 25 t =", 25 * t)

length_w = math.sqrt(w1 ** 2 + w2 ** 2)
A = (F(2), F(-1))
t_foot = score(*A) / (w1 ** 2 + w2 ** 2)
foot = (A[0] - t_foot * w1, A[1] - t_foot * w2)
ruler = math.sqrt((A[0] - foot[0]) ** 2 + (A[1] - foot[1]) ** 2)
print("length of w:", length_w)
print("A: score", score(*A), " score / length =", float(score(*A)) / length_w)
print("foot of A on the line:", tuple(str(v) for v in foot), " score there:", score(*foot), " ruler distance:", ruler)
```

<!-- out:NN01-05 -->
```text
boundary: x2 = -3/4 * x1 + -1/4
P = ('1', '-1')  score: 0
Q = ('-3', '2')  score: 0
step along the line: ('-4', '3')   w . step = 0
slope of line * slope of w = -1
t = 1/5  point P + t w = ('8/5', '-1/5')  score: 5  25 t = 5
t = 1/2  point P + t w = ('5/2', '1')  score: 25/2  25 t = 25/2
t = 1  point P + t w = ('4', '3')  score: 25  25 t = 25
length of w: 5.0
A: score 3  score / length = 0.6
foot of A on the line: ('41/25', '-37/25')  score there: 0  ruler distance: 0.6
```

- `from fractions import Fraction as F` gives exact rational arithmetic under the short name `F`. `F(3)` is the exact number 3 and `F(1, 5)` is one fifth.
- `score(x1, x2)` is the preactivation a. `score(*P)` unpacks the pair P into the two arguments. Say: "score of star P".
- `slope, intercept = -w1 / w2, -b / w2` is step 9 of Task A. The printed line is `x2 = -3/4 * x1 + -1/4`.
- `P` and `Q` are built from the line formula, and their scores print as 0: they are on the boundary.
- `step` is Q minus P, component by component. `w1 * step[0] + w2 * step[1]` is the dot product of w with the step. It prints 0.
- The product of the two slopes prints −1: the slope test for a right angle.
- The loop walks from P in the direction of w. The score equals `25 t` each time: the score grows at a constant rate along w.
- The last block measures the distance from A to the line a second way. `t_foot` is how many copies of w to walk back from A to reach score 0: solve `a(A)−t(w₁²+w₂²)=0`, as in Task C, step 9. `foot` is the point reached; its score prints 0. `ruler` is the ordinary distance between A and that foot, by Pythagoras. It prints 0.6, equal to score divided by the length of w.

Now the truth tables. This snippet tries every `(w₁,w₂,b)` on a grid and counts how many compute AND, OR and XOR. In `sum(g == t for g, t in zip(got, tables["XOR"]))`, each comparison is `True` for a correct row and `False` otherwise. In this sum Python counts `True` as 1 and `False` as 0, so the result counts correct rows (Sources, item 10).

<!-- run:NN01-06 -->
```python
from fractions import Fraction as F
from itertools import product

corners = ((0, 0), (0, 1), (1, 0), (1, 1))
tables = {"AND": (0, 0, 0, 1), "OR": (0, 1, 1, 1), "XOR": (0, 1, 1, 0), "XNOR": (1, 0, 0, 1)}


def predictions(w1, w2, b):
    return tuple(1 if w1 * x1 + w2 * x2 + b >= 0 else 0 for x1, x2 in corners)


print("AND neuron (1, 1, -1.5):", predictions(F(1), F(1), F(-3, 2)))

grid = [F(k, 4) for k in range(-12, 13)]           # -3, -2.75, ..., 3: 25 values
print("values per parameter:", len(grid), " triples tried:", len(grid) ** 3)
count = {name: 0 for name in tables}
best_xor = 0
for w1, w2, b in product(grid, repeat=3):
    got = predictions(w1, w2, b)
    for name, want in tables.items():
        if got == want:
            count[name] += 1
    right = sum(g == t for g, t in zip(got, tables["XOR"]))
    best_xor = max(best_xor, right)
print("triples that compute each table:", count)
print("most XOR rows any triple gets right:", best_xor, "of 4")

w1, w2, b = F(7, 3), F(-5, 2), F(1, 9)
a = {c: w1 * c[0] + w2 * c[1] + b for c in corners}
print("a(0,0) + a(1,1) =", a[(0, 0)] + a[(1, 1)], "   a(1,0) + a(0,1) =", a[(1, 0)] + a[(0, 1)])
```

<!-- out:NN01-06 -->
```text
AND neuron (1, 1, -1.5): (0, 0, 0, 1)
values per parameter: 25  triples tried: 15625
triples that compute each table: {'AND': 286, 'OR': 650, 'XOR': 0, 'XNOR': 0}
most XOR rows any triple gets right: 3 of 4
a(0,0) + a(1,1) = 1/18    a(1,0) + a(0,1) = 1/18
```

- `corners` holds the four inputs in the chapter's order. `tables` holds four target lists in the same order. XNOR is XOR with the labels exchanged.
- `predictions(w1, w2, b)` applies the rule to all four corners and returns a tuple of four labels. The expression `1 if ... >= 0 else 0` is the threshold rule.
- `grid` holds 25 exact values per parameter, so `product(grid, repeat=3)` visits `25³=15625` triples. `product` is the "every combination" loop from `itertools`.
- `count[name] += 1` counts the triples whose four predictions equal a table. Hundreds of triples compute AND and OR. None computes XOR or XNOR.
- `best_xor` is the largest number of XOR rows that any triple gets right. It is 3: one row is always wrong.
- The last two lines show the heart of the proof with arbitrary fractions: the two diagonal sums are the same number.

A caution about what this snippet shows. A search over 15625 triples could expose a counterexample on that grid. Finding none does not check the logical steps of the proof or cover parameters outside the grid; for example, a weight of `1/8` is never tried. It is not a proof: the grid is finite and the parameters are any real numbers. The eight-step argument above covers all of them.

**Picture.** Three pictures. In the first, look at the black line (the boundary) and the orange arrow (w), drawn from the point `P=(1,−1)` on the line. The small square marks the right angle between w and the green dashed arrow, which is the step `(−4,3)` along the line. Axes are the two inputs. The shaded side is where `a≥0`. Triangles are hand inputs with `a≥0`, circles are those with `a<0`, and D sits on the line. Conclude: the line is the set `a=0`, w is perpendicular to it, and w points into the shaded side.

![The line 3x₁+4x₂+1=0 in the input plane with the weight vector (3,4) drawn perpendicular to it from the point (1,−1), the side a≥0 shaded, and the five hand inputs A to E marked with their scores](../../figures/NN01_decision_boundary.png)

In the second picture, read the six panels in order. Each shows the boundary as a solid line, the starting boundary as a dotted grey line, and w as an orange arrow. Conclude: a weight turns the line, the bias slides it without turning, and multiplying everything by one positive number changes nothing that the classifier decides.

![Six panels: the boundary for w=(1,2), b=−2, then with w₁ raised, w₂ flipped in sign, b raised, b lowered, and all three parameters multiplied by 3, which leaves the line where it was](../../figures/NN01_weight_bias_grid.png)

In the third picture, look at the right panel first. The two triangles (target 1) are on one diagonal and the two circles (target 0) on the other. Each of the three lines tried is named in the legend with the row it gets wrong. Then compare the left panel, where one line does separate AND. Conclude: to put both triangles on one side, a line must put at least one circle there too.

![Left: the four corners with AND targets and the separating line x₁+x₂−1.5=0. Right: the four corners with XOR targets and three attempted lines, each of which classifies only three of the four correctly](../../figures/NN01_xor_no_line.png)

**Common mistake.** Treating the tie `a=0` carelessly. Two different slips produce two different wrong labels.

<!-- run:NN01-07 -->
```python
w1, w2, b = 3, 4, 1
x = (-1, 0.5)                       # input D: exactly on the boundary
a = w1 * x[0] + w2 * x[1] + b
print("a =", a, "  rule a >= 0:", int(a >= 0), "  rule a > 0:", int(a > 0))

w1, w2, b = 1, 1, -0.4              # mathematically, (0.1, 0.3) is exactly on this boundary
a_one_order = (w1 * 0.1 + w2 * 0.3) + b
a_other_order = (w1 * 0.1 + b) + w2 * 0.3
print("one order:  ", a_one_order, " label:", int(a_one_order >= 0))
print("other order:", a_other_order, " label:", int(a_other_order >= 0))
```

<!-- out:NN01-07 -->
```text
a = 0.0   rule a >= 0: 1   rule a > 0: 0
one order:   0.0  label: 1
other order: -5.551115123125783e-17  label: 0
```

The first line shows the convention: at `a=0` the rule `≥` says one and the rule `>` says zero. A paper and its code must use the same one. The last two lines show a second effect. The decimal numbers 0.1, 0.3 and 0.4 are not stored exactly in binary floating point. The score of the input `(0.1,0.3)` is zero in exact arithmetic. One order of the additions computes 0.0 and the label one. The other order computes a tiny negative number and the label zero. How to notice it: a label that flips when you reorder a sum. The repair: never rely on the label of a point that is on the boundary to within rounding, and report how such ties are handled.

**Why a researcher cares.** Many neural-network classifiers use an affine output layer, including the Transformer language models here, whose final vectors become vocabulary scores. Classification itself does not require such a layer: a nearest-neighbor classifier can choose the label of the closest stored example (Sources, item 8). The main tutorial states the same XOR limit in [Chapter 3, section 3.4](../../../tutorial/03_neural_networks_from_zero.md#34-a-network--layers-stacked) and in [NN Foundations 1, section 1.1](../../../tutorial/00_nn_foundations_1_from_neuron_to_deep_mlp.md#perceptron), whose code item is the function `perceptron` at line 50 of `code/nn/nn1.py`. Two habits come from this section. First, when a model fails, ask whether the failure is one of representation (no parameters could work, as here) or of optimization (good parameters exist and the search did not find them). The remedies are different: a larger family in the first case, a better search in the second. Second, the fact that `(w,b)` and `(3w,3b)` give the same labels means that the size of the weights is not fixed by the labels alone. That freedom reappears in chapter 02, where the loss does depend on the size.

## Nonlinear intermediate features can change the geometry

Construct two ReLU features:

```text
h₁=max(0,x₁−x₂)
h₂=max(0,x₂−x₁)
output=h₁+h₂.
```

At binary inputs, their sum is zero when inputs agree and one when they differ. In fact it equals |x₁−x₂| over all real inputs, although that continuous function is a chosen extension beyond the binary truth table. The hidden representation maps the diagonal corners to (0,0) and the off-diagonal corners to (1,0) and (0,1), making the target separable by a simple output rule.

These parameters were chosen by reasoning. Their existence proves this small architecture can represent XOR. It does not prove a particular training procedure will find them. The **hypothesis class** is the set of functions a model can represent. Its **representational capacity** concerns how rich that class is. **Optimization** searches for a useful member using a specified objective and procedure. These are distinct subjects.

Stacking only affine functions does not supply the same benefit. If `h=Ax+b` and `z=Ch+d`, substitution gives `z=(CA)x+(Cb+d)`, still affine. Here a **matrix** is a rectangular array that describes several weighted sums at once; matrix multiplication means composing those sums. You can see the same fact in one dimension: `3(2x+1)−4=6x−1`. Hidden nonlinearities permit a larger family of compositions.

### Step by step: nonlinear intermediate features can change the geometry

This part slows down the two ReLU features, shows the hidden representation as points you can see, writes the construction as a network with every parameter named, and proves by hand that stacking affine layers without a nonlinearity gains nothing.

**Say it aloud.**

- `h₁=max(0,x₁−x₂)` is "h one equals the larger of zero and x one minus x two": "h one measures how far x one exceeds x two, and is zero when it does not."
- `h₂=max(0,x₂−x₁)` is the same with the roles exchanged.
- "The hidden representation of the input (1,0) is (1,0)": "the pair of hidden values that the network computes for that input." Say "representation" for the list of hidden values of one input. Say "feature" for one entry of that list.
- `|x₁−x₂|` is "the absolute value of x one minus x two": "the distance between the two inputs on the number line."
- `z=(CA)x+(Cb+d)` is "z equals C A times x, plus C b plus d." Say "C A" as one object: the product matrix.
- "Hypothesis class" is said as written. It means "the set of all functions the model can compute, over all settings of its parameters". Do not say "the model" when you mean the class: one setting of the parameters is one member of the class.

**How to think about it.**

1. What kind of object is the hidden layer? A function from the input plane to another plane, the plane of `(h₁,h₂)`. It moves every input point to a new place.
2. What does the output neuron see? Only the new places. It is an ordinary single neuron whose inputs are `h₁,h₂`. The last section showed that a single neuron can separate points exactly when a line can.
3. So the question becomes: after the move, can a line separate the classes? For XOR in the input plane, no. In the hidden plane, look at the picture below.
4. What makes the move useful? It is not affine. An affine move takes the four corners of the square to the four corners of a parallelogram (possibly squashed), and the diagonal sums stay equal, so the XOR proof still applies. ReLU breaks that by flattening some points onto zero.
5. What is fixed and what varies? Here every parameter is chosen by hand. Nothing is trained.
6. What is it not saying? That a training procedure would find these parameters. Existence of good parameters is a statement about the hypothesis class. Finding them is a statement about optimization.

**By hand, every step.**

Task A: the two features and the output on all four corners. For each row compute the two differences, apply `max(0,·)` to each, then add.

| x | x₁ − x₂ | h₁ = max(0, x₁ − x₂) | x₂ − x₁ | h₂ = max(0, x₂ − x₁) | output h₁ + h₂ | XOR target |
| --- | --- | --- | --- | --- | --- | --- |
| (0, 0) | 0 − 0 = 0 | max(0, 0) = 0 | 0 | 0 | 0 + 0 = 0 | 0 |
| (0, 1) | 0 − 1 = −1 | max(0, −1) = 0 | 1 | max(0, 1) = 1 | 0 + 1 = 1 | 1 |
| (1, 0) | 1 − 0 = 1 | max(0, 1) = 1 | −1 | max(0, −1) = 0 | 1 + 0 = 1 | 1 |
| (1, 1) | 1 − 1 = 0 | 0 | 0 | 0 | 0 + 0 = 0 | 0 |

The output equals the target in every row.

Task B: the same construction written as a network, so that each number is a named parameter.

1. Hidden unit 1 computes `a₁=1·x₁+(−1)·x₂+0`. Its weights are `(1,−1)`, its bias is 0.
2. Hidden unit 2 computes `a₂=(−1)·x₁+1·x₂+0`. Its weights are `(−1,1)`, its bias is 0.
3. Both use ReLU: `h₁=max(0,a₁)`, `h₂=max(0,a₂)`.
4. The output unit computes `z=1·h₁+1·h₂+0`. Its weights are `(1,1)`, its bias is 0.
5. Count the parameters: 4 hidden weights, 2 hidden biases, 2 output weights, 1 output bias. `4+2+2+1=9`.
6. To make a classifier with the chapter's rule "predict one when the score is at least zero", lower the output bias to `−0.5`: score `=h₁+h₂−0.5`. The four scores are `−0.5, 0.5, 0.5, −0.5`. The signs give labels `0,1,1,0`.

Task C: why the sum is `|x₁−x₂|` for all real inputs. Put `u=x₁−x₂`. Then `x₂−x₁=−u`, and the output is `max(0,u)+max(0,−u)`.

1. Case `u>0`: `max(0,u)=u` and `max(0,−u)=0`, because `−u` is negative. Sum: `u`.
2. Case `u<0`: `max(0,u)=0` and `max(0,−u)=−u`, which is positive. Sum: `−u`.
3. Case `u=0`: both are 0. Sum: 0.
4. In every case the sum is u when u is positive and −u when u is negative. That is the definition of `|u|`.
5. Check with a non-binary input, `x=(2,0)`: `u=2`, output `2+0=2=|2|`. And `x=(−1,2)`: `u=−3`, output `0+3=3=|−3|`. The output can exceed 1, so it is not a probability.

Task D: where the four inputs land in the hidden plane. Read the columns `h₁,h₂` of the table in Task A as coordinates.

1. `(0,0)` lands on `(0,0)`.
2. `(1,1)` lands on `(0,0)` too. Two different inputs, one hidden point. The hidden layer has merged the two inputs that share target 0.
3. `(1,0)` lands on `(1,0)` and `(0,1)` lands on `(0,1)`.
4. Now there are three distinct hidden points: `(0,0)` with target 0, and `(1,0)`, `(0,1)` with target 1.
5. The line `h₁+h₂−0.5=0` separates them: at `(0,0)` the score is `−0.5<0`; at `(1,0)` and at `(0,1)` it is `0.5≥0`.
6. Check the XOR proof against the hidden points, to see why it no longer bites. The proof needed the two diagonal sums to be equal. In the hidden plane the two target-0 points have score sum `(−0.5)+(−0.5)=−1`, and the two target-1 points have score sum `0.5+0.5=1`. They differ. ReLU broke the equality.

Task E: stacking affine layers gives an affine layer. First in one dimension, the example of the original text: `h=2x+1`, then `z=3h−4`.

1. Substitute h into z: `z=3(2x+1)−4`.
2. Distribute the 3: `z=6x+3−4`.
3. Combine constants: `z=6x−1`.
4. One slope (6), one offset (−1): a single affine function. The slope is the product of the slopes, `3·2`. The offset is `3·1+(−4)`: the second layer's weight times the first offset, plus the second offset.

Then with two inputs and two hidden units. Take hidden layer `h₁=2x₁+1x₂+1`, `h₂=0x₁+3x₂−1`, output `z=1·h₁+(−2)·h₂+4`, and no activation.

1. Substitute: `z=(2x₁+x₂+1)−2(3x₂−1)+4`.
2. Distribute the −2: `z=2x₁+x₂+1−6x₂+2+4`.
3. Collect the `x₁` terms: `2x₁`. Collect the `x₂` terms: `x₂−6x₂=−5x₂`. Collect the constants: `1+2+4=7`.
4. Result: `z=2x₁−5x₂+7`. A single neuron with weights `(2,−5)` and bias 7.
5. In matrix words: the hidden weights form the array `A` with rows `(2,1)` and `(0,3)`; the output weights are `C=(1,−2)`. The combined weights are `CA`: first entry `1·2+(−2)·0=2`, second entry `1·1+(−2)·3=−5`. The combined bias is `Cb+d=1·1+(−2)·(−1)+4=7`.
6. Check at one input, `x=(1,1)`. Two layers: `h₁=2+1+1=4`, `h₂=0+3−1=2`, `z=4−4+4=4`. One layer: `2−5+7=4`. Equal.

Finally, remove the ReLU from the zero-output-bias network of Task B, steps 1–4, and see what is left. The classifier in step 6 instead has output bias `−0.5`; keeping that bias and removing only ReLU gives `z=−0.5` for every input.

1. `z=1·(x₁−x₂)+1·(x₂−x₁)+0`.
2. `z=x₁−x₂+x₂−x₁=0`.
3. Without the activation, that network outputs 0 for every input. All of its ability to compute XOR was in the two bends.

**Picture.** Look first at the left panel: the four inputs in the input plane, triangles for target 1 and circles for target 0. No line separates them (last section). Then look at the right panel: the same four examples at their hidden coordinates `(h₁,h₂)`. The two circles have landed on one point, `(0,0)`. The black line is the output neuron's boundary `h₁+h₂−0.5=0`, and the shaded side is where it predicts one. Both triangles are in the shaded side and the merged circles are not. Conclude: the hidden layer did not make a single neuron more powerful. It moved the points to places where a single neuron is enough.

![Left: the XOR corners in the input plane. Right: the same four examples in the plane of the two ReLU features, where (0,0) and (1,1) land on the same point and the line h₁+h₂−0.5=0 separates the two classes](../../figures/NN01_xor_hidden_relu.png)

**Moving picture.** [ReLU moves XOR into a separable plane](../../viz/pages/NN01_relu_folds_the_plane.html) Watch h₁ = max(0, x₁ − x₂) and h₂ = max(0, x₂ − x₁) move the XOR corners into a hidden plane. The line h₁ + h₂ = 0.5 separates the targets there; changing the first bias to 0.75 or removing ReLU breaks the chosen classifier. Open the file in a browser (double-click it; it needs no server and no internet). It has 8 steps with a line to say aloud at each, sliders for the first unit’s two weights and bias and a ReLU switch, 2 questions to answer before you look, and a Python program that prints the same numbers. First compute both hidden features and the score h₁ + h₂ − 0.5 at every binary input by hand.

**In Python, line by line.** Plain Python, then NumPy for the collapse of two affine layers.

<!-- run:NN01-08 -->
```python
import numpy as np

corners = ((0, 0), (0, 1), (1, 0), (1, 1))
xor = (0, 1, 1, 0)

W = ((1, -1), (-1, 1))      # row j holds the two input weights of hidden unit j
hidden_bias = (0, 0)
v = (1, 1)                  # output weights
c = -0.5                    # output bias, lowered so that the rule "score >= 0" works

print("x       a1  a2   h1 h2   score  label target")
for (x1, x2), target in zip(corners, xor):
    a = [W[j][0] * x1 + W[j][1] * x2 + hidden_bias[j] for j in range(2)]
    h = [max(0, a_j) for a_j in a]
    score = v[0] * h[0] + v[1] * h[1] + c
    print((x1, x2), f"{a[0]:3d} {a[1]:3d}   {h[0]:2d} {h[1]:2d}   {score:5.1f}  {int(score >= 0):5d} {target:6d}")

print("without ReLU:", [v[0] * (x1 - x2) + v[1] * (x2 - x1) + c for x1, x2 in corners])

A = np.array([[2, 1], [0, 3]])
b = np.array([1, -1])
C = np.array([1, -2])
d = 4
CA = C @ A
Cb_d = C @ b + d
print("combined weights C A =", CA, "  combined bias C b + d =", Cb_d)
for x in (np.array([1, 1]), np.array([-2, 5]), np.array([0, 0])):
    two_layers = C @ (A @ x + b) + d
    one_layer = CA @ x + Cb_d
    print("x =", x, " two affine layers:", two_layers, " one affine layer:", one_layer)
```

<!-- out:NN01-08 -->
```text
x       a1  a2   h1 h2   score  label target
(0, 0)   0   0    0  0    -0.5      0      0
(0, 1)  -1   1    0  1     0.5      1      1
(1, 0)   1  -1    1  0     0.5      1      1
(1, 1)   0   0    0  0    -0.5      0      0
without ReLU: [-0.5, -0.5, -0.5, -0.5]
combined weights C A = [ 2 -5]   combined bias C b + d = 7
x = [1 1]  two affine layers: 4  one affine layer: 4
x = [-2  5]  two affine layers: -22  one affine layer: -22
x = [0 0]  two affine layers: 7  one affine layer: 7

```

- `W = ((1, -1), (-1, 1))` stores the hidden weights as a tuple of rows. `W[j]` is the row for hidden unit j, and `W[j][k]` is the weight on input k. With Python's counting from zero, the mathematical `W_(1,2)` is `W[0][1]`.
- The line that builds `a` is a list comprehension over the two hidden units: each entry is one weighted sum plus its bias. After it, `a` holds `[a₁, a₂]`.
- `h = [max(0, a_j) for a_j in a]` applies ReLU to each preactivation.
- `score = v[0] * h[0] + v[1] * h[1] + c` is the output neuron: a weighted sum of the hidden values plus the output bias.
- In the `print`, `f"{a[0]:3d}"` formats an integer in a field three characters wide, and `{score:5.1f}` formats a float with one decimal. `int(score >= 0)` turns `True` or `False` into 1 or 0: the label.
- The "without ReLU" line keeps the classifier's weights and bias `c=−0.5` and removes only the activation. It prints four scores of `−0.5`. Task E's zero scores used the earlier network with output bias 0.
- `C @ A` multiplies the row of output weights into the array of hidden weights. The result `[ 2 -5]` is the pair of combined weights from the hand calculation. `C @ b + d` is the combined bias 7.
- The last loop compares two affine layers with the one combined layer on three inputs. The two columns are equal each time.

**Common mistake.** Believing that a deeper network must be able to fit more, without checking that there is a nonlinearity between the layers. The snippet below searches a grid of two-layer networks with no activation for one that computes XOR.

Read the search's parameter convention first. Here `c` is an integer grid offset; the actual output bias is `c−0.5`. The bias therefore ranges over `−2.5, −1.5, −0.5, 0.5, 1.5`, while the other eight parameters range over `−2, −1, 0, 1, 2`. For example, `c=0` gives output bias `−0.5`. On these binary inputs, the hidden preactivations, identity or ReLU values, and weighted sums are integers. Subtracting 0.5 therefore prevents a final score from being exactly zero. The reported count belongs to this shifted bias grid.

Read the function and counting syntax before the loop:

- `hidden_fn` is a function passed into `labels`, which calls it on each hidden preactivation. `lambda a: a` creates an unnamed identity function; `lambda a: max(0, a)` creates an unnamed ReLU function. Read the first as "a function taking a and returning a". At input −2, they return −2 and 0 respectively (Sources, item 9).
- `labels(...) == xor` compares the complete tuple of four labels with the target tuple. The result is `True` only if all four match. `found_relu += ...` adds that result to the count: `7 + True` gives 8, while `7 + False` gives 7, using the Boolean arithmetic explained in NN01-06. The identity count works the same way.

<!-- run:NN01-09 -->
```python
from itertools import product

corners = ((0, 0), (0, 1), (1, 0), (1, 1))
xor = (0, 1, 1, 0)
values = (-2, -1, 0, 1, 2)


def labels(hidden_fn, params):
    w11, w12, w21, w22, b1, b2, v1, v2, c = params
    out = []
    for x1, x2 in corners:
        h1 = hidden_fn(w11 * x1 + w12 * x2 + b1)
        h2 = hidden_fn(w21 * x1 + w22 * x2 + b2)
        out.append(1 if v1 * h1 + v2 * h2 + c - 0.5 >= 0 else 0)
    return tuple(out)


tried = found_identity = found_relu = 0
for params in product(values, repeat=9):
    tried += 1
    found_identity += labels(lambda a: a, params) == xor
    found_relu += labels(lambda a: max(0, a), params) == xor
print("networks tried:", tried)
print("compute XOR with no activation:", found_identity)
print("compute XOR with ReLU:", found_relu)
```

<!-- out:NN01-09 -->
```text
networks tried: 1953125
compute XOR with no activation: 0
compute XOR with ReLU: 894
```

Nearly two million two-layer networks with no activation were tried, and none computes XOR. With ReLU between the layers, 894 networks of the same grid do. How to notice the mistake in real code: an activation was left out, or was applied in the wrong place, and the model trains but behaves like a linear model. The repair: after writing a network, list its layers and check that every pair of affine layers has a nonlinearity between them.

**Why a researcher cares.** This is the reason every Transformer block has a nonlinearity in its feed-forward part. The main tutorial makes the same argument with the same scalar example in [Chapter 3, section 3.2](../../../tutorial/03_neural_networks_from_zero.md#32-why-we-need-the-non-linear-activation), and builds the ReLU XOR network in [section 3.4](../../../tutorial/03_neural_networks_from_zero.md#34-a-network--layers-stacked). The habit to keep is the separation of three questions that the original text names: what the class can represent (shown here by construction), whether training finds a good member (chapter 03 runs it and records the result in [EXPERIMENT_REPORT.md](EXPERIMENT_REPORT.md)), and whether that member works on new data (chapter 07). A claim such as "the model cannot learn X" is unclear until you say which of the three you tested. The picture of points moving in a hidden plane is also the working picture of representation research: people plot hidden values and ask whether a single linear readout can separate a property. Such a readout is called a linear probe.

## The laboratory uses smooth hidden features

Our trainable lab uses **hyperbolic tangent**, `tanh(a)=(e^a−e^(−a))/(e^a+e^(−a))`. It maps real inputs into (−1,1), is zero at zero, and approaches ±1 for large signed inputs. As a preview of chapter 02, its graph has no sharp corners: its local rates of change vary continuously. This makes introductory derivative checks easier than checking across the ReLU corner at zero.

There are h hidden neurons, each seeing all d input features:

```text
a_j = b_j + Σ_{k=1}^d W_(j,k) x_k
h_j = tanh(a_j), j=1,...,h
z = c + Σ_{j=1}^h v_j h_j.
```

W is the h-by-d array of input weights. b contains h hidden biases; v contains h output weights; c is one output bias. A **dense** layer connects each of its neurons to every input component. A **hidden layer** produces intermediate values rather than the final reported prediction. Here h is also used as a width symbol; `h_j` denotes an activation, whose subscript and context distinguish it.

The scalar output z is called a **logit**. Convert it to a number between zero and one using the **sigmoid** `p=1/(1+e^(−z))`. For z=0, p=1/2. Positive z gives p>1/2; negative z gives p<1/2. Our classification rule predicts one when p≥1/2. Calling p a probability describes the model's intended interpretation; it does not establish that it is calibrated to real-world frequencies.

Parameter count is hd+h+h+1: input weights, hidden biases, output weights, output bias. For d=2,h=4 this is 8+4+4+1=17. Inputs and targets are data; intermediate activations are computed values; none adds a trainable parameter just by being stored during evaluation.

### Step by step: the laboratory uses smooth hidden features

This part slows down tanh and the sigmoid (each computed by hand from its formula), the three equations of the laboratory network with their indices, a hand-chosen tanh network that computes XOR with every number shown, and the parameter count.

**Say it aloud.**

- `tanh` is said "tanch", or "tan h", or in full "hyperbolic tangent". `tanh(a)` is "tanch of a".
- `e^a` is "e to the a". `e^(−a)` is "e to the minus a". e is the constant 2.71828… of lesson 014.
- `tanh(a)=(e^a−e^(−a))/(e^a+e^(−a))` is "tanch of a equals e to the a minus e to the minus a, over e to the a plus e to the minus a."
- `a_j = b_j + Σ_{k=1}^d W_(j,k) x_k` is "a sub j equals b sub j plus the sum over k from one to d of W j k times x sub k": "the preactivation of hidden unit j is its bias plus its own weighted sum of all the inputs." The first index of W names the hidden unit that receives. The second names the input that sends.
- `z = c + Σ_{j=1}^h v_j h_j` is "z equals c plus the sum over j from one to h of v sub j times h sub j": "the logit is the output bias plus a weighted sum of the hidden values."
- `p=1/(1+e^(−z))` is "p equals one over one plus e to the minus z." The function is the **sigmoid**, written σ and said "sigma". "Logit" is said "LOW-jit".
- Do not say "p is the probability that the answer is one" as a fact about the world. Say "the model assigns probability p to class one".

**How to think about it.**

1. What kind of object is tanh? A function from one real number to one real number. Its outputs lie strictly between −1 and 1.
2. Why strictly between? The numerator `e^a−e^(−a)` is always smaller in size than the denominator `e^a+e^(−a)`, because both exponentials are positive: subtracting a positive number gives less than adding it.
3. How does it compare with ReLU? Both are nonlinear. ReLU has a corner at 0 and no upper limit. tanh has no corner and flattens on both sides. The flattening is called **saturation**.
4. What is the sigmoid for? It turns the logit, which can be any real number, into a number between 0 and 1. It does not change which side of the threshold an input is on: `p≥1/2` exactly when `z≥0` (shown by hand below).
5. What are the shapes? With d inputs and h hidden units: W has h rows and d columns, b has h entries, v has h entries, c is one number.
6. What is a symbol clash to watch? The letter h is the number of hidden units and `h_j` is a hidden value. The subscript tells them apart. Also b here is the list of hidden biases, and the single neuron of the first section used b for its one bias.
7. What is it not saying? That tanh is better than ReLU. It was chosen for this laboratory because its slope exists everywhere, which makes the derivative checks of chapter 02 clean.

**By hand, every step.**

Task A: `tanh(0.5)` from the formula. Python gives `e^0.5≈1.648721` and `e^(−0.5)≈0.606531`, rounded to six decimal places. The symbol `≈` marks an approximation. For this hand check, first use those rounded exponentials.

1. Approximate numerator: `1.648721−0.606531=1.042190`.
2. Approximate denominator: `1.648721+0.606531=2.255252`.
3. Divide: `1.042190/2.255252≈0.462117`, rounded to six decimal places.
4. Using the unrounded exponentials also gives `tanh(0.5)≈0.462117` to six decimal places. We checked both routes; rounding intermediate values need not preserve the last displayed digit in other calculations.
5. Check by a different route: `e^(−0.5)=1/e^0.5` exactly; using the rounded denominator gives `1/1.648721≈0.606531`. And tanh is an odd function: exchanging a for −a exchanges the two exponentials, which flips the sign of the numerator and leaves the denominator. So `tanh(−0.5)=−tanh(0.5)≈−0.462117`.

In the same way, `e^1.5≈4.481689` and `e^(−1.5)≈0.223130`. Subtracting and adding these rounded values gives an approximate numerator `4.258559` and denominator `4.704819`. Their quotient gives `tanh(1.5)≈0.905148`, and oddness gives `tanh(−1.5)≈−0.905148`, to six decimal places.

Task B: the sigmoid at three logits. The nonzero logits are those of Task C below. Keep their unrounded values through each calculation; the displayed approximations have six decimal places unless more are shown.

1. `z=0`: `e^(−0)=e^0=1`. `p=1/(1+1)=1/2`.
2. `z=8tanh(0.5)−2.7≈0.996937258080`: `e^(−z)≈0.369008`, then `1+e^(−z)≈1.369008`, then `p=1/(1+e^(−z))≈0.730456`.
3. `z=4(tanh(1.5)−tanh(0.5))−2.7≈−0.927875614461`: `e^(−z)≈2.529131`, then `1+e^(−z)≈3.529131`, then `p≈0.283356`. If you first round z to exactly `−0.927876`, its exponential is instead `e^0.927876≈2.529132`. That last-digit difference comes from rounding the input first.
4. Why `p≥1/2` exactly when `z≥0`: `p≥1/2` means `1/(1+e^(−z))≥1/2`. Both sides are positive, so take reciprocals and reverse the inequality: `1+e^(−z)≤2`. Subtract 1: `e^(−z)≤1`. The exponential is at most 1 exactly when its exponent is at most 0: `−z≤0`. Multiply by −1 and reverse: `z≥0`. Each step can be read backwards, so the two statements are equivalent.

Task C: a tanh network for XOR with hand-chosen parameters. Take `d=2` inputs and `h=2` hidden units.

```text
W = [[1, 1],        b = (−0.5, −1.5)        v = (4, −4)        c = −2.7
     [1, 1]]
```

The idea behind the choice, before any arithmetic. Both hidden units look at the sum `s=x₁+x₂`, which is 0, 1 or 2. Unit 1 has `a₁=s−0.5`: negative only when no input is on, so `h₁` says "at least one input is on". Unit 2 has `a₂=s−1.5`: positive only when both are on, so `h₂` says "both inputs are on". The output takes `h₁` minus `h₂`: "at least one, but not both". That is XOR.

Row `x=(0,1)`, every step:

1. `a₁=b₁+W_(1,1)x₁+W_(1,2)x₂=−0.5+1·0+1·1=0.5`.
2. `a₂=b₂+W_(2,1)x₁+W_(2,2)x₂=−1.5+1·0+1·1=−0.5`.
3. `h₁=tanh(0.5)≈0.462117` (Task A). Retain the unrounded value in later operations.
4. `h₂=tanh(−0.5)=−h₁≈−0.462117` (oddness).
5. First output product: `v₁h₁=4tanh(0.5)≈1.848469`. Multiplying the displayed six-decimal input instead gives exactly `4·0.462117=1.848468`.
6. Second output product: `v₂h₂=(−4)(−h₁)=4tanh(0.5)≈1.848469`.
7. Logit: `z=c+v₁h₁+v₂h₂=−2.7+8tanh(0.5)≈0.996937`. Each approximation is rounded to six decimal places from the unrounded expression. Adding the rounded products instead gives `−2.7+1.848469+1.848469=0.996938`.
8. `p≈0.730456` (Task B). `p≥1/2`, so the prediction is 1. The target is 1.

All four rows, with hidden values, logits and probabilities rounded to six decimal places for display only:

| x | a₁ = s − 0.5 | a₂ = s − 1.5 | h₁ = tanh(a₁) | h₂ = tanh(a₂) | z = 4h₁ − 4h₂ − 2.7 | p = σ(z) | label | target |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| (0, 0) | −0.5 | −1.5 | −0.462117 | −0.905148 | −0.927876 | 0.283356 | 0 | 0 |
| (0, 1) | 0.5 | −0.5 | 0.462117 | −0.462117 | 0.996937 | 0.730456 | 1 | 1 |
| (1, 0) | 0.5 | −0.5 | 0.462117 | −0.462117 | 0.996937 | 0.730456 | 1 | 1 |
| (1, 1) | 1.5 | 0.5 | 0.905148 | 0.462117 | −0.927876 | 0.283356 | 0 | 0 |

Check row `(0,0)`: the products are `−4tanh(0.5)≈−1.848469` and `4tanh(1.5)≈3.620593`. Their unrounded sum minus 2.7 gives `z=4(tanh(1.5)−tanh(0.5))−2.7≈−0.927876`, agreeing with the table. Adding the displayed products gives `−1.848469+3.620593−2.7=−0.927876` too; here the two routes happen to round alike. All four labels equal the XOR targets. The probabilities are not near 0 and 1: this network is right, and not confident. Practice problem 6 shows what multiplying v and c does to that.

Task D: the parameter count, by listing.

1. Input weights: one per (hidden unit, input) pair, `h·d`. Here `2·2=4`: `W_(1,1), W_(1,2), W_(2,1), W_(2,2)`.
2. Hidden biases: one per hidden unit, h. Here 2.
3. Output weights: one per hidden unit, h. Here 2.
4. Output bias: 1.
5. Total: `hd+h+h+1=4+2+2+1=9`.
6. The laboratory's default is `d=2`, `h=4`: `8+4+4+1=17`, as the original text says.
7. What is not counted: the inputs, the targets, and the computed values `a_j, h_j, z, p`. They are not adjusted by training.

**In Python, line by line.** Plain Python with the `math` module. The function `tanh_by_formula` follows Task A, and the forward function follows the three equations with explicit loops over j and k. It mirrors the `forward` method in [from_scratch/network.py](from_scratch/network.py), which stores the same numbers in one flat list in the order: input weights (hidden unit by hidden unit), hidden biases, output weights, output bias.

<!-- run:NN01-10 -->
```python
import math


def tanh_by_formula(a):
    up, down = math.exp(a), math.exp(-a)
    return (up - down) / (up + down)


for a in (0.5, 1.5):
    print(f"a = {a}: e^a = {math.exp(a):.6f}  e^-a = {math.exp(-a):.6f}  "
          f"formula = {tanh_by_formula(a):.6f}  math.tanh = {math.tanh(a):.6f}")


def sigmoid(z):
    return 1.0 / (1.0 + math.exp(-z))


W = [[1.0, 1.0], [1.0, 1.0]]
b = [-0.5, -1.5]
v = [4.0, -4.0]
c = -2.7


def forward(x):
    hidden = []
    for j in range(len(b)):
        a_j = b[j]
        for k in range(len(x)):
            a_j += W[j][k] * x[k]
        hidden.append(math.tanh(a_j))
    z = c
    for j in range(len(v)):
        z += v[j] * hidden[j]
    return hidden, z, sigmoid(z)


print("x        h1         h2         z          p         label target")
for x, target in (((0, 0), 0), ((0, 1), 1), ((1, 0), 1), ((1, 1), 0)):
    hidden, z, p = forward(x)
    print(x, f"{hidden[0]:10.6f} {hidden[1]:10.6f} {z:10.6f} {p:9.6f} {int(p >= 0.5):5d} {target:6d}")

d, h = 2, 2
print("parameters:", h * d, "+", h, "+", h, "+ 1 =", h * d + h + h + 1)
print("flat list in the laboratory's order:", [w for row in W for w in row] + b + v + [c])
```

<!-- out:NN01-10 -->
```text
a = 0.5: e^a = 1.648721  e^-a = 0.606531  formula = 0.462117  math.tanh = 0.462117
a = 1.5: e^a = 4.481689  e^-a = 0.223130  formula = 0.905148  math.tanh = 0.905148
x        h1         h2         z          p         label target
(0, 0)  -0.462117  -0.905148  -0.927876  0.283356     0      0
(0, 1)   0.462117  -0.462117   0.996937  0.730456     1      1
(1, 0)   0.462117  -0.462117   0.996937  0.730456     1      1
(1, 1)   0.905148   0.462117  -0.927876  0.283356     0      0
parameters: 4 + 2 + 2 + 1 = 9
flat list in the laboratory's order: [1.0, 1.0, 1.0, 1.0, -0.5, -1.5, 4.0, -4.0, -2.7]
```

- `math.exp(a)` is `e^a`. `tanh_by_formula` computes the two exponentials once, names them `up` and `down`, and returns the quotient. The printed table compares it with the library function `math.tanh`: equal to six decimals.
- `sigmoid(z)` is the formula `1/(1+e^(−z))`. (Chapter 02 replaces it with a form that is safe for very negative z.)
- `W`, `b`, `v`, `c` are the nine parameters. `W` is a list of two rows.
- In `forward`, `a_j = b[j]` starts the preactivation of hidden unit j at its bias. The inner loop adds one product `W[j][k] * x[k]` per input. `a_j += ...` means "a j becomes a j plus ...".
- `hidden.append(math.tanh(a_j))` stores `h_j`. After the outer loop, `hidden` is `[h₁, h₂]`.
- `z = c` starts the logit at the output bias, and the loop adds `v_j h_j` for each hidden unit.
- The function returns three things: the hidden values, the logit and the probability. The caller unpacks them with `hidden, z, p = forward(x)`.
- The table printed by the last loop is the hand table of Task C, digit for digit.
- The last line builds the flat parameter list `[1, 1, 1, 1, −0.5, −1.5, 4, −4, −2.7]`. `[w for row in W for w in row]` reads W row by row.

**Picture.** Two pictures. In the first, look at the left panel: tanh in solid blue, ReLU dashed for comparison. The four dots are the four preactivations that occur in Task C. The curve is steep near 0 and flat far from 0, and it never reaches the dotted lines at ±1. Then the right panel: the sigmoid, with the three logits of Task B marked. The dashed horizontal line is the threshold `p=1/2`, crossed exactly at `z=0`. Conclude: tanh is a smooth, bounded bend, and the sigmoid converts the sign of z into the side of 1/2.

![Left: the graph of tanh with the values at −1.5, −0.5, 0.5, 1.5 marked. Right: the graph of the sigmoid with the logits −0.928, 0 and 0.997 marked and the threshold p=1/2 drawn](../../figures/NN01_tanh_sigmoid.png)

In the second picture, look at the right panel: the four examples at their tanh hidden coordinates from the table of Task C. This time the two triangles (target 1) have landed on one point, `(0.462,−0.462)`, while the two circles lie on the line `h₁−h₂≈0.443031`. The merged triangle is off that line, at `h₁−h₂≈0.924234`. Dividing the output-boundary equation by 4 gives `h₁−h₂=0.675`, between these two values. The black line is the output neuron's boundary `4h₁−4h₂−2.7=0`. Conclude: a different hidden layer moves the points differently (ReLU merged the circles, this one merges the triangles), and in both cases one line then suffices. There is not one "right" representation.

![Left: the XOR corners in the input plane. Right: the same examples in the plane of the two tanh features, where (0,1) and (1,0) coincide and the line 4h₁−4h₂−2.7=0 separates them from the two circles](../../figures/NN01_xor_hidden_tanh.png)

**Common mistake.** Computing tanh or the sigmoid from the textbook formula for a large argument. The formula is correct mathematics, and the floating-point evaluation of `e^a` overflows.

<!-- run:NN01-11 -->
```python
import math


def tanh_by_formula(a):
    up, down = math.exp(a), math.exp(-a)
    return (up - down) / (up + down)


for a in (20.0, 710.0):
    try:
        print("formula at", a, "=", tanh_by_formula(a))
    except OverflowError as e:
        print("formula at", a, "raises", type(e).__name__, ":", e)
    print("math.tanh at", a, "=", math.tanh(a))

try:
    print(1.0 / (1.0 + math.exp(-(-710.0))))
except OverflowError as e:
    print("sigmoid formula at z = -710 raises", type(e).__name__, ":", e)
```

<!-- out:NN01-11 -->
```text
formula at 20.0 = 1.0
math.tanh at 20.0 = 1.0
formula at 710.0 raises OverflowError : math range error
math.tanh at 710.0 = 1.0
sigmoid formula at z = -710 raises OverflowError : math range error
```

At `a=20` both routes print 1.0: the true value is below 1 by about `2e^(−40)`, which is smaller than the spacing of floating-point numbers near 1. That is saturation in the stored number, not an error. At `a=710`, `e^710` is larger than the largest float, and Python raises `OverflowError`. The library function `math.tanh` returns 1.0 without trouble. How to notice it: an `OverflowError`, or `inf` and `nan` in NumPy. The repair: use the library function, or an algebraically equal form that only exponentiates non-positive numbers. Chapter 02's section on floating point does this for the sigmoid and the loss.

**Why a researcher cares.** The three equations of this section are the whole model of the laboratory, and [from_scratch/network.py](from_scratch/network.py) implements them in its `forward` method with the same loops as the snippet above. The main tutorial lists tanh and the sigmoid beside ReLU and GELU in the table of [Chapter 3, section 3.1](../../../tutorial/03_neural_networks_from_zero.md#31-the-neuron-a-weighted-vote). Saturation matters in research. Where tanh is flat, a small change of the preactivation changes the output very little, and chapter 02 shows that the training signal through that unit is then small too. Reading a logit correctly matters as well. Language models output logits, and the step from logits to probabilities (a sigmoid for two classes, a softmax for many) is where calibration, temperature and the loss are defined. A reported "probability" is a statement about the model's output, and whether it matches real frequencies is a separate measurement.

## Python forward experiment

Predict the table before running this hand-designed ReLU network. `for x1,x2 in ...` obtains each pair and assigns its two components to the two names. The `max` function returns the larger supplied value. No parameter updates occur in this block.

```python
for x1, x2 in ((0, 0), (0, 1), (1, 0), (1, 1)):
    h1 = max(0, x1 - x2)
    h2 = max(0, x2 - x1)
    prediction = h1 + h2
    print(x1, x2, h1, h2, prediction)
```

Expect rows `0 0 0 0 0`, `0 1 0 1 1`, `1 0 1 0 1`, `1 1 0 0 0`. Explain aloud how each hidden feature separates the inputs. Try (2,0): the output becomes two, showing why a binary truth-table construction must not be described as a probability model over arbitrary real inputs.

### Step by step: the Python forward experiment

This part walks through the original block line by line, then writes the tanh network of the last section three times (plain Python, NumPy, `torch`) and prints the three outputs side by side.

**Say it aloud.**

- `for x1, x2 in ((0, 0), (0, 1), (1, 0), (1, 1)):` is "for x one, x two in the four pairs": "take each pair in turn and give its two entries the names x1 and x2."
- `h1 = max(0, x1 - x2)` is "h one becomes the max of zero and x one minus x two."
- `X @ W.T + b` is "X at W transpose, plus b": "every row of X goes through every hidden unit's weighted sum, then each unit's bias is added."
- "Shape four by two" for an array with 4 rows and 2 columns. Always say rows first.
- `torch.tensor(...)` is "torch dot tensor". A tensor is `torch`'s array type.

**How to think about it.**

1. What does the program compute? The forward pass of a fixed network on four inputs. No parameter changes.
2. What do I predict before running? The table of Task A in the section on nonlinear features: rows `0 0 0 0 0`, `0 1 0 1 1`, `1 0 1 0 1`, `1 1 0 0 0`.
3. What is one row of output? The two inputs, the two hidden values, the prediction.
4. When the same model is written in three libraries, what should agree? Every intermediate value, not only the final answer. If hidden values disagree beyond the stated tolerance while final outputs agree, investigate the hidden calculation: even one error can be hidden by the output. Here a single bug that adds the same δ to both hidden values leaves the logit unchanged: `4(h₁+δ)−4(h₂+δ)−2.7=4h₁−4h₂−2.7`, because `4δ−4δ=0`.
5. How close is "agree"? Plain Python floats and NumPy's default floats are both 64-bit, so they should agree to about 15 or 16 significant digits. `torch` uses 32-bit floats unless told otherwise, which agree to about 7 digits.

**By hand, every step.** Trace the original block for the pair `(0,1)`, writing the value of every name after each line.

1. The `for` line assigns `x1=0`, `x2=1`.
2. `h1 = max(0, x1 - x2)`: first `x1 - x2 = 0−1 = −1`, then `max(0, −1)=0`. Now `h1=0`.
3. `h2 = max(0, x2 - x1)`: first `x2 - x1 = 1−0 = 1`, then `max(0, 1)=1`. Now `h2=1`.
4. `prediction = h1 + h2`: `0+1=1`. Now `prediction=1`.
5. `print(x1, x2, h1, h2, prediction)` writes `0 1 0 1 1`.
6. The loop returns to its first line with the next pair, `(1,0)`, and the names are overwritten.

The suggested extra input `(2,0)`: `h1=max(0,2−0)=2`, `h2=max(0,0−2)=0`, prediction 2. The output 2 is outside the interval from 0 to 1.

Now the batched form used by NumPy and `torch`, by hand, for the tanh network. Stack the four inputs as the rows of an array X with 4 rows and 2 columns. The hidden preactivations for all four inputs at once are `X @ W.T + b`, an array with 4 rows (one per input) and 2 columns (one per hidden unit).

1. `W.T` is W with rows and columns exchanged. Entry (k, j) of `W.T` is `W_(j,k)`.
2. Entry (i, j) of `X @ W.T` is row i of X dotted with column j of `W.T`, which is row j of W: `Σ_k X_(i,k) W_(j,k)`. That is the weighted sum of hidden unit j for input i.
3. For input row `i=2`, which is `(0,1)`, and hidden unit `j=1`: `0·1+1·1=1`. Add `b₁=−0.5`: `0.5`. This is `a₁` from Task C of the last section.
4. Adding b, a list of 2 numbers, to an array with 4 rows and 2 columns adds `b₁` to every entry of column 1 and `b₂` to every entry of column 2. This rule is called **broadcasting**.
5. The logit for all four inputs is `H @ v + c`: each row of hidden values dotted with v, plus c. The result has 4 entries.

**In Python, line by line.** First the original block as a runnable snippet, with the extra input added.

<!-- run:NN01-12 -->
```python
for x1, x2 in ((0, 0), (0, 1), (1, 0), (1, 1), (2, 0)):
    h1 = max(0, x1 - x2)
    h2 = max(0, x2 - x1)
    prediction = h1 + h2
    print(x1, x2, h1, h2, prediction)
```

<!-- out:NN01-12 -->
```text
0 0 0 0 0
0 1 0 1 1
1 0 1 0 1
1 1 0 0 0
2 0 2 0 2
```

The first four rows are the predicted table. The fifth row is the input `(2,0)` with output 2.

Now the same tanh network three times. The plain Python version is the reference: it is the hand calculation with loops. The NumPy version does all four inputs in one expression. The `torch` version does the same with tensors, here in 64-bit floats so that it can be compared digit by digit.

<!-- run:NN01-13 -->
```python
import math

import numpy as np
import torch

W = [[1.0, 1.0], [1.0, 1.0]]
b = [-0.5, -1.5]
v = [4.0, -4.0]
c = -2.7
inputs = [[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0]]

# 1. plain Python: one input at a time, explicit loops
plain = []
for x in inputs:
    hidden = [math.tanh(b[j] + sum(W[j][k] * x[k] for k in range(2))) for j in range(2)]
    z = c + sum(v[j] * hidden[j] for j in range(2))
    plain.append((hidden[0], hidden[1], z, 1.0 / (1.0 + math.exp(-z))))

# 2. NumPy: all four inputs at once
X = np.array(inputs)
W_np, b_np, v_np = np.array(W), np.array(b), np.array(v)
A_np = X @ W_np.T + b_np
H_np = np.tanh(A_np)
z_np = H_np @ v_np + c
p_np = 1.0 / (1.0 + np.exp(-z_np))
print("NumPy shapes: X", X.shape, " A", A_np.shape, " H", H_np.shape, " z", z_np.shape)

# 3. torch: the same expressions on tensors, in 64-bit floats
X_t = torch.tensor(inputs, dtype=torch.float64)
W_t = torch.tensor(W, dtype=torch.float64)
b_t = torch.tensor(b, dtype=torch.float64)
v_t = torch.tensor(v, dtype=torch.float64)
H_t = torch.tanh(X_t @ W_t.T + b_t)
z_t = H_t @ v_t + c
p_t = torch.sigmoid(z_t)
print("torch shapes: X", tuple(X_t.shape), " H", tuple(H_t.shape), " z", tuple(z_t.shape), " dtype", z_t.dtype)

print()
print("input   quantity  plain Python       NumPy              torch")
for i, x in enumerate(inputs):
    rows = (("h1", plain[i][0], H_np[i, 0], H_t[i, 0].item()),
            ("h2", plain[i][1], H_np[i, 1], H_t[i, 1].item()),
            ("z", plain[i][2], z_np[i], z_t[i].item()),
            ("p", plain[i][3], p_np[i], p_t[i].item()))
    for name, a, n, t in rows:
        print(f"{int(x[0])} {int(x[1])}     {name:8s}  {a: .12f}    {n: .12f}    {t: .12f}")

worst_np = max(abs(plain[i][q] - arr[i]) for i in range(4)
               for q, arr in ((0, H_np[:, 0]), (1, H_np[:, 1]), (2, z_np), (3, p_np)))
worst_t = max(abs(plain[i][q] - arr[i].item()) for i in range(4)
              for q, arr in ((0, H_t[:, 0]), (1, H_t[:, 1]), (2, z_t), (3, p_t)))
print()
print("largest |plain - NumPy| below 1e-12:", worst_np < 1e-12, "  largest |plain - torch| below 1e-12:", worst_t < 1e-12)
```

<!-- out:NN01-13 -->
```text
NumPy shapes: X (4, 2)  A (4, 2)  H (4, 2)  z (4,)
torch shapes: X (4, 2)  H (4, 2)  z (4,)  dtype torch.float64

input   quantity  plain Python       NumPy              torch
0 0     h1        -0.462117157260    -0.462117157260    -0.462117157260
0 0     h2        -0.905148253645    -0.905148253645    -0.905148253645
0 0     z         -0.927875614461    -0.927875614461    -0.927875614461
0 0     p          0.283355904959     0.283355904959     0.283355904959
0 1     h1         0.462117157260     0.462117157260     0.462117157260
0 1     h2        -0.462117157260    -0.462117157260    -0.462117157260
0 1     z          0.996937258080     0.996937258080     0.996937258080
0 1     p          0.730455981049     0.730455981049     0.730455981049
1 0     h1         0.462117157260     0.462117157260     0.462117157260
1 0     h2        -0.462117157260    -0.462117157260    -0.462117157260
1 0     z          0.996937258080     0.996937258080     0.996937258080
1 0     p          0.730455981049     0.730455981049     0.730455981049
1 1     h1         0.905148253645     0.905148253645     0.905148253645
1 1     h2         0.462117157260     0.462117157260     0.462117157260
1 1     z         -0.927875614461    -0.927875614461    -0.927875614461
1 1     p          0.283355904959     0.283355904959     0.283355904959

largest |plain - NumPy| below 1e-12: True   largest |plain - torch| below 1e-12: True
```

- The first block is the reference. The comprehension for `hidden` runs j over the two hidden units; inside it, `sum(W[j][k] * x[k] for k in range(2))` is the weighted sum. `plain` ends as a list of four tuples `(h₁, h₂, z, p)`.
- `X = np.array(inputs)` has shape `(4, 2)`: four inputs, two features each. Say: "X has shape four by two."
- `A_np = X @ W_np.T + b_np` is the batched preactivation derived by hand above. Its shape is `(4, 2)`: one row per input, one column per hidden unit. `b_np` has shape `(2,)` and is broadcast across the four rows.
- `H_np = np.tanh(A_np)` applies tanh to each of the eight entries.
- `z_np = H_np @ v_np + c` has shape `(4,)`: one logit per input.
- `torch.tensor(inputs, dtype=torch.float64)` makes a 64-bit tensor. The following lines are the NumPy lines with `torch` in place of `np`. `torch.sigmoid` is the library's sigmoid.
- `.item()` turns a tensor with one entry into a plain Python float, so that it can be formatted.
- The table has four quantities for each of the four inputs, each printed to 12 decimals in three columns. Read along a row: the three columns agree in every printed digit.
- In `H_np[:, 0]`, the colon selects every row, and 0 selects the first hidden column. Read it as "the first hidden value for every input". `H_np[:, 1]` selects the second hidden column. Each selected column has shape `(4,)` (Sources, item 11).
- In the `worst_np` generator, `i` selects an input row. For that row, `(q, arr)` takes four pairs: `(0, H_np[:, 0])` for h₁, `(1, H_np[:, 1])` for h₂, `(2, z_np)` for z, and `(3, p_np)` for p. Since `plain[i]` stores `(h₁, h₂, z, p)`, `plain[i][q]` and `arr[i]` select the same quantity from the two implementations.
- `abs(plain[i][q] - arr[i])` produces one absolute difference. The inner loop visits all four quantities for one input before the outer loop advances to the next input: four inputs times four quantities gives 16 differences. `max` keeps the largest. `worst_t` repeats those comparisons for tensors, with `.item()` converting each selected tensor value to a Python float.
- The last line tests the largest difference from the reference over all 16 numbers, for each library. Both are below `1e-12`. A 64-bit float carries 15 to 16 significant digits, and two libraries may differ in the last one, because they may compute tanh with different internal steps. So the honest test is "equal to within a stated small tolerance", not "equal".

**Picture.** The numbers in the columns `h1` and `h2` of the table above are the coordinates of the four points in the right panel of the tanh hidden-plane picture in the previous section. Find the row for input `0 1` in the table, read `h1≈0.462` and `h2≈−0.462`, and locate that triangle in the picture.

**Common mistake.** Two slips that return numbers and no error.

<!-- run:NN01-14 -->
```python
import numpy as np
import torch

inputs = [[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0]]
X = np.array(inputs)
b = np.array([-0.5, -1.5])

W_sym = np.array([[1.0, 1.0], [1.0, 1.0]])
print("symmetric W, with and without the transpose agree:",
      np.array_equal(X @ W_sym.T + b, X @ W_sym + b))

W_test = np.array([[1.0, 2.0], [3.0, 4.0]])
print("correct  X @ W.T + b, input (0, 1):", (X @ W_test.T + b)[1])
print("wrong    X @ W   + b, input (0, 1):", (X @ W_test + b)[1])
print("by hand, input (0, 1): a1 = 1*0 + 2*1 - 0.5 =", 1 * 0 + 2 * 1 - 0.5, "  a2 = 3*0 + 4*1 - 1.5 =", 3 * 0 + 4 * 1 - 1.5)

z64 = torch.tanh(torch.tensor(inputs, dtype=torch.float64) @ torch.tensor(W_sym).T + torch.tensor(b)) \
    @ torch.tensor([4.0, -4.0], dtype=torch.float64) - 2.7
x32 = torch.tensor(inputs)
print("default dtype of torch.tensor(list of floats):", x32.dtype)
z32 = torch.tanh(x32 @ torch.tensor(W_sym, dtype=torch.float32).T + torch.tensor(b, dtype=torch.float32)) \
    @ torch.tensor([4.0, -4.0]) - 2.7
for i in range(4):
    diff = abs(z64[i].item() - z32[i].item())
    print(f"z float64 {z64[i].item(): .12f}   z float32 {z32[i].item(): .6f}   "
          f"difference below 1e-6: {diff < 1e-6}   below 1e-12: {diff < 1e-12}")
```

<!-- out:NN01-14 -->
```text
symmetric W, with and without the transpose agree: True
correct  X @ W.T + b, input (0, 1): [1.5 2.5]
wrong    X @ W   + b, input (0, 1): [2.5 2.5]
by hand, input (0, 1): a1 = 1*0 + 2*1 - 0.5 = 1.5   a2 = 3*0 + 4*1 - 1.5 = 2.5
default dtype of torch.tensor(list of floats): torch.float32
z float64 -0.927875614461   z float32 -0.927876   difference below 1e-6: True   below 1e-12: False
z float64  0.996937258080   z float32  0.996937   difference below 1e-6: True   below 1e-12: False
z float64  0.996937258080   z float32  0.996937   difference below 1e-6: True   below 1e-12: False
z float64 -0.927875614461   z float32 -0.927876   difference below 1e-6: True   below 1e-12: False
```

The first slip is a missing transpose. With the symmetric W of the XOR network the wrong expression gives the right numbers, so the test passes and the bug survives. With a W whose entries are all different, the wrong expression gives `[2.5, 2.5]` for the input `(0,1)` where the hand calculation gives `1.5` and `2.5`. How to notice it: test a forward pass with weights that are all different and an input whose entries are all different, and compare one row with a hand calculation. The second slip is the data type. `torch.tensor` on a list of Python floats makes 32-bit floats, and the logits then agree with the 64-bit ones to six decimals and not to twelve. That is the expected precision of 32-bit arithmetic, not a bug, and it must be known before two implementations are compared "digit by digit". The repair when comparing: pass `dtype=torch.float64`.

**Why a researcher cares.** Reimplementing a small model in a second library and comparing every intermediate value is how implementations are verified in practice. The main tutorial does exactly this at full size: [Chapter 15, section 15.12](../../../tutorial/15_backprop_by_hand.md#1512-the-proof-our-gradients-equal-pytorch-autograds) compares a hand-written Transformer with `torch`, parameter by parameter, and reports differences near `1e-16`. The layout convention used here, weights stored as (output units) by (input features) and applied as `X @ W.T`, is the one `torch.nn.Linear` documents, and [NN Foundations 1, section 1](../../../tutorial/00_nn_foundations_1_from_neuron_to_deep_mlp.md#1-representation-what-a-network-can-express) states it for the main tutorial. The file `code/00_neural_net_numpy.py` uses the other convention: its line 24 creates `W1` with shape (inputs, outputs) "because we compute x @ W". Both are correct. Mixing them is the missing-transpose bug above, and with a square weight array no shape error will warn you.

## Mental model

A network is a composition of parameterized functions. Hidden units create intermediate measurements from which later units form predictions. Training changes those functions using an objective; it does not attach semantic truth to every hidden coordinate. The “feature detector” picture is useful when tested, but a feature may be distributed over many units or change under an equivalent reparameterization.

### Step by step: equivalent parameter choices

**How to think about it.** An **equivalent reparameterization** changes the parameters while preserving the complete input-to-output function. In the tanh network above, exchange the two rows of W and the two hidden biases. This exchanges the hidden values: the new pair is `(h₂,h₁)`. Exchange the output weights too, from `(4,−4)` to `(−4,4)`, and keep c fixed. The new logit is `−4h₂+4h₁−2.7=4h₁−4h₂−2.7`, the original logit for every input, by commutativity of addition. Applying the same sigmoid preserves the probability too. Thus a numbered hidden coordinate can hold a different feature without changing the network's output. By contrast, multiplying an affine classifier's weights and bias by a positive number preserves its labels but changes its scores.

**Say it aloud.** "Exchange the hidden units and exchange their output weights. Each weighted contribution is still present, so the logit and probability stay the same." This is equality of the mathematical functions; floating-point evaluation can still differ through rounding if the addition order changes.

## Speaking the language

Read `a_j=Σ_k W_(j,k)x_k+b_j` as “the preactivation of hidden unit j is the sum over input components of weight j k times input k, plus its bias.” Name the index ranges and dimensions. Distinguish parameter, hyperparameter, preactivation, activation, logit, prediction, target, loss, forward pass, and update.

## Translation practice

“Each hidden neuron sees both inputs” means W has two columns, one per input, and h rows, one per hidden unit. “Train the model” means choose an update procedure for W,b,v,c using data and loss. Repair “adding layers always adds expressive power”: repeated affine layers still compose to an affine map. Repair “the model learned XOR because my hand weights work”: hand weights prove representability, while a recorded optimization run is different evidence.

## Exercises

1. For w=(−2,3), x=(4,1), b=2, compute preactivation and ReLU activation.
2. Build an OR classifier for binary inputs using an affine threshold at zero. Check all four rows.
3. Explain the contradiction proving an affine threshold cannot represent XOR. Identify exactly where the target constraints disagree.
4. A dense d=3,h=5 network with one scalar output has how many parameters? Break down the count.
5. Compose `h=−2x+5` and `z=4h+3`. Does this create a nonlinear function?
6. Compute the two hand-designed ReLU features at x=(−1,2). Explain why their sum is not a binary probability.
7. Read the hidden-layer equation aloud and map W_(2,1), b₂, v₂, and c to their roles.

## Worked solutions

1. `a=−8+3+2=−3`; ReLU output zero.
2. Weights one and one, bias −1/2. Scores −1/2,1/2,1/2,3/2 produce labels 0,1,1,1.
3. The positive-target constraints require `w₁+w₂+2b≥0`; the negative-target constraints require the same quantity strictly negative. A quantity cannot satisfy both, regardless of how parameters are selected.
4. `3×5+5+5+1=26`: fifteen input weights, five hidden biases, five output weights, one output bias.
5. `z=4(−2x+5)+3=−8x+23`, still affine.
6. Features zero and three, sum three. The construction describes |x₁−x₂| beyond the binary domain, not a bounded probability.
7. W_(2,1) weights input one in hidden unit two; b₂ offsets that unit before tanh; v₂ weights its activation in the output logit; c offsets the output logit. Training may change these parameters; evaluating an example computes activations from them.

## Checkpoint

Explain a neural network without using the word “brain.” Calculate an unfamiliar unit's output, identify every parameter in a two-layer network, and distinguish a proof of representation from evidence of successful training. Then continue to [gradients and backpropagation](02_gradients_and_backpropagation.md).

[Research index](README.md) · [Main course](../../COURSE_MAP.md)

## Thinking like a researcher

### Questions to ask every time

When you meet a neuron, a layer or a small network, ask these in order.

1. What are the inputs, and what are the parameters? Which numbers come from data, and which belong to the model?
2. What are the shapes? How many inputs d, how many hidden units h, how many outputs? How many parameters in total, counted by listing?
3. What is computed, stage by stage? Products, sums, bias, activation. Can I do one example by hand?
4. Where is the nonlinearity? Between which affine maps? What happens if I remove it?
5. For a classifier: what is the decision rule, including the tie? Where is the boundary? Which way does the weight vector point?
6. Is a failure one of representation, of optimization, or of generalization? What evidence separates them?
7. What was chosen by hand, what was trained, and what was selected by looking at results?
8. Does a second implementation give the same intermediate values, to a stated tolerance, on a test with no symmetry?

### Where this lives in real systems

Each pointer below was opened and checked on 2026-12-08.

- The single neuron, with other numbers: [tutorial Chapter 3, section 3.1](../../../tutorial/03_neural_networks_from_zero.md#31-the-neuron-a-weighted-vote). A smaller-step version of one prediction and one update: [NN1A](../../../tutorial/00_nn_foundations_1a_prediction_and_update.md).
- A layer of neurons as one matrix product: `code/00_neural_net_numpy.py`, line 39 (`z1 = X @ W1 + b1`) and line 40 (`h = np.maximum(0, z1)`).
- The XOR limit and the ReLU construction: [tutorial Chapter 3, section 3.4](../../../tutorial/03_neural_networks_from_zero.md#34-a-network--layers-stacked) and [NN Foundations 1, section 1.1](../../../tutorial/00_nn_foundations_1_from_neuron_to_deep_mlp.md#perceptron), with its code item `perceptron` at line 50 of `code/nn/nn1.py`.
- The laboratory network of this part: [from_scratch/network.py](from_scratch/network.py). Its `forward` method is the three equations of the section on smooth hidden features. Its training results are in [EXPERIMENT_REPORT.md](EXPERIMENT_REPORT.md): a trained network with four hidden units reaches probabilities near 0.0003, 0.9995, 0.9993, 0.0008 on the four XOR rows, far more confident than the hand-chosen network here.
- The dot product and perpendicularity, treated in full later in the main course: [lesson 022](../../lessons/03_linear_algebra/022_dot_products_norms_and_projections.md).
- What comes next: how a machine finds parameters such as the ones chosen by hand here. [Chapter 02](02_gradients_and_backpropagation.md) computes the gradient of a network of this shape by hand, and the calculus behind it is in [lesson 039](../../lessons/05_calculus/039_derivatives_as_local_linear_maps.md) and [lesson 046](../../lessons/05_calculus/046_multivariable_chain_rule_and_reverse_mode.md).

### A small investigation

Question: how fragile is the hand-chosen tanh XOR network? If one of its nine parameters is moved and the other eight are held, how far can it move before some label becomes wrong?

Prediction, written before running: the output bias `c` is the most fragile parameter, because it shifts all four logits at once and the logits are only about 0.93 and 1.0 away from zero. The hidden parameters should tolerate more, because tanh compresses changes.

Method: for each parameter and each direction, add or subtract 0.01, 0.02, … up to 20.00, and record the first change at which the four labels are no longer `0,1,1,0`.

Criterion, decided before running: the most fragile parameter is the one with the smallest recorded change. The prediction is confirmed if that parameter is `c`, and refuted otherwise.

<!-- run:NN01-15 -->
```python
import math

base = [1.0, 1.0, 1.0, 1.0, -0.5, -1.5, 4.0, -4.0, -2.7]
names = ["W11", "W12", "W21", "W22", "b1", "b2", "v1", "v2", "c"]
corners = ((0, 0), (0, 1), (1, 0), (1, 1))
xor = (0, 1, 1, 0)


def labels(p):
    out = []
    for x1, x2 in corners:
        h1 = math.tanh(p[4] + p[0] * x1 + p[1] * x2)
        h2 = math.tanh(p[5] + p[2] * x1 + p[3] * x2)
        out.append(1 if p[8] + p[6] * h1 + p[7] * h2 >= 0 else 0)
    return tuple(out)


def first_failure(i, direction):
    for n in range(1, 2001):
        p = list(base)
        p[i] += direction * n / 100
        if labels(p) != xor:
            return n / 100
    return None


print("labels at the hand-chosen parameters:", labels(base))
print("name  first failure going down   first failure going up")
for i, name in enumerate(names):
    print(f"{name:4s}  {str(first_failure(i, -1)):>10s}                 {str(first_failure(i, +1)):>10s}")
```

<!-- out:NN01-15 -->
```text
labels at the hand-chosen parameters: (0, 1, 1, 0)
name  first failure going down   first failure going up
W11         0.29                       None
W12         0.29                       None
W21         0.27                       0.29
W22         0.27                       0.29
b1          0.29                       0.27
b2          0.27                       0.29
v1          2.01                       1.03
v2          1.03                       2.01
c            1.0                       0.93
```

Result: the prediction was wrong. The output bias tolerates a change of about 0.93 upward and 1.00 downward, which matches the two logit sizes. The hidden weights and hidden biases fail much sooner, after a change of only 0.27 to 0.29. The output weights tolerate 1.03 in one direction and 2.01 in the other. Raising `W11` or `W12` by as much as 20 never breaks a label (`None`).

Why, after looking again: the hidden preactivations sit at `±0.5`, close to the steep middle of tanh, and the output weights have size 4. A change of 0.28 in a hidden bias moves a hidden value by roughly 0.2, and the output weight multiplies that by 4, which is about 0.9: enough to cancel a logit of 0.93. The reasoning "tanh compresses changes" holds in the flat parts of tanh, and this network works in the steep part. The quantity that predicts fragility is the product of the slope of tanh and the output weight, which is the derivative that chapter 02 computes.

What would have changed the conclusion: the criterion compared smallest changes, and `c` would have won only if its tolerance were below 0.27. A different network for the same table (larger hidden weights, so that tanh saturates) could reverse the ranking. The result is about this parameter setting, not about XOR networks in general.

### Say it in one minute

"A neuron multiplies each input by a weight, adds the products, adds a bias, and applies an activation function. In two input dimensions, thresholding a score with nonzero weights gives a straight-line boundary; the weight vector is perpendicular to that line and the bias slides it. One such line cannot separate XOR, because the two diagonal pairs of corners have the same score sum, and XOR asks for one sum to be negative and the other not. A hidden layer with a nonlinearity fixes this by moving the points: two ReLU features send the two zero-target corners to the same place, and then one line is enough. Without the nonlinearity, two affine layers collapse into one, and nothing is gained. The laboratory's network uses tanh hidden units and a sigmoid on the output logit; with two inputs and h hidden units it has 2h plus h plus h plus 1 parameters. Hand-chosen weights prove that the network can represent XOR. They do not show that training finds such weights. That is a separate experiment."

## More practice, fully worked

**Problem 1 (by hand, routine).** A neuron has `w=(−1,2)`, `b=0.5` and ReLU. Compute the preactivation and the output for `x=(3,1)` and for `x=(1,2)`. Then give the decision boundary as a line `x₂=m·x₁+q`, and say on which side the origin lies.

Solution.

1. `x=(3,1)`: products `(−1)·3=−3` and `2·1=2`. Sum `−3+2=−1`. Add the bias: `−1+0.5=−0.5`. ReLU: `max(0,−0.5)=0`.
2. `x=(1,2)`: products `(−1)·1=−1` and `2·2=4`. Sum 3. Add the bias: `3.5`. ReLU: `3.5`.
3. Boundary: `−x₁+2x₂+0.5=0`. Add `x₁` to both sides: `2x₂+0.5=x₁`. Subtract 0.5: `2x₂=x₁−0.5`. Divide by 2: `x₂=(1/2)x₁−1/4`.
4. Check with the general formula: slope `−w₁/w₂=−(−1)/2=1/2`; intercept `−b/w₂=−0.5/2=−1/4`. Agreed.
5. The origin: `a(0,0)=0.5≥0`. The origin is on the side that predicts one.
6. Check a point on the line: `x₁=0.5` gives `x₂=0`. Score: `−0.5+0+0.5=0`. On the boundary.

**Problem 2 (by hand, design).** Find weights and a bias for a neuron with the rule "predict one when `a≥0`" that outputs one only for the input `(1,0)` among the four binary inputs. Derive them from the inequalities.

Solution.

1. Write the four requirements. `(0,0)` target 0: `b<0`. `(0,1)` target 0: `w₂+b<0`. `(1,0)` target 1: `w₁+b≥0`. `(1,1)` target 0: `w₁+w₂+b<0`.
2. Check that they are not contradictory, using the diagonal sums. The pair `(0,0),(1,1)` has sum `w₁+w₂+2b<0`. The pair `(1,0),(0,1)` has one requirement `≥0` and one `<0`, so their sum is not forced to be `≥0`. No contradiction arises.
3. Choose `b=−0.5` (satisfies `b<0`).
4. Need `w₁≥0.5`. Choose `w₁=1`.
5. Need `w₂<0.5` and `w₂<0.5−1=−0.5`. The second is stricter. Choose `w₂=−1`.
6. Check all four scores: `(0,0)`: `−0.5`, label 0. `(0,1)`: `−1−0.5=−1.5`, label 0. `(1,0)`: `1−0.5=0.5`, label 1. `(1,1)`: `1−1−0.5=−0.5`, label 0. Correct.
7. In words: the neuron computes "x one and not x two". The negative weight lets the second input veto the first.

**Problem 3 (find and repair the error).** A solution reads: "The neuron `w=(2,−4)`, `b=4` has the boundary `2x₁−4x₂+4=0`, so `−4x₂=−2x₁−4`, so `x₂=−(1/2)x₁−1`. With `d=3` inputs and `h=4` hidden units the laboratory network has `3·4+4+1=17` parameters." Find both errors.

Solution.

1. First error: the division by −4. From `−4x₂=−2x₁−4`, divide every term by −4: `x₂=(−2/−4)x₁+(−4/−4)=(1/2)x₁+1`. Dividing two negative numbers gives a positive number. The written answer kept the minus signs.
2. Test with a point: the wrong line passes through `(0,−1)`. Score: `2·0−4·(−1)+4=8≠0`. Not on the boundary. The repaired line passes through `(0,1)`: `0−4+4=0`. On the boundary.
3. Check with the general formula: slope `−w₁/w₂=−2/(−4)=1/2`, intercept `−b/w₂=−4/(−4)=1`.
4. Second error: the count leaves out the output weights. The four groups are input weights `hd=12`, hidden biases `h=4`, output weights `h=4`, output bias 1. Total `12+4+4+1=21`.
5. How the errors could have been caught: the first by testing one point in the original equation, the second by listing the groups by name. The number 17 was a coincidence with the count for `d=2,h=4`, which makes the wrong answer look familiar.

**Problem 4 (explain aloud).** Explain to a colleague, in under a minute and without writing, why adding a hidden layer with no activation function does not let a network compute XOR.

Model answer. "A layer with no activation computes weighted sums plus offsets: an affine map. If I feed one affine map into another, I can substitute the first into the second and multiply out. The result is again weighted sums of the original inputs plus one offset. So the two layers together are exactly one affine layer with different numbers. With these two inputs and nonzero combined weights, thresholding the affine score gives a straight-line boundary, which cannot separate XOR; zero combined weights give one label everywhere, which also fails. The proof used one fact: for an affine score, the scores at opposite corners of the square add to the same total on both diagonals. That is still true after any number of affine layers. A nonlinearity such as ReLU breaks that equality, because it flattens some of the values to zero, and that is what makes the hidden layer useful."

Points the answer must contain: the substitution argument, the word affine, the link to the straight-line boundary, and what the nonlinearity changes.

**Problem 5 (coding).** Build XOR from three threshold neurons: an OR neuron and a NAND neuron as the hidden layer, and an AND neuron on their outputs. Each neuron uses the rule "output one when `a≥0`". Print the full table.

Solution. OR: `w=(1,1)`, `b=−0.5` (the original worked solution 2). NAND is "not both": `w=(−1,−1)`, `b=1.5`, which is the AND neuron with every sign reversed, so that its score is `≥0` exactly when AND's is `≤0`. AND: `w=(1,1)`, `b=−1.5`.

<!-- run:NN01-16 -->
```python
def unit(w, b, x):
    a = w[0] * x[0] + w[1] * x[1] + b
    return 1 if a >= 0 else 0


OR = ((1, 1), -0.5)
NAND = ((-1, -1), 1.5)
AND = ((1, 1), -1.5)

print("x1 x2  OR NAND  AND(OR, NAND)  XOR target")
for x, target in (((0, 0), 0), ((0, 1), 1), ((1, 0), 1), ((1, 1), 0)):
    h = (unit(*OR, x), unit(*NAND, x))
    out = unit(*AND, h)
    print(f"{x[0]:2d} {x[1]:2d}  {h[0]:2d} {h[1]:4d}  {out:13d}  {target:10d}")
```

<!-- out:NN01-16 -->
```text
x1 x2  OR NAND  AND(OR, NAND)  XOR target
 0  0   0    1              0           0
 0  1   1    1              1           1
 1  0   1    1              1           1
 1  1   1    0              0           0
```

Walk through it. `unit(w, b, x)` is one threshold neuron. `unit(*OR, x)` unpacks the pair `OR` into `w` and `b`. The hidden pair `h` is `(OR, NAND)`. In the hidden plane the four inputs land on `(0,1)`, `(1,1)`, `(1,1)`, `(1,0)`: the two target-1 inputs coincide at `(1,1)`, and AND picks out exactly that point. The activation here is the threshold itself, a third nonlinearity beside ReLU and tanh. It has slope zero everywhere except at its jump, which is why chapter 02 cannot train it with derivatives and why the laboratory uses tanh.

**Problem 6 (connects to machine learning).** In the hand-chosen tanh network, multiply the output weights and the output bias by a factor k: `v=(4k,−4k)`, `c=−2.7k`. Show that the labels do not change for any `k>0`, and compute the four probabilities for `k=1,2,5,10`. What does this say about training with a loss that rewards confident correct probabilities?

Solution.

1. The new logit is `z'=4k·h₁−4k·h₂−2.7k=k(4h₁−4h₂−2.7)=k·z`. (Common factor k.)
2. For `k>0`, `k·z` has the same sign as z, and it is zero exactly when z is. So the rule "`z≥0`" gives the same labels.
3. The probabilities change, because `σ(kz)` moves away from 1/2 as k grows.

<!-- run:NN01-17 -->
```python
import math

z_values = {}
for x1, x2 in ((0, 0), (0, 1), (1, 0), (1, 1)):
    s = x1 + x2
    z_values[(x1, x2)] = 4 * math.tanh(s - 0.5) - 4 * math.tanh(s - 1.5) - 2.7

for k in (1, 2, 5, 10):
    row = []
    for x, z in z_values.items():
        p = 1.0 / (1.0 + math.exp(-k * z))
        row.append(f"{p:.6f}")
    print("k =", k, " probabilities:", row, " labels:", [int(k * z >= 0) for z in z_values.values()])
```

<!-- out:NN01-17 -->
```text
k = 1  probabilities: ['0.283356', '0.730456', '0.730456', '0.283356']  labels: [0, 1, 1, 0]
k = 2  probabilities: ['0.135199', '0.880152', '0.880152', '0.135199']  labels: [0, 1, 1, 0]
k = 5  probabilities: ['0.009571', '0.993205', '0.993205', '0.009571']  labels: [0, 1, 1, 0]
k = 10  probabilities: ['0.000093', '0.999953', '0.999953', '0.000093']  labels: [0, 1, 1, 0]
```

4. Reading the output: at `k=1` the probabilities are 0.28 and 0.73. At `k=10` they are 0.000093 and 0.999953. The labels are `0,1,1,0` in every row.
5. The connection: accuracy is the same for all four values of k. This snippet chooses k by hand; it does not run training. For these correctly classified rows, increasing k raises the probability assigned to the correct target. Binary cross-entropy, introduced in chapter 02, is minus the natural logarithm of that probability. It therefore decreases along this scaling path when no weight penalty is added. This shows how loss can fall after every label is correct. It does not establish which path a training procedure will follow, or whether it will keep increasing the weights.

**Problem 7 (hard, proof).** Show that a network with two inputs, one ReLU hidden unit and a thresholded affine output cannot compute XOR. That is: there are no `w₁,w₂,b,v,c` such that `z=v·max(0,w₁x₁+w₂x₂+b)+c` satisfies `z<0` at `(0,0)` and `(1,1)` and `z≥0` at `(1,0)` and `(0,1)`.

Solution. Write `a₀₀, a₀₁, a₁₀, a₁₁` for the hidden preactivations at the four corners and `r=max(0,a)` for the hidden values, so `r≥0` and `r≥a` always, and `r=a` whenever `r>0`.

1. The diagonal sums of the preactivations are equal: `a₀₀+a₁₁=b+(w₁+w₂+b)` and `a₁₀+a₀₁=(w₁+b)+(w₂+b)`. Both are `w₁+w₂+2b`. (The fact from the XOR proof.)
2. Case `v=0`: then `z=c` at every corner, so all four corners get the same label. XOR needs two different labels. Impossible.
3. Case `v>0`: `z≥0` means `v·r+c≥0`, that is `r≥−c/v` (divide by the positive v). Call `τ=−c/v`. XOR requires `r₁₀≥τ`, `r₀₁≥τ`, `r₀₀<τ`, `r₁₁<τ`.
4. So `r₁₀>r₀₀≥0` and `r₀₁>r₁₁≥0`. Both `r₁₀` and `r₀₁` are positive, so they equal their preactivations: `r₁₀=a₁₀`, `r₀₁=a₀₁`.
5. Add the two strict inequalities of step 4: `r₁₀+r₀₁>r₀₀+r₁₁`.
6. But `r₀₀+r₁₁≥a₀₀+a₁₁` (because `r≥a`), and `a₀₀+a₁₁=a₁₀+a₀₁` (step 1), and `a₁₀+a₀₁=r₁₀+r₀₁` (step 4). So `r₀₀+r₁₁≥r₁₀+r₀₁`.
7. Steps 5 and 6 contradict each other. Impossible.
8. Case `v<0`: dividing by the negative v reverses the inequality, so `z≥0` means `r≤τ`. XOR requires `r₁₀≤τ`, `r₀₁≤τ`, `r₀₀>τ`, `r₁₁>τ`. ReLU gives `0≤r₁₀≤τ`, so `τ≥0`. Therefore `r₀₀>τ≥0` and `r₁₁>τ≥0`: both are positive. Hence `r₀₀=a₀₀` and `r₁₁=a₁₁`. Also `r₀₀>τ≥r₁₀` and `r₁₁>τ≥r₀₁`; adding gives `r₀₀+r₁₁>r₁₀+r₀₁`. But `r₁₀+r₀₁≥a₁₀+a₀₁=a₀₀+a₁₁=r₀₀+r₁₁`. Contradiction again.
9. All three cases are impossible, so no such parameters exist. One ReLU unit is not enough, and two are (Task B of the section on nonlinear features). The smallest ReLU hidden layer for XOR in this architecture has exactly two units.

Where each fact was used: equal diagonal sums in steps 6 and 8, `r≥a` in the same steps, `r=a` when `r>0` in steps 4 and 8, and the sign of v to turn the output rule into a threshold on r.

## Notebook

The companion notebook is the workbench for this chapter: [pqNN01_neurons_and_representations.ipynb](../../../notebooks/prereq_steps/pqNN01_neurons_and_representations.ipynb) (its source of truth is the paired file `pqNN01_neurons_and_representations.py` in the same folder). It follows the chapter's order: one neuron by hand, the decision boundary with its weight vector, the grid of parameter changes, the XOR search, the two hidden-plane pictures and the forward pass in plain Python and NumPy. Each code cell is preceded by a "Say it aloud" line and a "Predict first" prompt and followed by "What to notice". Values marked `# <- edit me` are meant to be changed: the weights and bias of the neuron, the output weights of the tanh network, and the hidden weights whose picture is redrawn live. It ends with five "Try it" exercises with worked answer cells. The notebook uses only the standard library, NumPy and Matplotlib, so the `torch` comparison stays in this chapter's snippet NN01-13.

## Sources

Accessed 2026-12-08. The original source-check record is `runs/prereq_steps_20261208/NN01_sources_checked.md`. The first disposition (local/historical artifact omitted) records that repair's checks. The second disposition (local/historical artifact omitted) records the new checks and supporting quotes for items 9–11 below.

**Primary sources**

1. D. E. Rumelhart, G. E. Hinton and R. J. Williams, "Learning representations by back-propagating errors", Nature 323, 533–536 (9 October 1986). Copy opened: <https://www.cs.toronto.edu/~hinton/absps/naturebp.pdf> (pages 533 and 534 read). States that hidden units "come to represent important features of the task domain", defines a unit's total input as a weighted sum of the outputs of the units connected to it (its equation 1), treats the bias as a weight on an input that is always 1, and uses the output function `1/(1+e^(−x))` (its equation 2). Used in: the neuron section, the sections on hidden features and on the sigmoid. Note: that paper's units all use the logistic function; the tanh hidden units here are this laboratory's choice.
2. Python Software Foundation, "math — Mathematical functions", Python 3.13 documentation, <https://docs.python.org/3.13/library/math.html>. `math.tanh` returns the hyperbolic tangent, `math.exp` returns e raised to the power x, and results that overflow raise `OverflowError` (the page's example is `exp(1000.0)`). Used in: snippets NN01-10 and NN01-11.
3. Python Software Foundation, "Built-in Functions", Python 3.13 documentation, <https://docs.python.org/3.13/library/functions.html>. `max` returns the largest of its arguments; `zip` stops at the shortest iterable unless `strict=True`, which raises `ValueError`. The behaviour was also confirmed by running snippet NN01-03 on Python 3.13.5. Used in: the neuron section.
4. Python Software Foundation, "Floating-Point Arithmetic: Issues and Limitations", Python 3.13 tutorial, <https://docs.python.org/3.13/tutorial/floatingpoint.html>. Floats are binary fractions with 53 bits of precision on most machines, so decimals such as 0.1 are approximated. Used in: the tie at `a=0` (snippet NN01-07).
5. NumPy Developers, "numpy.matmul", NumPy v2.5 manual, <https://numpy.org/doc/stable/reference/generated/numpy.matmul.html>, and "numpy.tanh", <https://numpy.org/doc/stable/reference/generated/numpy.tanh.html>. The `@` operator is shorthand for `np.matmul`; one-dimensional arguments are promoted and the added axis removed; `np.tanh` is elementwise. Used in: snippets NN01-02, NN01-08, NN01-13.
6. PyTorch Contributors, "Linear", PyTorch 2.15 documentation, <https://docs.pytorch.org/docs/2.15/generated/torch.nn.Linear.html>, and "torch.Tensor", <https://docs.pytorch.org/docs/2.15/tensors.html>. `Linear` applies an affine transformation `y = xAᵀ + b` with weight of shape (out_features, in_features); the default floating dtype is typically `torch.float32`. Used in: the Python forward experiment (snippets NN01-13 and NN01-14).

7. scikit-learn developers, "Cross-validation: evaluating estimator performance", <https://scikit-learn.org/stable/modules/cross_validation.html> (opened 2026-12-08). Distinguishes parameter fitting on training data, hyperparameter selection using validation data, and final test evaluation. Used in the forward-evaluation section's common mistake.
8. scikit-learn developers, "Nearest Neighbors", section 1.6.2, <https://scikit-learn.org/stable/modules/neighbors.html#nearest-neighbors-classification> (opened 2026-12-08). Describes classification by votes among stored neighbors; with one neighbor the closest example supplies the label. Used as the counterexample to requiring an affine output layer.
9. Python Software Foundation, "More Control Flow Tools", Python 3.13 tutorial, section 4.9.6, <https://docs.python.org/3.13/tutorial/controlflow.html#lambda-expressions> (opened 2026-12-08). Defines lambda expressions and shows passing a function as an argument. Used in the explanation of NN01-09.
10. Python Software Foundation, "Built-in Types", Python 3.13 documentation, Boolean Type, <https://docs.python.org/3.13/library/stdtypes.html#boolean-type-bool> (opened 2026-12-08). Describes Boolean values behaving as 0 and 1 in numeric contexts; it recommends explicit `int()` conversion in new code. Used to explain the existing counters in NN01-06 and NN01-09.
11. NumPy Developers, "Indexing on ndarrays", NumPy v2.5 manual, <https://numpy.org/doc/2.5/user/basics.indexing.html> (opened 2026-12-08). Defines zero-based indexing and selecting every index of an axis with `:`. Used in the explanation of the intermediate-value comparisons in NN01-13.

**Secondary sources to expand with**

- Stanford CS231n notes, "Neural Networks Part 1: Setting up the Architecture", <https://cs231n.github.io/neural-networks-1/> (opened). A neuron as a dot product plus bias followed by an activation, with a comparison of sigmoid, tanh and ReLU and their practical drawbacks.
- Wikipedia, "Perceptrons (book)", <https://en.wikipedia.org/wiki/Perceptrons_(book)> (opened). The history around Minsky and Papert's 1969 book. The page warns that the common story "the book proved a single neuron cannot do XOR and stopped the field" is a simplification; read it for that nuance, and treat the encyclopedia page as a pointer, not as a primary source.
- The main tutorial of this repository: [Chapter 3](../../../tutorial/03_neural_networks_from_zero.md) for the same ideas at tutorial pace with a trained NumPy network, and [NN Foundations 1](../../../tutorial/00_nn_foundations_1_from_neuron_to_deep_mlp.md) for the perceptron update rule, universal approximation and depth versus width.
- [Lesson 022](../../lessons/03_linear_algebra/022_dot_products_norms_and_projections.md) of this course, for the dot product, orthogonality and distance from a line in any dimension.

**Unverified**

- I. Goodfellow, Y. Bengio and A. Courville, "Deep Learning" (MIT Press, 2016), chapter 6, <https://www.deeplearningbook.org/contents/mlp.html>. The page did not return readable text on 2026-12-08, so nothing in this chapter relies on it. It is commonly recommended for a worked XOR example; check that yourself.
- M. Minsky and S. Papert, "Perceptrons" (MIT Press, 1969). The book itself was not opened. The XOR impossibility proof in this chapter is the self-contained argument given in the original text and does not depend on it.
- The publisher's page for source 1, <https://www.nature.com/articles/323533a0>, redirected to a login page and was not read.
