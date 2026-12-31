# 03 Building testing and training a neural network

<!-- steps-layer: 2026-12-08 -->

This chapter has a step-by-step layer added on 2026-12-08. The original text is unchanged. After each section there is a "Step by step" part that slows the section down: how to say each formula and each line of code aloud, which questions to ask, the arithmetic by hand with one operation per step, the same thing in Python explained line by line, and a picture. The layer builds a training loop one line at a time and prints every parameter and every gradient after each line. It then writes the tests that a careful researcher runs before trusting a network, as real `assert` statements, and shows each test catching a bug that was planted on purpose. Every snippet is complete: it runs alone in an empty folder. The snippets re-type the small parts of the companion code that they need and say which file they mirror. Run every snippet yourself, and predict its output before you run it.

How to run the commands of this chapter in this repository: the original text writes `uv run --offline python research/...`. In this checkout the same files are run from the repository root as `.venv/bin/python -B prereq/research/neural_networks/from_scratch/test_network.py` (checked on 2026-12-08: `Ran 8 tests`, `OK`). The option `-B` tells Python not to write cache files beside the source.

## Prerequisites

Complete the two preceding chapters and use the course's Python 3.14 environment. The implementation uses lists, loops, functions, and a small class. The explanations below introduce how these appear in the lab; the full Python track will teach the language independently. No GPU, external framework, dataset download, credentials, or installed package is needed.

**A correction to the text above.** The standard-library claim describes the original list implementation. The added snippets also import NumPy and PyTorch, and the notebook imports NumPy and Matplotlib. Use this repository's `.venv/bin/python` for the layer: this repair was checked with Python 3.13.5, NumPy 2.5.4, PyTorch 2.15.0+cpu and Matplotlib 3.11.2 on 2026-12-08. No GPU is needed.

## Learning goals

Trace equations through the code, inspect parameter and gradient storage, run meaningful correctness tests, train the model under a specified protocol, distinguish types of failure, and demonstrate that a checkpoint resumes the same computation. Interpret the result within the experiment's actual scope.

## Read the implementation in mathematical order

[network.py](from_scratch/network.py) contains the numerical model. `XOR` is a tuple of four `(input,target)` examples. Each input is a pair of floats. A `def` block defines a reusable function; indented statements form its body. `return` supplies a result to its caller. A `class` groups data with methods that operate on it. `Network` stores three fields: input width, hidden width, and a parameter list.

`@dataclass` asks the standard library to generate routine field-initialization behavior. The method `__post_init__` validates dimensions and values after construction and copies the supplied list. A method's `self` parameter refers to the instance being used. `net.forward(x)` calls the method with net as self and x as the explicit input. `@classmethod` instead passes the class itself as `cls`; `Network.initialize(...)` uses this factory method to construct and return a new network instance. These conventions organize the implementation; the mathematical function remains the weighted sums and activations from chapter 01.

The flat parameter list uses this layout for input width d and hidden width h:

| Position range | Contents | Number |
| --- | --- | --- |
| 0 through dh−1 | W in hidden-neuron order, W_(j,k) at `j*d+k` with zero-based indices | dh |
| dh through dh+h−1 | Hidden biases b | h |
| dh+h through dh+2h−1 | Output weights v | h |
| dh+2h | Output bias c | 1 |

For d=2,h=4, W occupies positions 0–7, b positions 8–11, v positions 12–15, c position 16. Python `p[-1]` selects the last element. For the single-input hand example from chapter 02, `Network(1, 1, [0, 0, 3, 0])` stores `[W,b,v,c]`. With x=2,y=1 its forward values are h=0,z=0, its gradient list is `[−3,−1.5,0,−0.5]`, and rate 0.1 gives `[0.3,0.15,3,0.05]`. Trace each index before generalizing to a wider layer. This ordering is part of the implementation contract: a gradient in a different order could have correct numbers but update the wrong parameters.

`forward` checks input width, computes each a_j in an explicit loop, applies tanh, and then forms z. It returns both hidden values and z so differentiation can reuse the activations. `loss_and_gradients` creates zero accumulators, traverses all examples, forms δ and each hidden signal, adds parameter contributions, and divides loss and gradients by the example count. Read each update beside the corresponding row of chapter 02's gradient table.

`step` computes the entire gradient before replacing the parameter list. A **list comprehension**, such as `[p-rate*g for p,g in zip(parameters,gradient)]`, constructs the updated list. `zip` supplies corresponding pairs. Lengths agree because the validated parameter count and gradient allocation share the same layout. No parameter is updated early while another derivative still depends on its old value.

### Step by step: read the implementation in mathematical order

This part slows down four things: the flat parameter list and its index formulas, the forward pass, the gradient, and the update. It ends with the complete training loop, written one line at a time, with the parameter and gradient lists printed after every line.

Words used below, each defined once:

- A **parameter** is a number that training is allowed to change. This network has four groups of parameters: the input weights `W`, the hidden biases `b`, the output weights `v`, and the output bias `c`.
- A **gradient** is the list of partial derivatives of the loss, one per parameter, in the same order as the parameters (chapter 02).
- The **state** of a training run is every stored number that the next line of the program will read. It includes parameters, gradients, temporary values, inputs and settings needed by later operations. The two lists printed below are only part of that state.
- A **cache** is a value that the forward pass stores so that the backward pass can use it again without computing it a second time. The hand loop below keeps `a`, `h` and `z`; the wider network returns the hidden values `h_j` and the logit `z`.

#### The parameter layout

**Say it aloud.** The original table gives four index formulas. Read each one two ways.

- `W_(j,k)` is stored at position `j*d+k`. Symbol by symbol: "W sub j k is at position j times d plus k." By meaning: "skip j complete rows of d weights each, then move k places into the next row."
- `b_j` is stored at position `d*h+j`: "d times h, plus j." By meaning: "skip all d times h input weights, then move j places."
- `v_j` is stored at position `d*h+h+j`: "skip the input weights and the h hidden biases, then move j places."
- `c` is stored at position `d*h+2*h`, which is also the last position, written `p[-1]` in Python and read "p at minus one" or "the last element of p".
- Say "position" or "index" for the place in the list. Do not say "the seventh weight" for position 7: positions start at zero, so position 7 is the eighth number.
- The letter `h` has two meanings in this chapter and the original text uses both: the hidden width (a whole number, as in `d*h`) and a hidden value `h_j=tanh(a_j)` (a real number). The subscript tells them apart. When the code needs both, it calls the values `hidden_values`.

**How to think about it.**

1. What kind of object is the parameter list? One Python `list` of floats. Its length is `d*h + 2*h + 1`.
2. Why one flat list and not four separate tables? Because the update `p - rate*g` then treats every parameter in the same way, and a checkpoint is one list. The price is that you must know which position holds what.
3. What is fixed and what varies? The layout is fixed when the network is created. The numbers in the list change at every update. The layout never changes during training.
4. What would break it? A gradient list in a different order. The numbers would be correct derivatives, attached to the wrong parameters. Nothing would raise an error.
5. What is the smallest example? `d=1`, `h=1`: four parameters `[W, b, v, c]`.
6. What is it not saying? The layout says nothing about the values. It is only an address book.

**By hand, every step.** The task: find the layout for `d=2`, `h=4`, and locate `W_(3,1)`.

1. Count the input weights: each of the `h=4` hidden neurons has `d=2` weights. `4·2=8`. (One weight per pair of hidden neuron and input.)
2. Count the hidden biases: one per hidden neuron, so 4.
3. Count the output weights: one per hidden neuron, so 4.
4. Count the output bias: 1.
5. Add: `8+4=12`, `12+4=16`, `16+1=17`. The list has 17 numbers.
6. The first group starts at position 0 and has 8 numbers, so it fills positions 0 through 7. (A group of n numbers that starts at position s fills positions s through s+n−1.)
7. The second group starts at position 8 and has 4 numbers: positions 8 through 11.
8. The third group starts at position 12 and has 4 numbers: positions 12 through 15.
9. The last group is position 16.
10. Locate `W_(3,1)` with zero-based `j=3`, `k=1`: `j*d+k = 3·2+1 = 7`.
11. Check by a different route: count along the list. Row 0 holds positions 0 and 1, row 1 holds 2 and 3, row 2 holds 4 and 5, row 3 holds 6 and 7. The second entry of row 3 is position 7. The same.
12. Check the total by the formula: `d*h+2*h+1 = 8+8+1 = 17`. The same as step 5.

**In Python, line by line.** The snippet builds the list of names in the layout order with plain loops, for three sizes, and checks the index formulas. It mirrors `parameter_labels` in `from_scratch/gradient_audit.py`.

<!-- run:NN03-01 -->
```python
def layout(d, h):
    names = []
    for j in range(h):
        for k in range(d):
            names.append(f"W[{j},{k}]")
    for j in range(h):
        names.append(f"b[{j}]")
    for j in range(h):
        names.append(f"v[{j}]")
    names.append("c")
    return names


for d, h in ((2, 4), (1, 1), (3, 2)):
    names = layout(d, h)
    print(f"d={d} h={h}: {len(names)} parameters; formula d*h + 2*h + 1 = {d * h + 2 * h + 1}")
    for position, name in enumerate(names):
        print(f"  position {position:2d}  {name}")

d, h, j, k = 2, 4, 3, 1
print("W[3,1] by the formula j*d+k:", j * d + k)
print("b[2] by the formula d*h+j:", d * h + 2)
print("v[0] by the formula d*h+h+j:", d * h + h + 0)
print("c by the formula d*h+2*h:", d * h + 2 * h, " and by p[-1]:", layout(d, h)[-1])
```

<!-- out:NN03-01 -->
```text
d=2 h=4: 17 parameters; formula d*h + 2*h + 1 = 17
  position  0  W[0,0]
  position  1  W[0,1]
  position  2  W[1,0]
  position  3  W[1,1]
  position  4  W[2,0]
  position  5  W[2,1]
  position  6  W[3,0]
  position  7  W[3,1]
  position  8  b[0]
  position  9  b[1]
  position 10  b[2]
  position 11  b[3]
  position 12  v[0]
  position 13  v[1]
  position 14  v[2]
  position 15  v[3]
  position 16  c
d=1 h=1: 4 parameters; formula d*h + 2*h + 1 = 4
  position  0  W[0,0]
  position  1  b[0]
  position  2  v[0]
  position  3  c
d=3 h=2: 11 parameters; formula d*h + 2*h + 1 = 11
  position  0  W[0,0]
  position  1  W[0,1]
  position  2  W[0,2]
  position  3  W[1,0]
  position  4  W[1,1]
  position  5  W[1,2]
  position  6  b[0]
  position  7  b[1]
  position  8  v[0]
  position  9  v[1]
  position 10  c
W[3,1] by the formula j*d+k: 7
b[2] by the formula d*h+j: 10
v[0] by the formula d*h+h+j: 12
c by the formula d*h+2*h: 16  and by p[-1]: c
```

- `def layout(d, h):` defines a function with two inputs. Say: "define layout of d and h."
- `names = []` creates an empty list. After this line `names` holds nothing.
- `for j in range(h):` runs its body once for each `j` in `0, 1, ..., h-1`. Say: "for j in range h."
- `for k in range(d):` is a loop inside a loop. For each `j` it runs through every `k`. The outer index `j` changes slowly and the inner index `k` changes fast. That order is what "hidden-neuron order" means in the original table.
- `names.append(f"W[{j},{k}]")` adds one string to the end of the list. The `f` before the quotation mark makes Python replace `{j}` and `{k}` by their values.
- The two loops that follow add the names of the hidden biases and of the output weights. `names.append("c")` adds the last name.
- `for position, name in enumerate(names):` gives each element together with its position, starting at 0. Say: "for position and name in enumerate of names."
- `{position:2d}` prints a whole number in a field two characters wide, so that the column lines up.
- The four `print` lines at the end evaluate the four formulas for `d=2`, `h=4`. The last one also reads the final element with `[-1]`.

What to notice in the output: the count from the loops equals the formula in all three cases (17, 4 and 11). The case `d=3`, `h=2` is exercise 1 of this chapter: `W` in positions 0–5, `b` in 6–7, `v` in 8–9, `c` at 10.

**Picture.**

![A row of seventeen numbered boxes for d = 2 and h = 4. Boxes 0 to 7 are labelled W[0,0] to W[3,1] and carry diagonal hatching, boxes 8 to 11 are labelled b[0] to b[3] and are dotted, boxes 12 to 15 are labelled v[0] to v[3] and carry crossed hatching, and box 16 is labelled c and is plain. Under each group is its index formula. A second row shows the four boxes W, b, v, c of the smallest network.](../../figures/NN03_parameter_layout.png)

Look first at the top row: it is the flat list for `d=2`, `h=4`, one box per parameter, with the position above each box and the name inside. The four groups differ by colour and also by hatching, so the picture can be read without colour. Under each group is the formula that gives a position from `j` and `k`. The bottom row is the smallest network, `d=1`, `h=1`, which the rest of this part uses. Conclude: every parameter has exactly one address, and the gradient list must use the same addresses.

#### The forward pass, the loss and the gradient of the smallest network

The original text gives one hand example: `Network(1, 1, [0, 0, 3, 0])` with `x=2`, `y=1`. It states the forward values, the gradient list `[−3, −1.5, 0, −0.5]` and the updated list `[0.3, 0.15, 3, 0.05]`. Here is every step.

**Say it aloud.** The formulas come from chapters 01 and 02. For one hidden neuron and one input they are:

```text
a = W x + b          h = tanh(a)          z = v h + c
p = σ(z)             ℓ = −y ln p − (1−y) ln(1−p)
δ = p − y            δ_hidden = δ v (1 − h²)
∂ℓ/∂c = δ      ∂ℓ/∂v = δ h      ∂ℓ/∂b = δ_hidden      ∂ℓ/∂W = δ_hidden x
```

- `a = W x + b`: "a equals W times x plus b." By meaning: "the weighted input of the hidden neuron, before its activation." The name for `a` is the **preactivation**.
- `h = tanh(a)`: "h equals tanch of a" (some people say "tan h of a" or "hyperbolic tangent of a"). By meaning: "squash the preactivation into the interval from −1 to 1."
- `z = v h + c`: "z equals v times h plus c." By meaning: "the output score, called the logit."
- `p = σ(z)`: "p equals sigma of z." By meaning: "turn the score into a probability of class one."
- `δ = p − y`: "delta equals p minus y." By meaning: "how far the probability is above the target; it is also the derivative of the loss with respect to the logit."
- `δ_hidden = δ v (1 − h²)`: "delta hidden equals delta times v times one minus h squared." By meaning: "the derivative of the loss with respect to the hidden preactivation."
- Do not read `∂ℓ/∂W` as "the change in the loss". It is a rate: "the partial derivative of the loss with respect to W", the change in the loss per unit change in `W` when the change is very small and the other parameters are held fixed.

**How to think about it.**

1. What goes in and what comes out? In: one input `x`, one target `y`, four parameters. Out of the forward pass: the cache `h` and the logit `z`. Out of the backward pass: four derivatives.
2. In which order must things be computed? Forward: `a`, then `h`, then `z`, then `p`, then the loss. Backward: the opposite direction, `δ` first, then the derivatives of `c` and `v`, then `δ_hidden`, then the derivatives of `b` and `W`. Each backward quantity needs one that was computed before it.
3. Which numbers does the backward pass reuse? `h` (twice), `p`, `v` and `x`. That is why the forward pass returns `h` and not only `z`.
4. What would break it? Using a parameter value that was already updated when a derivative is computed. All four derivatives must be taken at the same four old values.
5. What is it not saying? A derivative of zero for `v` does not mean that `v` is unimportant. It means that at this point a small change in `v` does not change the loss, because `v` is multiplied by `h=0`.

**By hand, every step.** Parameters `W=0`, `b=0`, `v=3`, `c=0`. Example `x=2`, `y=1`. Learning rate `η=0.1`.

Forward:

1. `a = W·x + b = 0·2 + 0 = 0`. (Definition of the preactivation.)
2. `h = tanh(0) = 0`. (The value of tanh at zero.)
3. `z = v·h + c = 3·0 + 0 = 0`. (Definition of the logit.)
4. `p = σ(0) = 1/(1+e⁰) = 1/(1+1) = 1/2`. (Definition of the sigmoid; `e⁰=1`.)
5. `ℓ = −y ln p − (1−y) ln(1−p) = −1·ln(1/2) − 0·ln(1/2) = ln 2 ≈ 0.693147`. (Definition of the loss with `y=1`; `−ln(1/2)=ln 2`.)

Backward:

6. `δ = p − y = 1/2 − 1 = −1/2`. (Chapter 02: the derivative of this loss with respect to the logit.)
7. `∂ℓ/∂c = δ = −1/2`. (The logit changes at rate one when `c` changes.)
8. `∂ℓ/∂v = δ·h = (−1/2)·0 = 0`. (The logit changes at rate `h` when `v` changes.)
9. `1 − h² = 1 − 0² = 1`. (The derivative of tanh at this point.)
10. `δ_hidden = δ·v·(1−h²) = (−1/2)·3·1 = −3/2`. (Chain rule through `v` and through tanh.)
11. `∂ℓ/∂b = δ_hidden = −3/2`. (The preactivation changes at rate one when `b` changes.)
12. `∂ℓ/∂W = δ_hidden·x = (−3/2)·2 = −3`. (The preactivation changes at rate `x` when `W` changes.)
13. Write the four derivatives in the layout order `[W, b, v, c]`: `[−3, −3/2, 0, −1/2]`. This is the gradient list `[−3, −1.5, 0, −0.5]` of the original text.

Update, each parameter by the rule `new = old − η·derivative`:

14. `W: 0 − 0.1·(−3) = 0 + 0.3 = 0.3`.
15. `b: 0 − 0.1·(−1.5) = 0 + 0.15 = 0.15`.
16. `v: 3 − 0.1·0 = 3`.
17. `c: 0 − 0.1·(−0.5) = 0 + 0.05 = 0.05`.
18. The new list is `[0.3, 0.15, 3, 0.05]`, as the original text says.

Check by a different route (does the loss go down?):

19. New preactivation: `a = 0.3·2 + 0.15 = 0.75`.
20. `h = tanh(0.75) ≈ 0.635149`.
21. `z = 3·tanh(0.75) + 0.05 ≈ 1.955447`.
22. `p = σ(z) ≈ 0.876039`.
23. `ℓ = −ln(p) ≈ 0.132344`. Keep the unrounded `z` and `p` until the final display. The loss fell from 0.693147 to 0.132344. The three negative derivatives increase `W`, `b` and `c`; the zero derivative leaves `v=3` unchanged. Steps 19 to 23 agree with chapter 02's "A complete hand gradient".

#### The training loop, one line at a time

A **training loop** repeats five actions. The names are the ones every framework uses:

1. **Forward**: compute the output from the input and the current parameters, and keep the cache.
2. **Loss**: compare the output with the target and get one number.
3. **Backward**: compute the derivative of that number with respect to every parameter and add it into the gradient list.
4. **Update**: change every parameter by `−rate × its derivative`.
5. **Zero the gradients**: set the gradient list back to zeros, so that the next backward pass starts from nothing.

**How to think about it.** For each of the five lines ask two questions: what does this line read, and what does this line write? A line that writes nothing to the parameters cannot train. A line that writes to the parameters before all derivatives exist is a bug. The snippet below answers both questions by printing the parameter list and the gradient list after every line.

**In Python, line by line.** Plain Python, standard library only. The network is the smallest one, so the printed numbers are the ones computed by hand above. The functions mirror `forward`, `loss_and_gradients` and `step` in `from_scratch/network.py`, written out flat. One difference is deliberate: the companion code creates a new list of zeros inside `loss_and_gradients` at every call, and this snippet keeps one gradient list alive and zeroes it as a separate fifth line, because that is how PyTorch works and it makes the fifth action visible.

<!-- run:NN03-02 -->
```python
import math


def sigmoid(z):
    return 1.0 / (1.0 + math.exp(-z))


x, y = 2.0, 1.0                  # one training example: input and target
params = [0.0, 0.0, 3.0, 0.0]    # layout [W, b, v, c]
grads = [0.0, 0.0, 0.0, 0.0]     # same layout: one slot per parameter
rate = 0.1


def show(label):
    print(f"  {label:<21} params={[round(p, 6) for p in params]}  grads={[round(g, 6) for g in grads]}")


for step in (1, 2):
    print(f"step {step}")
    show("start")

    # line 1: forward
    W, b, v, c = params
    a = W * x + b
    h = math.tanh(a)
    z = v * h + c
    show("1 forward")
    print(f"      cache: a={a:.6f} h={h:.6f} z={z:.6f}")

    # line 2: loss
    p = sigmoid(z)
    loss = -math.log(p) if y == 1.0 else -math.log(1.0 - p)
    show("2 loss")
    print(f"      p={p:.6f} loss={loss:.6f}")

    # line 3: backward
    delta = p - y
    grads[3] += delta
    grads[2] += delta * h
    hidden_delta = delta * v * (1.0 - h * h)
    grads[1] += hidden_delta
    grads[0] += hidden_delta * x
    show("3 backward")
    print(f"      delta={delta:.6f} hidden_delta={hidden_delta:.6f}")

    # line 4: update
    params = [p_old - rate * g for p_old, g in zip(params, grads)]
    show("4 update")

    # line 5: zero the gradients
    grads = [0.0 for _ in grads]
    show("5 zero the gradients")
```

<!-- out:NN03-02 -->
```text
step 1
  start                 params=[0.0, 0.0, 3.0, 0.0]  grads=[0.0, 0.0, 0.0, 0.0]
  1 forward             params=[0.0, 0.0, 3.0, 0.0]  grads=[0.0, 0.0, 0.0, 0.0]
      cache: a=0.000000 h=0.000000 z=0.000000
  2 loss                params=[0.0, 0.0, 3.0, 0.0]  grads=[0.0, 0.0, 0.0, 0.0]
      p=0.500000 loss=0.693147
  3 backward            params=[0.0, 0.0, 3.0, 0.0]  grads=[-3.0, -1.5, 0.0, -0.5]
      delta=-0.500000 hidden_delta=-1.500000
  4 update              params=[0.3, 0.15, 3.0, 0.05]  grads=[-3.0, -1.5, 0.0, -0.5]
  5 zero the gradients  params=[0.3, 0.15, 3.0, 0.05]  grads=[0.0, 0.0, 0.0, 0.0]
step 2
  start                 params=[0.3, 0.15, 3.0, 0.05]  grads=[0.0, 0.0, 0.0, 0.0]
  1 forward             params=[0.3, 0.15, 3.0, 0.05]  grads=[0.0, 0.0, 0.0, 0.0]
      cache: a=0.750000 h=0.635149 z=1.955447
  2 loss                params=[0.3, 0.15, 3.0, 0.05]  grads=[0.0, 0.0, 0.0, 0.0]
      p=0.876039 loss=0.132344
  3 backward            params=[0.3, 0.15, 3.0, 0.05]  grads=[-0.443719, -0.221859, -0.078733, -0.123961]
      delta=-0.123961 hidden_delta=-0.221859
  4 update              params=[0.344372, 0.172186, 3.007873, 0.062396]  grads=[-0.443719, -0.221859, -0.078733, -0.123961]
  5 zero the gradients  params=[0.344372, 0.172186, 3.007873, 0.062396]  grads=[0.0, 0.0, 0.0, 0.0]
```

The walk through the snippet:

- `import math` makes `math.exp`, `math.log` and `math.tanh` available. These are standard-library functions on single floats.
- `def sigmoid(z):` is the plain formula `1/(1+e^(−z))`. The companion code uses a version with two branches that cannot overflow; chapter 04 produces that overflow and repairs it. Here `z` stays small.
- `x, y = 2.0, 1.0` assigns two names at once. Say: "x and y get two point zero and one point zero."
- `params = [0.0, 0.0, 3.0, 0.0]` holds the parameters that training updates. `grads` has one slot for each parameter, at the same position.
- `def show(label):` prints both lists, rounded to six decimals for reading. Rounding happens only in the printout. The stored numbers are not rounded.
- `for step in (1, 2):` runs the five lines twice.
- Line 1, `W, b, v, c = params`, unpacks the list into four names. `a = W * x + b`, `h = math.tanh(a)` and `z = v * h + c` are steps 1 to 3 of the hand calculation. Look at the printout after "1 forward": `params` and `grads` are the same as at the start. **The forward pass leaves the parameter and gradient lists unchanged.** It writes the temporary cache `a`, `h`, `z`.
- Line 2 computes `p` and the loss. The expression `-math.log(p) if y == 1.0 else -math.log(1.0 - p)` is a conditional expression: "minus log p if y equals one, otherwise minus log of one minus p." The parameter and gradient lists remain unchanged; `p` and `loss` are new stored values. Computing the loss does not update the parameters.
- Line 3 is the backward pass. `grads[3] += delta` means `grads[3] = grads[3] + delta`. Say: "add delta into slot three." The four `+=` lines are steps 7, 8, 11 and 12 of the hand calculation. After "3 backward" the gradient list is `[-3.0, -1.5, 0.0, -0.5]`, and `params` is still unchanged. **The backward pass adds to the gradients and leaves the parameters unchanged.** It also computes the temporary derivatives `delta` and `hidden_delta`.
- Line 4 is the update. `[p_old - rate * g for p_old, g in zip(params, grads)]` is a list comprehension. `zip(params, grads)` gives the pairs (parameter, its derivative), position by position. For each pair the expression `p_old - rate * g` is computed, and the results form a new list. Say: "p old minus rate times g, for p old and g in zip of params and grads." Only after the whole new list exists is the name `params` moved to it. So no parameter is changed while another derivative still needs its old value. After "4 update" the parameters are `[0.3, 0.15, 3.0, 0.05]`. The gradients are still there: **the update reads the gradients and writes the parameters.**
- Line 5 replaces the gradient list by zeros. **Zeroing writes only the gradients.**
- Step 2 repeats the five lines from the new parameters. Its cache line shows `a=0.750000 h=0.635149 z=1.955447`, and its loss line shows `p=0.876039 loss=0.132344`: steps 19 to 23 of the hand calculation. Its derivatives for `W`, `b` and `c` are smaller in size (`-0.443719` for `W` where step 1 had `-3.0`). The derivative for `v` instead grows from zero to about `-0.078733`: `h` is now nonzero. The prediction is closer to the target, so `delta` shrinks from `-0.5` to about `-0.123961`.

What each line changes, collected from the code and printout. The table tracks retained results; backward also computes temporary derivatives. Inputs and settings stay fixed:

| Line | Reads | Writes | Parameters change? | Gradients change? |
| --- | --- | --- | --- | --- |
| 1 forward | `x`, parameters | cache `a`, `h`, `z` | no | no |
| 2 loss | `z`, `y` | `p`, `loss` | no | no |
| 3 backward | cache, `p`, `y`, `x`, parameters, gradients | gradients (adds) | no | yes |
| 4 update | parameters, gradients, rate | parameters | yes | no |
| 5 zero the gradients | nothing | gradients (to zero) | no | yes |

**Picture.**

![A table drawn as a grid. Rows are the five lines of the loop: forward, loss, backward, update, zero the gradients. Columns are selected stored quantities: cache, probability p, scalar loss, gradients, parameters. Backward reads p and adds to gradients; it does not read the scalar loss. Each cell says writes, reads or a dash, and the cells that write are shaded and hatched. Under the grid are the numbers of step 1: gradients become minus 3, minus 1.5, 0, minus 0.5 at the backward line and parameters become 0.3, 0.15, 3, 0.05 at the update line.](../../figures/NN03_loop_state_table.png)

Read the picture row by row. Each row is one line of the loop and each column is one stored quantity. Shaded, hatched cells mark the quantities that the line writes; "reads" marks what it uses; a dash means that the line does not touch it. Look first at the column "parameters": exactly one row writes to it, the update. Then look at the column "gradients": two rows write to it, backward (which reads and adds) and zero (which clears). This is the plain-Python loop: backward uses `p`, not the scalar `loss`. PyTorch's later `loss.backward()` instead follows a computation graph attached to a tensor. Conclude: if the parameters do not move, the fault is in the update line or in a zero gradient; if the gradients look wrong at the second step, ask whether the zero line ran.

**In Python, line by line.** The same loop with PyTorch. PyTorch (imported as `torch`) is the library that the main tutorial uses for every model. It does three of the five lines for you: `loss.backward()` computes all derivatives, `opt.step()` applies the update, and `opt.zero_grad()` clears the gradients. The snippet uses the same four numbers, so the printout can be compared line for line with the plain Python one.

<!-- run:NN03-03 -->
```python
import torch

x = torch.tensor(2.0, dtype=torch.float64)
y = torch.tensor(1.0, dtype=torch.float64)
params = torch.tensor([0.0, 0.0, 3.0, 0.0], dtype=torch.float64, requires_grad=True)
opt = torch.optim.SGD([params], lr=0.1)


def show(label):
    grad = None if params.grad is None else [round(g, 6) for g in params.grad.tolist()]
    print(f"  {label:<19} params={[round(p, 6) for p in params.tolist()]}  params.grad={grad}")


for step in (1, 2):
    print(f"step {step}")
    show("start")
    W, b, v, c = params
    z = v * torch.tanh(W * x + b) + c
    show("1 forward")
    loss = torch.nn.functional.binary_cross_entropy_with_logits(z, y)
    show("2 loss")
    print(f"      loss={loss.item():.6f}")
    loss.backward()
    show("3 loss.backward()")
    opt.step()
    show("4 opt.step()")
    opt.zero_grad()
    show("5 opt.zero_grad()")
```

<!-- out:NN03-03 -->
```text
step 1
  start               params=[0.0, 0.0, 3.0, 0.0]  params.grad=None
  1 forward           params=[0.0, 0.0, 3.0, 0.0]  params.grad=None
  2 loss              params=[0.0, 0.0, 3.0, 0.0]  params.grad=None
      loss=0.693147
  3 loss.backward()   params=[0.0, 0.0, 3.0, 0.0]  params.grad=[-3.0, -1.5, -0.0, -0.5]
  4 opt.step()        params=[0.3, 0.15, 3.0, 0.05]  params.grad=[-3.0, -1.5, -0.0, -0.5]
  5 opt.zero_grad()   params=[0.3, 0.15, 3.0, 0.05]  params.grad=None
step 2
  start               params=[0.3, 0.15, 3.0, 0.05]  params.grad=None
  1 forward           params=[0.3, 0.15, 3.0, 0.05]  params.grad=None
  2 loss              params=[0.3, 0.15, 3.0, 0.05]  params.grad=None
      loss=0.132344
  3 loss.backward()   params=[0.3, 0.15, 3.0, 0.05]  params.grad=[-0.443719, -0.221859, -0.078733, -0.123961]
  4 opt.step()        params=[0.344372, 0.172186, 3.007873, 0.062396]  params.grad=[-0.443719, -0.221859, -0.078733, -0.123961]
  5 opt.zero_grad()   params=[0.344372, 0.172186, 3.007873, 0.062396]  params.grad=None
```

- `torch.tensor(2.0, dtype=torch.float64)` makes a **tensor**, PyTorch's array type, that holds one 64-bit float. Python's own `float` is also 64 bits wide, so the two snippets do the same arithmetic. PyTorch's default is 32 bits; chapter 04 measures what that changes.
- `requires_grad=True` tells PyTorch to record every operation that uses `params`, so that it can compute derivatives with respect to `params` later.
- `torch.optim.SGD([params], lr=0.1)` creates an **optimizer**, an object that owns the update rule. SGD stands for stochastic gradient descent. With no other options its rule is `p = p − lr·p.grad`, the same rule as line 4 above.
- `z = v * torch.tanh(W * x + b) + c` is the forward pass. PyTorch stores the cache for you inside the recorded operations.
- `binary_cross_entropy_with_logits(z, y)` computes the loss from the logit directly, in a numerically stable way (the same idea as `binary_loss` in `from_scratch/network.py`).
- `loss.backward()` is line 3. It walks the recorded operations in reverse order and **adds** each derivative into `params.grad`. Before the first call `params.grad` is `None`: no gradient storage exists yet.
- `opt.step()` is line 4. It reads `params.grad` and changes `params` in place.
- `opt.zero_grad()` is line 5. In the installed PyTorch 2.15 its default is `set_to_none=True`: it does not write zeros, it discards the gradient tensors, and the printout shows `None`. The next `backward` creates them again.

What to notice: the numbers agree with the plain Python loop at every line: gradients `[-3.0, -1.5, -0.0, -0.5]`, then parameters `[0.3, 0.15, 3.0, 0.05]`, then loss `0.132344` at step 2. One printed value differs in form: `-0.0` where plain Python printed `0.0`. Floating-point numbers have a positive zero and a negative zero. They compare equal (`-0.0 == 0.0` is `True`). PyTorch computed this entry as a negative number times zero, and that product is negative zero.

**Common mistake.** Two wrong moves in the update, both run for real below. The first puts correct derivatives at wrong positions. The second updates one parameter and then computes the next derivative from the already changed list.

<!-- run:NN03-04 -->
```python
import math

x, y, rate = 2.0, 1.0, 0.1


def loss_of(params):
    W, b, v, c = params
    z = v * math.tanh(W * x + b) + c
    return math.log(1.0 + math.exp(-z))      # the loss for the target y = 1


def gradient_of(params):
    W, b, v, c = params
    h = math.tanh(W * x + b)
    delta = 1.0 / (1.0 + math.exp(-(v * h + c))) - y
    hidden_delta = delta * v * (1.0 - h * h)
    return [hidden_delta * x, hidden_delta, delta * h + 0.0, delta]     # layout [W, b, v, c]


def rounded(values):
    return [round(value, 6) for value in values]


start = [0.0, 0.0, 3.0, 0.0]
gradient = gradient_of(start)
print("gradient in the layout [W, b, v, c]:", rounded(gradient))

right = [p - rate * g for p, g in zip(start, gradient)]
print("correct update:          ", rounded(right), " loss", round(loss_of(start), 6), "->", round(loss_of(right), 6))

wrong_order = list(reversed(gradient))                 # the same four numbers as [c, v, b, W]
wrong = [p - rate * g for p, g in zip(start, wrong_order)]
print("gradient in a wrong order:", rounded(wrong_order))
print("update with wrong order: ", rounded(wrong), " loss", round(loss_of(start), 6), "->", round(loss_of(wrong), 6))

early = list(start)
for index in (0, 1, 2, 3):                             # update one parameter, then differentiate again
    early[index] = early[index] - rate * gradient_of(early)[index]
print("one parameter at a time: ", rounded(early), " loss", round(loss_of(start), 6), "->", round(loss_of(early), 6))
```

<!-- out:NN03-04 -->
```text
gradient in the layout [W, b, v, c]: [-3.0, -1.5, 0.0, -0.5]
correct update:           [0.3, 0.15, 3.0, 0.05]  loss 0.693147 -> 0.132344
gradient in a wrong order: [-0.5, 0.0, -1.5, -3.0]
update with wrong order:  [0.05, 0.0, 3.15, 0.3]  loss 0.693147 -> 0.432566
one parameter at a time:  [0.3, 0.035528, 3.008785, 0.015571]  loss 0.693147 -> 0.166854
```

How to read the result. The correct update moves the loss from 0.693147 to 0.132344. With the same four derivative values attached in the reversed order, the loss moves only to 0.432566: the large derivative `−3` now moves `c`, and `W` receives the small `−0.5`. No error is raised, and the loss still falls, so a loss curve alone would not reveal the bug. The third line of the result updates `W` first and then computes the derivative for `b` from the changed `W`; it ends at a different parameter list `[0.3, 0.035528, 3.008785, 0.015571]` and loss 0.166854. That is a different algorithm from the one the equations describe. How to notice: compare one update with the hand calculation (the test `test_hand_forward_and_loss` in the companion file does this for the forward pass), and run a gradient check that reports the position of the worst entry. The repair: compute the complete gradient list first, in the layout order, and only then build the complete new parameter list, as `step` in `from_scratch/network.py` does. (In `gradient_of`, the `+ 0.0` turns the negative zero into a positive zero so that the printout shows `0.0`.)

**Why a researcher cares.** These five lines are the centre of every training program, at every scale. In this repository the GPT training script has them at `code/03_train_tiny_gpt.py` lines 141 to 144: `opt.zero_grad()`, `loss.backward()`, `torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)`, `opt.step()` (opened and checked on 2026-12-08; the zeroing comes first there, which is equivalent as long as it happens exactly once between two backward calls). When a run misbehaves, the first useful question is the one asked above for each line: what did it read, and what did it write? [Chapter 44, section 44.1](../../../tutorial/44_debugging_training_runs.md) of the main tutorial builds its diagnostic toolkit on observing the whole update. A researcher who cannot say which line changes which numbers has no way to locate a fault, and ends up changing the learning rate until the curve looks better.

## Initialization is part of the experiment

`Network.initialize` creates a local pseudo-random generator with an integer seed. The seed determines a repeatable stream in the tested runtime, without altering the global random generator. Weights are sampled uniformly in an interval scaled by inverse square root of the incoming width; biases start at zero. Input and output weights differ between neurons, breaking the all-zero symmetry that would stall this lab.

This is a modest teaching initialization, not a claim to implement every detail of a named published initialization method. The [Glorot and Bengio paper](https://proceedings.mlr.press/v9/glorot10a.html) studies initialization and signal propagation in deeper networks; its full derivation and controlled recreation belong to the later research stage. This one-hidden-layer example cannot establish conclusions about very deep networks.

Do not try seeds until a successful one appears and report only that run. The reference protocol uses seeds 0,1,2,3,4, hidden width four, learning rate 0.5, and 4000 full-batch updates for each. The dataset and ordering are fixed. These choices and the success criterion—classify all four training cases and mean loss below 0.03—are explicit so failures can be recorded rather than hidden.

### Step by step: initialization is part of the experiment

This part slows down three things: what `Network.initialize` computes, why an all-zero start cannot learn XOR, and why the seed and the list of seeds are fixed before the first run.

Words used below:

- **Initialization** is the choice of the parameter values before the first update.
- A **pseudo-random generator** is a program that produces a long list of numbers that look random but are completely determined by one starting number.
- The **seed** is that starting number. The same seed gives the same list of numbers every time.
- **Uniform on the interval from −1 to 1** means: every number between −1 and 1 can be drawn, and two subintervals of equal length are equally likely.
- A **symmetry** here is a situation in which two hidden neurons hold exactly the same numbers. They then compute the same value, receive the same derivative and stay the same after every update.

**Say it aloud.** The rule in `initialize` for one input weight is

```text
W_(j,k) = u / √d,   with u drawn uniformly from the interval from −1 to 1.
```

- Symbol by symbol: "W sub j k equals u over the square root of d, where u is uniform on minus one to one."
- By meaning: "each input weight is a random number whose size is at most one over the square root of the number of inputs."
- The output weights use `u/√h`, with the hidden width `h` in place of `d`. In both cases the number under the root is the **incoming width**: the number of values that the neuron adds up.
- The biases start at exactly zero. Say "the biases are initialized to zero", not "the biases are random".
- Do not say "the seed is the model". The seed reproduces the starting values. The trained values are in the parameter list (the Translation practice section of this chapter repairs the same sentence).

**How to think about it.**

1. What kind of object does `Network.initialize(2, 4, seed=0)` return? A `Network` instance. Its `.parameters` field holds 17 numbers: 8 random input weights, 4 zeros, 4 random output weights, 1 zero. The simplified standalone `initialize(d, h, seed)` below returns that list directly.
2. What is fixed and what varies? The rule is fixed. The seed selects one list among many. Two runs with the same generator, seed, draw order and tested runtime start from the same list. A seed number alone does not match different generators.
3. Why divide by `√d`? The preactivation is a sum of `d` products. With weights of size at most `1/√d` and inputs of size at most 1, the sum has size at most `d·(1/√d) = √d`. For `d=2` that is about 1.414, and tanh is not yet flat there: `1 − tanh²(1.414) ≈ 0.21`. With weights of size 10, the sum could reach 20, where `1 − tanh²(20)` is about `1.7·10⁻¹⁷` (and a 64-bit float stores `tanh(20)` as exactly 1, so the computed factor is 0), and the gradient through that neuron is lost. So the scale keeps the hidden neurons in the region where their derivative is not tiny. This is a worst-case bound for this small network. It is not the full argument of the Glorot and Bengio paper, which is about the spread of values through many layers.
4. What would break learning? Starting all hidden neurons with the same numbers. The section below proves that all zeros gives a gradient of exactly zero on XOR.
5. What is it not saying? A good initialization does not guarantee that training succeeds. It is one of the conditions of the experiment, and it is recorded like the others.
6. Why five seeds named in advance? If you try seeds until one works and report that one, the reader of your report cannot tell how often the method fails. Naming the seeds before running makes a failure visible.

**By hand, every step.** Task A: the two bounds for `d=2`, `h=4`.

1. Input weights: `1/√d = 1/√2`. `√2 ≈ 1.41421`, so `1/√2 ≈ 0.70711`. Every input weight lies between −0.70711 and 0.70711.
2. Output weights: `1/√h = 1/√4 = 1/2`. Every output weight lies between −0.5 and 0.5.
3. Largest possible size of a hidden preactivation on XOR inputs (each input is 0 or 1, biases are zero): `|a| ≤ |W_(j,0)|·1 + |W_(j,1)|·1 ≤ 2/√2 = √2 ≈ 1.41421`. (Triangle inequality: the size of a sum is at most the sum of the sizes.)
4. Largest possible size of the first logit: `|z| ≤ Σ_j |v_j|·|h_j| ≤ 4·0.5·1 = 2`. (Each `|h_j|` is below 1 because tanh is.)
5. Check with the real draw for seed 0 (next snippet): the largest input weight in size is 0.4871, below 0.7071; the largest output weight in size is 0.4081, below 0.5.

Task B: the gradient at the all-zero start, on the four XOR rows. Let every parameter be 0.

1. For every row and every hidden neuron: `a_j = 0 + 0·x₁ + 0·x₂ = 0`. (All weights and biases are zero.)
2. `h_j = tanh(0) = 0`.
3. `z = c + Σ_j v_j h_j = 0`.
4. `p = σ(0) = 1/2` for every row.
5. `δ = p − y`. The targets are 0, 1, 1, 0, so the four values of δ are `+1/2, −1/2, −1/2, +1/2`.
6. Derivative for `c`: the mean of δ over the rows, `(1/2 − 1/2 − 1/2 + 1/2)/4 = 0`. (This step uses that the data are **balanced**: two rows of each class.)
7. Derivative for `v_j`: the mean of `δ·h_j`. Every `h_j` is 0, so every product is 0. The mean is 0.
8. `δ_hidden = δ·v_j·(1 − h_j²) = δ·0·1 = 0` for every row and every `j`. (Every `v_j` is zero.)
9. Derivative for `b_j`: the mean of `δ_hidden`, which is 0. Derivative for `W_(j,k)`: the mean of `δ_hidden·x_k`, which is 0.
10. All 17 derivatives are 0. The update `p − η·0` leaves every parameter at 0, so the next step is the same calculation. The network never moves. The loss stays at `ln 2`.
11. Where each fact was used: balance of the classes in step 6 only; `h_j = 0` in step 7; `v_j = 0` in step 8. With unbalanced data step 6 gives a nonzero derivative, so `c` moves, but steps 7 to 9 are unchanged: `W`, `b` and `v` stay at zero for ever. (Problem 7 at the end of this chapter runs that case.)

**In Python, line by line.** First the draw itself. The snippet mirrors `Network.initialize` in `from_scratch/network.py`.

<!-- run:NN03-05 -->
```python
import math
import random


def initialize(d, h, seed):
    rng = random.Random(seed)
    weights = [rng.uniform(-1, 1) / math.sqrt(d) for _ in range(d * h)]
    biases = [0.0] * h
    output = [rng.uniform(-1, 1) / math.sqrt(h) for _ in range(h)]
    return weights + biases + output + [0.0]


p = initialize(2, 4, 0)
print("seed 0, input weights :", [round(v, 4) for v in p[0:8]])
print("seed 0, hidden biases :", p[8:12])
print("seed 0, output weights:", [round(v, 4) for v in p[12:16]])
print("seed 0, output bias   :", p[16])
print("bound for input weights 1/sqrt(2) =", round(1 / math.sqrt(2), 4),
      "; largest size drawn:", round(max(abs(v) for v in p[0:8]), 4))
print("bound for output weights 1/sqrt(4) =", 1 / math.sqrt(4),
      "; largest size drawn:", round(max(abs(v) for v in p[12:16]), 4))
print("same seed again gives the same list:", initialize(2, 4, 0) == p)
print("another seed gives the same list:   ", initialize(2, 4, 1) == p)

random.seed(0)
first = random.uniform(-1, 1)
random.seed(0)
random.random()                      # some other code uses the shared generator once
second = random.uniform(-1, 1)
print("shared generator, same seed, one extra call in between:", round(first, 4), "then", round(second, 4))
print("the local generator is not affected:", initialize(2, 4, 0) == p)
```

<!-- out:NN03-05 -->
```text
seed 0, input weights : [0.4871, 0.3648, -0.1123, -0.3409, 0.0159, -0.1344, 0.4014, -0.2782]
seed 0, hidden biases : [0.0, 0.0, 0.0, 0.0]
seed 0, output weights: [-0.0234, 0.0834, 0.4081, 0.0047]
seed 0, output bias   : 0.0
bound for input weights 1/sqrt(2) = 0.7071 ; largest size drawn: 0.4871
bound for output weights 1/sqrt(4) = 0.5 ; largest size drawn: 0.4081
same seed again gives the same list: True
another seed gives the same list:    False
shared generator, same seed, one extra call in between: 0.6888 then 0.5159
the local generator is not affected: True
```

- `rng = random.Random(seed)` creates a generator object of its own, started from `seed`. Say: "r n g is a new Random started at seed." The name `rng` is short for random number generator.
- `rng.uniform(-1, 1)` asks that generator for one float between −1 and 1.
- `[... for _ in range(d * h)]` repeats the draw `d*h` times and collects the results in a list. The name `_` says that the loop variable is not used.
- `[0.0] * h` is a list of `h` zeros. `weights + biases + output + [0.0]` joins four lists end to end, in the layout order. For lists, `+` means "join", not "add number by number".
- `p[0:8]` is a **slice**: the elements at positions 0 up to but not including 8.
- `initialize(2, 4, 0) == p` compares two lists element by element. `True` means that every float is exactly equal.
- `random.seed(0)` and `random.uniform(...)` with the module name in front use one generator that the whole program shares.

What to notice: the same seed gives exactly the same list, and another seed does not. The last two lines show why the companion code uses a local generator. With the shared generator, one extra call made by any other part of the program moves the stream on by one, and the same seed then gives a different number (0.6888, then 0.5159). The local generator is not affected by what other code does.

Second, the consequences for learning. From here on, snippets that need the whole network start with the same block: `sigmoid`, `binary_loss`, `initialize`, `forward` and `loss_and_gradients`. It is `from_scratch/network.py` with the class and the input checks removed, and the parameter list passed as the argument `p`. Read it once here, beside the companion file; after that you can skip to the lines below it.

<!-- run:NN03-06 -->
```python
import math
import random

XOR = (((0.0, 0.0), 0.0), ((0.0, 1.0), 1.0), ((1.0, 0.0), 1.0), ((1.0, 1.0), 0.0))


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


print("seed  initial loss  largest |derivative|")
for seed in range(5):
    p = initialize(2, 4, seed)
    loss, gradient = loss_and_gradients(p, 2, 4, XOR)
    print(f"{seed:4d}  {loss:.9f}  {max(abs(g) for g in gradient):.6f}")

zero = [0.0] * 17
loss, gradient = loss_and_gradients(zero, 2, 4, XOR)
print("all-zero start: loss", round(loss, 9), " ln 2 =", round(math.log(2), 9))
print("all-zero start: every derivative is exactly zero:", gradient == [0.0] * 17)

same = [0.5, -0.5] * 4 + [0.0] * 4 + [0.3] * 4 + [0.0]      # four identical hidden neurons
p = list(same)
for _ in range(4000):
    loss, gradient = loss_and_gradients(p, 2, 4, XOR)
    p = [a - 0.5 * g for a, g in zip(p, gradient)]
rows = [tuple(p[2 * j:2 * j + 2]) for j in range(4)]
print("identical neurons after 4000 updates: the four rows of W are still equal:", len(set(rows)) == 1)
print("   one row of W:", [round(v, 4) for v in rows[0]], " output weights all equal:", len(set(p[12:16])) == 1)
print("   loss:", round(loss_and_gradients(p, 2, 4, XOR)[0], 4),
      " probabilities:", [round(sigmoid(forward(p, 2, 4, x)[1]), 3) for x, _ in XOR])
```

<!-- out:NN03-06 -->
```text
seed  initial loss  largest |derivative|
   0  0.694196128  0.020268
   1  0.693949365  0.018912
   2  0.692582694  0.027902
   3  0.696884344  0.023552
   4  0.704239580  0.040543
all-zero start: loss 0.693147181  ln 2 = 0.693147181
all-zero start: every derivative is exactly zero: True
identical neurons after 4000 updates: the four rows of W are still equal: True
   one row of W: [3.6062, -3.9257]  output weights all equal: True
   loss: 0.48  probabilities: [0.335, 0.332, 0.997, 0.334]
```

The block, line by line (compare with `from_scratch/network.py`):

- `XOR` is a tuple of four pairs `(input, target)`. Each input is itself a pair of floats.
- `sigmoid(z)` has two branches so that `math.exp` never receives a large positive number. For `z ≥ 0` it computes `1/(1+e^(−z))`; otherwise it computes `e^z/(1+e^z)`. The two formulas are equal as mathematics.
- `binary_loss(z, y)` is the stable form of the loss from chapter 02: `max(z,0) − z·y + ln(1+e^(−|z|))`. `math.log1p(t)` computes `ln(1+t)` accurately when `t` is small.
- `forward(p, d, h, x)`: for each hidden neuron `j`, `a` starts at the bias `p[d*h+j]`; the inner loop adds `p[j*d+k] * x[k]` for each input; `math.tanh(a)` is appended to `hidden`. Then `z` starts at the output bias `p[-1]` and the second loop adds `p[d*h+h+j] * hidden[j]`. The function returns the cache and the logit.
- `loss_and_gradients(p, d, h, examples)`: `gradient = [0.0] * len(p)` creates the accumulators; for every example the loop runs the forward pass, adds the loss, forms `delta`, and adds the four kinds of derivative at their positions; at the end the loss and every derivative are divided by the number of examples once. The four `+=` lines are the four rows of chapter 02's gradient table.

The lines after the block:

- The first loop builds the network for each of the five declared seeds and prints the loss and the largest derivative in size before any training. `max(abs(g) for g in gradient)` reads "the maximum of the absolute value of g, for g in gradient."
- `zero = [0.0] * 17` is the all-zero start of Task B.
- `same = [0.5, -0.5] * 4 + ...` builds a start in which the four hidden neurons are identical but not zero: every row of `W` is `(0.5, −0.5)` and every output weight is 0.3.
- The loop runs 4000 updates at rate 0.5, the protocol of the experiment.
- `rows = [tuple(p[2*j:2*j+2]) for j in range(4)]` cuts the first eight numbers into the four rows of `W`. `len(set(rows)) == 1` is `True` when all four rows are exactly the same: a `set` keeps one copy of each distinct value.

What to notice:

1. The five initial losses are 0.694196128, 0.693949365, 0.692582694, 0.696884344 and 0.704239580. These are the "Initial mean loss" column of the recorded [experiment report](EXPERIMENT_REPORT.md), to nine decimals. So the re-typed block computes the same numbers as the companion code on this machine. All five are close to `ln 2 ≈ 0.693147`, and not equal to it; the next section explains both facts.
2. At the all-zero start the loss is exactly `ln 2` and every derivative is exactly zero, as Task B proved. This is the companion test `test_zero_initialization_stalls_balanced_xor`.
3. With four identical nonzero neurons the network does move, but the four rows stay exactly equal for all 4000 updates. Four identical neurons act as one neuron. With one hidden neuron the logit `v·tanh(w·x+b)+c` only rises or only falls as `w·x` grows, and XOR needs a logit that is low, high, high, low on its four rows in a way that no single direction can order: for the weights found here, `w·x` is 0, −3.9257, 3.6062 and −0.3195 on the rows 00, 01, 10, 11, so in increasing order of `w·x` the targets read 1, 0, 0, 1. The loss stops near 0.48, and three of the four probabilities sit near 1/3: the network gets three rows right at best. Different random numbers in different neurons are what breaks the symmetry.

**How to think about it.** Why does the single-neuron limit hold for every choice of weights, rather than only the ordering printed above?

1. Predicting class 1 when `σ(z)≥1/2` is equivalent to `z≥0`, because sigmoid is strictly increasing and `σ(0)=1/2`.
2. Write `s=w·x+b`, so `z=v·tanh(s)+c`. If `v>0`, the condition is `tanh(s)≥−c/v`. When `−c/v` lies strictly between −1 and 1, tanh's continuity and strict increase give a unique threshold `t` with `tanh(t)=−c/v`. The condition becomes `w·x+b−t≥0`, an affine threshold.
3. If `v<0`, division reverses the inequality. The condition becomes `s≤t`, or `−w·x−b+t≥0`, again an affine threshold. If the threshold lies outside tanh's open output interval, or if `v=0`, the prediction is constant instead.
4. Chapter 01 proved that an affine threshold cannot fit XOR: its scores on the two diagonal pairs have the same sum, while XOR requires one sum to be negative and the other nonnegative. A constant prediction also cannot fit both labels. Thus no single hidden tanh neuron can classify all four rows. Identical hidden neurons reduce to this case by adding their output weights.

**Common mistake.** "The run with seed 3 failed, so I used seed 7 and reported the result." What this produces is a report in which every run succeeds, whatever the method. How to notice it in someone else's work: the seeds are not listed, or the list has gaps, or the text says "a representative run". The repair is the protocol of the original text: name the seeds, the widths, the rate, the number of updates and the success rule before the first run, then report every seed, including the failures. The investigation at the end of this chapter does that and reports rates at which some seeds fail.

**Why a researcher cares.** A result that holds for one seed is an anecdote; a result reported over a list of seeds fixed in advance is evidence. The same applies to initialization scale: [chapter 08 of this part](08_initialization_and_signal_propagation.md) measures how the scale of the starting weights decides whether a signal survives many layers, and chapter 04 of this part measures the product of many layer derivatives directly. In the main tutorial, [Chapter 44, section 44.2, case (n)](../../../tutorial/44_debugging_training_runs.md) treats a seed and determinism mismatch as a bug class of its own. When initialization is misunderstood, two things go wrong in real research: a method is credited with an improvement that came from a lucky start, or a network that cannot train (a symmetry, a saturated start) is given more compute where a one-line check of the first gradient would have shown the cause.

## Tests answer different questions

Run:

```bash
uv run --offline python research/neural_networks/from_scratch/test_network.py
```

The [test file](from_scratch/test_network.py) uses `unittest`, Python's standard test framework. A method beginning with `test_` is a test case; assertions raise an error when a claimed relationship fails. Read each test's expected result and why it is independent of the code path under test.

The hand-forward check uses a manually specified single hidden neuron and a separately written expression. The gradient test checks every parameter by central differences at several nonsymmetric parameter settings and verifies that batch gradients equal the mean of single-example contributions. A small-step descent check establishes local consistency for those fixtures. Extreme-logit tests verify finite stable loss at ±1000. Invalid-input tests reject wrong widths, nonfinite numbers, nonbinary targets, invalid learning rates, and malformed checkpoint state.

The all-zero initialization case deliberately expects failure to learn: the derived gradient is identically zero on balanced XOR. This is a known failure mode, not an exception to suppress. Multi-seed training checks that the selected nonzero initialization and update protocol fit this truth table. Checkpoint tests compare an uninterrupted run with two segments separated by a real JSON serialization round trip. CLI tests execute from an unrelated directory so path assumptions are exercised.

No one test substitutes for the others. A network can overfit a tiny dataset with a bug, and a correct derivative can coexist with a broken data pipeline or a bad objective. Finite differences can also agree with the derivative of the wrong forward function; that is why the hand calculation and task-level checks remain necessary.

### Step by step: tests answer different questions

This part writes the tests that a careful researcher runs before trusting a network. Each test is a real `assert` that runs. Then five bugs are planted on purpose, one at a time, and every test is run against every bug. The result is a table that shows which test catches which bug, and which bugs pass which tests.

Words used below:

- A **test** is a small program that computes something in two different ways and fails loudly when the two disagree.
- An **assertion** is the line that does the comparison. In Python: `assert condition, message`. If the condition is true, nothing happens. If it is false, Python raises `AssertionError` with the message, and the program stops there.
- A **fixture** is the fixed small input that a test uses: these parameters, these examples.
- An **oracle** is the independent source of the expected answer: a hand calculation, a second formula, a mathematical fact. A test is only as good as its oracle is independent of the code under test.
- A **planted bug** (the main tutorial says **mutation**) is a deliberate small error put into correct code to find out whether the tests notice.
- A **batch** is a group of examples processed together. In the array version below a batch is a table `X` with one example per row.

**Say it aloud.**

- `assert abs(first - LN2) < 0.1` reads: "assert that the absolute value of first minus L N two is less than zero point one." By meaning: "the loss before training must lie within 0.1 of the natural logarithm of two; otherwise stop."
- The gradient check compares two numbers for each parameter, the **analytic** derivative `a` (from the backward pass) and the **numerical** derivative `n` (from two loss evaluations):

```text
n = [L(θ + ε e_r) − L(θ − ε e_r)] / (2ε)          relative error = |a − n| / max(|a|, |n|)
```

  Symbol by symbol: "n equals L at theta plus epsilon e r, minus L at theta minus epsilon e r, all over two epsilon"; "the relative error is the absolute value of a minus n, over the larger of the absolute values of a and n." By meaning: "nudge one parameter up and down by ε, see how much the loss changes per unit of nudge, and compare that with what the backward pass claims, as a fraction of their size."
- Do not say "the gradient check proves the gradient". Say "the gradient check found no disagreement at these points with this step size". Chapter 04 is about exactly what that sentence does and does not cover.
- `X @ W.T` reads "X matmul W transpose": the matrix product of the batch with the transposed weight table.

**How to think about it.** Each test answers one question, and each has its own oracle. Read the list as a set of questions, not as a ritual.

| Test | The question it answers | Its oracle (the independent source) |
| --- | --- | --- |
| 1 shapes | Does every array have the size the equations say? | The equations: hidden values are (batch, h), logits are (batch,), each gradient has its parameter's shape |
| 2 hand forward | Does the forward pass compute the function I wrote down? | A value computed by hand with a separate formula |
| 3 initial loss | Is the initial loss consistent with this initialization and objective? | For mean unweighted binary cross-entropy with probabilities near 1/2, expect loss near `−ln(1/2) = ln 2` |
| 4 gradient check | Does the backward pass return the derivative of the loss that the forward pass computes? | Central differences of the loss itself |
| 5 update contract | Does one training step change each parameter by exactly `−rate × derivative`, and does the second step do the same? | The update rule, applied by hand to a second copy |
| 6 small step | Does a small step lower the loss? | Calculus: for this smooth loss and a nonzero exact gradient, a sufficiently small positive step against it decreases loss in exact arithmetic; choose a fixture whose decrease is visible in floating-point arithmetic |
| 7 overfit a tiny batch | Can the whole loop drive the loss on four examples to nearly zero? | Capacity: a network with enough hidden units can memorize four points |

Ask of every test: what bug would make this test fail, and what bug would it let through? The table of planted bugs below answers that by experiment.

**By hand, every step.** Task A: why small initial logits give binary cross-entropy near `ln 2`. We use the mean unweighted loss. Initialization, not the word "untrained", supplies the small-logit assumption.

1. The recorded starts have small logits: the bias is zero and the output weights have a small scale. First derive the exact baseline for `z=0`, then consider nearby logits.
2. `p = σ(0) = 1/(1+e⁰) = 1/2`. (Definition of the sigmoid.)
3. If the target is 1, the loss is `−ln p = −ln(1/2)`. If the target is 0, the loss is `−ln(1−p) = −ln(1/2)`. (Definition of binary cross-entropy.)
4. `−ln(1/2) = ln 2`. (`ln(1/t) = −ln t`.)
5. So every example gives `ln 2`, and the mean over any batch is `ln 2 ≈ 0.693147`. (The mean of equal numbers is that number.)
6. For K classes with every class assigned probability `1/K`, mean unweighted cross-entropy is `−ln(1/K) = ln K`. Training status alone does not imply these probabilities. For `K=2` this is `ln 2`. For the 16-token vocabulary of the main tutorial's test chapter it is `ln 16 ≈ 2.772589`.
7. What if the logits are small but not zero? For a small logit the loss is close to `ln 2 + z·(1/2 − y) + z²/8`. Where the three terms come from: the value at `z=0` is `ln 2` (step 5); the slope at `z=0` is `p − y = 1/2 − y` (chapter 02's `δ`); the curvature at `z=0` is `p(1−p) = 1/4`, and a quadratic approximation uses half of the curvature, `(1/2)(1/4) = 1/8`. Chapter 04 introduces this kind of approximation (a Taylor approximation) properly. Here it is checked by measurement in the next snippet.
8. Reading step 7: the middle term can be positive or negative. It is negative when the random logits happen to lean toward the targets and positive when they lean away. The last term is never negative. For these small logits the loss sits near `ln 2`. The band must come from the initialization and objective; this argument does not constrain arbitrary untrained models.
9. Check with the recorded runs: the five initial losses of the experiment are 0.6942, 0.6939, 0.6926, 0.6969 and 0.7042. Four are a little above 0.6931 and one (seed 2) is a little below. All are within 0.012 of `ln 2`. As a counterexample to a universal baseline, zero every weight and set `c=ln 9`. Then `p=0.9` on every row and balanced XOR has mean loss `−[ln(0.9)+ln(0.1)]/2≈1.203973`. The loss is correct even though it lies outside `ln 2 ± 0.1`.

Task B: a gradient check by hand, on the smallest network of the first section (`W=0`, `b=0`, `v=3`, `c=0`, `x=2`, `y=1`), for the parameter `W`. The analytic derivative from the first section is `−3`.

1. With `b=0`, `c=0`, `v=3`, the loss as a function of `W` alone is `L(W) = ln(1 + e^(−z))` with `z = 3·tanh(2W)`. (The loss for target 1 is `−ln σ(z) = ln(1+e^(−z))`.)
2. Take `ε = 0.1`. Plus side: `tanh(2·0.1) = tanh(0.2) ≈ 0.197375`, so `z₊ = 3·tanh(0.2) ≈ 0.5921259607 ≈ 0.592126`. Keep the unrounded value for later operations; the final display has six decimal places.
3. Minus side: `tanh(−0.2) ≈ −0.197375`, so `z₋ ≈ −0.592126`. (tanh is an odd function: `tanh(−t) = −tanh(t)`.)
4. A useful identity: `ln(1+e^(−z)) − ln(1+e^(z)) = −z`. (Factor `e^(−z)` out of `1+e^(−z) = e^(−z)(e^z+1)` and take logarithms.) So `L(0.1) − L(−0.1) = −z₊ ≈ −0.592126`.
5. Divide by `2ε = 0.2`: `n = −3·tanh(0.2)/0.2 ≈ −2.960630`.
6. Absolute error: `|a − n| = |−3 + 3·tanh(0.2)/0.2| ≈ 0.039370`.
7. Relative error: `|a−n|/max(|a|,|n|) = |a−n|/3 ≈ 0.0131`, about 1.3 percent. With this large step the check would fail a tolerance of `10⁻⁶`, and the backward pass is correct. The error is in the numerical side.
8. Repeat with `ε = 0.01`: `tanh(0.02) ≈ 0.0199973`, `z₊ ≈ 0.0599920`, `n = −3·tanh(0.02)/0.02 ≈ −2.999600`. Absolute error is about `0.000400`, relative error about `0.000133`.
9. Compare: the step became 10 times smaller and the error became `0.039370/0.000400 ≈ 98` times smaller, close to `10² = 100`. Chapter 04 derives why the error of a central difference shrinks with the square of the step.
10. Conclusion for the test: use a small step (the test below uses `10⁻⁵`, the companion `gradient_check` uses `10⁻⁶`) and 64-bit floats. Chapter 04 shows that a much smaller step makes the result worse again.

Task C: the fixture of test 2. `W = [[1, −1], [0.5, 2]]`, `b = (0, 0)`, `v = (2, −1)`, `c = 0.3`, input `x = (1, 0)`.

1. `a₀ = 1·1 + (−1)·0 + 0 = 1`. (Row 0 of `W` times `x`.)
2. `a₁ = 0.5·1 + 2·0 + 0 = 0.5`. (Row 1 of `W` times `x`.)
3. `h₀ = tanh(1) ≈ 0.761594`, `h₁ = tanh(0.5) ≈ 0.462117`.
4. `z = 2·tanh(1) − tanh(0.5) + 0.3 ≈ 1.361071`.
5. Why this fixture and not a simpler one: the off-diagonal entries of `W` differ (−1 and 0.5). If the code used the columns of `W` where it should use the rows, it would compute `a₀ = 1·1 + 0.5·0 = 1` and `a₁ = (−1)·1 + 2·0 = −1`, and `z = 2·tanh(1) − tanh(−1) + 0.3 ≈ 2.584782`. The two answers differ, so the fixture can tell rows from columns. A symmetric `W` could not.

**In Python, line by line.** The same network on a whole batch at once with NumPy, then the seven tests. NumPy (imported as `np`) is the array library; an **array** is a table of numbers with a `shape`, and arithmetic on arrays acts on every entry. The class mirrors `forward`, `loss_and_gradients` and `step` of `from_scratch/network.py`, with the loops over examples, neurons and inputs replaced by array operations and with the gradients kept in storage that must be zeroed, as in PyTorch.

The generator changes here: `np.random.default_rng(0)` uses PCG64 in NumPy 2.5, while Python's `random.Random(0)` uses Mersenne Twister. These are different algorithms for producing random numbers. The same seed number does not make their draws equal. The initial-loss test below also changes the inputs, targets and widths: it uses eight generated rows with three inputs and three hidden neurons, rather than the four-row XOR fixture. Expect a different initial loss. To compare implementations at the same starting point, copy the actual parameter values and use the same data, as the PyTorch experiment below does. See Sources 7 and 12.

<!-- run:NN03-07 -->
```python
import math

import numpy as np

LN2 = math.log(2.0)


class Net:
    """One hidden tanh layer and one logit, on a whole batch at once. Mean binary cross-entropy."""

    def __init__(self, d, h, seed=0):
        rng = np.random.default_rng(seed)
        self.p = {"W": rng.uniform(-1, 1, (h, d)) / math.sqrt(d), "b": np.zeros(h),
                  "v": rng.uniform(-1, 1, h) / math.sqrt(h), "c": np.zeros(())}
        self.g = {name: np.zeros_like(value) for name, value in self.p.items()}

    def forward(self, X):
        H = np.tanh(X @ self.p["W"].T + self.p["b"])
        return H, H @ self.p["v"] + self.p["c"]

    def loss(self, X, y):
        z = self.forward(X)[1]
        each = np.maximum(z, 0.0) - z * y + np.log1p(np.exp(-np.abs(z)))
        return float(each.mean())

    def backward(self, X, y):
        H, z = self.forward(X)
        prob = 1.0 / (1.0 + np.exp(-z))
        delta = (prob - y) / len(y)
        hidden = np.outer(delta, self.p["v"]) * (1.0 - H**2)
        self.g["c"] += delta.sum()
        self.g["v"] += H.T @ delta
        self.g["b"] += hidden.sum(axis=0)
        self.g["W"] += hidden.T @ X

    def zero_grad(self):
        for value in self.g.values():
            value[...] = 0.0

    def step(self, rate):
        for name in self.p:
            self.p[name][...] = self.p[name] - rate * self.g[name]

    def train_step(self, X, y, rate):
        self.zero_grad()
        self.backward(X, y)
        self.step(rate)


def data(n, d, seed=1):
    rng = np.random.default_rng(seed)
    return rng.normal(size=(n, d)), (np.arange(n) % 2).astype(float)


# Test 1: shapes.
net = Net(2, 3)
X, y = data(5, 2)
H, z = net.forward(X)
net.backward(X, y)
print("test 1 shapes: X", X.shape, " W", net.p["W"].shape, " H", H.shape, " z", z.shape,
      " gradient of W", net.g["W"].shape)
assert H.shape == (5, 3) and z.shape == (5,)
for name in net.p:
    assert net.g[name].shape == net.p[name].shape, name

# Test 2: a forward value computed by hand.
net = Net(2, 2)
net.p = {"W": np.array([[1.0, -1.0], [0.5, 2.0]]), "b": np.zeros(2), "v": np.array([2.0, -1.0]),
         "c": np.array(0.3)}
z = net.forward(np.array([[1.0, 0.0]]))[1][0]
by_hand = 2.0 * math.tanh(1.0) - 1.0 * math.tanh(0.5) + 0.3
print(f"test 2 hand forward: network {z:.6f}  by hand {by_hand:.6f}")
assert abs(z - by_hand) < 1e-12

# Test 3: the loss before training is near ln 2.
net = Net(3, 3)
X, y = data(8, 3)
z = net.forward(X)[1]
first = net.loss(X, y)
second_order = LN2 + float(np.mean(z * (0.5 - y))) + float(np.mean(z**2)) / 8
print(f"test 3 initial loss: {first:.6f}  ln 2 = {LN2:.6f}  second-order estimate {second_order:.6f}")
assert abs(first - LN2) < 0.1

# Test 4: gradient check, every parameter, central differences.
for completed in (0, 1):
    if completed:
        net.train_step(X, y, 0.1)
    net.zero_grad()
    net.backward(X, y)
    worst = 0.0
    for name in net.p:
        flat = net.p[name].reshape(-1)          # a view: writing to flat writes into the parameter
        for i in range(flat.size):
            old = flat[i]
            flat[i] = old + 1e-5
            plus = net.loss(X, y)
            flat[i] = old - 1e-5
            minus = net.loss(X, y)
            flat[i] = old
            numeric = (plus - minus) / 2e-5
            analytic = net.g[name].reshape(-1)[i]
            worst = max(worst, abs(numeric - analytic) / max(abs(numeric), abs(analytic), 1e-12))
    print(f"test 4 gradient check after {completed} updates: worst relative error below 1e-6:", worst < 1e-6, " below 1e-8:", worst < 1e-8)
    assert worst < 1e-6

# Test 5: two training steps equal two updates written out by hand.
net, ref = Net(3, 3), Net(3, 3)
for _ in range(2):
    ref.zero_grad()
    ref.backward(X, y)
    ref.p = {name: np.array(ref.p[name] - 0.1 * ref.g[name]) for name in ref.p}
    net.train_step(X, y, 0.1)
    for name in net.p:
        assert np.allclose(net.p[name], ref.p[name], rtol=0, atol=1e-12), name
print("test 5 update contract: two steps equal old - rate*gradient, twice")

# Test 6: one small step lowers the loss.
net = Net(3, 3)
before = net.loss(X, y)
net.train_step(X, y, 0.01)
after = net.loss(X, y)
print(f"test 6 small step: loss {before:.6f} -> {after:.6f}")
assert after < before

# Test 7: overfit one tiny batch.
net = Net(3, 8)
X4, y4 = data(4, 3)
curve = [net.loss(X4, y4)]
for _ in range(2000):
    net.train_step(X4, y4, 0.5)
    curve.append(net.loss(X4, y4))
print("test 7 overfit 4 examples: loss at steps 0, 10, 100, 1000, 2000:",
      [round(curve[i], 5) for i in (0, 10, 100, 1000, 2000)])
assert curve[-1] < 0.01
print("all seven tests passed")
```

<!-- out:NN03-07 -->
```text
test 1 shapes: X (5, 2)  W (3, 2)  H (5, 3)  z (5,)  gradient of W (3, 2)
test 2 hand forward: network 1.361071  by hand 1.361071
test 3 initial loss: 0.737832  ln 2 = 0.693147  second-order estimate 0.737839
test 4 gradient check after 0 updates: worst relative error below 1e-6: True  below 1e-8: True
test 4 gradient check after 1 updates: worst relative error below 1e-6: True  below 1e-8: True
test 5 update contract: two steps equal old - rate*gradient, twice
test 6 small step: loss 0.737832 -> 0.737624
test 7 overfit 4 examples: loss at steps 0, 10, 100, 1000, 2000: [0.73729, 0.67544, 0.16852, 0.00426, 0.00169]
all seven tests passed
```

The class, line by line:

- `self.p = {...}` is a dictionary of four arrays: `W` with shape `(h, d)` (one row per hidden neuron), `b` with shape `(h,)`, `v` with shape `(h,)`, and `c`, an array with the empty shape `()`, which holds one number. `rng.uniform(-1, 1, (h, d))` draws a whole table of uniform numbers.
- `self.g = {name: np.zeros_like(value) ...}` creates, for every parameter, a gradient array of zeros with the same shape. Say: "g is a dictionary that maps each name to zeros shaped like its parameter."
- `forward`: `X @ self.p["W"].T` multiplies the batch `X`, shape `(n, d)`, by the transposed weights, shape `(d, h)`. The result has shape `(n, h)`: row i holds the weighted sums of example i for every hidden neuron. `+ self.p["b"]` adds the bias vector to every row (NumPy repeats a shorter array along the missing axis; this is called **broadcasting**). `np.tanh` acts on every entry. `H @ self.p["v"]` multiplies `(n, h)` by `(h,)` and gives `(n,)`: one logit per example.
- `loss`: the stable loss from `binary_loss`, applied to all logits at once. `np.maximum(z, 0.0)` is the larger of each entry and zero. `.mean()` divides the sum by the number of examples.
- `backward`: `prob - y` is `δ` for every example, shape `(n,)`. Dividing by `len(y)` here puts the `1/n` of the mean loss in once, for all four parameter groups. `np.outer(delta, v)` is the table with entries `delta[i]*v[j]`, shape `(n, h)`; multiplied by `1 - H**2` it is `δ_hidden` for every example and neuron. The four `+=` lines add into the gradient storage: `delta.sum()` for `c`; `H.T @ delta`, shape `(h,)`, for `v`; `hidden.sum(axis=0)`, the sum down each column, for `b`; `hidden.T @ X`, shape `(h, d)`, for `W`. Each line is one row of chapter 02's table, summed over the examples.
- `zero_grad`: `value[...] = 0.0` writes zero into every entry of the existing array (the three dots mean "all entries").
- `step`: `self.p[name][...] = ...` writes the updated values into the existing array. This keeps `c` as a mutable array with shape `()`. Rebinding with `self.p[name] = ...` instead would turn `c` into an immutable NumPy scalar here; reshaping that scalar would give separate storage and break a later gradient check.
- `train_step`: zero, backward, update. The forward pass happens inside `backward`.
- `data(n, d)`: `n` random input rows and the targets `0, 1, 0, 1, ...`. `np.arange(n) % 2` is the remainder of `0, 1, 2, ...` after division by 2.

The tests, line by line:

- Test 1 builds a network with `d=2`, `h=3` and a batch of 5, and asserts the shapes. The sizes 2, 3 and 5 are all different on purpose: if two sizes were equal, a swapped axis could go unnoticed.
- Test 2 sets the parameters of Task C directly and compares the logit with a formula written with `math.tanh`, not with the network's own code.
- Test 3 computes the loss before training and asserts that it lies within 0.1 of `ln 2`. It also prints the estimate from step 7 of Task A.
- Test 4 is the gradient check. `flat = net.p[name].reshape(-1)` gives a one-axis **view** for the arrays this class creates: the same memory seen as a flat array, so that writing `flat[i]` changes the parameter itself. For each entry: save the old value, set it to `old + 1e-5`, evaluate the loss, set it to `old - 1e-5`, evaluate the loss, restore the old value. Then compare `(plus - minus) / 2e-5` with the entry of the stored gradient. `max(abs(numeric), abs(analytic), 1e-12)` is the larger size, with a floor so that two zeros do not divide by zero. The outer loop repeats the check after one training update, so it also tests that the checker can still change the stored parameters. These parameter arrays are contiguous: their entries occupy consecutive storage locations. `step` preserves that storage. For other layouts, `reshape` can return a copy; it is not a universal promise of shared memory.
- Test 5 trains one network with `train_step` and keeps a second copy `ref` that is updated by the rule written out in the test: zero, backward, `p - 0.1*g`. After each of two steps the two parameter sets must agree to `10⁻¹²`. `np.allclose(a, b, rtol=0, atol=1e-12)` is true when every entry of `a` is within `1e-12` of the matching entry of `b`.
- Test 6 takes one small step and asserts that the loss fell.
- Test 7 trains on four examples for 2000 steps and asserts a final loss below 0.01. It keeps the whole curve and prints five points of it.

What to notice in the output:

1. Test 1: `X` is `(5, 2)`, `W` is `(3, 2)`, the hidden values are `(5, 3)`, the logits `(5,)`.
2. Test 2: both numbers are 1.361071, the value of Task C.
3. Test 3: the loss is 0.737832, inside the band around 0.693147. The second-order estimate is 0.737839: the difference from `ln 2` is explained almost completely by the two correction terms.
4. Test 4: the worst relative error over all 16 parameters is below `10⁻⁸`, both before training and after one update.
5. Test 6: 0.737832 → 0.737624, a small decrease, as a small step should give.
6. Test 7: 0.73729, 0.67544, 0.16852, 0.00426, 0.00169. The loss on four examples goes to nearly zero.

Now the planted bugs. The class below is the same class with switches. Each switch changes one line, marked by a comment. `bug=None` is the correct code.

1. **wrong sign**: the backward pass uses `y − p` where it should use `p − y`.
2. **missing zero_grad**: the training step does not clear the gradients, so each backward pass adds to the previous total.
3. **update applied twice**: the training step applies the update two times.
4. **transposed weight**: the forward pass multiplies by `W` where it should multiply by `W.T`.
5. **loss summed**: the loss adds the examples and does not divide by their number, while the gradient still belongs to the mean.

<!-- run:NN03-08 -->
```python
import math

import numpy as np

LN2 = math.log(2.0)


class Net:
    """The network of the previous snippet with five switchable bugs. bug=None is the correct code."""

    def __init__(self, d, h, seed=0, bug=None):
        rng = np.random.default_rng(seed)
        self.p = {"W": rng.uniform(-1, 1, (h, d)) / math.sqrt(d), "b": np.zeros(h),
                  "v": rng.uniform(-1, 1, h) / math.sqrt(h), "c": np.zeros(())}
        self.g = {name: np.zeros_like(value) for name, value in self.p.items()}
        self.bug = bug

    def forward(self, X):
        swapped = self.bug in ("transposed weight", "transposed everywhere")
        W = self.p["W"] if swapped else self.p["W"].T                              # planted bug 4
        H = np.tanh(X @ W + self.p["b"])
        return H, H @ self.p["v"] + self.p["c"]

    def loss(self, X, y):
        z = self.forward(X)[1]
        each = np.maximum(z, 0.0) - z * y + np.log1p(np.exp(-np.abs(z)))
        return float(each.sum() if self.bug == "loss summed" else each.mean())     # planted bug 5

    def backward(self, X, y):
        H, z = self.forward(X)
        prob = 1.0 / (1.0 + np.exp(-z))
        delta = (y - prob if self.bug == "wrong sign" else prob - y) / len(y)      # planted bug 1
        hidden = np.outer(delta, self.p["v"]) * (1.0 - H**2)
        self.g["c"] += delta.sum()
        self.g["v"] += H.T @ delta
        self.g["b"] += hidden.sum(axis=0)
        self.g["W"] += X.T @ hidden if self.bug == "transposed everywhere" else hidden.T @ X

    def zero_grad(self):
        for value in self.g.values():
            value[...] = 0.0

    def step(self, rate):
        for name in self.p:
            self.p[name][...] = self.p[name] - rate * self.g[name]

    def train_step(self, X, y, rate):
        if self.bug != "missing zero_grad":                                        # planted bug 2
            self.zero_grad()
        self.backward(X, y)
        self.step(rate)
        if self.bug == "update applied twice":                                     # planted bug 3
            self.step(rate)


def data(n, d, seed=1):
    rng = np.random.default_rng(seed)
    return rng.normal(size=(n, d)), (np.arange(n) % 2).astype(float)


def gradient_errors(net, X, y):
    """Absolute and relative difference between backward() and central differences, worst entry."""
    net.zero_grad()
    net.backward(X, y)
    worst_abs = worst_rel = 0.0
    for name in net.p:
        flat = net.p[name].reshape(-1)
        for i in range(flat.size):
            old = flat[i]
            flat[i] = old + 1e-5
            plus = net.loss(X, y)
            flat[i] = old - 1e-5
            minus = net.loss(X, y)
            flat[i] = old
            numeric = (plus - minus) / 2e-5
            analytic = net.g[name].reshape(-1)[i]
            worst_abs = max(worst_abs, abs(numeric - analytic))
            worst_rel = max(worst_rel, abs(numeric - analytic) / max(abs(numeric), abs(analytic), 1e-12))
    return worst_abs, worst_rel


def test_shapes(bug):
    net = Net(2, 3, bug=bug)
    X, y = data(5, 2)
    H, z = net.forward(X)
    assert H.shape == (5, 3) and z.shape == (5,), f"hidden {H.shape}, logits {z.shape}"
    net.backward(X, y)
    for name in net.p:
        assert net.g[name].shape == net.p[name].shape, f"gradient of {name} has shape {net.g[name].shape}"


def test_hand(bug):
    net = Net(2, 2, bug=bug)
    net.p = {"W": np.array([[1.0, -1.0], [0.5, 2.0]]), "b": np.zeros(2), "v": np.array([2.0, -1.0]),
             "c": np.array(0.3)}
    z = net.forward(np.array([[1.0, 0.0]]))[1][0]
    by_hand = 2.0 * math.tanh(1.0) - 1.0 * math.tanh(0.5) + 0.3
    assert abs(z - by_hand) < 1e-12, f"logit {z:.6f}, by hand {by_hand:.6f}"


def test_init(bug):
    net = Net(3, 3, bug=bug)
    X, y = data(8, 3)
    first = net.loss(X, y)
    assert abs(first - LN2) < 0.1, f"initial loss {first:.4f}, expected near {LN2:.4f}"


def test_gradcheck(bug):
    net = Net(3, 3, bug=bug)
    X, y = data(8, 3)
    for completed in (0, 1):
        if completed:
            net.train_step(X, y, 0.1)
        worst = gradient_errors(net, X, y)[1]
        assert worst < 1e-6, f"worst relative error {worst:.3g}"


def test_update(bug):
    net, ref = Net(3, 3, bug=bug), Net(3, 3, bug=bug)
    X, y = data(8, 3)
    for number in (1, 2):
        ref.zero_grad()
        ref.backward(X, y)
        ref.p = {name: np.array(ref.p[name] - 0.1 * ref.g[name]) for name in ref.p}
        net.train_step(X, y, 0.1)
        for name in net.p:
            assert np.allclose(net.p[name], ref.p[name], rtol=0, atol=1e-12), \
                f"after step {number}, {name} is not old - rate*gradient"


def test_small(bug):
    net = Net(3, 3, bug=bug)
    X, y = data(8, 3)
    before = net.loss(X, y)
    net.train_step(X, y, 0.01)
    after = net.loss(X, y)
    assert after < before, f"loss went from {before:.6f} to {after:.6f}"


def test_overfit(bug):
    net = Net(3, 8, bug=bug)
    X, y = data(4, 3)
    for _ in range(2000):
        net.train_step(X, y, 0.5)
    final = net.loss(X, y)
    assert final < 0.01, f"loss after 2000 steps on 4 examples is not below 0.01 (above 1: {final > 1})"


TESTS = [test_shapes, test_hand, test_init, test_gradcheck, test_update,
         test_small, test_overfit]
BUGS = [None, "wrong sign", "missing zero_grad", "update applied twice", "transposed weight", "loss summed"]

print(f"{'planted bug':<22}" + "".join(f"{t.__name__[5:]:>11}" for t in TESTS))
reasons = []
for bug in BUGS:
    row = f"{str(bug):<22}"
    for test in TESTS:
        try:
            with np.errstate(all="ignore"):
                test(bug)
            row += f"{'pass':>11}"
        except (AssertionError, ValueError) as error:
            row += f"{'FAIL':>11}"
            reasons.append(f"{bug} / {test.__name__[5:]}: {type(error).__name__}: {str(error)[:90]}")
    print(row)
print()
for reason in reasons:
    print(reason)

# A weak fixture: all parameters zero and balanced targets. Every derivative is zero, so a sign error is invisible.
print()
for bug in (None, "wrong sign"):
    net = Net(3, 3, bug=bug)
    for value in net.p.values():
        value[...] = 0.0
    X, y = data(8, 3)
    worst_abs = gradient_errors(net, X, y)[0]
    print(f"gradient check at the all-zero point, bug = {bug}: largest difference below 1e-7: {worst_abs < 1e-7}")

# The same wrong table in the forward pass and in the backward pass: the two agree with each other.
print()
for test in (test_gradcheck, test_hand):
    try:
        test("transposed everywhere")
        print(f"transposed everywhere / {test.__name__[5:]}: pass")
    except AssertionError as error:
        print(f"transposed everywhere / {test.__name__[5:]}: FAIL: {error}")
```

<!-- out:NN03-08 -->
```text
planted bug                shapes       hand       init  gradcheck     update      small    overfit
None                         pass       pass       pass       pass       pass       pass       pass
wrong sign                   pass       pass       pass       FAIL       pass       FAIL       FAIL
missing zero_grad            pass       pass       pass       pass       FAIL       pass       pass
update applied twice         pass       pass       pass       pass       FAIL       pass       pass
transposed weight            FAIL       FAIL       pass       FAIL       pass       pass       FAIL
loss summed                  pass       pass       FAIL       FAIL       pass       pass       pass

wrong sign / gradcheck: AssertionError: worst relative error 2
wrong sign / small: AssertionError: loss went from 0.737832 to 0.738039
wrong sign / overfit: AssertionError: loss after 2000 steps on 4 examples is not below 0.01 (above 1: True)
missing zero_grad / update: AssertionError: after step 2, W is not old - rate*gradient
update applied twice / update: AssertionError: after step 1, W is not old - rate*gradient
transposed weight / shapes: ValueError: matmul: Input operand 1 has a mismatch in its core dimension 0, with gufunc signature (n?,
transposed weight / hand: AssertionError: logit 2.584782, by hand 1.361071
transposed weight / gradcheck: AssertionError: worst relative error 1.84
transposed weight / overfit: ValueError: matmul: Input operand 1 has a mismatch in its core dimension 0, with gufunc signature (n?,
loss summed / init: AssertionError: initial loss 5.9027, expected near 0.6931
loss summed / gradcheck: AssertionError: worst relative error 0.875

gradient check at the all-zero point, bug = None: largest difference below 1e-7: True
gradient check at the all-zero point, bug = wrong sign: largest difference below 1e-7: True

transposed everywhere / gradcheck: pass
transposed everywhere / hand: FAIL: logit 2.584782, by hand 1.361071
```

- Each test is now a function that takes the bug's name, builds its own network with that bug, and asserts. A test function that returns without an exception has passed.
- `gradient_errors` is test 4's loop as a function. It returns the worst absolute and the worst relative difference. `test_gradcheck` calls it before training and after one update.
- The loop at the bottom runs every test against every bug. `try: ... except (AssertionError, ValueError) as error:` catches a failed assertion or an array-size error, so that the table can continue. `np.errstate(all="ignore")` silences NumPy's overflow warnings while a broken network diverges.
- `str(error)[:90]` keeps the first 90 characters of the message.
- The switch "transposed everywhere" is a sixth variant used only by the last loop of the snippet: it plants the transposed table in the forward pass and makes the backward pass agree with it (`X.T @ hidden`). The second Common mistake below explains what it shows.

Read the table one row at a time.

- **None** (the correct code): seven passes. A test suite that fails on correct code is useless, so this row comes first.
- **wrong sign**: the gradient check fails with relative error approximately 2, printed as `2` to three significant digits. Let `g` be the exact nonzero derivative and `n` its finite-difference estimate. Comparing `−g` with `g` gives exactly `|−g − g|/|g| = 2`; this check compares with approximate `n`, so it need not give exactly 2. Here the denominator floor is inactive; for derivatives smaller than the floor, even the exact comparison would give a different ratio. The small step raises the loss (0.737832 → 0.738039) and the overfit test fails. The update contract passes, because the update is applied faithfully to a wrong gradient.
- **missing zero_grad**: only the update contract fails, and only at step 2 ("after step 2, W is not old - rate*gradient"). The first step is correct because the storage starts at zero. The gradient check passes because it calls `zero_grad` itself. The overfit test passes: the network still learns four examples with accumulated gradients. So the one test that many people rely on, "it trains", does not see this bug.
- **update applied twice**: again only the update contract fails, at step 1. Two updates with the same gradient equal one update at twice the rate, and at this rate the network still trains.
- **transposed weight**: the shape test fails at once with a `ValueError` from the matrix product, because `d=2` and `h=3` differ. The hand-forward test fails with the two numbers of Task C: 2.584782 and 1.361071. The gradient check on the square 3-by-3 fixture fails with relative error 1.84: the backward pass differentiates a function that the forward pass no longer computes. The initial-loss, update and small-step tests pass: with a square weight table the transposed network runs, starts near `ln 2` and follows its wrong gradient downhill for one small step.
- **loss summed**: the initial loss is 5.9027, which is eight times the mean loss 0.737832, because the batch has eight examples. The gradient check fails with relative error approximately 0.875, printed as `0.875`. In exact arithmetic the summed-loss derivative is eight times the mean-loss derivative; for a nonzero component above the denominator floor, comparing these gives `1 − 1/8 = 0.875`. Finite differences approximate that comparison.

Three conclusions from the table, each supported by a row:

1. No single test catches every bug. The gradient check, the most powerful single test here, passes two of the five bugs.
2. "The loss goes down" and "it overfits a tiny batch" are weak evidence about the update line. Both pass with a missing `zero_grad` and with a doubled update.
3. Every column fails for at least one planted bug, so every test earns its place. A test that never fails on any plausible bug would be decoration.

The two lines about the all-zero point show a weak fixture. At the all-zero point with balanced targets every derivative is zero (Task B of the previous section). The correct code passes the gradient check there, and so does the code with the wrong sign, because `−0 = 0`. To detect a sign reversal, choose a fixture with at least one nonzero true derivative large enough to test at the chosen tolerance. A zero-gradient fixture can still detect a spurious nonzero derivative: if the numerical derivative is 0 and the faulty routine returns 0.1, the relative error is `|0.1−0|/max(0.1,0,1e-12) = 1`. This is why the companion test uses three nonsymmetric examples and seeds 0, 1 and 9.

**Picture.**

![A grid with six rows, one per planted bug (none, wrong sign, missing zero_grad, update applied twice, transposed weight, loss summed), and seven columns, one per test (shapes, hand forward, initial loss, gradient check, update contract, small step, overfit). Each cell holds the word pass or FAIL; FAIL cells are dark and hatched. The row for the correct code is all pass. The rows for missing zero_grad and update applied twice have FAIL only in the update contract column.](../../figures/NN03_bug_detection_matrix.png)

The picture is the table above, recomputed by the figure script. Rows are planted bugs and columns are tests. A dark hatched cell with the word FAIL means that the test caught the bug; a light cell with "pass" means that the bug went through. Look first along the row "missing zero_grad": one dark cell only. Then look down the column "overfit": it is light for three of the five bugs. Conclude: choose tests so that every row has at least one dark cell, and do not treat a light column as proof that the code is right.

![Two panels. Left: the binary cross-entropy loss against the logit z from minus 4 to 4, one solid curve for target 1 falling from left to right and one dashed curve for target 0 rising; both pass through the point z = 0, loss = ln 2 ≈ 0.693, which is marked. Right: the initial loss of the five recorded seeds as five points close to a horizontal dashed line at ln 2, with the band of plus and minus 0.1 shaded.](../../figures/NN03_initial_loss.png)

Left panel first: the horizontal axis is the logit `z`, the vertical axis is the loss of one example. The solid curve is the loss when the target is 1 and the dashed curve is the loss when the target is 0. They cross at `z=0` at height `ln 2`: at this zero logit the two targets cost the same. Away from zero one curve falls and the other rises faster than the first falls, which is why random nonzero logits usually give a loss a little above `ln 2`. Right panel: the five initial losses of the experiment (one marker per seed) against the dashed line `ln 2`, with the test's band of ±0.1 shaded. All five sit close to the line. Conclude: a loss outside the band is a reason to check this fixture and its implementation. With another initialization, weighting or reduction, derive a new baseline before choosing a band.

**In Python, line by line.** What PyTorch gives you for two of these tests. `torch.autograd.gradcheck` is the library's gradient check: it compares its own backward pass with finite differences for every input that requires a gradient.

<!-- run:NN03-09 -->
```python
import torch

torch.manual_seed(0)
X = torch.randn(8, 3, dtype=torch.float64)
y = (torch.arange(8) % 2).to(torch.float64)
W = (torch.rand(3, 3, dtype=torch.float64) * 2 - 1).requires_grad_()
b = torch.zeros(3, dtype=torch.float64, requires_grad=True)
v = (torch.rand(3, dtype=torch.float64) - 0.5).requires_grad_()
c = torch.zeros((), dtype=torch.float64, requires_grad=True)


def loss_fn(W, b, v, c):
    z = torch.tanh(X @ W.T + b) @ v + c
    return torch.nn.functional.binary_cross_entropy_with_logits(z, y)


print("torch.autograd.gradcheck in float64:", torch.autograd.gradcheck(loss_fn, (W, b, v, c)))

loss_fn(W, b, v, c).backward()
first = v.grad.clone()
loss_fn(W, b, v, c).backward()                # a second backward with no zeroing in between
second = v.grad.clone()
print("gradient of v after one backward:  ", [round(g, 6) for g in first.tolist()])
print("gradient of v after two backwards: ", [round(g, 6) for g in second.tolist()])
print("ratio:", [round(g, 6) for g in (second / first).tolist()])
for tensor in (W, b, v, c):
    tensor.grad = None                        # what opt.zero_grad() does for each parameter
loss_fn(W, b, v, c).backward()
print("after clearing, one backward again:", [round(g, 6) for g in v.grad.tolist()])
```

<!-- out:NN03-09 -->
```text
torch.autograd.gradcheck in float64: True
gradient of v after one backward:   [0.087369, 0.129446, -0.159455]
gradient of v after two backwards:  [0.174738, 0.258891, -0.31891]
ratio: [2.0, 2.0, 2.0]
after clearing, one backward again: [0.087369, 0.129446, -0.159455]
```

- `torch.manual_seed(0)` fixes PyTorch's generator. `torch.randn(8, 3, dtype=torch.float64)` is a table of 8 rows and 3 columns of normal random numbers in 64-bit floats.
- `.requires_grad_()` marks a tensor as a parameter whose derivative is wanted. The trailing underscore is PyTorch's sign for "changes the tensor in place".
- `loss_fn` is the forward pass and the loss of this section's network, written with tensors.
- `torch.autograd.gradcheck(loss_fn, (W, b, v, c))` returns `True` when the analytic and numerical derivatives agree for all inputs within its tolerances. Its documentation asks for 64-bit inputs; with 32-bit floats the finite differences are too coarse (chapter 04 measures this).
- `loss_fn(W, b, v, c).backward()` computes all derivatives and adds them into `.grad`. `v.grad.clone()` copies the current values so that a later change does not alter the copy.
- `tensor.grad = None` discards the stored gradient. This is what `opt.zero_grad()` does for each parameter.

What to notice: `gradcheck` prints `True`. After two backward calls at unchanged parameters and data, with no zeroing, the stored gradient is exactly twice the true gradient (ratio 2.0 in every entry). After clearing, one backward call gives the first numbers again. This is the mechanism of the "missing zero_grad" row of the table, shown in the library itself.

**Common mistake.** Leaving out `opt.zero_grad()`, as in the snippet above. What it produces: at step k the stored gradient is the sum of the gradients of steps 1 to k, and signed contributions can grow, shrink or cancel. Growth is not guaranteed. For `L(w)=w²/2`, start at `w=1` with rate 1.5: the first stored gradient is 1 and the update is −1.5, leaving `w=−0.5`. The next stored gradient is `1−0.5=0.5`, giving the smaller update −0.75. There is no error message. The loss often still falls at first (the table shows that the overfit test passes), and later the run becomes unstable for no visible reason. How to notice: print the gradient norm before the update at two consecutive steps with the parameters held fixed, as the snippet does; a ratio of 2 is the signature. Or write test 5. The repair: clear the gradients exactly once between two updates. The main tutorial produces the same doubling on a GPT in [Chapter 44, section 44.2, case (h)](../../../tutorial/44_debugging_training_runs.md) (norm 4.099501, then 8.199002, ratio 2.000000) and explains the one situation where accumulating on purpose is correct.

**Common mistake.** A test whose oracle is the code under test. Example: `assert net.loss(X, y) == net.loss(X, y)` always passes, whatever the loss computes. A subtler case: in the table the gradient check caught the transposed weight, but only because the backward pass was left correct. The last two lines of the output of the bug snippet plant the transposed table in the forward pass and in the backward pass alike ("transposed everywhere"). The gradient check then passes, because the backward pass is the true derivative of the wrong function, and only the hand-forward test fails (2.584782 against 1.361071). The original text says this in one sentence: "Finite differences can also agree with the derivative of the wrong forward function." How to notice: ask of each test where its expected value comes from. If the answer is "from the same function", the test checks consistency, not correctness. The repair: keep at least one test whose expected value comes from outside the code, such as the hand-forward value of Task C.

**Why a researcher cares.** A wrong sign or a doubled update does not crash. It produces a loss curve, and a loss curve looks like a result. The tests of this section are the cheapest protection against reporting such a curve. The main tutorial uses the same set on real models: a gradient check with absolute tolerance `1e-8` and relative tolerance `1e-5` in [Chapter 60, section 60.2, "Gradients: an independent numerical experiment"](../../../tutorial/60_testing_ml_code.md); the initial loss near `ln 16 ≈ 2.772588722239781` in section 60.6 of the same chapter, with the remark that a loss far below the baseline before training can mean that the targets leak into the inputs; the overfit-one-batch test and what it does and does not prove in [Chapter 44, section 44.6](../../../tutorial/44_debugging_training_runs.md); and planted bugs under the name mutation testing in Chapter 60, section 60.8. Those tolerances differ from this lesson's: NN03-07 and NN03-08 require `|n−a|/max(|n|,|a|,1e-12) < 1e-6`, with perturbation `1e-5`; the denominator floor is not an absolute tolerance. NN03-09 uses PyTorch defaults `eps=1e-6`, `atol=1e-5`, `rtol=0.001` ([documentation](https://docs.pytorch.org/docs/2.15/generated/torch.autograd.gradcheck.gradcheck.html), reopened 2026-12-08). In the code, `torch.autograd.gradcheck` guards the attention and loss functions of the from-scratch models at `code/nn/test_nn_nn2.py` lines 71 and 93 and `code/nn/test_nn_nn3.py` lines 20 and 26 (opened and checked on 2026-12-08).

## Run the experiment and read its record

```bash
uv run --offline python research/neural_networks/from_scratch/train.py --seed 0
```

The runner prints JSON, a text format containing named fields, lists, strings, and numbers. It records seed, width, parameter count, learning rate, start and completed steps, starting and final losses, the initial gradient-check discrepancy, probabilities in the fixed 00,01,10,11 order, the number of correct training cases, and a loss trajectory every 500 updates.

There are four examples, and every update uses all four; one update processes one full pass through this tiny dataset. That makes updates and training-data passes numerically equal here. They need not agree for minibatch training. The runner computes a loss snapshot after selected updates, so its trajectory states which parameter version the loss describes.

Before running, predict that the zero-logit baseline loss is ln 2 and that a successful run assigns probabilities below 1/2 to 00 and 11 and above 1/2 to 01 and 10. A random initialized network need not start with every logit zero, so its initial loss need not equal ln 2 exactly. Compare the run with the [recorded report](EXPERIMENT_REPORT.md) afterward. Exact floating results can vary across runtimes, so interpret the mathematical behavior as well as printed decimals.

The four inputs exhaust the binary truth table and are all used in training. There is no held-out set. Correctly fitting them establishes this implementation learned the specified finite mapping under this protocol. It says nothing about generalization to unseen continuous inputs, robustness, or a real classification population. Later experiments will introduce disjoint data and statistical evaluation rather than relabeling these same four rows as test data.

### Step by step: run the experiment and read its record

This part runs the experiment of the original text inside a snippet, reads the record field by field, draws the loss curve, and repeats the run with PyTorch's own building blocks.

Words used below:

- An **update** (also called a **step**) is one change of the parameters.
- A **pass through the data** (also called an **epoch**) is the processing of every training example once.
- **Full-batch** training uses every example for every update. Then one update is one pass.
- A **trajectory** is the list of losses recorded at stated update counts.
- **JSON** is a text format for records: names in quotation marks, a colon, a value; lists in square brackets; records in braces.

**Say it aloud.**

- "The loss after 500 updates is 0.012." Always say which parameter version a loss belongs to: "after 500 updates", not "at step 500", which could mean before or after the 500th update.
- The success rule: "all four training cases are classified correctly, and the mean loss is below zero point zero three." Both parts must hold. Say "training cases", not "test accuracy": the four rows were used for training.
- `int(q >= 0.5) == int(y)` reads: "the integer of q at least one half equals the integer of y." By meaning: "the thresholded prediction equals the target."
- Read a probability list in the fixed order of the record: "for the inputs zero zero, zero one, one zero, one one."

**How to think about it.**

1. What was fixed before the run? Seed 0 (one of the five declared seeds), width 4, rate 0.5, 4000 full-batch updates, the four rows in a fixed order, and the success rule. Nothing was chosen after seeing the result.
2. What do I predict before running? A starting loss near `ln 2 ≈ 0.6931`; a loss that falls; final probabilities below 1/2 for the rows 00 and 11 and above 1/2 for 01 and 10.
3. What does each field of the record let me check? The parameter count checks the architecture (`2·4 + 2·4 + 1 = 17`). The starting loss checks the untrained state. The probabilities check the task. The trajectory checks the path, not only the end.
4. What is the result evidence of? That this implementation fitted these four rows under this protocol. It is not evidence about inputs that were not in the table: there are none held out.
5. What would make me distrust it? A starting loss far from `ln 2`; a loss that rises; a final loss that changes when the same command is run again.

**By hand, every step.** Task A: from four probabilities to "correct cases" and "mean loss". Use the probabilities that the run below prints: 0.000317, 0.999474, 0.999265, 0.000830 for the targets 0, 1, 1, 0.

1. Threshold each probability at 1/2: `0.000317 < 0.5` gives class 0; `0.999474 ≥ 0.5` gives class 1; `0.999265 ≥ 0.5` gives class 1; `0.000830 < 0.5` gives class 0.
2. Compare with the targets 0, 1, 1, 0: four agreements. Correct training cases: 4.
3. The probability given to the true class is `1 − p` when the target is 0 and `p` when the target is 1: `1 − 0.000317 = 0.999683`, `0.999474`, `0.999265`, `1 − 0.000830 = 0.999170`.
4. The loss of each row is minus the natural logarithm of that probability. For a number close to 1, `−ln(1 − t) ≈ t` when `t` is small. So the four losses are about 0.000317, 0.000526, 0.000735 and 0.000830.
5. Add: `0.000317 + 0.000526 = 0.000843`; `0.000843 + 0.000735 = 0.001578`; `0.001578 + 0.000830 = 0.002408`.
6. Divide by 4: `0.002408/4 = 0.000602`. This is the final mean loss of the record, 0.000602141, to the digits carried.
7. Check the success rule: 4 correct, and `0.000602 < 0.03`. Both hold.

Task B: a run that classifies every row correctly and still fails the rule (exercise 3 of this chapter).

1. Suppose the four probabilities given to the true class are all 0.67.
2. Each row is correct, because 0.67 is on the right side of 1/2.
3. Each loss is `−ln(0.67) ≈ 0.4005`. The mean is 0.4005.
4. `0.4005 < 0.03` is false. The rule is not met.
5. What can lower the loss with no label changing: moving 0.67 toward 1. At 0.97 the loss is `−ln(0.97) ≈ 0.0305`, still a little above 0.03; at 0.98 it is `−ln(0.98) ≈ 0.0202`, below. The labels are the same in all three cases. This is the difference between a metric (the count of correct cases) and the loss.

Task C: updates and passes.

1. Each update uses all 4 rows. So one update processes 4 examples and is one pass.
2. 4000 updates process `4000·4 = 16000` example evaluations, in 4000 passes.
3. If the same data were used in batches of 2, one pass would be `4/2 = 2` updates, and 4000 updates would be 2000 passes. The two counts agree only for full-batch training.

**In Python, line by line.** The run. The lines after the block mirror `experiment` in `from_scratch/train.py`.

<!-- run:NN03-10 -->
```python
import math
import random

XOR = (((0.0, 0.0), 0.0), ((0.0, 1.0), 1.0), ((1.0, 0.0), 1.0), ((1.0, 1.0), 0.0))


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

import json

seed, hidden, rate, steps = 0, 4, 0.5, 4000
p = initialize(2, hidden, seed)
trajectory = [(0, loss_and_gradients(p, 2, hidden, XOR)[0])]
for index in range(steps):
    gradient = loss_and_gradients(p, 2, hidden, XOR)[1]
    p = [value - rate * g for value, g in zip(p, gradient)]
    if (index + 1) % 500 == 0:
        trajectory.append((index + 1, loss_and_gradients(p, 2, hidden, XOR)[0]))
probabilities = [sigmoid(forward(p, 2, hidden, x)[1]) for x, _ in XOR]
correct = sum(int(q >= 0.5) == int(y) for q, (_, y) in zip(probabilities, XOR))
record = {"seed": seed, "hidden_width": hidden, "parameters": len(p), "learning_rate": rate,
          "starting_step": 0, "completed_steps": steps,
          "starting_loss": round(trajectory[0][1], 9), "final_loss": round(trajectory[-1][1], 9),
          "probabilities_in_00_01_10_11_order": [round(q, 6) for q in probabilities],
          "correct_training_cases": correct}
print(json.dumps(record, indent=1))
print("trajectory (loss after the stated number of updates):")
for step, loss in trajectory:
    print(f"  step {step:4d}  loss {loss:.9f}")
print("criterion: 4 correct and final loss below 0.03 ->", correct == 4 and trajectory[-1][1] < 0.03)
by_hand = [-math.log(q if y == 1.0 else 1.0 - q) for q, (_, y) in zip(probabilities, XOR)]
print("loss of each row:", [round(value, 6) for value in by_hand], " mean:", round(sum(by_hand) / 4, 9))
```

<!-- out:NN03-10 -->
```text
{
 "seed": 0,
 "hidden_width": 4,
 "parameters": 17,
 "learning_rate": 0.5,
 "starting_step": 0,
 "completed_steps": 4000,
 "starting_loss": 0.694196128,
 "final_loss": 0.000602141,
 "probabilities_in_00_01_10_11_order": [
  0.000317,
  0.999474,
  0.999265,
  0.00083
 ],
 "correct_training_cases": 4
}
trajectory (loss after the stated number of updates):
  step    0  loss 0.694196128
  step  500  loss 0.012081380
  step 1000  loss 0.003608312
  step 1500  loss 0.002025863
  step 2000  loss 0.001390171
  step 2500  loss 0.001052248
  step 3000  loss 0.000843991
  step 3500  loss 0.000703310
  step 4000  loss 0.000602141
criterion: 4 correct and final loss below 0.03 -> True
loss of each row: [0.000317, 0.000526, 0.000736, 0.00083]  mean: 0.000602141
```

- `trajectory = [(0, ...)]` starts the list with the loss before any update.
- The loop computes the gradient, builds the new parameter list, and every 500 updates records the loss of the new parameters. `(index + 1) % 500 == 0` is true when the number of completed updates is a multiple of 500: `index` counts from 0, so after the body has run for `index = 499`, 500 updates are complete.
- `probabilities = [sigmoid(forward(p, 2, hidden, x)[1]) for x, _ in XOR]` runs the forward pass for each row, takes the logit (element 1 of the returned pair) and turns it into a probability.
- `sum(int(q >= 0.5) == int(y) for ...)` counts the rows where the thresholded prediction equals the target. `True` counts as 1 in a sum.
- `json.dumps(record, indent=1)` turns the dictionary into JSON text with one field per line.
- The last two lines repeat Task A in code: the loss of each row from its probability, and the mean.

What to notice: the starting loss 0.694196128, the final loss 0.000602141, the four probabilities and every trajectory value agree with the first report of the recorded file `results/xor_reference.json` and with the row for seed 0 in the [experiment report](EXPERIMENT_REPORT.md), to the digits printed. The record was made on another machine with another Python version; here the numbers agree, and the report explains why agreement to the last digit is not guaranteed in general. The loss falls by a factor of about 57 in the first 500 updates (0.6942 to 0.0121) and then slowly: from 3500 to 4000 updates it falls from 0.000703 to 0.000602. The four row losses are 0.000317, 0.000526, 0.000736 and 0.00083, the numbers of Task A (the third differs in its last digit because Task A used the approximation `−ln(1−t) ≈ t`).

**Picture.**

![A line plot of the mean training loss against the number of updates from 0 to 4000 for the five seeds 0 to 4, on a logarithmic vertical axis from 0.0003 to 1. All five curves start at about 0.69, fall steeply during the first few hundred updates and then fall slowly to about 0.001. A dashed horizontal line marks ln 2 ≈ 0.693 and a dotted horizontal line marks the success threshold 0.03. Each curve has its own line style and marker.](../../figures/NN03_loss_curves.png)

**Moving picture.** [The boundary moves while the network trains](../../viz/pages/NN03_boundary_moves_while_training.html) Replay the four XOR rows through the lesson’s network with 4 tanh units, learning rate 0.5 and 4000 full-batch updates. The page computes its own runs with MathX.rng seeds 0 and 1, so its initial weights differ from Python Random; an all-zero start shows the stalled case. Open the file in a browser (double-click it; it needs no server and no internet). It has 7 steps with a line to say aloud at each, an update slider, an initialization choice and a Play control, 2 questions to answer before you look, and a Python program that prints the same numbers. Count the parameters and compute the mean loss at the all-zero start by hand first.

Look first at the left edge: all five curves start near the dashed line `ln 2`, the zero-logit baseline for this mean loss. The horizontal axis is the number of updates. The vertical axis is the mean loss on a logarithmic scale: each step up the axis multiplies by ten, so a straight falling line would mean "divided by the same factor in every interval". The curves are told apart by line style and marker as well as colour. The dotted line is the threshold 0.03 of the success rule; every curve crosses it within the first few hundred updates. Notice the flat start of some curves: for the first hundred updates or so the loss stays near `ln 2` (the next section's table shows 0.5913 after 100 updates for seed 0) before it drops. Conclude: all five declared seeds meet the rule, the path is not a straight line, and a run stopped after 50 updates would have looked like a failure.

**In Python, line by line.** The same experiment with PyTorch's building blocks. `torch.nn.Linear(2, 4)` is a layer that holds a weight table of shape `(4, 2)` and a bias of shape `(4,)` and computes `x @ W.T + b`. `torch.nn.Sequential` chains layers. The snippet copies the same starting numbers into the layers, so that the two programs can be compared digit by digit.

<!-- run:NN03-11 -->
```python
import math
import random

import torch

rng = random.Random(0)                                    # the same draws as Network.initialize(2, 4, seed=0)
W0 = [rng.uniform(-1, 1) / math.sqrt(2) for _ in range(8)]
v0 = [rng.uniform(-1, 1) / math.sqrt(4) for _ in range(4)]

model = torch.nn.Sequential(torch.nn.Linear(2, 4), torch.nn.Tanh(), torch.nn.Linear(4, 1)).double()
with torch.no_grad():
    model[0].weight.copy_(torch.tensor(W0, dtype=torch.float64).reshape(4, 2))
    model[0].bias.zero_()
    model[2].weight.copy_(torch.tensor(v0, dtype=torch.float64).reshape(1, 4))
    model[2].bias.zero_()

X = torch.tensor([[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0]], dtype=torch.float64)
y = torch.tensor([0.0, 1.0, 1.0, 0.0], dtype=torch.float64)
loss_fn = torch.nn.BCEWithLogitsLoss()
opt = torch.optim.SGD(model.parameters(), lr=0.5)

print("parameters:", sum(p.numel() for p in model.parameters()))
for step in range(4001):
    loss = loss_fn(model(X).squeeze(1), y)
    if step % 500 == 0:
        print(f"step {step:4d}  loss {loss.item():.9f}")
    if step == 4000:
        break
    opt.zero_grad()
    loss.backward()
    opt.step()
print("probabilities:", [round(q, 6) for q in torch.sigmoid(model(X).squeeze(1)).tolist()])
```

<!-- out:NN03-11 -->
```text
parameters: 17
step    0  loss 0.694196128
step  500  loss 0.012081380
step 1000  loss 0.003608312
step 1500  loss 0.002025863
step 2000  loss 0.001390171
step 2500  loss 0.001052248
step 3000  loss 0.000843991
step 3500  loss 0.000703310
step 4000  loss 0.000602141
probabilities: [0.000317, 0.999474, 0.999265, 0.00083]
```

- The first three lines after the imports repeat the draws of `initialize(2, 4, 0)`: eight input weights, then four output weights, from `random.Random(0)`.
- `torch.nn.Sequential(Linear(2, 4), Tanh(), Linear(4, 1)).double()` builds the network: input weights and hidden biases, tanh, output weights and output bias. `.double()` converts all parameters to 64-bit floats.
- `with torch.no_grad():` switches off the recording of operations while the starting values are written. `copy_` writes values into an existing parameter; `.reshape(4, 2)` arranges the eight numbers as four rows of two, the hidden-neuron order of the layout.
- `torch.nn.BCEWithLogitsLoss()` is the mean binary cross-entropy from logits.
- `model(X).squeeze(1)` runs the forward pass on all four rows and removes the axis of length one, so that the logits have shape `(4,)` like `y`.
- At loop index `step = k`, the parameters have undergone `k` updates. When `k` is a multiple of 500, the loop prints their loss. It then performs update `k+1` with `opt.zero_grad()`, `loss.backward()`, `opt.step()`, except at `k=4000`, where it stops after measuring. Thus the line labelled 500 reports the loss after update 500 and before update 501.

What to notice: 17 parameters, and the nine printed losses equal the plain Python trajectory to nine decimals. The library's layers, loss and optimizer compute the same numbers as the 50 lines of plain Python. What the library adds is the backward pass for any network you can write, not a different algorithm.

**Common mistake.** Reporting, as "the loss after update k", the loss that was computed together with the gradient of update k. That loss belongs to the parameters before the update.

<!-- run:NN03-12 -->
```python
import math
import random

XOR = (((0.0, 0.0), 0.0), ((0.0, 1.0), 1.0), ((1.0, 0.0), 1.0), ((1.0, 1.0), 0.0))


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



p = initialize(2, 4, 0)
print("update  loss returned with the gradient  loss after the update")
for update in (1, 2, 3):
    loss_with_gradient, gradient = loss_and_gradients(p, 2, 4, XOR)
    p = [value - 0.5 * g for value, g in zip(p, gradient)]
    loss_after = loss_and_gradients(p, 2, 4, XOR)[0]
    print(f"{update:6d}  {loss_with_gradient:.9f}                      {loss_after:.9f}")
```

<!-- out:NN03-12 -->
```text
update  loss returned with the gradient  loss after the update
     1  0.694196128                      0.693874484
     2  0.693874484                      0.693627427
     3  0.693627427                      0.693429571
```

Each "loss returned with the gradient" equals the "loss after the update" of the row above it: 0.693874484 appears as the after-loss of update 1 and as the with-gradient loss of update 2. A program that logs the first column under the heading "after update k" is off by one update. What it produces: curves from two programs that differ by one step, and a "final loss" that is not the loss of the saved parameters. How to notice: evaluate the saved parameters once more and compare with the last logged loss. The repair is what `train.py` does: it computes a fresh loss after selected updates and states which parameter version each number describes. Note that `step` in `from_scratch/network.py` returns the loss from before its update, and the runner does not use that return value for its trajectory.

**Why a researcher cares.** Every claim in a paper's training section is a reading of a record like this one. The questions asked here are the questions a reviewer asks: which parameter version does this loss describe, on which data, under a protocol fixed when? The main tutorial's [Chapter 44, section 44.3](../../../tutorial/44_debugging_training_runs.md) is about reading the shape of a curve to choose the next test, and its "first 100 steps checklist" in section 44.1 starts by recording the source, the command, the configuration and the seeds before the run. When the record is misread, a model that memorized four rows is reported as one that "solves XOR", and a number measured on training data is quoted as accuracy.

## Interrupt and resume deliberately

Create your `learner/` directory if it does not exist. These commands save an explicit checkpoint path and then train 600 additional steps:

```bash
mkdir -p learner
uv run --offline python research/neural_networks/from_scratch/train.py --seed 0 --steps 400 --save learner/xor-checkpoint.json
uv run --offline python research/neural_networks/from_scratch/train.py --resume learner/xor-checkpoint.json --steps 600 --save learner/xor-resumed.json
```

The saved record includes architecture, parameters, completed-step count, learning rate, seed, schema version, and a task identifier tied to this fixed XOR dataset. The resumed record ends at 1000 total steps. When resuming, the checkpoint's architecture, rate, and seed are authoritative; initialization flags do not redefine that existing state. Use a new output path when retaining an older checkpoint for comparison; `--save` writes the requested file.

Plain full-batch gradient descent has no momentum or adaptive optimizer state, and no randomness is consumed after initialization. Thus these fields suffice for the tested continuation. Adding shuffling, dropout, momentum, Adam, a schedule, or a different data source changes the state that must be saved. A checkpoint that loads without an error is weaker evidence than a resumed run that agrees with the uninterrupted reference.

### Step by step: interrupt and resume deliberately

This part answers one question with a run: which numbers must a checkpoint hold so that "stop, save, load, continue" gives exactly the same result as "never stop"? It then adds momentum to the optimizer and shows the checkpoint that used to be complete failing.

Words used below:

- A **checkpoint** is a saved copy of the state of a training run, written so that the run can continue later.
- To **resume** is to load a checkpoint and continue training.
- **Serialization** is turning values in memory into text or bytes that can be stored in a file. `json.dumps` serializes; `json.loads` reads back.
- **Momentum** is a change to the update rule: the optimizer keeps one extra number per parameter, the **velocity**, which is a running total of past gradients. The rule used below (PyTorch's form) is `velocity = μ·velocity + gradient`, then `parameter = parameter − rate·velocity`, with `μ` (read "mu") a fixed number such as 0.9.

**Say it aloud.**

- "A run of 300 updates must equal a run of 123 updates, a save, a load, and 177 more updates." `123 + 177 = 300`.
- `resumed == full` reads "resumed equals full": the two parameter lists are compared float by float, with no tolerance.
- `velocity = μ·velocity + gradient` reads "velocity gets mu times velocity plus gradient."
- Do not say "the checkpoint loaded, so resuming works." Loading without an error shows that the file can be read. Only the comparison with an uninterrupted run shows that the state was complete.

**How to think about it.**

1. What is the state of this training run? Ask what the next update reads. For plain full-batch gradient descent the next update reads the parameters, the learning rate and the data. Nothing else.
2. What must be saved? Everything the next update reads that is not rebuilt from the source code: the parameters and the learning rate. The companion checkpoint adds the architecture, the completed-step count, the seed, a schema number and a task name, so that a file cannot be loaded into the wrong experiment without notice.
3. What changes when the optimizer changes? With momentum the next update also reads the velocity. With a learning-rate schedule it reads the step count. With shuffled batches it reads the state of the random generator. Each of these becomes part of the state.
4. What is the test? Equality with the uninterrupted run. Here exact equality is the right criterion, because the two computations perform the same floating-point operations in the same order.
5. What would break exact equality without any bug? A different order of additions, as in some parallel GPU operations (exercise 6 of this chapter). Then the criterion must be a stated tolerance, with its own evidence.

**By hand, every step.** Use the smallest possible problem so that every number can be checked: one parameter `w`, loss `L(w) = w²/2`, whose derivative is `w`. Start at `w = 1`, rate `η = 0.1`, momentum `μ = 0.9`, velocity 0.

Two updates without interruption:

1. Gradient at `w = 1`: `g = 1`.
2. Velocity: `0.9·0 + 1 = 1`.
3. Parameter: `1 − 0.1·1 = 0.9`.
4. Gradient at `w = 0.9`: `g = 0.9`.
5. Velocity: `0.9·1 + 0.9 = 1.8`.
6. Parameter: `0.9 − 0.1·1.8 = 0.9 − 0.18 = 0.72`.

Stop after the first update, save only `w = 0.9`, resume with velocity 0:

7. Gradient at `w = 0.9`: `g = 0.9`.
8. Velocity: `0.9·0 + 0.9 = 0.9`. (The saved file had no velocity, so it starts at zero again.)
9. Parameter: `0.9 − 0.1·0.9 = 0.9 − 0.09 = 0.81`.

10. Compare: 0.72 without interruption, 0.81 after the incomplete resume. They differ by 0.09, which is `η·μ·(old velocity) = 0.1·0.9·1`. The file loaded without any error.
11. Save `w = 0.9` and the velocity 1, resume: velocity `0.9·1 + 0.9 = 1.8`, parameter `0.9 − 0.18 = 0.72`. Equal to step 6.
12. Check with plain gradient descent (`μ = 0`, no velocity): uninterrupted `1 → 0.9 → 0.81`; resumed from `w = 0.9`: `0.9 − 0.1·0.9 = 0.81`. Equal, with only `w` saved. The state of the plain optimizer is the parameter alone.

**In Python, line by line.** The same comparison on the XOR network. The first half mirrors the companion test `test_checkpoint_resume_matches_uninterrupted` (seed 3, 123 + 177 against 300) and the fields of `checkpoint` in `from_scratch/network.py`. The file is written into the folder where the snippet runs.

<!-- run:NN03-13 -->
```python
import math
import random

XOR = (((0.0, 0.0), 0.0), ((0.0, 1.0), 1.0), ((1.0, 0.0), 1.0), ((1.0, 1.0), 0.0))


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

import json
from pathlib import Path


def train(p, steps, rate):
    for _ in range(steps):
        gradient = loss_and_gradients(p, 2, 4, XOR)[1]
        p = [value - rate * g for value, g in zip(p, gradient)]
    return p


# Plain gradient descent: 300 updates in one run, against 123 updates, a file, and 177 more.
full = train(initialize(2, 4, 3), 300, 0.5)
prefix = train(initialize(2, 4, 3), 123, 0.5)
record = {"schema": 1, "task": "xor_full_batch_v1", "inputs": 2, "hidden": 4, "parameters": prefix,
          "completed_steps": 123, "learning_rate": 0.5, "seed": 3}
Path("xor-checkpoint.json").write_text(json.dumps(record, indent=2) + "\n")
loaded = json.loads(Path("xor-checkpoint.json").read_text())
print("fields in the file:", sorted(loaded))
print("the floats survive the file exactly:", loaded["parameters"] == prefix)
resumed = train(loaded["parameters"], 300 - loaded["completed_steps"], loaded["learning_rate"])
print("plain gradient descent: resumed == uninterrupted:", resumed == full)
print("   final loss, uninterrupted and resumed:", round(loss_and_gradients(full, 2, 4, XOR)[0], 9),
      round(loss_and_gradients(resumed, 2, 4, XOR)[0], 9))


def train_momentum(p, velocity, steps, rate, mu=0.9):
    for _ in range(steps):
        gradient = loss_and_gradients(p, 2, 4, XOR)[1]
        velocity = [mu * v + g for v, g in zip(velocity, gradient)]
        p = [value - rate * v for value, v in zip(p, velocity)]
    return p, velocity


zeros = [0.0] * 17
full_m, _ = train_momentum(initialize(2, 4, 3), zeros, 300, 0.1)
prefix_m, velocity_m = train_momentum(initialize(2, 4, 3), zeros, 123, 0.1)
saved = json.loads(json.dumps({"parameters": prefix_m, "velocity": velocity_m}))
without, _ = train_momentum(saved["parameters"], zeros, 177, 0.1)
with_velocity, _ = train_momentum(saved["parameters"], saved["velocity"], 177, 0.1)
print("momentum, checkpoint without the velocity: resumed == uninterrupted:", without == full_m)
print("   largest parameter difference:", round(max(abs(a - b) for a, b in zip(without, full_m)), 6))
print("   final losses:", round(loss_and_gradients(full_m, 2, 4, XOR)[0], 6),
      round(loss_and_gradients(without, 2, 4, XOR)[0], 6))
print("momentum, checkpoint with the velocity:    resumed == uninterrupted:", with_velocity == full_m)
```

<!-- out:NN03-13 -->
```text
fields in the file: ['completed_steps', 'hidden', 'inputs', 'learning_rate', 'parameters', 'schema', 'seed', 'task']
the floats survive the file exactly: True
plain gradient descent: resumed == uninterrupted: True
   final loss, uninterrupted and resumed: 0.026406894 0.026406894
momentum, checkpoint without the velocity: resumed == uninterrupted: False
   largest parameter difference: 0.051601
   final losses: 0.009706 0.010302
momentum, checkpoint with the velocity:    resumed == uninterrupted: True
```

- `train(p, steps, rate)` runs plain full-batch gradient descent and returns the final parameter list.
- `full` is the uninterrupted run of 300 updates. `prefix` is a separate run of 123 updates from the same start.
- `record = {...}` holds the eight fields of the companion checkpoint.
- `Path("xor-checkpoint.json").write_text(json.dumps(record, indent=2) + "\n")` serializes the record and writes the file. `Path` (from the standard module `pathlib`) is an object for a file location. `json.loads(Path(...).read_text())` reads it back into a new dictionary.
- `loaded["parameters"] == prefix` checks that the 17 floats that came back from the file are exactly the floats that went in. Python's `repr` of a float is the shortest decimal text that reads back as the same float (Python tutorial, floating-point chapter), and the printed `True` is the measurement that the file preserved every digit here.
- `resumed = train(loaded["parameters"], 300 - loaded["completed_steps"], loaded["learning_rate"])` continues for the remaining 177 updates, using the rate stored in the file. This is what "the checkpoint's rate is authoritative" means in the original text.
- `train_momentum` adds the velocity list. Its two lines inside the loop are the momentum rule.
- `without` resumes from the saved parameters with a zero velocity. `with_velocity` resumes from the saved parameters and the saved velocity.

What to notice:

1. Plain gradient descent: the resumed list equals the uninterrupted list exactly, and the final losses are the same number, 0.026406894.
2. Momentum, velocity not saved: the lists differ. The largest parameter difference is 0.051601, and the final losses are 0.009706 and 0.010302. The file loaded, the run continued, the loss kept falling. Nothing but the comparison reveals the problem.
3. Momentum, velocity saved: exact equality again.

**Common mistake.** Testing a checkpoint by loading it and looking at the loss. What it produces: the incomplete momentum checkpoint above passes that test, because the loss right after loading is correct (the parameters are correct) and it continues to fall. How to notice: run the comparison, uninterrupted against split, and compare the parameters, not only the loss. The repair: save every piece of state that the next update reads, and keep the comparison as a test. A second form of the same mistake is to resume with flags that redefine the saved state, for example a new learning rate on the command line; the companion runner prevents that by treating the checkpoint as authoritative.

**Why a researcher cares.** Long runs are interrupted: a job reaches its time limit, a machine restarts. If resuming changes the computation, then the curve after the interruption belongs to a different experiment, and comparisons across runs that were interrupted at different times are not comparisons of the method. The main tutorial reproduces a real case in [Chapter 44, section 44.2, case (r), "Resume restarts the schedule"](../../../tutorial/44_debugging_training_runs.md), and [Chapter 60, section 60.5, "A checkpoint is the state of a computation"](../../../tutorial/60_testing_ml_code.md) turns the comparison of this section into a regression test for a GPT with an adaptive optimizer. For the Adam optimizer the extra state is two running averages per parameter and a step count; the principle is the one shown here with one velocity.

## Diagnose a failed run from evidence

If a hand-forward value is wrong, inspect feature order, parameter indices, bias placement, and activation. If the forward values are right but gradients fail, inspect each chain-rule factor, averaging, and shared parameter accumulation. If gradients pass but loss rises, inspect step size and update timing before blaming differentiation. If loss is finite but flat, inspect saturation, symmetry, and whether the current parameterization can represent the target.

For this lab, all-zero parameters have a known stationary gradient. Very large hidden preactivations can saturate tanh, making `1−h²` tiny and hindering changes to the input weights. A huge learning rate can jump into such regions or yield unsuitable updates despite initially correct gradients. Training failure should be recorded with the seed, parameters, and measured quantities; explanations are hypotheses until an intervention isolates them.

Once real held-out data exists, low training loss with poor validation performance requires a different diagnosis: overfitting, split mismatch, leakage, label issues, or an unsuitable evaluation objective. Do not introduce a validation conclusion in this XOR lab where no validation dataset exists.

### Step by step: diagnose a failed run from evidence

This part produces three failed runs on purpose, measures the same three quantities in each, and shows how the measurements separate causes that look the same on a loss curve.

Words used below:

- A **symptom** is what you observe: the loss is flat, the loss rises.
- A **diagnosis** is a claim about the cause.
- **Saturation**: tanh is saturated when its input is far from zero. Its output is then close to 1 or −1 and its derivative `1 − h²` is close to 0. A saturated neuron passes almost no gradient to its input weights.
- A **stationary point** is a parameter setting where every derivative is zero. Gradient descent does not move from it.
- An **intervention** is a deliberate change of one factor, made to test a diagnosis.

**Say it aloud.**

- `1 − h²`: "one minus h squared." By meaning: "the slope of tanh at the point where this neuron is working." It lies between 0 and 1. A value of 1 means "in the middle, steepest"; a value near 0 means "saturated, flat".
- The update `θ − η·g`: "theta minus eta times g." With `η = 32` and a derivative of size 0.17, one update moves a parameter by `32·0.17 ≈ 5.4`. Say the size of the step, not only the rate.
- Do not say "the gradient vanished" for a run where the gradient is exactly zero because of symmetry. Reserve "vanishing gradient" for derivatives that become tiny through small factors such as `1 − h²`.

**How to think about it.** The original text gives an order of inspection. Written as questions:

1. Is a hand-computed forward value wrong? Then look at feature order, parameter positions, bias placement and the activation. Do not look at the gradient yet.
2. Is the forward pass right and the gradient check failing? Then look at each chain-rule factor, at the averaging, and at parameters that are used more than once.
3. Does the gradient check pass and the loss rise? Then look at the size of the update (`rate × derivative`) and at the order of the update lines. A passed check only covers its tested states. Inspect the update next, and repeat the derivative check at the state where the loss rises.
4. Is the loss finite and flat? Then measure: are the derivatives exactly zero (a symmetry or a stationary point), or tiny because `1 − h²` is tiny (saturation), or is the model unable to represent the target?
5. For each diagnosis, which measurement would be different if the diagnosis were wrong? Take that measurement.

The three measurements used below: the loss, the largest derivative in size, and the mean of `1 − h²` over all hidden neurons and all four rows.

**By hand, every step.** Task A: how fast tanh saturates. Keep unrounded values between operations; the first few displays round each result to six decimal places.

1. At `a = 0`: `h = tanh(0) = 0`, `1 − h² = 1`.
2. At `a = 1`: `h ≈ 0.761594`, `h² ≈ 0.580026`, `1 − h² ≈ 0.419974`.
3. At `a = 2`: `h ≈ 0.964028`, `h² ≈ 0.929349`, `1 − h² ≈ 0.070651`.
4. At `a = 5`: `h ≈ 0.999909`, `1 − h² ≈ 0.000182`.
5. At `a = 10`: `1 − h² ≈ 8.2·10⁻⁹`.
6. To derive the factor 4, put `q=e^(−2a)`. Dividing the numerator and denominator in chapter 02's formula for tanh by `e^(2a)` gives `tanh(a)=(1−q)/(1+q)`.
7. Subtract the square from one with a common denominator: `1−tanh²(a) = [(1+q)²−(1−q)²]/(1+q)²`. Expand the numerator: `(1+2q+q²)−(1−2q+q²) = 4q`. Thus `1−tanh²(a) = 4e^(−2a)/(1+e^(−2a))²` exactly.
8. For large positive `a`, `q` is close to zero, so `(1+q)²` is close to one. This gives the approximation `1−tanh²(a) ≈ 4e^(−2a)`. Say: "four times e to minus twice a; this approximates the slope on the positive tail." Each increase of `a` by 1 divides this approximation by `e² ≈ 7.39`. For large negative `a`, use `|a|`, since squaring tanh gives the same value at `a` and `−a`.
9. Check at `a = 5`: the exact slope is approximately `0.000181583231`; `4e^(−10) ≈ 0.000181599719`. Both round to `0.000182`, as in step 4.

Task B: the size of the first update at rate 32 against rate 0.5 (run D against run A below).

1. The largest derivative at the start is 0.020268 (first row of both runs).
2. At rate 0.5 the largest parameter change is `0.5·0.020268 ≈ 0.0101`.
3. At rate 32 it is `32·0.020268 ≈ 0.649`.
4. The starting weights have size at most 0.7071. A change of 0.649 is as large as the weights themselves. The derivative describes the loss only for small changes, so nothing promises that such a step lowers the loss. The run shows that it does not: the loss goes from 0.6942 to 0.7502.

**In Python, line by line.** Four runs with the same network code: a reference and three failures.

<!-- run:NN03-14 -->
```python
import math
import random

XOR = (((0.0, 0.0), 0.0), ((0.0, 1.0), 1.0), ((1.0, 0.0), 1.0), ((1.0, 1.0), 0.0))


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



def run(name, p, rate, steps=4000):
    print(name)
    print("    step      loss  largest |derivative|  mean of 1 - h*h")
    for step in range(steps + 1):
        loss, gradient = loss_and_gradients(p, 2, 4, XOR)
        if step in (0, 1, 10, 100, 1000, 3998, 3999, 4000):
            slopes = [1 - value * value for x, _ in XOR for value in forward(p, 2, 4, x)[0]]
            shown = f"{loss:8.4f}" if loss < 1 else f"{loss:8.0f}"
            print(f"    {step:4d}  {shown}  {max(abs(g) for g in gradient):20.6e}  {sum(slopes) / len(slopes):15.6e}")
        if step == steps:
            break                         # final measurement; do not take an extra update
        p = [value - rate * g for value, g in zip(p, gradient)]
    probabilities = [sigmoid(forward(p, 2, 4, x)[1]) for x, _ in XOR]
    print("    correct training cases:", sum(int(q >= 0.5) == int(y) for q, (_, y) in zip(probabilities, XOR)))


base = initialize(2, 4, 0)
run("A. reference: seed 0, rate 0.5", list(base), 0.5)
run("B. all-zero start, rate 0.5", [0.0] * 17, 0.5)
saturated = [100 * w for w in base[0:8]] + [50.0, -50.0, 50.0, -50.0] + base[12:17]
run("C. input weights times 100, hidden biases +50 and -50, rate 0.5", saturated, 0.5)
hidden_gradient = loss_and_gradients(saturated, 2, 4, XOR)[1][6]   # W[3,0] at the start of C
hidden_change = (saturated[6] - 0.5 * hidden_gradient) - saturated[6]
print(f"    C initial W[3,0] derivative: {hidden_gradient:.6e}; stored change after one update: {hidden_change:.6e}")
run("D. seed 0, rate 32", list(base), 32.0)
```

<!-- out:NN03-14 -->
```text
A. reference: seed 0, rate 0.5
    step      loss  largest |derivative|  mean of 1 - h*h
       0    0.6942          2.026779e-02     9.142701e-01
       1    0.6939          1.880863e-02     9.147634e-01
      10    0.6925          1.355654e-02     9.152888e-01
     100    0.5913          4.808654e-02     7.620287e-01
    1000    0.0036          1.505159e-03     2.819652e-01
    3998    0.0006          2.985040e-04     2.178815e-01
    3999    0.0006          2.984227e-04     2.178721e-01
    4000    0.0006          2.983415e-04     2.178628e-01
    correct training cases: 4
B. all-zero start, rate 0.5
    step      loss  largest |derivative|  mean of 1 - h*h
       0    0.6931          0.000000e+00     1.000000e+00
       1    0.6931          0.000000e+00     1.000000e+00
      10    0.6931          0.000000e+00     1.000000e+00
     100    0.6931          0.000000e+00     1.000000e+00
    1000    0.6931          0.000000e+00     1.000000e+00
    3998    0.6931          0.000000e+00     1.000000e+00
    3999    0.6931          0.000000e+00     1.000000e+00
    4000    0.6931          0.000000e+00     1.000000e+00
    correct training cases: 2
C. input weights times 100, hidden biases +50 and -50, rate 0.5
    step      loss  largest |derivative|  mean of 1 - h*h
       0    0.7041          7.362116e-02     6.752544e-10
       1    0.6947          2.811731e-02     6.752544e-10
      10    0.6931          4.136746e-06     6.752544e-10
     100    0.6931          5.402035e-10     6.752544e-10
    1000    0.6931          5.402036e-10     6.752545e-10
    3998    0.6931          5.402039e-10     6.752548e-10
    3999    0.6931          5.402039e-10     6.752548e-10
    4000    0.6931          5.402039e-10     6.752548e-10
    correct training cases: 2
    C initial W[3,0] derivative: -5.397649e-12; stored change after one update: 2.700062e-12
D. seed 0, rate 32
    step      loss  largest |derivative|  mean of 1 - h*h
       0    0.6942          2.026779e-02     9.142701e-01
       1    0.7502          1.675494e-01     9.221921e-01
      10        25          5.000000e-01     5.530000e-05
     100        22          5.000000e-01     9.999932e-07
    1000        30          5.000000e-01     2.812829e-09
    3998        30          5.000000e-01     2.867860e-09
    3999        10          5.000000e-01     2.867897e-09
    4000        30          5.000000e-01     2.867897e-09
    correct training cases: 2
```

- `run(name, p, rate)` trains for 4000 updates and prints the three measurements at updates 0, 1, 10, 100, 1000, 3998, 3999 and 4000. The final iteration measures without updating, so the final loss and class count use the same parameters.
- `slopes = [1 - value * value for x, _ in XOR for value in forward(p, 2, 4, x)[0]]` is a list comprehension with two loops: for each row, for each hidden value, compute `1 − h²`. With 4 rows and 4 hidden neurons the list has 16 numbers.
- `base = initialize(2, 4, 0)` is the declared start for seed 0.
- Run B starts from 17 zeros.
- Run C multiplies the eight input weights by 100 and sets the hidden biases to +50, −50, +50, −50. Every hidden preactivation is then far from zero on every row.
- Run D uses the declared start with the rate 32 where the protocol says 0.5.
- The derivative and slope columns use scientific notation (`.6e`) so tiny nonzero values remain visible. After run C, the extra line checks its initial derivative for `W[3,0]` and subtracts the old stored weight from the updated one. A tiny nonzero slope alone does not prove a stored weight changes; this subtraction measures the change.

Read the four runs as evidence.

| Run | Symptom on the loss curve | Largest derivative | Mean of `1 − h²` | Diagnosis supported by the measurements |
| --- | --- | --- | --- | --- |
| A | falls to 0.0006 | small and nonzero | from 0.91 down to 0.22 | healthy |
| B | flat at 0.6931 from the first update | exactly 0 at every step | exactly 1 | a stationary point caused by symmetry; the neurons are not saturated at all |
| C | flat at 0.6931 after about ten updates | about 0.07 at first, then tiny | about `6.75·10⁻¹⁰` | saturation: hidden-layer derivatives are tiny, so hidden parameters move very little while output-layer changes dominate |
| D | rises to about 25, then alternates between about 30 and 10 at consecutive late updates | 0.5 | from 0.92 to 0.000055 within ten updates | a step that is too large threw the network into the saturated region |

After the first few updates, runs B and C look like the same flat line near `ln 2` at the plotted scale. The mean of `1 − h²` separates them at once: exactly 1 in B and about `6.75·10⁻¹⁰` in C. Run C's extra line shows an initial `W[3,0]` derivative of about `−5.40·10⁻¹²` and a stored change of about `2.70·10⁻¹²`: tiny, but nonzero. The repair for B is a non-symmetric start. The repair for C is a smaller starting scale. Applying B's repair to C, or C's to B, would not help. Run D uses the same derivative formulas as A; its initial check found a largest discrepancy of 7.58 × 10⁻¹¹. That check alone does not validate later states. The comparison supports investigating the rate: the largest derivative 0.5 belongs to the output bias, which jumps back and forth by `32·0.5 = 16` at each update.

One more observation, as a warning about explanations. A test made while this part was written multiplied all the starting weights by 100, input and output weights alike, and the run still reached 4 correct cases. The large output weights gave large derivatives that pulled the network out. So "large weights cause saturation and stall training" was false for that start, and true for run C, which has large input weights, large biases and small output weights. This is the sense of the original sentence "explanations are hypotheses until an intervention isolates them".

**Picture.**

![Two panels with the number of updates on a logarithmic horizontal axis from 1 to 4000. Left: the loss on a logarithmic vertical axis for four runs: the reference run falls from 0.69 to below 0.001; the all-zero run is a flat line at 0.693; the saturated run is flat at 0.693 after a short initial drop; the run with rate 32 oscillates, with late even-update losses near 30 and odd-update losses near 10 shown as separate branches. Right: the mean of one minus h squared for the same four runs: the all-zero run stays at 1, the reference run falls from 0.9 to 0.2, and the saturated run and the run with rate 32 are at or near 0. Each run has its own line style and marker.](../../figures/NN03_failure_curves.png)

Left panel first: the horizontal axis is the number of updates on a logarithmic scale and the vertical axis is the loss, also logarithmic. Find the two flat lines at 0.693: they are runs B and C, and on this panel they cannot be told apart after the first updates. Now the right panel: the same runs, but the vertical axis is the mean of `1 − h²`. Run B is at the top (1.0) and run C is near the bottom (about `6.75·10⁻¹⁰`, visually indistinguishable from 0 on this scale). The four runs differ by line style and marker as well as colour; the legend in the left panel holds for both panels. Run D jumps back and forth. Its marked checkpoints include mostly even late updates; the additional dashed branch shows odd updates from 1001 onward, near loss 10. Consecutive updates 3998–4000 in the printed table expose both phases. Conclude: a loss curve shows that something is wrong; a second measurement, chosen because two diagnoses predict different values for it, shows what.

**Common mistake.** Changing the code that differentiates when the loss rises. In run D the derivative is correct and the rate is the cause. What the mistake produces: hours spent on a correct backward pass, sometimes ending with a wrong "fix" that happens to shrink the step (dividing the gradient by the batch size twice makes every step smaller and can make run D converge). How to notice: run the gradient check first; if it passes, inspect the update next, without ruling out derivative errors at untested states. Then compute `rate × largest derivative` and compare it with the size of the parameters, as in Task B. The repair for run D is a smaller rate, and a record of the failed run with its seed, rate and measurements.

**Why a researcher cares.** Most of the time spent on a research project that trains models goes into runs that do not work yet. A researcher who goes from symptom to measurement to intervention finds the cause in a few short runs; one who goes from symptom to a favourite explanation changes several things at once and learns nothing from the result. The main tutorial's [Chapter 44, section 44.6, "A debugging protocol: bisect the assumptions"](../../../tutorial/44_debugging_training_runs.md) orders the search as data, model, loss, optimizer, infrastructure, and its gallery in section 44.2 pairs each symptom with a diagnostic, a fix and a rerun, starting with case (a), a learning rate that is too high or too low. Chapter 04 of this part produces saturation, dead units and exploding products of derivatives one at a time and repairs each.

## Mental model

Treat a training run as a controlled computation whose intermediate values and state can be inspected. Equations specify the computation, tests compare independent consequences, and experiments measure behavior under recorded conditions. The “engine that learns” picture becomes useful only when you can identify its inputs, state, update rule, and outputs.

## Speaking the language

Say “parameter layout,” “forward cache,” “mean gradient,” “full-batch update,” “seed,” “checkpoint state,” “training loss,” “training cases,” and “held-out evaluation.” Read a run report as evidence with a scope. Avoid calling a four-row fit “production accuracy” or a successful load “verified resumability.”

## Translation practice

“Check every parameter without changing the model” means perturb one parameter, evaluate plus and minus losses with all else fixed, then restore it even if evaluation fails. The Python `try`/`finally` in `gradient_check` enforces the restoration. Repair “a seed saves the trained model”: the seed reconstructs initialization under a compatible runtime, while the checkpoint stores the actual learned parameters and continuation state.

## Exercises

1. For d=3,h=2, list the parameter position ranges and total count.
2. Which test would first reveal a missing tanh derivative factor? Which could reveal a forward bias placed on the wrong neuron?
3. A run predicts every XOR row correctly but has mean BCE 0.4. Has it met the stated criterion? What additional improvement can reduce loss without changing any label?
4. Explain why a momentum optimizer would need more checkpoint state than this lab.
5. Change one experimental factor in a copy of the runner, keeping the five-seed protocol. What must be recorded before comparing the result?
6. Explain why exact equality between split and uninterrupted runs is expected here but may not hold for all parallel GPU kernels.

## Worked solutions

1. W positions 0–5, b 6–7, v 8–9, c 10; total eleven.
2. A nonsaturated, nontrivial finite-difference fixture should detect the missing factor. A hand-forward check with distinct biases can expose the wrong bias placement. A passing gradient check alone might differentiate the wrongly implemented function correctly.
3. It has met the four-label condition but not loss below 0.03. Moving correctly oriented probabilities closer to the corresponding targets can reduce BCE without changing threshold labels.
4. Momentum stores a velocity or accumulated gradient per parameter. Restoring weights without it changes the next update even with the same data and rate. Schedules and random data order would add further state.
5. Record the question, changed factor, fixed factors, seeds, update and compute budget, metrics, and comparison rule. Keep all runs. Separate exploratory tuning from a later confirmation protocol with fresh evaluation data where relevant.
6. This program uses the same sequential operations and complete state, with no stochastic updates. Parallel floating-point reductions can use different addition orders and some kernels can be nondeterministic; an exact-recovery claim on another runtime requires its own controls and evidence.

## Checkpoint

Map each gradient equation to a source line, explain one test that could catch its incorrect implementation, run the five-seed protocol, and demonstrate checkpoint equivalence. State what these results establish and what remains untested. The [research program](README.md) continues into arrays, autodiff, optimization, generalization, architectures, and systems; those advanced stages are still to be developed.

## Thinking like a researcher

### Questions to ask every time

Use this list, in this order, whenever you build or inherit a training program.

1. **State.** Which numbers does the next update read? Parameters, gradients, optimizer state, random state, data position. Can I print each of them?
2. **Layout.** Where is each parameter stored, and does the gradient use the same positions and shapes?
3. **The five lines.** For forward, loss, backward, update and zero: what does each read and what does each write? Is there exactly one clearing of the gradients between two updates?
4. **Before the first update.** Derive the expected loss from the initialization, targets and reduction. For mean unweighted cross-entropy with probabilities near `1/K`, expect loss near `ln K`. If the measured loss misses the justified band, investigate before training.
5. **Derivatives.** Does a gradient check pass at a fixture with nonzero gradients, with a stated step and tolerance?
6. **Update.** Does one step change each parameter by exactly `−rate × derivative`? Does the second step too?
7. **Capacity.** Can the loop drive the loss on a handful of examples to nearly zero?
8. **Negative control.** For each test: which planted bug makes it fail? If none, the test has not earned trust.
9. **Protocol.** Were the seeds, the budget and the success rule written down before the run? Are all runs reported?
10. **Scope.** On which data was each number measured, and what does the result not show?
11. **Resume.** Does a split run equal an uninterrupted run, with every piece of state saved?
12. **Failure.** When a run fails: symptom, measurement that separates the candidate causes, one intervention, rerun.

### Where this lives in real systems

Every pointer below was opened and checked on 2026-12-08.

- The five lines in the GPT training script: `code/03_train_tiny_gpt.py` lines 141 to 144 (`opt.zero_grad()`, `loss.backward()`, `torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)`, `opt.step()`), and in the first script of the course, `code/01_first_taste.py` lines 235 to 238 (`loss.backward()`, the clipping line, `opt.step()`, `opt.zero_grad(set_to_none=True)`).
- The gradient check on real model code: `torch.autograd.gradcheck` at `code/nn/test_nn_nn2.py` lines 71 and 93 and `code/nn/test_nn_nn3.py` lines 20 and 26.
- Missing `zero_grad` measured on a GPT: [Chapter 44, section 44.2, case (h)](../../../tutorial/44_debugging_training_runs.md).
- The overfit-one-batch test and the tiny-model test, and what they prove: [Chapter 44, section 44.6](../../../tutorial/44_debugging_training_runs.md).
- The initial loss near `ln V` for nearly uniform predictions and mean cross-entropy, the gradient check with stated tolerances, checkpoints as state, and mutation testing: [Chapter 60, sections 60.2, 60.5, 60.6 and 60.8](../../../tutorial/60_testing_ml_code.md).
- The split-run comparison for the real training command line: `code/lab_gpt/test_resume.py` (named in Chapter 60, section 60.5).
- What happens to these tests when the numbers are stored in fewer bits: [Chapter 40](../../../tutorial/40_numerics_and_mixed_precision.md), and chapter 04 of this part.

### A small investigation

The reference protocol uses learning rate 0.5 and 4000 updates. This investigation uses a shorter, fixed budget of 2000 full-batch updates. Question: at each tested learning rate, which of seeds 0–4 meets the declared success rule within that budget, with the width and data fixed?

- **Prediction, written before running.** The rule holds for small rates and fails for large rates, with one threshold somewhere between 2 and 32. Below the threshold all five seeds succeed; above it all five fail.
- **Method.** Rates 0.05, 0.5, 2, 8 and 32. Seeds 0 to 4 for each rate. Width 4, full batch, 2000 updates (half of the protocol's budget, so that the snippet runs in about a second). For each run record the final loss and the number of correct training cases.
- **Criterion, decided before running.** A run meets the rule when all 4 cases are correct and the final loss is below 0.03, the rule of the original protocol. The prediction passes if the count of successful seeds, read down the rates, is 5, then possibly more 5s, then only 0s, with no value strictly between 0 and 5.

<!-- run:NN03-15 -->
```python
import math
import random

XOR = (((0.0, 0.0), 0.0), ((0.0, 1.0), 1.0), ((1.0, 0.0), 1.0), ((1.0, 1.0), 0.0))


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



def train(p, steps, rate):
    for _ in range(steps):
        gradient = loss_and_gradients(p, 2, 4, XOR)[1]
        p = [value - rate * g for value, g in zip(p, gradient)]
    return p


print("rate   " + "".join(f"seed {seed}          " for seed in range(5)) + "seeds that meet the rule")
for rate in (0.05, 0.5, 2.0, 8.0, 32.0):
    cells, met = [], 0
    for seed in range(5):
        p = train(initialize(2, 4, seed), 2000, rate)
        loss = loss_and_gradients(p, 2, 4, XOR)[0]
        probabilities = [sigmoid(forward(p, 2, 4, x)[1]) for x, _ in XOR]
        correct = sum(int(q >= 0.5) == int(y) for q, (_, y) in zip(probabilities, XOR))
        met += correct == 4 and loss < 0.03
        shown = f"{loss:8.4f}" if loss < 1 else " above 1"
        cells.append(f"{shown} {correct}/4  ")
    print(f"{rate:<6} " + "".join(cells) + f"{met}/5")
```

<!-- out:NN03-15 -->
```text
rate   seed 0          seed 1          seed 2          seed 3          seed 4          seeds that meet the rule
0.05     0.1514 4/4    0.0495 4/4    0.1219 4/4    0.0545 4/4    0.1816 4/4  0/5
0.5      0.0014 4/4    0.0025 4/4    0.0028 4/4    0.0025 4/4    0.0023 4/4  5/5
2.0      0.0003 4/4    0.0006 4/4    0.0006 4/4    0.0006 4/4    0.0005 4/4  5/5
8.0      0.0001 4/4   above 1 3/4    0.0003 4/4   above 1 3/4    0.0001 4/4  3/5
32.0    above 1 2/4   above 1 2/4   above 1 2/4   above 1 2/4   above 1 2/4  0/5
```

How the snippet works: `train` is the plain loop. For each rate and seed it trains, evaluates the final loss, counts the correct cases and adds one to `met` when both parts of the rule hold (`True` counts as 1). A loss of 1 or more is printed as "above 1", because the exact value of a diverged run carries no information.

- **Result.** The prediction fails in two places. At rate 0.05 no seed meets the rule: all five runs classify 4 of 4 cases, but their losses (0.0495 to 0.1816) are above 0.03. The rate is not too large; the budget of 2000 updates is too small for it. At rate 8 three seeds meet the rule and two do not (seeds 1 and 3 end with 3 of 4 cases and a loss above 1). At rates 0.5 and 2 all five seeds succeed, and at rate 32 none does.
- **What this shows.** Success is not a property of the rate alone. It depends on the rate together with the budget (rate 0.05) and on the rate together with the starting point (rate 8). A report of rate 8 on seed 0 alone would say "works"; on seed 1 alone, "fails". Five seeds fixed in advance show a rate at which the method is unreliable.
- **What would have changed my mind.** A count of 5 at rate 0.05 would have meant that 2000 updates suffice for these five seeds at rate 0.05. Smaller rates need separate checks; this count would say nothing about them. Counts of only 5 and 0 would have supported a sharp threshold.
- **What it does not show.** Nothing about other widths, other data, or more than five seeds. Three of five is a small sample: it shows that failures happen at rate 8, not how often.

### Say it in one minute

Practise this aloud until you can say it without reading.

"A training loop repeats five lines. Forward computes the output and keeps a cache. Loss turns the output and the target into one number. Backward adds the derivative of that number into the gradient storage of every parameter. Update subtracts the rate times the derivative from every parameter, all at the same time. Zero clears the gradient storage. Only the update writes to the parameters; backward and zero write to the gradients. Before I trust a network I run tests with independent oracles: the shapes; one forward value computed by hand; the loss before training, whose baseline follows from the initialization and objective (near the natural log of the class count for nearly uniform probabilities and mean unweighted cross-entropy); a gradient check by central differences at a point where the gradients are not zero; a check that one step equals old minus rate times gradient, twice; and overfitting a handful of examples. Then I plant bugs and check that each one is caught, because a missing zero or a doubled update still trains. The experiment itself runs under a protocol written in advance: the seeds, the budget and the success rule. A checkpoint must hold everything the next update reads, and the test is that a split run equals an uninterrupted run. When a run fails I measure before I explain."

## More practice, fully worked

Work each problem on paper before you read its solution. The problems go from routine to hard.

**Problem 1 (by hand).** For input width `d=2` and hidden width `h=3`, give the position ranges of the four parameter groups and the total count. At which positions are `W_(2,0)`, `b_1` and `v_2` (zero-based indices)?

*Solution.*

1. Input weights: `d·h = 2·3 = 6` numbers, positions 0 through 5.
2. Hidden biases: 3 numbers, starting at position 6: positions 6 through 8.
3. Output weights: 3 numbers, starting at position 9: positions 9 through 11.
4. Output bias: position 12.
5. Total: `6 + 3 + 3 + 1 = 13`. By the formula: `d·h + 2·h + 1 = 6 + 6 + 1 = 13`. The same.
6. `W_(2,0)`: `j·d + k = 2·2 + 0 = 4`.
7. `b_1`: `d·h + j = 6 + 1 = 7`.
8. `v_2`: `d·h + h + j = 6 + 3 + 2 = 11`.
9. Check by counting: the rows of `W` occupy (0, 1), (2, 3), (4, 5); row 2 starts at position 4. The biases occupy 6, 7, 8; the second one is 7. The output weights occupy 9, 10, 11; the third one is 11.

**Problem 2 (by hand: one complete training step).** The smallest network has `W=0`, `b=0`, `v=−2`, `c=0`. The example is `x=1`, `y=0`. The rate is 0.2. Compute the forward values, the loss, the four derivatives, the updated parameters, and the loss after the update.

*Solution.*

1. `a = 0·1 + 0 = 0`.
2. `h = tanh(0) = 0`.
3. `z = (−2)·0 + 0 = 0`.
4. `p = σ(0) = 1/2`.
5. Loss with `y=0`: `−ln(1 − p) = −ln(1/2) = ln 2 ≈ 0.693147`.
6. `δ = p − y = 1/2 − 0 = 1/2`.
7. `∂ℓ/∂c = δ = 1/2`.
8. `∂ℓ/∂v = δ·h = (1/2)·0 = 0`.
9. `δ_hidden = δ·v·(1 − h²) = (1/2)·(−2)·1 = −1`.
10. `∂ℓ/∂b = −1`.
11. `∂ℓ/∂W = δ_hidden·x = (−1)·1 = −1`.
12. Gradient in the layout `[W, b, v, c]`: `[−1, −1, 0, 1/2]`.
13. Update: `W = 0 − 0.2·(−1) = 0.2`; `b = 0 − 0.2·(−1) = 0.2`; `v = −2 − 0.2·0 = −2`; `c = 0 − 0.2·(1/2) = −0.1`.
14. New forward pass: `a = 0.2·1 + 0.2 = 0.4`; `h = tanh(0.4) ≈ 0.379949`; `z = −2·tanh(0.4) − 0.1 ≈ −0.859898`; `p = σ(z) ≈ 0.297361`.
15. New loss: `−ln(1 − p) ≈ 0.352912`, using the unrounded `p`. The displays keep six decimal places.
16. Check of the direction: the target is 0, so the logit should fall. It went from 0 to −0.859898, and the loss fell from 0.693147 to 0.352912.
17. Check of one derivative by a central difference on `c` with `ε = 0.1`: with `h = 0` the logit equals `c`, and the loss for `y=0` is `ln(1+e^c)`. `[ln(1+e^0.1) − ln(1+e^(−0.1))]/0.2 = 0.1/0.2 = 0.5`, using the identity `ln(1+e^t) − ln(1+e^(−t)) = t`. It equals `∂ℓ/∂c = 1/2`.

**Problem 3 (find and repair the error).** A student's loop keeps one gradient list for the whole run. The run prints the two blocks below. Which line is missing in the second version, what is the first step at which the two versions differ, and why does the loss in the faulty version look better?

<!-- run:NN03-16 -->
```python
import math

x, y, rate = 2.0, 1.0, 0.1


def train(zero_the_gradients):
    params = [0.0, 0.0, 3.0, 0.0]          # layout [W, b, v, c]
    grads = [0.0, 0.0, 0.0, 0.0]
    for step in (1, 2, 3):
        W, b, v, c = params
        h = math.tanh(W * x + b)
        p = 1.0 / (1.0 + math.exp(-(v * h + c)))
        loss = -math.log(p)
        delta = p - y
        hidden_delta = delta * v * (1.0 - h * h)
        grads[0] += hidden_delta * x
        grads[1] += hidden_delta
        grads[2] += delta * h
        grads[3] += delta
        print(f"  step {step}: loss {loss:.6f}  gradient used {[round(g, 6) for g in grads]}")
        params = [value - rate * g for value, g in zip(params, grads)]
        if zero_the_gradients:
            grads = [0.0, 0.0, 0.0, 0.0]
    return params


print("with the zeroing line:")
good = train(True)
print("without the zeroing line:")
bad = train(False)
print("final parameters, with:   ", [round(value, 6) for value in good])
print("final parameters, without:", [round(value, 6) for value in bad])
```

<!-- out:NN03-16 -->
```text
with the zeroing line:
  step 1: loss 0.693147  gradient used [-3.0, -1.5, 0.0, -0.5]
  step 2: loss 0.132344  gradient used [-0.443719, -0.221859, -0.078733, -0.123961]
  step 3: loss 0.109344  gradient used [-0.32062, -0.16031, -0.072166, -0.103578]
without the zeroing line:
  step 1: loss 0.693147  gradient used [-3.0, -1.5, 0.0, -0.5]
  step 2: loss 0.132344  gradient used [-3.443719, -1.721859, -0.078733, -0.623961]
  step 3: loss 0.054110  gradient used [-3.490463, -1.745232, -0.127366, -0.676633]
final parameters, with:    [0.376434, 0.188217, 3.01509, 0.072754]
final parameters, without: [0.993418, 0.496709, 3.02061, 0.180059]
```

*Solution.*

1. The two versions use the same gradient at step 1, `[-3.0, -1.5, 0.0, -0.5]`, and reach the same parameters and the same loss at the start of step 2, 0.132344.
2. At step 2 the correct version uses `[-0.443719, -0.221859, -0.078733, -0.123961]`. The faulty version uses `[-3.443719, -1.721859, -0.078733, -0.623961]`.
3. Subtract entry by entry: `−3.443719 − (−0.443719) = −3`, `−1.721859 − (−0.221859) = −1.5`, `−0.078733 − (−0.078733) = 0`, `−0.623961 − (−0.123961) = −0.5`. The difference is exactly the gradient of step 1. So the faulty version adds each new gradient to the old total: the line that zeroes the gradients is missing (in the code, the branch `if zero_the_gradients:` is skipped).
4. First step that differs: step 2. Step 1 is correct because the list starts at zero. A test that runs one step cannot see this bug.
5. Why the loss looks better (0.054110 against 0.109344 at step 3): on this one-example problem all the gradients point the same way, so the accumulated total acts like a larger rate, and a larger rate happens to help here. That is luck of the problem. On a problem where the gradient changes direction, the stale part of the total pushes the wrong way.
6. The repair: clear the list once per update (`grads = [0.0, 0.0, 0.0, 0.0]` after the update, or `opt.zero_grad()` in PyTorch).
7. The test that would have caught it: the update contract, checked for two consecutive steps (test 5 of this chapter).

**Problem 4 (explain aloud).** A colleague starts training a classifier with 10 classes, nearly uniform initial probabilities and mean unweighted cross-entropy. The first printed loss is 2.31. A second colleague's 10-class model prints 0.4 as its first loss, and a third prints 9.2. Explain aloud, in under a minute, what each number suggests.

*Model answer.* "Under the stated initialization, each of the ten classes has probability near one tenth, and the loss is minus the log of one tenth, which is the log of ten, about 2.30. So 2.31 is consistent with this baseline: the loss, the targets and the output layer are probably wired together correctly. 0.4 before any training is far below the baseline. Given the stated nearly uniform probabilities, I would check for target leakage, previously trained weights, or a loss divided by something too large. 9.2 is far above the baseline. I would suspect a loss that is summed where it should be averaged — 9.2 is four times 2.3, so summing four losses near ln 10 would give about this — or output scores that are much too large at the start. In both cases I stop and inspect before training. The number alone does not tell me which cause it is; it tells me where to look."

**Problem 5 (coding).** A gradient function divides by the batch size twice. Write a test that catches this bug, and show by a run that the test "training lowers the loss" does not catch it. Use a model with no hidden layer (logistic regression: `z = w·x + b`), so that the whole program is short.

*Solution.*

<!-- run:NN03-17 -->
```python
import math

DATA = (((0.5, -1.0), 1.0), ((1.5, 0.5), 0.0), ((-1.0, 2.0), 1.0), ((2.0, 1.0), 0.0))


def mean_loss(w, b):
    total = 0.0
    for (x1, x2), y in DATA:
        z = w[0] * x1 + w[1] * x2 + b
        total += max(z, 0.0) - z * y + math.log1p(math.exp(-abs(z)))
    return total / len(DATA)


def gradient(w, b, bug=False):
    g = [0.0, 0.0, 0.0]                           # layout [w0, w1, b]
    for (x1, x2), y in DATA:
        z = w[0] * x1 + w[1] * x2 + b
        delta = 1.0 / (1.0 + math.exp(-z)) - y
        g[0] += delta * x1 / len(DATA)
        g[1] += delta * x2 / len(DATA)
        g[2] += delta / len(DATA)
    if bug:
        g = [value / len(DATA) for value in g]    # the planted bug: a second division by the batch size
    return g


def worst_relative_error(w, b, bug, step=1e-5):
    analytic = gradient(w, b, bug)
    worst = 0.0
    for i in range(3):
        plus, minus = [w[0], w[1], b], [w[0], w[1], b]
        plus[i] += step
        minus[i] -= step
        numeric = (mean_loss(plus[:2], plus[2]) - mean_loss(minus[:2], minus[2])) / (2 * step)
        worst = max(worst, abs(numeric - analytic[i]) / max(abs(numeric), abs(analytic[i]), 1e-12))
    return worst


def test_gradient(bug):
    worst = worst_relative_error([0.3, -0.2], 0.1, bug)
    assert worst < 1e-6, f"worst relative error {worst:.4f}"


def test_training_lowers_loss(bug):
    w, b = [0.3, -0.2], 0.1
    before = mean_loss(w, b)
    for _ in range(200):
        g = gradient(w, b, bug)
        w, b = [w[0] - 0.5 * g[0], w[1] - 0.5 * g[1]], b - 0.5 * g[2]
    after = mean_loss(w, b)
    assert after < before, f"loss went from {before:.4f} to {after:.4f}"
    return before, after


for bug in (False, True):
    for test in (test_gradient, test_training_lowers_loss):
        try:
            result = test(bug)
            extra = "" if result is None else f"  (loss {result[0]:.4f} -> {result[1]:.4f})"
            print(f"bug={bug!s:<5} {test.__name__:<26} pass{extra}")
        except AssertionError as error:
            print(f"bug={bug!s:<5} {test.__name__:<26} FAIL: {error}")
```

<!-- out:NN03-17 -->
```text
bug=False test_gradient              pass
bug=False test_training_lowers_loss  pass  (loss 0.8620 -> 0.0262)
bug=True  test_gradient              FAIL: worst relative error 0.7500
bug=True  test_training_lowers_loss  pass  (loss 0.8620 -> 0.0999)
```

1. `mean_loss` is the mean binary cross-entropy of the four examples in the stable form.
2. `gradient` adds `δ·x₁/n`, `δ·x₂/n` and `δ/n` for each example: the gradient of the mean loss. With `bug=True` it divides the finished list by `n` again.
3. `worst_relative_error` perturbs each of the three parameters by `±10⁻⁵`, forms the central difference, and returns the largest relative error against the analytic value.
4. Reading the output: with the bug, the gradient test fails with relative error approximately 0.75, printed as `0.7500`. For an exact nonzero derivative `g` above the denominator floor, comparing `g/4` with `g` gives `|g/4 − g|/|g| = 3/4`. The finite-difference estimate makes the measured ratio approximate. Its size is consistent with a second division by the batch size.
5. The training test passes with the bug: the loss goes from 0.8620 to 0.0999. A gradient that is too small by a constant factor still points downhill; it acts like a rate four times smaller. The correct code reaches 0.0262 in the same 200 updates.
6. Conclusion: a wrong scale in the gradient is invisible to "the loss goes down" and visible to a gradient check. Chapter 04 lists "double averaging" as one of its two negative controls for this reason.

**Problem 6 (connects to machine learning).** A language model predicts the next token out of a vocabulary of V tokens. (a) With nearly uniform initial probabilities and mean unweighted cross-entropy, what baseline applies for `V = 16`, and for `V = 50257`? (b) A run with `V = 50257` prints 10.9 at the start and 7.6 after training. By what factor did the model's probability of the correct token rise, on the geometric average? (c) Why does the main tutorial's test use a band around the baseline and not equality?

*Solution.*

1. (a) The baseline is `ln V`. `ln 16 = 4·ln 2 ≈ 2.772589`. `ln 50257 ≈ 10.8249`.
2. (b) The mean loss is the mean of `−ln(probability of the correct token)`. Define the **geometric mean** of the correct-token probabilities `q₁,…,qₙ` as `G=(q₁q₂⋯qₙ)^(1/n)`. Taking logs gives `ln G=(1/n)Σᵢln qᵢ=−L`; exponentiating gives `G=e^(−L)`. The ratio of the two is `e^(−7.6)/e^(−10.9) = e^(10.9−7.6) = e^3.3 ≈ 27.1`.
3. So the geometric mean of the model's correct-token probabilities rose by a factor of about 27, from about `e^(−10.9) ≈ 1/54000` to about `e^(−7.6) ≈ 1/2000`. This is neither the arithmetic mean nor a promise that every token's probability rose by that factor.
4. (c) With the small random initialization assumed here, the scores are small but generally nonzero, and Task A of this chapter showed that small scores move the loss a little away from the baseline, usually upward. Chapter 60, section 60.6, uses a band of 0.3 around `ln 16` and states that the band is a broad diagnostic choice.
5. Check of (a) with Python's `math.log`: `math.log(16)` is 2.772588722239781, the number quoted in Chapter 60; `math.log(50257)` is 10.82490511970208.

**Problem 7 (hard: the all-zero start with unbalanced data).** Replace the XOR targets by 1, 1, 1, 0, so that three of the four rows have target 1. Start from all zeros. (a) Prove which parameters move. (b) Predict the value that the output bias `c` approaches and the loss it ends at. (c) Confirm by a run.

*Solution.*

1. (a) At the all-zero start every `h_j = 0` and every `v_j = 0` (Task B of the initialization section). The derivative for `c` is the mean of `δ = p − y`: with `p = 1/2`, the four values are `−1/2, −1/2, −1/2, +1/2`, and their mean is `−1/4`. It is not zero, so `c` moves.
2. The derivative for `v_j` is the mean of `δ·h_j`, and `h_j = 0`: zero. The derivative for `b_j` and `W_(j,k)` contains the factor `v_j = 0`: zero.
3. After the update, `c` has changed and nothing else has. So `h_j` is still `tanh(0) = 0` and `v_j` is still 0, and step 2 applies again. By repeating the argument (induction on the number of updates), `W`, `b` and `v` stay exactly zero for ever, and only `c` moves.
4. (b) With `W`, `b`, `v` at zero, the logit is `c` for every row, so the prediction is the same probability `p = σ(c)` for every row. The derivative for `c` is `(3(p − 1) + (p − 0))/4 = (4p − 3)/4 = p − 3/4`. It is zero when `p = 3/4`.
5. `σ(c) = 3/4` means `1/(1+e^(−c)) = 3/4`, so `1 + e^(−c) = 4/3`, `e^(−c) = 1/3`, `c = ln 3 ≈ 1.098612`.
6. Why does the stated update approach this point? Write `c*=ln 3` and `σ(c)=1/(1+e^(−c))`. The rate-0.5 update is `c_next=c+0.5[3/4−σ(c)]`. For `0≤c<c*`, the bracket is positive because sigmoid is increasing.
7. Its slope is `σ'(c)=σ(c)[1−σ(c)]≤1/4`: for a probability `p`, `p(1−p)=1/4−(p−1/2)²≤1/4`. The **mean value theorem** says that a smooth function's change equals its slope at some intermediate point times the interval width. Apply it between `c` and `c*`: `0<σ(c*)−σ(c)≤(c*−c)/4`.
8. Multiply by the rate 0.5: `0<c_next−c≤(c*−c)/8`. Each step moves upward by at most one eighth of the remaining gap, so it cannot reach or cross `c*`. Starting at zero, the sequence is increasing and bounded, so it has a limit.
9. At a limit `c∞`, continuity in the update gives `c∞=c∞+0.5[3/4−σ(c∞)]`. Subtract `c∞` and divide by 0.5 to get `σ(c∞)=3/4`. Step 5 then gives `c∞=ln 3`. This argument is in exact arithmetic; finite-precision updates eventually stop changing.
10. The loss at that point: three rows cost `−ln(3/4)` and one row costs `−ln(1/4)`. Mean: `−(3/4)ln(3/4) − (1/4)ln(1/4) ≈ 0.562335`. The two terms are approximately 0.215761554339 and 0.346573590280; their displayed sum is `0.215761554339+0.346573590280=0.562335144619≈0.562335`. The final loss is rounded to six decimal places.
11. (c) The run:

<!-- run:NN03-18 -->
```python
import math
import random

XOR = (((0.0, 0.0), 0.0), ((0.0, 1.0), 1.0), ((1.0, 0.0), 1.0), ((1.0, 1.0), 0.0))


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



UNBALANCED = (((0.0, 0.0), 1.0), ((0.0, 1.0), 1.0), ((1.0, 0.0), 1.0), ((1.0, 1.0), 0.0))
p = [0.0] * 17
for step in range(2000):
    loss, gradient = loss_and_gradients(p, 2, 4, UNBALANCED)
    if step in (0, 1, 10, 100):
        moving = [i for i, g in enumerate(gradient) if g != 0.0]
        print(f"step {step:4d}  loss {loss:.6f}  positions with a nonzero derivative: {moving}  c = {p[16]:.6f}")
    p = [value - 0.5 * g for value, g in zip(p, gradient)]
print("after 2000 updates: c =", round(p[16], 6), " loss =", round(loss_and_gradients(p, 2, 4, UNBALANCED)[0], 6))
print("all of W, b, v still exactly zero:", p[0:16] == [0.0] * 16)
print("ln 3 =", round(math.log(3), 6), "  loss of the constant prediction 3/4:",
      round(-(0.75 * math.log(0.75) + 0.25 * math.log(0.25)), 6))
```

<!-- out:NN03-18 -->
```text
step    0  loss 0.693147  positions with a nonzero derivative: [16]  c = 0.000000
step    1  loss 0.663849  positions with a nonzero derivative: [16]  c = 0.125000
step   10  loss 0.574573  positions with a nonzero derivative: [16]  c = 0.747157
step  100  loss 0.562335  positions with a nonzero derivative: [16]  c = 1.098567
after 2000 updates: c = 1.098612  loss = 0.562335
all of W, b, v still exactly zero: True
ln 3 = 1.098612   loss of the constant prediction 3/4: 0.562335
```

12. Reading the output: at every printed step the only position with a nonzero derivative is 16, the position of `c`. After 2000 updates `c≈ln 3≈1.098612` and the loss is 0.562335, the two predicted numbers. `W`, `b` and `v` are still exactly zero.
13. What this teaches: the network learned the class frequency and nothing else. Its loss fell from 0.693147 to 0.562335, so "the loss went down" is true, and the hidden layer is dead. A loss that stalls at the best constant prediction is a reason to inspect dependence on the input. Here the zero `W`, `b` and `v` prove that every logit equals `c`. The scalar loss alone does not: on these targets, nonconstant predictions `(3/4,3/4,1/2,5/8)` give true-class probabilities with product `27/256`, just like the constant predictor. Both have mean loss `−ln(27/256)/4≈0.562335`.

## Notebook

The companion notebook is [pqNN03_building_testing_and_training.ipynb](../../../notebooks/prereq_steps/pqNN03_building_testing_and_training.ipynb), with its source `pqNN03_building_testing_and_training.py` beside it. It follows this chapter's order: the layout, the five-line loop with the state printed after each line, initialization and symmetry, the seven tests and the planted bugs, the experiment and its loss curve, the checkpoint comparison, and the failed runs. Before each code cell a text cell says what the cell does, gives a "Say it aloud" line and asks for a prediction; after it a "What to notice" cell reads the output. Values marked `# <- edit me` are meant to be changed: the learning rate, the seed, the hidden width, the planted bug. The notebook draws this chapter's figures again from the figure script, adds a loss-curve plot that you can change, and ends with five "Try it" exercises with worked answers that run. It uses the standard library, NumPy and Matplotlib only, and runs in a few seconds.

## Sources

The layer's original source checks are recorded in `runs/prereq_steps_20261208/NN03_sources_checked.md`. The first repair disposition (local/historical artifact omitted) records that repair's calculations and reopened page. The second review disposition (local/historical artifact omitted) records this repair's calculations and supporting phrases from Python `random` and NumPy's generator, copies/views and scalar documentation, checked on 2026-12-08. The remaining source entries retain their earlier checks.

**Primary sources**

1. PyTorch documentation 2.15, `torch.Tensor.backward`. PyTorch Foundation. <https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.backward.html>. Accessed 2026-12-08. States that `backward` accumulates gradients in the leaves and that the `.grad` attributes may need to be zeroed or set to `None` first. Used in: the training loop with PyTorch; the tests section (missing `zero_grad`).
2. PyTorch documentation 2.15, `torch.optim.Optimizer.zero_grad`. <https://docs.pytorch.org/docs/2.15/generated/torch.optim.Optimizer.zero_grad.html>. Accessed 2026-12-08. States the signature `zero_grad(set_to_none=True)`. Used in: the training loop with PyTorch.
3. PyTorch documentation 2.15, `torch.optim.SGD`. <https://docs.pytorch.org/docs/2.15/generated/torch.optim.SGD.html>. Accessed 2026-12-08. States the momentum rule `v = μ·v + g`, `p = p − lr·v` and that it differs from the form of Sutskever et al. Used in: the checkpoint section.
4. PyTorch documentation 2.15, `torch.autograd.gradcheck`. <https://docs.pytorch.org/docs/2.15/generated/torch.autograd.gradcheck.gradcheck.html>. Accessed 2026-12-08. States that it checks gradients computed by small finite differences against analytical gradients, with defaults `eps=1e-06`, `atol=1e-05`, `rtol=0.001`, designed for double-precision input. Used in: the tests section.
5. PyTorch documentation 2.15, `torch.nn.Linear` and `torch.nn.BCEWithLogitsLoss`. <https://docs.pytorch.org/docs/2.15/generated/torch.nn.Linear.html>, <https://docs.pytorch.org/docs/2.15/generated/torch.nn.BCEWithLogitsLoss.html>. Accessed 2026-12-08. State `y = xAᵀ + b` with a weight of shape (out_features, in_features), and that the loss combines a sigmoid layer and the binary cross-entropy in one numerically more stable class with default reduction `'mean'`. Used in: the experiment with PyTorch's building blocks.
6. PyTorch documentation 2.15, `torch.optim.Adam`. <https://docs.pytorch.org/docs/2.15/generated/torch.optim.Adam.html>. Accessed 2026-12-08. The algorithm keeps a first-moment and a second-moment average and uses the step count in the bias corrections. Used in: the checkpoint section (state of an adaptive optimizer).
7. Python 3.13 documentation, `random`. Python Software Foundation. <https://docs.python.org/3.13/library/random.html>. Accessed 2026-12-08. States that the module functions are bound methods of a hidden `random.Random` instance, that separate instances do not share state, what `uniform(a, b)` returns, and the notes on reproducibility. Used in: the initialization section.
8. Python 3.13 documentation, "Floating-Point Arithmetic: Issues and Limitations" and `json`. <https://docs.python.org/3.13/tutorial/floatingpoint.html>, <https://docs.python.org/3.13/library/json.html>. Accessed 2026-12-08. State that `repr` of a float chooses the shortest decimal string that reads back to the same float, that floats are IEEE 754 binary64 values, and that JSON numbers are decoded with `float(num_str)` by default. Used in: the checkpoint section. The exact round trip of the 17 parameters through the file is measured in snippet NN03-13.
9. NumPy 2.5 documentation, `numpy.allclose`. NumPy Developers. <https://numpy.org/doc/stable/reference/generated/numpy.allclose.html>. Accessed 2026-12-08. States the comparison `absolute(a - b) <= (atol + rtol * absolute(b))` with defaults `rtol=1e-05`, `atol=1e-08`. Used in: the update-contract test.
10. Xavier Glorot and Yoshua Bengio, "Understanding the difficulty of training deep feedforward neural networks", Proceedings of the Thirteenth International Conference on Artificial Intelligence and Statistics, PMLR 9:249–256, 2010. <https://proceedings.mlr.press/v9/glorot10a.html>. Accessed 2026-12-08. Cited by the original text for initialization and saturation in deeper networks. Used in: the initialization section, which states that this chapter's worst-case bound is not that paper's argument.
11. Stanford CS231n course notes, "Neural Networks Part 3: Learning and Evaluation". <https://cs231n.github.io/neural-networks-3/>. Accessed 2026-12-08. States the centered difference formula, the relative error `|f'a − f'n| / max(|f'a|, |f'n|)`, the advice to use double precision, and the sanity checks "Look for correct loss at chance performance" (2.302 for ten classes) and "Overfit a tiny subset of data". Used in: the tests section. (Chapter 02 of this part cites the same page.)

12. NumPy 2.5 documentation, "Random Generator", "Copies and views", and "Scalars". NumPy Developers. <https://numpy.org/doc/stable/reference/random/generator.html>, <https://numpy.org/doc/stable/user/basics.copies.html>, <https://numpy.org/doc/stable/reference/arrays.scalars.html>. Accessed 2026-12-08. State that `default_rng` uses PCG64, reshape can return a view or a copy, and array scalars are immutable. Used in: the transition to NumPy, preserving mutable parameter arrays during an update, and the gradient check before and after training.

**Secondary sources to expand with**

- Andrej Karpathy, "A Recipe for Training Neural Networks", blog post, 25 April 2019. <https://karpathy.github.io/2019/04/25/recipe/>. Opened 2026-12-08. A practitioner's ordered list that includes "verify loss @ init" and "overfit one batch"; read it for the order in which to add complexity to a training program.
- Main tutorial, [Chapter 44](../../../tutorial/44_debugging_training_runs.md) and [Chapter 60](../../../tutorial/60_testing_ml_code.md): the same tests and failures on a GPT, with measured logs.
- The companion files of this part: [network.py](from_scratch/network.py), [test_network.py](from_scratch/test_network.py), [train.py](from_scratch/train.py) and the [experiment report](EXPERIMENT_REPORT.md). Read each test beside the snippet that mirrors it.
- Chapter 02 of this part, [Gradients and backpropagation](02_gradients_and_backpropagation.md), for the derivations of every derivative used here.

**Unverified**

- Nothing in this layer rests on a source that was not opened. The statement that some parallel GPU operations are not bit-for-bit reproducible is the original text's (exercise 6) and is not tested here; this machine has no GPU.

[Previous chapter](02_gradients_and_backpropagation.md) · [Research index](README.md)
