# The Transformer, line by line 8: the backward pass, part 1

> **Level:** 201. Assumes you can read a Python class and a NumPy shape ([Chapter 4](04_coding_from_zero.md)) and have seen the model's forward pass (sibling lessons 1 to 7 of this section, or Chapters 6 and 7). No calculus is assumed: the lesson starts from "nudge one number and watch the output".
> **Goal:** explain, out loud and line by line, what `loss.backward()` does: derive the gradient of every module in this lesson entry by entry, find the line of NumPy that implements each formula, and check each line twice, once by nudging and once against PyTorch autograd.
> **Code:** `code/09_transformer_numpy_backprop.py` lines 1–171, 302–320, 347–380 and 429–451 (the file under study) · `code/transformer_lbl/part8.py` (prints every transcript below) · `code/transformer_lbl/test_part8.py` · notebook: [notebooks/nb00t_8_backward_pass_part_1.ipynb](../notebooks/nb00t_8_backward_pass_part_1.ipynb)
> **Time:** 5 to 7 hours with the hand calculations.

This is part 8 of the section "The Transformer, line by line". Parts 1 to 7 read `code/transformer.py`, the forward pass, where PyTorch computes every gradient for you. This part and [part 9](00_transformer_line_by_line_9_backward_pass_part_2.md) open the box. They read a second file, `code/09_transformer_numpy_backprop.py`, in which the forward pass **and** the backward pass are written by hand in NumPy. [Chapter 15](15_backprop_by_hand.md) derives the same gradients at chapter pace; [Chapter 3 §3.8](03_neural_networks_from_zero.md) and [Chapter 8](08_math_deep_dive.md) state the matrix rules. This lesson is the slow version. It agrees with Chapter 15 on every formula and reuses two of its worked examples so that you can check one against the other.

Labels used below: **[run here]** means the output was produced on the authoring laptop by the command shown, and you can produce it again. **[from docs]** means the statement comes from the official documentation page linked beside it, opened on 2026-12-08.

Run everything from the repository root. The standard prefix is:

```bash
OMP_NUM_THREADS=4 .venv/bin/python code/transformer_lbl/part8.py --list
```

---

## 8.1 What you need from the earlier parts

Three facts, restated so that this lesson stands alone.

1. **A model is a chain of small functions.** Token ids go into an embedding table and come out as vectors. Position information is added. Linear layers (`y = xW + b`), ReLU and attention transform the vectors. A last linear layer produces **logits**: one score per vocabulary entry, per position.
2. **The loss is one number.** Softmax turns each row of logits into probabilities. Cross-entropy takes the probability the model gave to the correct next token and returns `-log` of it. The loss is the mean of that over the positions that count. A smaller loss means a better prediction.
3. **Training changes the parameters to lower the loss.** To do that, the optimizer needs to know, for every parameter, in which direction the loss moves when that parameter moves. That set of numbers is the **gradient**. Computing it is the job of the backward pass.

The shape letters of the section, each defined here once: **B** is the batch size (the number of sequences processed together), **T** is the sequence length in tokens, **D** is the width of each token vector (`d_model`), **V** is the vocabulary size, **Dff** is the width of the hidden layer inside the feed-forward network, and **N = B·T** is the number of token positions when the batch and time axes are flattened into one. The shared tiny model has D = 4, V = 8, Dff = 8; the tiny batch has B = 1, T = 3.

### 🧠 Think: the question behind this chapter

The question: a model has millions of parameters and one loss. Nudging each parameter in turn and re-running the model would cost millions of forward passes per training step. Is there a way to get all the gradients for about the cost of one more pass, and how do we know that the cheap method gives the same numbers as the expensive one?

Who asked it: Rumelhart, Hinton and Williams gave the answer its modern form in "Learning representations by back-propagating errors" (1986). The Transformer paper uses the method without comment; it states its optimizer and learning-rate schedule (§5.3) and its regularization (§5.4) and never says how the gradients are computed.

Before you read on, predict one number. The tiny linear layer of this lesson has a weight matrix of 4 × 8 = 32 entries. The referee (nudging) needs two forward passes per entry. The backward pass is one call. If both are correct to the limits of 64-bit arithmetic, how many decimal digits will they agree to: about 3, about 7, or about 11?

Prediction: ____ (write it in your log before continuing)

---

## 8.2 A derivative is "nudge one input, watch the output"

**The idea in plain words.** Take a function with one input and one output. Change the input by a small amount `h`. The output changes by some amount. The **derivative** is the ratio: change in output divided by change in input, for a very small `h`. It answers "if I move the input by one small unit, by how many units does the output move?"

**Say it aloud.** $\frac{dL}{dx}$ is read "dee L by dee x", or "the derivative of L with respect to x". In code it is usually named `dx`: the letter `d` followed by the name of the thing we differentiate with respect to. The loss is implied. So `dW` means "the derivative of the loss with respect to W".

**The estimate by nudging**, also called a **finite difference**. There are two versions:

$$\text{forward: } \frac{f(x+h)-f(x)}{h} \qquad\qquad \text{central: } \frac{f(x+h)-f(x-h)}{2h}$$

Read the second as "f of x plus h, minus f of x minus h, all over two h". The forward version nudges one way. The central version nudges both ways and divides by the full distance `2h` between the two inputs.

A worked example. Take $f(x)=x^3$ at $x=3$. Calculus gives the exact slope $3x^2 = 27$. We do not need to trust that yet. We nudge:

```bash
OMP_NUM_THREADS=4 .venv/bin/python code/transformer_lbl/part8.py nudge
```

[run here]

<!-- part8:nudge -->
```
f(x) = x**3 at x = 3.0: f = 27.0
exact slope 3*x**2 = 27.0
    h      forward (f(x+h)-f(x))/h   error      central (f(x+h)-f(x-h))/(2h)   error
    1.0      37.000000              10.000000      28.000000                    1.000000
    0.1      27.910000               0.910000      27.010000                    0.010000
   0.01      27.090100               0.090100      27.000100                    0.000100
  0.001      27.009001               0.009001      27.000001                    0.000001
```

**How to read the table.** With `h = 0.1` the forward estimate is wrong by 0.91 and the central estimate by 0.01. Each time `h` shrinks by a factor of 10, the forward error shrinks by about 10 and the central error by 100. The reason is algebra, written out in full:

$$(x+h)^3 = x^3 + 3x^2h + 3xh^2 + h^3,\qquad (x-h)^3 = x^3 - 3x^2h + 3xh^2 - h^3.$$

Forward: $\frac{(x+h)^3 - x^3}{h} = 3x^2 + 3xh + h^2$. The error is $3xh + h^2$; at $x=3$, $h=0.1$ that is $0.9 + 0.01 = 0.91$, the number in the table. Central: subtract the two expansions; the $x^3$ and $3xh^2$ terms cancel, leaving $6x^2h + 2h^3$; divide by $2h$ to get $3x^2 + h^2$. The error is $h^2 = 0.01$. The even terms cancel in the central version, so it is the one we use.

**The referee.** From here on, every formula in this lesson is checked against the central difference with `h = 1e-5`. The function that does it is `nudge_grad` in `code/transformer_lbl/part8.py`: it loops over every entry of an array, nudges that one entry up, then down, and stores the ratio. (The file under study has its own version, `numerical_gradient`; [part 9](00_transformer_line_by_line_9_backward_pass_part_2.md) reads it line by line.) Agreement within a justified tolerance supports the derivative values at the tested inputs; it is not a proof. Disagreement asks us to check the formula, the nudge size, rounding and whether the derivative exists. Section 8.11 shows a correct ReLU slope disagreeing when the nudge crosses a corner.

**What the referee cannot do.** It is slow: two forward passes per number. And it is only as exact as `h` allows: too large and the $h^2$ error shows, too small and rounding in 64-bit arithmetic takes over. The experiment in the 🔬 Do block measures both limits.

> **Check yourself.** For $f(x) = x^2$ at $x=5$ with $h=0.1$, compute the forward and the central estimate by hand. *(Forward: $(5.1^2 - 5^2)/0.1 = (26.01-25)/0.1 = 10.1$. Central: $(26.01 - 24.01)/0.2 = 10.0$. The exact slope is $2x = 10$; the central estimate is exact for a quadratic because the error term involves the third derivative, which is zero here.)*

---

## 8.3 The chain rule on a three-node graph, by hand

A model is a chain of functions, so we need the derivative of a chain. Take the smallest chain that has a parameter in it. Two inputs, `w = 3` and `x = 2`, and three nodes:

- node 1: `u = w * x`
- node 2: `v = u + 1`
- node 3: `L = v * v`

**The chain rule in plain words.** If a nudge to `w` moves `u` at rate $\frac{du}{dw}$, and a nudge to `u` moves `L` at rate $\frac{dL}{du}$, then a nudge to `w` moves `L` at the product of the two rates:

$$\frac{dL}{dw} = \frac{dL}{du}\cdot\frac{du}{dw}.$$

Read it "dee L by dee w equals dee L by dee u times dee u by dee w". Rates multiply along a chain, as gear ratios do.

**The local slopes**, each found by asking "if only this input moves by `h`, how much does this node's output move?":

- node 3, `L = v * v`: $(v+h)^2 = v^2 + 2vh + h^2$, so the output moves by $2vh$ plus a term that is negligible for small $h$. Slope $2v$.
- node 2, `v = u + 1`: the output moves by exactly $h$. Slope 1.
- node 1, `u = w * x`: if `w` moves by $h$, `u` moves by $xh$. Slope with respect to `w` is $x$. By the same argument the slope with respect to `x` is $w$.

**The backward pass**: start at the end with $\frac{dL}{dL}=1$ and walk back, multiplying by one local slope per node.

```bash
OMP_NUM_THREADS=4 .venv/bin/python code/transformer_lbl/part8.py chain
```

[run here]

<!-- part8:chain -->
```
forward:  w = 3.0, x = 2.0
  node 1  u = w * x = 3.0 * 2.0 = 6.0
  node 2  v = u + 1 = 6.0 + 1 = 7.0
  node 3  L = v * v = 7.0 * 7.0 = 49.0
backward (each line: gradient arriving  *  local slope):
  dL/dv = 2 * v            = 2 * 7.0 = 14.0
  dL/du = dL/dv * dv/du    = 14.0 * 1.0 = 14.0
  dL/dw = dL/du * du/dw    = 14.0 * x = 14.0 * 2.0 = 28.0
  dL/dx = dL/du * du/dx    = 14.0 * w = 14.0 * 3.0 = 42.0
referee (nudge by h = 1e-05):
  dL/dw by nudging = 28.000000
  dL/dx by nudging = 42.000000
  one concrete nudge: L(w = 3.01, x = 2) = 49.2804; predicted 49.0 + 0.01 * 28.0 = 49.2800
```

The last line makes the meaning concrete. The gradient says "L moves 28 units per unit of w". Move `w` by 0.01 and the prediction is 49 + 0.28 = 49.28; the true value is 49.2804. The leftover 0.0004 is the $h^2$ term.

**Three things to notice, because every module below repeats them.**

1. Each backward line needs a value from the forward pass: node 3 needs `v`, node 1 needs `x` and `w`. So the forward pass must **save** those values.
2. Each node only needs to know its own local slope and the gradient that arrives from the node after it. It does not need to know what the rest of the graph looks like.
3. The work is shared. $\frac{dL}{du}=14$ was computed once and used for both `dw` and `dx`. That sharing is why one backward pass gives every gradient for about the cost of one forward pass.

**The same graph in PyTorch.** `loss.backward()` does this walk for you. PyTorch records the graph during the forward pass and applies the chain rule from the output back to the leaves [from docs: [Autograd mechanics](https://docs.pytorch.org/docs/stable/notes/autograd.html): "By tracing this graph from roots to leaves, you can automatically compute the gradients using the chain rule"].

```python
import torch

w = torch.tensor(3.0, requires_grad=True)   # a leaf we want a gradient for
x = torch.tensor(2.0, requires_grad=True)
u = w * x          # node 1
v = u + 1          # node 2
L = v * v          # node 3
L.backward()       # walk the graph backward
print("L =", L.item(), " dL/dw =", w.grad.item(), " dL/dx =", x.grad.item())
```

<!-- out -->
```
L = 49.0  dL/dw = 28.0  dL/dx = 42.0
```

The same 28 and 42. From here on "compare with PyTorch autograd" means: build the same computation with `torch` tensors in 64-bit floats, call `.backward()`, and subtract.

> **Check yourself.** Change node 2 to `v = 2 * u + 1`, keep `w = 3`, `x = 2`. Compute `L`, `dL/dw` and `dL/dx` by hand. *(`u = 6`, `v = 13`, `L = 169`. `dL/dv = 26`; `dL/du = 26 · 2 = 52`; `dL/dw = 52 · 2 = 104`; `dL/dx = 52 · 3 = 156`.)*

---

## 8.4 Shapes: the gradient of a scalar with respect to a tensor has the tensor's shape

A weight matrix `W` with 2 rows and 3 columns holds 6 numbers. The loss `L` is one number. "The gradient of L with respect to W" is the answer to six separate questions: "if I nudge `W[0,0]` alone, how fast does L move?", "if I nudge `W[0,1]` alone…", and so on. Six questions give six answers. We store answer `(i, j)` at position `(i, j)`. So the gradient is an array with the same shape as `W`.

**Say it aloud.** $\frac{\partial L}{\partial W_{ij}}$ is read "the partial derivative of L with respect to W i j". The curly ∂ ("partial") means "nudge this one entry and hold all the others still". The array of all of them is written $\frac{\partial L}{\partial W}$ or, in code, `dW`.

```bash
OMP_NUM_THREADS=4 .venv/bin/python code/transformer_lbl/part8.py shapes
```

[run here]

<!-- part8:shapes -->
```
W  shape (2, 3)
[[0.1 0.2 0.3]
 [0.4 0.5 0.6]]
y = x @ W = [0.9 1.2 1.5]    L = sum(y*y)/2 = 2.2500
dL/dW by nudging each of the 6 entries once  shape (2, 3)
[[0.9000 1.2000 1.5000]
 [1.8000 2.4000 3.0000]]
dL/dW by the formula  outer(x, y)  shape (2, 3)
[[0.9000 1.2000 1.5000]
 [1.8000 2.4000 3.0000]]
shape of W (2, 3) == shape of dL/dW (2, 3): True
```

**What the transcript computed.** The input is `x = [1, 2]` (the script does not print it; you can recover it from `y`: $1\cdot0.1 + 2\cdot0.4 = 0.9$). The loss is $L = \tfrac12\sum_j y_j^2$ with $y_j = \sum_i x_i W_{ij}$. Check one of the six answers by hand. Nudge `W[1,2]` alone by $h$: only $y_2$ contains it, and $y_2$ moves by $x_1 h = 2h$. $L$ moves at rate $y_2$ per unit of $y_2$ (the slope of $\tfrac12 y^2$ is $y$, by the argument of node 3 in §8.3). So $L$ moves at rate $y_2 \cdot x_1 = 1.5 \cdot 2 = 3.0$, the bottom-right entry of the table. The same argument for every entry gives $\partial L/\partial W_{ij} = x_i\,y_j$. `np.outer(x, y)` builds exactly that table: entry $(i, j)$ is `x[i] * y[j]`. §8.10 derives the general rule, of which this is the one-token case.

**Why this matters in practice.** It gives you a free check on every backward line: the thing you assign to `grads["W"]` must have the shape of `params["W"]`, and the thing `backward` returns must have the shape of the input that `forward` received. When you forget a formula, the shapes usually leave only one way to combine the pieces. It is also what makes the update `W -= lr * dW` legal: the two arrays line up entry by entry.

One more convention. In this file the argument of `backward` is named `dy` or `dout`. It is $\frac{\partial L}{\partial y}$, the gradient of the loss with respect to the module's **output**, and it has the output's shape. We call it "the gradient arriving from above", because it comes from the module that runs after this one in the forward pass.

---

## 8.5 The file's opening lines

The file under study starts with a docstring. A docstring is a string placed as the first statement of a module, class or function; Python stores it as documentation and does not execute it.

<!-- lbl:code/09_transformer_numpy_backprop.py:1-5 -->
```python
"""
09_transformer_numpy_backprop.py -- A decoder-only Transformer whose forward AND
backward pass are written by hand in NumPy. No autograd anywhere.

Read alongside tutorial/15_backprop_by_hand.md.
```

**Say it aloud.** "Zero-nine transformer numpy backprop dot py: a decoder-only Transformer whose forward and backward pass are written by hand in NumPy. No autograd anywhere."

**What it tells you.** *Decoder-only* means the model has one stack that reads a sequence and predicts the next token at each position (the GPT layout), not the encoder–decoder pair of `code/transformer.py`. The building blocks are the same; [part 9](00_transformer_line_by_line_9_backward_pass_part_2.md) and [part 10](00_transformer_line_by_line_10_whole_model_by_hand.md) assemble them. *No autograd* means no library computes a gradient: every `backward` is ordinary array arithmetic that you can read.

<!-- lbl:code/09_transformer_numpy_backprop.py:6-10 -->
```python

Every component is a Module with
    forward(x)      -> y      (caches whatever backward will need)
    backward(dy)    -> dx     (and accumulates dW into self.grads)
using the matrix rules of Chapter 3.8:  Y = XW  =>  dX = dY W^T,  dW = X^T dY.
```

**Say it aloud.** "Every component is a Module with forward of x giving y, which caches whatever backward will need, and backward of dee y giving dee x, which accumulates dee W into self dot grads." Then: "Y equals X W implies dee X equals dee Y W-transpose, and dee W equals X-transpose dee Y."

This is the whole lesson in five lines. Section 8.6 reads the contract; section 8.10 derives the two matrix rules from single entries.

<!-- lbl:code/09_transformer_numpy_backprop.py:11-12 -->
```python

Everything is float64 so that numerical gradient checks are meaningful.
```

**Say it aloud.** "Everything is float sixty-four so that numerical gradient checks are meaningful."

**Why.** A 64-bit float carries about 16 significant decimal digits; a 32-bit float carries about 7. The referee subtracts two nearly equal losses, `f(x+h) - f(x-h)`. With `h = 1e-5` the two losses agree in their first several digits, and those digits cancel. Count the digits: the losses differ by about `2h` times the slope, so for a slope near 1 they agree in their first four or five digits. A 32-bit float has about 7 digits, so only two or three survive the subtraction. A 64-bit float has about 16, so eleven or twelve survive. This item measures it on this lesson's tiny linear layer (§8.10) with `h = 1e-5`. It runs the same referee twice, once in 64-bit and once in 32-bit arithmetic, and compares each with the formula for $dW$:

```bash
OMP_NUM_THREADS=4 .venv/bin/python code/transformer_lbl/part8.py float32
```

[run here]

<!-- part8:float32 -->
```
loss = sum((x @ W + b) * dy);  dW = x.T @ dy;  largest |dW| entry = 0.36;  h = 1e-05
  referee in float64: largest |nudged - formula| = 1.7e-12
  referee in float32: largest |nudged - formula| = 1.8e-03
```

The 64-bit referee differs from the formula by 1.7e-12. The 32-bit referee differs by 1.8e-3, on gradient entries no larger than 0.36. A 32-bit check could not tell a correct formula from one that is wrong in its third digit. NumPy's default float type is already 64-bit, so the file gets this by not asking for anything else. PyTorch's default is 32-bit, which is why every comparison below converts to `torch.float64` first.

<!-- lbl:code/09_transformer_numpy_backprop.py:13-20 -->
```python

Run:
    OMP_NUM_THREADS=4 python code/09_transformer_numpy_backprop.py
It (1) gradient-checks every component, (2) prints the 3-token worked example,
(3) shows what typical bugs look like in a gradient check, (4) trains the model
on digit reversal with hand-written backprop + NumPy Adam, (5) cross-checks the
full model's gradients against PyTorch autograd (if torch is installed).
"""
```

**Say it aloud.** "Run: O-M-P num threads equals four, python, code slash zero-nine transformer numpy backprop dot py." The numbered list says what the script does when run as a program; its last step compares the full model with PyTorch, which [part 10](00_transformer_line_by_line_10_whole_model_by_hand.md) covers. The closing `"""` on line 20 ends the docstring.

<!-- lbl:code/09_transformer_numpy_backprop.py:21-26 -->
```python

import math
import time

import numpy as np

```

**Say it aloud.** "Import math. Import time. Import numpy as n-p."

**What each name holds after these lines.** `math` is the standard-library module of scalar functions; the lines in this lesson use `math.sqrt` once. `time` is the standard-library clock module, used by the training demo in part 10. `np` is NumPy, the array library; every array in the file is an `np.ndarray`. There is no `import torch` at the top: the file must run without PyTorch. Lines 21, 24 and 26 are blank. By convention the standard-library imports come first and the third-party import follows after a blank line.

---

## 8.6 The Module contract, line by line

<!-- lbl:code/09_transformer_numpy_backprop.py:27-31 -->
```python
# =============================================================================
# 15.2  The module contract
# =============================================================================


```

Lines 27 to 29 are a comment banner: a `#` starts a comment, and Python ignores the rest of the line. "15.2" is the section of Chapter 15 that covers the same code.

<!-- lbl:code/09_transformer_numpy_backprop.py:32-35 -->
```python
class Module:
    """Parameters live in self.params; same-shaped gradients live in self.grads.
    backward() must ADD into self.grads. Each instance holds one forward cache:
    use it for one forward call per backward, before another forward call."""
```

**Say it aloud.** "Class Module. Parameters live in self dot params; gradients with the same shapes live in self dot grads. Backward must add into those gradients. Each instance keeps one forward cache: use one forward call per backward, before calling forward again."

**The contract, stated as three promises.** Every component in the file is a subclass of `Module` and keeps them:

1. `forward(x)` computes the output `y` and **caches** (saves on `self`) whatever `backward` will need later.
2. `backward(dy)` receives $\frac{\partial L}{\partial y}$, the gradient of the loss with respect to its output, and **returns** $\frac{\partial L}{\partial x}$, the gradient with respect to its input. The returned array becomes the `dy` of the module that ran before it.
3. On the way, `backward` **adds** the gradient with respect to each of its own parameters into `self.grads`.

These promises require the cache from the particular forward call being differentiated. These NumPy modules store only their latest cache. Calling the same instance's `forward` again can overwrite values that the earlier call's `backward` still needs. Sharing a parameter array means adding contributions to that parameter's gradient; it does not save a separate cache for each use. Reusing an instance in one graph needs a cache per call, plus correct accumulation. The sequential examples here use distinct instances and leave their caches and parameters intact until backward finishes.

This is the three-node graph of §8.3 with arrays in place of numbers. Promise 1 is "save `v` and `x`". Promise 2 is "multiply the arriving gradient by the local slope and pass it back". Promise 3 is "`dL/dw`".

**Why "add" and not "set".** Suppose one weight matrix is used in two places (a tied embedding and output layer, for example). A nudge to it changes the loss through both uses. The total rate is the sum of the two rates. If the second `backward` overwrote the first, half the gradient would be lost. PyTorch has the same rule [from docs: [`torch.Tensor.backward`](https://docs.pytorch.org/docs/stable/generated/torch.Tensor.backward.html): it "accumulates gradients in the leaves - you might need to zero .grad attributes"].

<!-- lbl:code/09_transformer_numpy_backprop.py:36-39 -->
```python

    def __init__(self):
        self.params = {}
        self.grads = {}
```

**Say it aloud.** "Define init of self. Self dot params equals an empty dictionary. Self dot grads equals an empty dictionary."

**Mechanics.** `__init__` (spoken "init" or "dunder init") is the method Python calls on a new object right after creating it. `self` is that object. `{}` is an empty `dict`: a table from keys to values. After line 39 the object has two attributes, both empty tables. Keys will be parameter names such as `"W"`; values will be NumPy arrays.

<!-- lbl:code/09_transformer_numpy_backprop.py:40-43 -->
```python

    def add_param(self, name, value):
        self.params[name] = value
        self.grads[name] = np.zeros_like(value)
```

**Say it aloud.** "Define add-param of self, name, value. Self dot params at name equals value. Self dot grads at name equals n-p zeros-like value."

**What each name holds.** `name` is a string, `value` is an array. Line 42 stores the array itself (not a copy) under that name. Line 43 creates the matching gradient slot. `np.zeros_like(value)` returns "an array of zeros with the same shape and type as a given array" [from docs: [`numpy.zeros_like`](https://numpy.org/doc/stable/reference/generated/numpy.zeros_like.html)]. This one line enforces §8.4: a gradient always has its parameter's shape, because it is created from it.

<!-- lbl:code/09_transformer_numpy_backprop.py:44-48 -->
```python

    def named_parameters(self, prefix=""):
        """Yield (name, param, grad) for this module and all sub-modules."""
        for k in self.params:
            yield prefix + k, self.params[k], self.grads[k]
```

**Say it aloud.** "Define named-parameters of self, prefix equals empty string. Yield name, param, grad for this module and all sub-modules. For k in self dot params: yield prefix plus k, self dot params at k, self dot grads at k."

**Mechanics: `yield`.** A function that contains `yield` is a **generator**. Calling it does not run the body. It returns an object that you loop over, and each `yield` hands one value to the loop and pauses until the next value is asked for. Here each value is a tuple of three things: the full name, the parameter array, the gradient array. Looping over a `dict` (`for k in self.params`) gives its keys in insertion order.

<!-- lbl:code/09_transformer_numpy_backprop.py:49-51 -->
```python
        for attr, val in self.__dict__.items():
            if isinstance(val, Module):
                yield from val.named_parameters(f"{prefix}{attr}.")
```

**Say it aloud.** "For attr, val in self dot dunder-dict dot items: if val is an instance of Module, yield from val dot named-parameters of the prefix followed by attr and a dot."

**Mechanics, one piece at a time.** `self.__dict__` is the table of every attribute stored on the object: for a `FeedForward` it holds `params`, `grads`, `w1`, `relu` and `w2`. `.items()` gives (name, value) pairs. `isinstance(val, Module)` is true when `val` is a `Module` or any subclass of it [from docs: [`isinstance`](https://docs.python.org/3/library/functions.html#isinstance)]. `yield from` hands over, one by one, everything that another generator yields [from docs: [yield expressions](https://docs.python.org/3/reference/expressions.html#yield-expressions)]. The `f"{prefix}{attr}."` is an f-string: the values of `prefix` and `attr` are pasted in, followed by a dot. So the sub-module `w1` yields its `"W"` under the name `"w1.W"`. The method calls itself on each child, which is **recursion**: it reaches every parameter at any depth.

```python
def inner():
    yield "a"
    yield "b"

def outer():
    yield "first"
    yield from inner()        # hand over everything inner() yields
    yield "last"

print(list(outer()))
```

<!-- out -->
```
['first', 'a', 'b', 'last']
```

<!-- lbl:code/09_transformer_numpy_backprop.py:52-56 -->
```python
            elif isinstance(val, (list, tuple)):
                for i, m in enumerate(val):
                    if isinstance(m, Module):
                        yield from m.named_parameters(f"{prefix}{attr}.{i}.")

```

**Say it aloud.** "Else if val is an instance of list or tuple: for i, m in enumerate val: if m is an instance of Module, yield from m dot named-parameters of prefix, attr, dot, i, dot."

**Why it is there.** A model keeps its repeated blocks in a Python list (`self.blocks = [Block(...), Block(...)]`). A list is not a `Module`, so line 50 would skip it. Lines 52 to 55 look inside lists and tuples; `isinstance` accepts a tuple of types and is true if any matches. `enumerate` pairs each element with its index, so block 0's parameters get names that start with `blocks.0.`. This is the hand-written equivalent of what `nn.ModuleList` does in PyTorch.

<!-- lbl:code/09_transformer_numpy_backprop.py:57-59 -->
```python
    def zero_grad(self):
        for _, _, g in self.named_parameters():
            g[...] = 0.0
```

**Say it aloud.** "Define zero-grad of self. For underscore, underscore, g in self dot named-parameters: g at ellipsis equals zero point zero."

**Mechanics: `g[...] = 0.0` and why not `g = 0.0`.** The `_` is an ordinary variable name used by convention for "a value I do not need". `g[...] = 0.0` writes zero into every entry of the existing array (the three dots, called Ellipsis, mean "all axes"). `g = 0.0` would only make the local name `g` point at a new number and leave the stored array untouched:

```python
import numpy as np

grads = {"W": np.array([1.0, 2.0, 3.0])}

g = grads["W"]
g = 0.0                     # rebinds the NAME g; the array is untouched
print("after g = 0.0     :", grads["W"])

g = grads["W"]
g[...] = 0.0                # writes INTO the array that grads["W"] also names
print("after g[...] = 0.0:", grads["W"])
```

<!-- out -->
```
after g = 0.0     : [1. 2. 3.]
after g[...] = 0.0: [0. 0. 0.]
```

That difference between rebinding a name and writing into an array comes back in the last line of Adam (§8.14).

<!-- lbl:code/09_transformer_numpy_backprop.py:60-64 -->
```python

    def n_params(self):
        return sum(p.size for _, p, _ in self.named_parameters())


```

**Say it aloud.** "Define n-params of self. Return the sum of p dot size for underscore, p, underscore in self dot named-parameters."

`p.size` is the number of entries in an array (a 4 × 8 matrix has size 32). The expression inside `sum(...)` is a generator expression: it produces one size per parameter and `sum` adds them.

**The contract, run.** One command exercises every method of the class:

```bash
OMP_NUM_THREADS=4 .venv/bin/python code/transformer_lbl/part8.py contract
```

[run here]

<!-- part8:contract -->
```
a bare Module:  params = {}  grads = {}
after add_param('W', 2x2):  params keys ['W']  grads['W'] = [[0.0, 0.0], [0.0, 0.0]]
named_parameters() of FeedForward(d=4, d_ff=8):
  w1.W  param shape (4, 8)  grad shape (4, 8)  same object as ff.w1.params: True
  w1.b  param shape (8,)    grad shape (8,)    same object as ff.w1.params: True
  w2.W  param shape (8, 4)  grad shape (8, 4)  same object as ff.w2.params: True
  w2.b  param shape (4,)    grad shape (4,)    same object as ff.w2.params: True
n_params() = 76   (4*8 + 8 + 8*4 + 4 = 76)
Linear: grads['W'] after one backward : [[1.0, 1.0], [2.0, 2.0]]
        grads['W'] after two backwards: [[2.0, 2.0], [4.0, 4.0]]  (accumulated: backward ADDS)
        grads['W'] after zero_grad()  : [[0.0, 0.0], [0.0, 0.0]]
```

**How to think** when you meet a new module in this file. Ask four questions, in this order. (1) What is the forward equation, entry by entry? (2) Which values of the forward pass will the slopes need, and where does `forward` save them? (3) For each parameter and for the input: which output entries does one entry touch, and at what rate? (4) Does each result have the shape of the thing it is the gradient of? The next eight sections ask these four questions of each module.

> **Check yourself.** A `FeedForward(4, 8)` object has attributes `params`, `grads`, `w1`, `relu`, `w2`. List the names `named_parameters()` yields and explain why `relu` contributes none. *(`w1.W`, `w1.b`, `w2.W`, `w2.b`. The object's own `params` is empty, so the first loop yields nothing; `w1` and `w2` are `Module`s with two parameters each; `relu` is a `Module` whose `params` is empty and which has no sub-modules.)*

---

## 8.7 The tiny numbers this lesson differentiates

The section's shared fixture is `common.tiny_model()`: the reference Transformer with V = 8, D = 4, Dff = 8, seeded, so that every part of the section traces the same numbers. `part8.py` copies four of its tensors into NumPy as 64-bit floats and feeds them to the hand-written modules:

```bash
OMP_NUM_THREADS=4 .venv/bin/python code/transformer_lbl/part8.py tiny
```

[run here]

<!-- part8:tiny -->
```
E   the tiny model's embedding table model.tgt_embed.lut.weight  (V=8 rows, D=4 columns)  shape (8, 4)
[[ 0.5260  0.0592  0.4659  0.6233]
 [ 0.8078  0.1712  0.0041  0.1547]
 [ 0.2936  0.4565 -0.1764 -0.1715]
 [ 0.1905 -0.2276 -1.1228 -0.5206]
 [-0.7292 -0.1408 -0.5150 -0.3442]
 [-0.0167 -0.7134  0.1160 -0.8659]
 [ 0.8672  0.3335 -0.5207 -0.7009]
 [ 0.4657 -0.2034 -0.4546  0.2798]]
ids      = [[1, 6, 7]]  (tgt_in: <bos>, 6, 7)   shape (1, 3)  (B=1, T=3)
targets  = [[6, 7, 2]]  (tgt_out: 6, 7, <eos>) shape (1, 3)
W1  encoder layer 0 FFN w_1.weight, transposed to (D=4, Dff=8)  shape (4, 8)
[[ 0.3566 -0.3271 -0.2013 -0.6445  0.2236 -0.2813 -0.4187 -0.4585]
 [ 0.1001  0.6689 -0.4817 -0.0445  0.0657 -0.6609  0.1014  0.6762]
 [ 0.6016  0.1674  0.6200  0.4441  0.2636 -0.5327  0.2257 -0.4112]
 [ 0.0951 -0.6899 -0.1168  0.1837 -0.1723  0.3065  0.0501  0.5816]]
b1  (Dff=8,)  shape (8,)
[-0.0577 -0.2232  0.3998 -0.4040  0.0537 -0.1047  0.3571  0.1396]
W2  encoder layer 0 FFN w_2.weight, transposed to (Dff=8, D=4)  shape (8, 4)
[[-0.5625  0.1143  0.0751 -0.1242]
 [-0.1701  0.6511  0.6650  0.2292]
 [ 0.3846 -0.3376 -0.0972  0.2774]
 [-0.2889  0.2529  0.5490  0.5429]
 [ 0.5940 -0.1773 -0.2178 -0.1053]
 [-0.4866 -0.1533  0.5692 -0.0280]
 [-0.5938  0.5199 -0.6840  0.4842]
 [-0.3188 -0.5480 -0.1019 -0.1913]]
b2  (D=4,)  shape (4,)
[-0.2766 -0.1853  0.2855 -0.2869]
x = E[ids] + pe[:3]   the input this lesson feeds to Linear and FeedForward  (B=1, T=3, D=4)  shape (1, 3, 4)
[[[ 0.8078  1.1712  0.0041  1.1547]
  [ 1.7087  0.8738 -0.5107  0.2990]
  [ 1.3750 -0.6195 -0.4346  1.2796]]]
```

Three things to know about these numbers. First, PyTorch's `nn.Linear` stores its weight with shape (out, in) and computes $y = xA^\top + b$ [from docs: [`torch.nn.Linear`](https://docs.pytorch.org/docs/stable/generated/torch.nn.Linear.html)]; the NumPy file stores (in, out) and computes $y = xW + b$. So `W1` here is the PyTorch weight transposed. The numbers are the same. Second, the reference model multiplies embeddings by $\sqrt{d_\text{model}}$ (paper §3.4); the NumPy `Embedding` does not, and this lesson's `x` is the plain sum `E[ids] + pe[:3]`. Third, the "gradient arriving from above" in the checks is a fixed, readable array whose entries cycle through −0.2, −0.1, 0.0, 0.1, 0.2. The trick behind it: define the scalar $L = \sum (y \odot R)$ for a fixed array $R$ (the symbol $\odot$ means entry-by-entry product). Nudging one entry $y_k$ by $h$ changes $L$ by $R_k h$, so $\frac{\partial L}{\partial y}=R$ exactly. That lets us test one module alone, with any arriving gradient we choose.

---

## 8.8 Embedding: the gradient scatters into the looked-up rows

<!-- lbl:code/09_transformer_numpy_backprop.py:65-69 -->
```python
# =============================================================================
# 15.3 (a) Embedding lookup: the gradient scatters into rows
# =============================================================================


```

A comment banner; "15.3 (a)" is Chapter 15's label for this module.

<!-- lbl:code/09_transformer_numpy_backprop.py:70-73 -->
```python
class Embedding(Module):
    def __init__(self, vocab, d, rng, std=0.1):
        super().__init__()
        self.add_param("W", rng.normal(0, std, (vocab, d)))
```

**Say it aloud.** "Class Embedding, a subclass of Module. Define init of self, vocab, d, r-n-g, s-t-d equals zero point one. Call super's init. Add the parameter W: r-n-g dot normal of zero, s-t-d, with shape vocab by d."

**Mechanics.** `class Embedding(Module)` makes `Embedding` inherit every method of `Module`. `super().__init__()` calls the parent's `__init__`, which creates the empty `params` and `grads` tables [from docs: [`super`](https://docs.python.org/3/library/functions.html#super)]. Forget that call and line 73 fails, because `add_param` writes into `self.params`, which would not exist:

```python
import sys
sys.path.insert(0, "code/transformer_lbl")
import part8

class Broken(part8.bp.Module):
    def __init__(self):
        self.add_param("W", [1.0])      # super().__init__() was forgotten

try:
    Broken()
except AttributeError as e:
    print("AttributeError:", e)
```

<!-- out -->
```
AttributeError: 'Broken' object has no attribute 'params'
```

`rng` is a NumPy random generator (`np.random.default_rng(seed)`); `rng.normal(0, std, (vocab, d))` draws a `vocab × d` array from a normal distribution with mean 0 and standard deviation `std` [from docs: [`Generator.normal`](https://numpy.org/doc/stable/reference/random/generated/numpy.random.Generator.normal.html)].

**What `W` holds.** A table with V rows and D columns: one row of D numbers per vocabulary entry. In the tiny model V = 8 and D = 4, and the table is the array `E` printed in §8.7.

<!-- lbl:code/09_transformer_numpy_backprop.py:74-77 -->
```python

    def forward(self, ids):                      # ids (B, T) int
        self.ids = ids
        return self.params["W"][ids]             # (B, T, D)  row lookup
```

**Say it aloud.** "Define forward of self, ids. Self dot ids equals ids. Return self dot params at W, indexed by ids." The comments give the shapes: ids is B by T integers; the result is B by T by D.

**The forward equation.** $\text{out}_{b,t,:} = W_{\text{ids}_{b,t},:}$. In words: the output at batch `b`, position `t` is a copy of the row of `W` whose number is the token id at that place.

**Mechanics: indexing an array with an array of integers.** `W[ids]` with an integer array `ids` picks rows. The result has the shape of `ids` followed by the remaining axes of `W`, and it is a copy [from docs: [Indexing on ndarrays](https://numpy.org/doc/stable/user/basics.indexing.html): "Advanced indexing always returns a copy of the data"]. On three elements first:

```python
import numpy as np

W = np.array([[10.0, 11.0],      # row 0
              [20.0, 21.0],      # row 1
              [30.0, 31.0]])     # row 2
ids = np.array([[2, 0, 2]])      # (B=1, T=3): row 2, row 0, row 2 again
out = W[ids]
print(out.shape)
print(out)
```

<!-- out -->
```
(1, 3, 2)
[[[30. 31.]
  [10. 11.]
  [30. 31.]]]
```

Line 76 is promise 1 of the contract: `backward` will need to know which rows were read, so `forward` saves the ids.

<!-- lbl:code/09_transformer_numpy_backprop.py:78-84 -->
```python

    def backward(self, dout):                    # dout (B, T, D)
        # Row v of W was copied to every position whose id is v, so its
        # gradient is the SUM of dout over those positions. np.add.at sums
        # correctly even when an id repeats (plain fancy-index += would not).
        np.add.at(self.grads["W"], self.ids, dout)
        return None                              # ids are integers: no gradient
```

**Say it aloud.** "Define backward of self, dee-out. N-p dot add dot at: self dot grads at W, self dot ids, dee-out. Return None." The comment says why: row v of W was copied to every position whose id is v, so its gradient is the sum of dee-out over those positions.

**The derivation, entry by entry.** Ask question 3 of §8.6: which outputs does one entry $W_{v,d}$ touch, and at what rate? It touches $\text{out}_{b,t,d}$ for every position $(b,t)$ whose id is $v$, and nothing else. The rate is 1, because a copy moves by exactly as much as its source. By the chain rule the loss moves through each of those copies at rate $\frac{\partial L}{\partial \text{out}_{b,t,d}}\cdot 1$, and the paths add.

**Why paths add.** §8.3 had one path from `w` to `L`. Here one number feeds several outputs, so there are several paths. Take the smallest case: $a = w$ and $b = w$ (two copies of one number), and $L = 3a + 5b$. The slope of $L$ along the path through $a$ is 3 and along the path through $b$ is 5. Substitute: $L = 3w + 5w = 8w$, so a nudge of $h$ to $w$ moves $L$ by $8h$. The slope is $3 + 5$: one term per path. That is the chain rule for a quantity used more than once: **multiply along each path, add across paths**. Every sum sign in the gradient formulas of this lesson is this rule. For the embedding:

$$\frac{\partial L}{\partial W_{v,d}} = \sum_{(b,t)\,:\,\text{ids}_{b,t}=v} \frac{\partial L}{\partial \text{out}_{b,t,d}}.$$

Read it: "the gradient of row v is the sum of the arriving gradient over every position that looked up row v". A row that was never looked up gets zero. A row looked up twice gets two contributions. The operation "send each arriving row to the table row named by its id, adding" is called a **scatter-add**.

**Why `backward` returns `None`.** The input is an array of integers. You cannot nudge token id 6 by 0.00001; there is no token 6.00001. So there is no gradient with respect to the input, and nothing runs before the embedding that could use one.

**The numbers.** The tiny batch `[[1, 6, 7]]` has no repeated id, so for the backward pass we use `[[6, 7, 6]]`, where token 6 appears at positions 0 and 2:

```bash
OMP_NUM_THREADS=4 .venv/bin/python code/transformer_lbl/part8.py embedding
```

[run here]

<!-- part8:embedding -->
```
forward: ids = [[1, 6, 7]]
out = W[ids]  shape (1, 3, 4)
[[[ 0.8078  0.1712  0.0041  0.1547]
  [ 0.8672  0.3335 -0.5207 -0.7009]
  [ 0.4657 -0.2034 -0.4546  0.2798]]]
out[0, 1] is row 6 of W: True

backward with a repeated id: ids = [[6, 7, 6]]
dout  (the gradient arriving from above)  shape (1, 3, 4)
[[[0.8 0.9 1.0 1.1]
  [2.2 1.8 1.9 2.0]
  [3.1 3.2 2.8 2.9]]]
grads['W'] after np.add.at(grads['W'], ids, dout)  shape (8, 4)
[[0.0 0.0 0.0 0.0]
 [0.0 0.0 0.0 0.0]
 [0.0 0.0 0.0 0.0]
 [0.0 0.0 0.0 0.0]
 [0.0 0.0 0.0 0.0]
 [0.0 0.0 0.0 0.0]
 [3.9 4.1 3.8 4.0]
 [2.2 1.8 1.9 2.0]]
by hand, row 6 = dout[0,0] + dout[0,2] = [0.8 0.9 1.0 1.1] + [3.1 3.2 2.8 2.9] = [3.9 4.1 3.8 4.0]
by hand, row 7 = dout[0,1]             = [2.2 1.8 1.9 2.0]
backward returned: None

the wrong way:  wrong[ids] += dout
  row 6 = [3.1 3.2 2.8 2.9]   <- only dout[0,2]; dout[0,0] was lost
  row 7 = [2.2 1.8 1.9 2.0]
  largest error against np.add.at: 1.1

np.add.at  vs nudging every entry of W         below 1e-07: True
+=         vs nudging every entry of W         below 1e-07: False
np.add.at  vs torch autograd                   below 1e-10: True
```

**`np.add.at` versus `+=`: the mistake on this line.** The natural way to write "add `dout` into the rows named by `ids`" is `grads["W"][ids] += dout`. It runs without an error and gives the wrong answer whenever an id repeats. The transcript shows it: row 6 should be `[3.9 4.1 3.8 4.0]`, the sum of two arriving rows, and `+=` leaves `[3.1 3.2 2.8 2.9]`, only the second. The reason is how NumPy executes the statement: it reads the selected rows into a temporary array, adds, and writes the temporary back. Both copies of row 6 start from the same old value; the second write replaces the first. NumPy's documentation says this directly [from docs: [`numpy.ufunc.at`](https://numpy.org/doc/stable/reference/generated/numpy.ufunc.at.html): "For addition ufunc, this method is equivalent to `a[indices] += b`, except that results are accumulated for elements that are indexed more than once"]. The smallest possible demonstration:

```python
import numpy as np

a = np.zeros(3)
a[[0, 0, 2]] += 1.0                 # index 0 appears twice
print("a[[0, 0, 2]] += 1       ->", a)

b = np.zeros(3)
np.add.at(b, [0, 0, 2], 1.0)        # accumulates for repeated indices
print("np.add.at(b, [0, 0, 2]) ->", b)
```

<!-- out -->
```
a[[0, 0, 2]] += 1       -> [1. 0. 1.]
np.add.at(b, [0, 0, 2]) -> [2. 0. 1.]
```

**Why it matters.** In real text, ids repeat all the time ("the" appears many times in one batch). With `+=` each frequent token would receive the gradient of only one of its occurrences. Training would still run without an error. The loss would probably still fall, more slowly (my estimate; this lesson does not measure it). Nothing would tell you why. The referee does tell you: in the transcript, `+=` fails the nudge check and `np.add.at` passes it. The last line compares with PyTorch: `E[ids]` on a `torch` tensor followed by `.backward()` gives the same array to within 1e-10.

> **Check yourself.** V = 4, D = 2, ids = `[2, 0, 2]`, arriving rows `[1, 1]`, `[2, 3]`, `[10, 20]`. Write the 4 × 2 gradient of the table by hand. *(Row 0 = `[2, 3]` (position 1). Row 1 = `[0, 0]` (never used). Row 2 = `[1, 1] + [10, 20] = [11, 21]`. Row 3 = `[0, 0]`. This is Chapter 15 §15.3's example.)*

---

## 8.9 Positional encoding: a constant passes the gradient through

<!-- lbl:code/09_transformer_numpy_backprop.py:85-91 -->
```python


# =============================================================================
# 15.3 (b) Positional encoding: sinusoidal (no params) and learned
# =============================================================================


```

<!-- lbl:code/09_transformer_numpy_backprop.py:92-95 -->
```python
def sinusoidal_table(max_len, d):
    pos = np.arange(max_len)[:, None]                       # (L, 1)
    i2 = np.arange(0, d, 2)[None, :]                        # (1, D/2)
    ang = pos / 10000 ** (i2 / d)
```

**Say it aloud.** "Define sinusoidal-table of max-len, d. Pos equals n-p a-range of max-len, with a new axis after it. I-two equals n-p a-range from zero to d in steps of two, with a new axis before it. Ang equals pos divided by ten thousand to the power i-two over d."

**What each name holds** for `max_len = 16`, `d = 4`. `np.arange(16)` is the integers 0 to 15, shape (16,). Indexing with `[:, None]` adds an axis of length 1 at the end: shape (16, 1), a column of positions. `np.arange(0, 4, 2)` is `[0, 2]`, the even column numbers; `[None, :]` makes it a row of shape (1, 2). In line 95, `**` (power) binds tighter than `/`, so the divisor is $10000^{i_2/d}$: for `i2 = [0, 2]` and `d = 4` that is $[10000^0, 10000^{0.5}] = [1, 100]$. Dividing a (16, 1) column by a (1, 2) row **broadcasts**: NumPy compares shapes from the right, and an axis of length 1 stretches to match the other [from docs: [Broadcasting](https://numpy.org/doc/stable/user/basics.broadcasting.html)]. So `ang` has shape (16, 2) and `ang[pos, k] = pos / 10000**(2k/d)`.

<!-- lbl:code/09_transformer_numpy_backprop.py:96-98 -->
```python
    pe = np.zeros((max_len, d))
    pe[:, 0::2], pe[:, 1::2] = np.sin(ang), np.cos(ang)
    return pe                                               # (L, D)
```

**Say it aloud.** "P-e equals n-p zeros of shape max-len by d. P-e, all rows, columns zero-colon-colon-two, and p-e, all rows, columns one-colon-colon-two, equal n-p sine of ang and n-p cosine of ang. Return p-e."

**Mechanics.** The slice `0::2` means "start at 0, go to the end, step 2": columns 0, 2. The slice `1::2` is columns 1, 3. Line 97 assigns two things at once (tuple assignment): sines go to the even columns and cosines to the odd ones.

Use a positive even width `d` with this implementation. It assigns one cosine for each sine, so the two slices must have equal widths. With `d = 3`, `ang` has two columns but `pe[:, 1::2]` has only one. The cosine assignment raises a `ValueError`. Supporting odd widths would require keeping only the cosine columns that fit.

**The mathematics.** The paper's §3.5 defines $PE_{(pos,2i)} = \sin(pos/10000^{2i/d_\text{model}})$ and $PE_{(pos,2i+1)} = \cos(pos/10000^{2i/d_\text{model}})$. Here $pos$ is the position in the sequence and $i$ counts sine–cosine pairs. Sibling lesson [1](00_transformer_line_by_line_1_config_embeddings_positions.md) studies the table itself; this lesson only needs one fact about it: no entry depends on a parameter or on the input.

<!-- lbl:code/09_transformer_numpy_backprop.py:99-104 -->
```python


class SinusoidalPositionalEncoding(Module):
    def __init__(self, max_len, d):
        super().__init__()
        self.pe = sinusoidal_table(max_len, d)              # buffer, not a param
```

**Say it aloud.** "Class Sinusoidal-positional-encoding, a subclass of Module. Init of self, max-len, d: call super's init; self dot p-e equals sinusoidal-table of max-len, d." The comment: "buffer, not a param".

**Why the comment matters.** The table is stored as a plain attribute, not through `add_param`. So `named_parameters()` never yields it, `zero_grad` never touches it, and the optimizer never changes it. PyTorch calls such an array a *buffer* (`register_buffer` in `code/transformer.py`).

<!-- lbl:code/09_transformer_numpy_backprop.py:105-107 -->
```python

    def forward(self, x):                                   # x (B, T, D)
        return x + self.pe[: x.shape[1]][None]
```

**Say it aloud.** "Define forward of self, x. Return x plus self dot p-e, rows up to x dot shape one, with a new leading axis."

**What each name holds.** `x` has shape (B, T, D). `x.shape[1]` is T. `self.pe[: x.shape[1]]` is the first T rows of the table, shape (T, D). `[None]` adds a leading axis: (1, T, D). Adding (B, T, D) and (1, T, D) broadcasts over the batch: every sequence gets the same position rows.

**The forward equation.** $y_{b,t,d} = x_{b,t,d} + P_{t,d}$.

<!-- lbl:code/09_transformer_numpy_backprop.py:108-112 -->
```python

    def backward(self, dout):
        return dout                                         # d(x + const)/dx = I


```

**Say it aloud.** "Define backward of self, dee-out. Return dee-out." The comment: the derivative of x plus a constant with respect to x is the identity.

**The derivation.** Nudge one input entry $x_{b,t,d}$ by $h$. Exactly one output entry changes, $y_{b,t,d}$, and it changes by exactly $h$; $P_{t,d}$ does not move. So $\frac{\partial y_{b,t,d}}{\partial x_{b,t,d}} = 1$ and every other local slope is 0. By the chain rule

$$\frac{\partial L}{\partial x_{b,t,d}} = \frac{\partial L}{\partial y_{b,t,d}}\cdot 1.$$

The gradient with respect to the input equals the gradient with respect to the output, entry for entry. The code returns `dout` itself. Nothing is cached in `forward`, because the slope does not depend on any forward value. There is no parameter, so nothing is stored. This is node 2 of §8.3 (`v = u + 1`) with arrays.

<!-- lbl:code/09_transformer_numpy_backprop.py:113-116 -->
```python
class LearnedPositionalEncoding(Module):
    def __init__(self, max_len, d, rng, std=0.1):
        super().__init__()
        self.add_param("W", rng.normal(0, std, (max_len, d)))
```

**Say it aloud.** "Class Learned-positional-encoding. Init of self, max-len, d, r-n-g, s-t-d equals zero point one: call super's init; add the parameter W, a normal random table of shape max-len by d."

**The learned variant.** Here the position table is a parameter. The paper tried this too: "We also experimented with using learned positional embeddings [9] instead, and found that the two versions produced nearly identical results (see Table 3 row (E))" (§3.5). GPT-style models use it, and the decoder-only model that part 10 trains uses it.

<!-- lbl:code/09_transformer_numpy_backprop.py:117-120 -->
```python

    def forward(self, x):                                   # x (B, T, D)
        self.T = x.shape[1]
        return x + self.params["W"][: self.T][None]
```

**Say it aloud.** "Define forward of self, x. Self dot T equals x dot shape one. Return x plus self dot params at W, rows up to self dot T, with a new leading axis."

The forward equation is the same with a parameter in place of the constant: $y_{b,t,d} = x_{b,t,d} + W_{t,d}$ for $t < T$. Line 119 caches T, because `backward` must know how many rows of the table were used.

<!-- lbl:code/09_transformer_numpy_backprop.py:121-127 -->
```python

    def backward(self, dout):                               # (B, T, D)
        # Row t of W was added to every batch element at position t.
        self.grads["W"][: self.T] += dout.sum(axis=0)       # (T, D)
        return dout


```

**Say it aloud.** "Define backward of self, dee-out. Self dot grads at W, rows up to self dot T, plus-equals dee-out summed over axis zero. Return dee-out."

**The derivation for the table.** One entry $W_{t,d}$ was added to $y_{b,t,d}$ for **every** batch element $b$. Each of those outputs moves at rate 1 when $W_{t,d}$ moves. The paths add:

$$\frac{\partial L}{\partial W_{t,d}} = \sum_{b=0}^{B-1}\frac{\partial L}{\partial y_{b,t,d}}.$$

That is a sum over the batch axis, axis 0 of a (B, T, D) array: `dout.sum(axis=0)` has shape (T, D), the shape of the rows that were used. Rows T and beyond were not used and keep gradient zero. The gradient for the input is `dout`, as before. Here plain `+=` is correct, because the slice `[: self.T]` names each row once; the trap of §8.8 needs a repeated index.

**The general pattern**, which returns for the bias in §8.10: when forward **broadcasts** one value to many places, backward **sums** over those places.

```bash
OMP_NUM_THREADS=4 .venv/bin/python code/transformer_lbl/part8.py posenc
```

[run here]

<!-- part8:posenc -->
```
sinusoidal_table(16, 4)[:3]   (rows = positions 0, 1, 2; columns = sin, cos, sin, cos)  shape (3, 4)
[[ 0.000000  1.000000  0.000000  1.000000]
 [ 0.841471  0.540302  0.010000  0.999950]
 [ 0.909297 -0.416147  0.019999  0.999800]]
table entries and hand results rounded to 6 decimal places:
by hand: pe[1, 0] = sin(1 / 10000**(0/4)) = sin(1)    ≈ 0.841471
         pe[1, 1] = cos(1 / 10000**(0/4)) = cos(1)    ≈ 0.540302
         pe[1, 2] = sin(1 / 10000**(2/4)) = sin(0.01) ≈ 0.010000
         pe[2, 3] = cos(2 / 10000**(2/4)) = cos(0.02) ≈ 0.999800
largest difference from the tiny PyTorch model's buffer (float32): 3.2e-08

forward: y = x + pe[:3][None]; x shape (1, 3, 4), pe[:3][None] shape (1, 3, 4), y shape (1, 3, 4)
  y[0,1] = x[0,1] + pe[1] ≈ [ 0.8672  0.3335 -0.5207 -0.7009] + [0.8415 0.5403 0.0100 1.0000] ≈ [ 1.7087  0.8738 -0.5107  0.2990]  (4 decimal places)
backward returns dout itself: True;  named_parameters() is empty: True
sinusoidal dx vs nudging x                     below 1e-07: True

learned variant: table W shape (5, 4), batch of B=2 sequences, T=3
dout[0]  shape (3, 4)
[[-0.2 -0.1  0.0  0.1]
 [ 0.2 -0.2 -0.1  0.0]
 [ 0.1  0.2 -0.2 -0.1]]
dout[1]  shape (3, 4)
[[1.0 1.0 1.0 1.0]
 [1.0 1.0 1.0 1.0]
 [1.0 1.0 1.0 1.0]]
grads['W'] = dout summed over the batch axis, rows 0..2; rows 3, 4 were not used  shape (5, 4)
[[0.8 0.9 1.0 1.1]
 [1.2 0.8 0.9 1.0]
 [1.1 1.2 0.8 0.9]
 [0.0 0.0 0.0 0.0]
 [0.0 0.0 0.0 0.0]]
by hand, row 0 = dout[0,0] + dout[1,0] = [-0.2 -0.1  0.0  0.1] + [1.0 1.0 1.0 1.0] = [0.8 0.9 1.0 1.1]
learned dW vs nudging W                        below 1e-07: True
learned dx vs nudging x                        below 1e-07: True
learned dW vs torch autograd                   below 1e-10: True
learned dx vs torch autograd                   below 1e-10: True
```

The first block checks four table entries by hand and against the tiny PyTorch model's own buffer (which is 32-bit, hence a difference near 1e-8 and not 1e-16). The learned block uses a batch of two sequences so that the sum over the batch axis has something to add.

> **Check yourself.** B = 2, T = 1, D = 2. The arriving gradient is `[[[1, 2]], [[10, 20]]]`. What is the gradient of row 0 of a learned position table, and what does `backward` return? *(Row 0 gets `[1, 2] + [10, 20] = [11, 22]`. It returns the arriving gradient unchanged, shape (2, 1, 2).)*

---

## 8.10 Linear: `dW`, `db` and `dx` from single entries

This is the most important derivation in the lesson. Every other module with a matrix in it reuses it.

<!-- lbl:code/09_transformer_numpy_backprop.py:128-132 -->
```python
# =============================================================================
# 15.4 (c) Linear layer with bias
# =============================================================================


```

<!-- lbl:code/09_transformer_numpy_backprop.py:133-139 -->
```python
class Linear(Module):
    def __init__(self, d_in, d_out, rng, bias=True):
        super().__init__()
        self.add_param("W", rng.normal(0, 1 / math.sqrt(d_in), (d_in, d_out)))
        if bias:
            self.add_param("b", np.zeros(d_out))
        self.bias = bias
```

**Say it aloud.** "Class Linear. Init of self, d-in, d-out, r-n-g, bias equals True. Call super's init. Add the parameter W: normal random numbers with mean zero and standard deviation one over the square root of d-in, shape d-in by d-out. If bias: add the parameter b, n-p zeros of d-out. Self dot bias equals bias."

**What each name holds.** `W` has shape (D_in, D_out): row `i` holds the weights that leave input feature `i`, column `j` holds the weights that enter output feature `j`. `b` has shape (D_out,), one number per output feature, starting at zero. `self.bias` remembers the True/False choice for `forward` and `backward`.

The standard deviation $1/\sqrt{D_\text{in}}$ preserves the average input **mean square** in expectation at initialization. Mean square means $E[x_i^2]$, the average of squared values. Assume independent zero-mean weights with variance $1/D_\text{in}$, independent of the inputs, and zero bias. For $y_j=\sum_i x_i W_{ij}$, expand the square. Terms with different weight indices average to zero, leaving

$$E[y_j^2] = \frac{1}{D_\text{in}}\sum_i E[x_i^2].$$

Here $E$ averages over weight draws and any randomness in the inputs. Read the equation as "the output's mean square equals the average of the input features' mean squares". Mean square equals variance only for a zero-mean quantity. If every input feature has mean zero and variance $q$, the output variance is also $q$ under these assumptions. This is an expectation over initialization, not a guarantee for one sampled matrix. [Chapter 18](18_optimization_deep_dive.md) measures initialization.

<!-- lbl:code/09_transformer_numpy_backprop.py:140-146 -->
```python

    def forward(self, x):                                   # x (..., D_in)
        self.x = x
        y = x @ self.params["W"]                            # (..., D_out)
        if self.bias:
            y = y + self.params["b"]
        return y
```

**Say it aloud.** "Define forward of self, x. Self dot x equals x. Y equals x mat-mul self dot params at W. If self dot bias: y equals y plus self dot params at b. Return y."

**The forward equation, for one token.** Let $x$ be one row of D_in numbers. Output feature $j$ is

$$y_j = \sum_{i} x_i\,W_{ij} + b_j .$$

Read it: "y j equals the sum over i of x i times W i j, plus b j". With many tokens stacked as rows $n = 0,\dots,N-1$:

$$y_{nj} = \sum_{i} x_{ni}\,W_{ij} + b_j \qquad\Longleftrightarrow\qquad Y = XW + \mathbf{b}.$$

**Mechanics.** `@` is matrix multiplication. When the left side has more than two axes, as (B, T, D_in) does, NumPy treats it as a stack of matrices in the last two axes [from docs: [`numpy.matmul`](https://numpy.org/doc/stable/reference/generated/numpy.matmul.html)], so each token row is multiplied by `W` separately: (B, T, D_in) @ (D_in, D_out) gives (B, T, D_out). Adding `b` of shape (D_out,) broadcasts it to every token row. Line 142 caches the input: the slope of `y` with respect to `W` is `x`, exactly as the slope of `u = w * x` with respect to `w` was `x` in §8.3.

**Derivation 1: the weights.** Fix one weight $W_{ab}$ (row $a$, column $b$). Ask: which outputs contain it, and at what rate does each move? Look at the forward equation. $W_{ab}$ appears in $y_{nj}$ only when $j = b$, and there it is multiplied by $x_{na}$. So

$$\frac{\partial y_{nj}}{\partial W_{ab}} = \begin{cases} x_{na} & \text{if } j = b\\ 0 & \text{otherwise.}\end{cases}$$

The chain rule says: sum over every output that $W_{ab}$ touches, arriving gradient times local slope. Write $dY_{nj}$ for $\frac{\partial L}{\partial y_{nj}}$:

$$\frac{\partial L}{\partial W_{ab}} = \sum_{n}\sum_{j} dY_{nj}\,\frac{\partial y_{nj}}{\partial W_{ab}} = \sum_{n} dY_{nb}\,x_{na} = \sum_n x_{na}\,dY_{nb}.$$

The sum over $j$ collapsed because only $j=b$ survives. Now read the result as a matrix product. Entry $(a,b)$ of a product $PQ$ is $\sum_n P_{an}Q_{nb}$. Our sum has $x_{na}$ where the product needs $P_{an}$: the indices are in the other order. A matrix with its two indices swapped is the **transpose**: $(X^\top)_{an} = x_{na}$. Therefore

$$\frac{\partial L}{\partial W} = X^\top\,dY .$$

**Why a transpose appears.** It is not a trick. `X` is stored with tokens along rows. The sum that builds `dW[a, b]` runs over tokens and holds input feature `a` fixed. Matrix multiplication sums over the *inner* index, so the token index has to be on the inside: that means features on the rows of the left factor, which is `X.T`. Shapes confirm it: (D_in, N) @ (N, D_out) gives (D_in, D_out), the shape of `W`. `X @ dY` would be (N, D_in) @ (N, D_out), which is not even defined unless N = D_in.

**Derivation 2: the bias.** $b_b$ appears in $y_{nj}$ only when $j=b$, with coefficient 1, and it appears in **every** row $n$, because it was broadcast to every token:

$$\frac{\partial y_{nj}}{\partial b_b} = \begin{cases}1 & j=b\\ 0 & \text{otherwise}\end{cases}\qquad\Longrightarrow\qquad \frac{\partial L}{\partial b_b} = \sum_n dY_{nb}.$$

The gradient of the bias is the sum of `dY` down each column, over the token axis. This is the pattern of §8.9: broadcast in forward, sum in backward.

**Derivation 3: the input.** Fix one input entry $x_{na}$. It appears only in row $n$ of the output, in every column $j$, multiplied by $W_{aj}$:

$$\frac{\partial y_{mj}}{\partial x_{na}} = \begin{cases} W_{aj} & m = n\\ 0 & \text{otherwise}\end{cases}\qquad\Longrightarrow\qquad \frac{\partial L}{\partial x_{na}} = \sum_{j} dY_{nj}\,W_{aj}.$$

As a matrix product, entry $(n,a)$ of $dY\cdot Q$ is $\sum_j dY_{nj}Q_{ja}$. We have $W_{aj}$ where $Q_{ja}$ is needed, so $Q = W^\top$:

$$\frac{\partial L}{\partial X} = dY\,W^\top .$$

Shapes: (N, D_out) @ (D_out, D_in) gives (N, D_in), the shape of `X`. These are the two rules the file's docstring quoted on line 10.

**Say it aloud.** "Dee W equals X-transpose times dee Y. Dee b equals dee Y summed over the tokens. Dee X equals dee Y times W-transpose." **How to remember which side the transpose goes on:** do not memorise it. Write the shapes. `dW` must be (D_in, D_out) and you hold `X` (N, D_in) and `dY` (N, D_out); the only product that fits is `X.T @ dY`. `dX` must be (N, D_in) and you hold `dY` (N, D_out) and `W` (D_in, D_out); the only product that fits is `dY @ W.T`. When D_in = D_out the shapes no longer decide, and you need the index derivation above.

**A tiny example by hand.** Chapter 15 §15.4 uses $X=\begin{bmatrix}1&2\\3&4\end{bmatrix}$, $W=\begin{bmatrix}1&0\\2&1\end{bmatrix}$, $\mathbf b=[0,1]$ and an arriving gradient equal to the identity matrix. Every entry, written out:

```bash
OMP_NUM_THREADS=4 .venv/bin/python code/transformer_lbl/part8.py linear_hand
```

[run here]

<!-- part8:linear_hand -->
```
X = [[1.0, 2.0], [3.0, 4.0]]   W = [[1.0, 0.0], [2.0, 1.0]]   b = [0.0, 1.0]
  y[0,0] = x[0,0]*W[0,0] + x[0,1]*W[1,0] + b[0] = 1*1 + 2*2 + 0 = 5
  y[0,1] = x[0,0]*W[0,1] + x[0,1]*W[1,1] + b[1] = 1*0 + 2*1 + 1 = 3
  y[1,0] = x[1,0]*W[0,0] + x[1,1]*W[1,0] + b[0] = 3*1 + 4*2 + 0 = 11
  y[1,1] = x[1,0]*W[0,1] + x[1,1]*W[1,1] + b[1] = 3*0 + 4*1 + 1 = 5
Y = [[5.0, 3.0], [11.0, 5.0]]
dY (given) = [[1.0, 0.0], [0.0, 1.0]]
  dW[0,0] = x[0,0]*dY[0,0] + x[1,0]*dY[1,0] = 1*1 + 3*0 = 1
  dW[0,1] = x[0,0]*dY[0,1] + x[1,0]*dY[1,1] = 1*0 + 3*1 = 3
  dW[1,0] = x[0,1]*dY[0,0] + x[1,1]*dY[1,0] = 2*1 + 4*0 = 2
  dW[1,1] = x[0,1]*dY[0,1] + x[1,1]*dY[1,1] = 2*0 + 4*1 = 4
  db[0]   = dY[0,0] + dY[1,0] = 1 + 0 = 1
  db[1]   = dY[0,1] + dY[1,1] = 0 + 1 = 1
  dX[0,0] = dY[0,0]*W[0,0] + dY[0,1]*W[0,1] = 1*1 + 0*0 = 1
  dX[0,1] = dY[0,0]*W[1,0] + dY[0,1]*W[1,1] = 1*2 + 0*1 = 2
  dX[1,0] = dY[1,0]*W[0,0] + dY[1,1]*W[0,1] = 0*1 + 1*0 = 0
  dX[1,1] = dY[1,0]*W[1,0] + dY[1,1]*W[1,1] = 0*2 + 1*1 = 1
dW = [[1.0, 3.0], [2.0, 4.0]]  db = [1.0, 1.0]  dX = [[1.0, 2.0], [0.0, 1.0]]
```

The last line is what Chapter 15 states for the same inputs. Now the code that produced it.

<!-- lbl:code/09_transformer_numpy_backprop.py:147-151 -->
```python

    def backward(self, dy):                                 # dy (..., D_out)
        d_in, d_out = self.params["W"].shape
        X = self.x.reshape(-1, d_in)                        # (N, D_in)   rows = tokens
        dY = dy.reshape(-1, d_out)                          # (N, D_out)
```

**Say it aloud.** "Define backward of self, dee-y. D-in, d-out equal the shape of self dot params at W. Capital X equals self dot x reshaped to minus one by d-in. Dee-capital-Y equals dee-y reshaped to minus one by d-out."

**What each name holds, with the tiny numbers.** Line 149 unpacks the shape tuple (4, 8) into two names. `self.x` has shape (1, 3, 4). `reshape(-1, d_in)` keeps the last axis at 4 and lets NumPy work out the other: "One shape dimension can be -1. In this case, the value is inferred from the length of the array and remaining dimensions" [from docs: [`numpy.reshape`](https://numpy.org/doc/stable/reference/generated/numpy.reshape.html)]. 12 numbers in rows of 4 gives (3, 4): N = 3 token rows. `dY` becomes (3, 8) in the same way. **Why flatten.** The derivation used one token index $n$. The batch axis and the time axis are both "which token" as far as a linear layer is concerned, because it treats every position alike. Flattening them into one axis of length N = B·T turns the code into the derivation.

<!-- lbl:code/09_transformer_numpy_backprop.py:152-152 -->
```python
        self.grads["W"] += X.T @ dY                         # (D_in, D_out)  dW = X^T dY
```

**Say it aloud.** "Self dot grads at W plus-equals capital-X transpose mat-mul dee-capital-Y." This line is Derivation 1, $\partial L/\partial W = X^\top dY$. `.T` is the transpose. `+=` is promise 3: add into the stored gradient.

<!-- lbl:code/09_transformer_numpy_backprop.py:153-154 -->
```python
        if self.bias:
            self.grads["b"] += dY.sum(axis=0)               # (D_out,)      db = column sums
```

**Say it aloud.** "If self dot bias: self dot grads at b plus-equals dee-capital-Y summed over axis zero." This is Derivation 2. Axis 0 of the flattened `dY` is the token axis; summing over it leaves shape (D_out,), the shape of `b`.

<!-- lbl:code/09_transformer_numpy_backprop.py:155-155 -->
```python
        return dy @ self.params["W"].T                      # (..., D_in)   dX = dY W^T
```

**Say it aloud.** "Return dee-y mat-mul the transpose of self dot params at W." This is Derivation 3, $\partial L/\partial X = dY\,W^\top$. It uses the un-flattened `dy`, shape (B, T, D_out), so the result comes out as (B, T, D_in), the shape `forward` received; `@` again treats the leading axes as a stack.

**The tiny model's numbers through these lines:**

```bash
OMP_NUM_THREADS=4 .venv/bin/python code/transformer_lbl/part8.py linear
```

[run here]

<!-- part8:linear -->
```
displayed tensor entries and hand sums rounded to 4 decimal places; code uses full precision
forward: x (1, 3, 4) @ W (4, 8) + b (8,) -> y (1, 3, 8)
y  shape (1, 3, 8)
[[[ 0.4598 -0.5000 -0.4592 -0.7629  0.1133 -0.7543  0.1964  1.2311]
  [ 0.3603 -0.4895 -0.7165 -1.7160  0.3069 -0.7991 -0.3700  0.3310]
  [ 0.2307 -2.0430  0.0026 -1.2207 -0.0146  0.5417 -0.3155  0.0132]]]
by hand, y[0,0,0] = sum_i x[0,0,i] W[i,0] + b[0]
  ≈ (0.8078)(0.3566) + (1.1712)(0.1001) + (0.0041)(0.6016) + (1.1547)(0.0951) + (-0.0577)
  ≈ 0.4598   (code: 0.4598)
dy  (the gradient arriving from above; we choose it)  shape (1, 3, 8)
[[[-0.2 -0.1  0.0  0.1  0.2 -0.2 -0.1  0.0]
  [ 0.1  0.2 -0.2 -0.1  0.0  0.1  0.2 -0.2]
  [-0.1  0.0  0.1  0.2 -0.2 -0.1  0.0  0.1]]]
grads['W'] = X.T @ dY  shape (4, 8)
[[-0.1282  0.2609 -0.2042  0.1849 -0.1134 -0.1282  0.2609 -0.2042]
 [-0.0849  0.0576 -0.2367 -0.0942  0.3581 -0.0849  0.0576 -0.2367]
 [-0.0084 -0.1025  0.0587 -0.0354  0.0877 -0.0084 -0.1025  0.0587]
 [-0.3290 -0.0557  0.0682  0.3415 -0.0250 -0.3290 -0.0557  0.0682]]
by hand, dW[0,0] = sum_n x[n,0] dy[n,0] ≈ (0.8078)(-0.2) + (1.7087)(0.1) + (1.3750)(-0.1) ≈ -0.1282   (code: -0.1282)
grads['b'] = dY.sum(axis=0)  shape (8,)
[-0.2  0.1 -0.1  0.2  0.0 -0.2  0.1 -0.1]
by hand, db[0] = dy[0,0] + dy[1,0] + dy[2,0] = -0.2 + 0.1 + -0.1 = -0.2
dx = dy @ W.T  shape (1, 3, 4)
[[[ 0.0398  0.0438  0.0440 -0.0324]
  [ 0.0548  0.0635 -0.0007 -0.1992]
  [-0.2471  0.0535  0.0501  0.0775]]]
by hand, dx[0,0,0] = sum_j dy[0,0,j] W[0,j]
  ≈ (-0.2)(0.3566) + (-0.1)(-0.3271) + (0.0)(-0.2013) + (0.1)(-0.6445) + (0.2)(0.2236) + (-0.2)(-0.2813) + (-0.1)(-0.4187) + (0.0)(-0.4585)
  ≈ 0.0398   (code: 0.0398)

dW vs nudging every entry of W                 below 1e-07: True
db vs nudging every entry of b                 below 1e-07: True
dx vs nudging every entry of x                 below 1e-07: True
dW vs torch autograd                           below 1e-10: True
db vs torch autograd                           below 1e-10: True
dx vs torch autograd                           below 1e-10: True
```

Each "by hand" line is one of the three sums of the derivation. The display rounds the inputs and results to four decimal places; the script computes each sum with full precision. The six verdicts at the end are the two referees. Run the same command with `--exact` to see the sizes: on the authoring laptop the nudge differences are near 1e-12 and the PyTorch differences are near 1e-17 or exactly zero. That answers the prediction of the 🧠 Think block: the formula and the nudge agree to about 11 or 12 decimal places.

**The PyTorch comparison, written out** so that you can run it yourself. This builds the same forward computation on the 2 × 2 example and lets autograd produce the three gradients:

```python
import torch

X = torch.tensor([[1.0, 2.0], [3.0, 4.0]], dtype=torch.float64, requires_grad=True)
W = torch.tensor([[1.0, 0.0], [2.0, 1.0]], dtype=torch.float64, requires_grad=True)
b = torch.tensor([0.0, 1.0], dtype=torch.float64, requires_grad=True)
R = torch.eye(2, dtype=torch.float64)          # the arriving gradient dY

Y = X @ W + b
L = (Y * R).sum()                              # a scalar whose dL/dY is exactly R
L.backward()
print("dW =", W.grad.tolist())
print("db =", b.grad.tolist())
print("dX =", X.grad.tolist())
```

<!-- out -->
```
dW = [[1.0, 3.0], [2.0, 4.0]]
db = [1.0, 1.0]
dX = [[1.0, 2.0], [0.0, 1.0]]
```

**Common mistakes on these lines, produced for real:**

```bash
OMP_NUM_THREADS=4 .venv/bin/python code/transformer_lbl/part8.py linear_mistakes
```

[run here]

<!-- part8:linear_mistakes -->
```
mistake 1: forget the transpose,  dy @ W  instead of  dy @ W.T
  ValueError: matmul: Input operand 1 has a mismatch in its core dimension 0, with gufunc signature (n?,k),(k,m?)->(n?,m?) (size 4 is different from 8)
mistake 2: forget that the bias was added to every row,  db = dY[0]  instead of  dY.sum(axis=0)
  wrong db = [-0.2 -0.1  0.0  0.1  0.2 -0.2 -0.1  0.0]
  right db = [-0.2  0.1 -0.1  0.2  0.0 -0.2  0.1 -0.1]
  wrong db vs nudging b: largest difference 0.2  (the referee catches it)
mistake 3: call backward twice without zero_grad() between
  grads['b'] after one call : [-0.2  0.1 -0.1  0.2  0.0 -0.2  0.1 -0.1]
  grads['b'] after two calls: [-0.4  0.2 -0.2  0.4  0.0 -0.4  0.2 -0.2]  (twice as large: by design, so call zero_grad() each step)
```

Mistake 1 is loud: the shapes do not fit and NumPy refuses. Read the message as "the inner sizes 8 and 4 differ". Mistake 2 is silent: the shape is right, the numbers are wrong, and only the referee notices. Mistake 3 is the accumulation rule doing what it promises; the cure is `zero_grad()` before each backward pass.

> **Check yourself.** One token, $x = [2, 3]$; $W=\begin{bmatrix}1&-1\\0&2\end{bmatrix}$; $b=[0,0]$; arriving gradient $dy = [1, 10]$. Compute $y$, $dW$, $db$, $dx$ by hand. *($y = [2\cdot1+3\cdot0,\ 2\cdot(-1)+3\cdot2] = [2, 4]$. $dW = x^\top dy = \begin{bmatrix}2\cdot1&2\cdot10\\3\cdot1&3\cdot10\end{bmatrix}=\begin{bmatrix}2&20\\3&30\end{bmatrix}$. $db = [1, 10]$. $dx = dy\,W^\top = [1\cdot1+10\cdot(-1),\ 1\cdot0+10\cdot2] = [-9, 20]$.)*

---

## 8.11 ReLU: the mask

<!-- lbl:code/09_transformer_numpy_backprop.py:156-162 -->
```python


# =============================================================================
# 15.4 (d) ReLU
# =============================================================================


```

<!-- lbl:code/09_transformer_numpy_backprop.py:163-166 -->
```python
class ReLU(Module):
    def forward(self, x):
        self.mask = x > 0
        return x * self.mask
```

**Say it aloud.** "Class ReLU. Define forward of self, x. Self dot mask equals x greater than zero. Return x times self dot mask."

**The forward equation.** $y = \max(0, x)$, entry by entry: positive entries pass, the rest become zero. ReLU is "rectified linear unit". The class has no `__init__` of its own, so Python uses `Module.__init__`, which creates the two empty tables; there are no parameters.

**Mechanics.** `x > 0` compares every entry with zero and returns an array of the same shape holding `True` or `False`. Multiplying a float array by a boolean array treats `True` as 1 and `False` as 0. So `x * self.mask` keeps the positive entries and zeroes the others. (A negative entry times `False` is stored as `-0.0`, which equals `0.0`.) The mask is what `forward` caches. It does not cache `x`: the slope only needs to know *where* `x` was positive.

<!-- lbl:code/09_transformer_numpy_backprop.py:167-171 -->
```python

    def backward(self, dy):
        return dy * self.mask                               # slope 1 where x>0, else 0


```

**Say it aloud.** "Define backward of self, dee-y. Return dee-y times self dot mask." The comment: slope one where x is greater than zero, else zero.

**The derivation.** Each output entry depends on one input entry, the one at the same place. If $x_k > 0$ then $y_k = x_k$: a nudge of $h$ moves the output by $h$, slope 1. If $x_k < 0$ then $y_k = 0$ before and after a small nudge: slope 0. So

$$\frac{\partial L}{\partial x_k} = \frac{\partial L}{\partial y_k}\cdot\begin{cases}1 & x_k > 0\\ 0 & x_k < 0.\end{cases}$$

That case-split **is** the mask. At exactly $x_k = 0$ the function has a corner: nudging up gives slope 1, nudging down gives slope 0, and the derivative does not exist. The code must return something, and `x > 0` being `False` at zero gives slope 0, the same choice PyTorch makes (last line of the transcript). PyTorch states its rule for such corners [from docs: [Autograd mechanics](https://docs.pytorch.org/docs/stable/notes/autograd.html), "Gradients for non-differentiable functions": "If the function is convex (at least locally), use a subgradient of minimum norm"]. In plain words: at the corner every slope between 0 and 1 is defensible, and the rule picks the one closest to zero, which is 0.

```bash
OMP_NUM_THREADS=4 .venv/bin/python code/transformer_lbl/part8.py relu
```

[run here]

<!-- part8:relu -->
```
x  (the output of the tiny Linear: 3 positions, 8 hidden units)  shape (1, 3, 8)
[[[ 0.4598 -0.5000 -0.4592 -0.7629  0.1133 -0.7543  0.1964  1.2311]
  [ 0.3603 -0.4895 -0.7165 -1.7160  0.3069 -0.7991 -0.3700  0.3310]
  [ 0.2307 -2.0430  0.0026 -1.2207 -0.0146  0.5417 -0.3155  0.0132]]]
mask = x > 0
[[1 0 0 0 1 0 1 1]
 [1 0 0 0 1 0 0 1]
 [1 0 1 0 0 1 0 1]]
out = x * mask  shape (1, 3, 8)
[[[0.4598 0.0000 0.0000 0.0000 0.1133 0.0000 0.1964 1.2311]
  [0.3603 0.0000 0.0000 0.0000 0.3069 0.0000 0.0000 0.3310]
  [0.2307 0.0000 0.0026 0.0000 0.0000 0.5417 0.0000 0.0132]]]
dy  shape (1, 3, 8)
[[[-0.2 -0.1  0.0  0.1  0.2 -0.2 -0.1  0.0]
  [ 0.1  0.2 -0.2 -0.1  0.0  0.1  0.2 -0.2]
  [-0.1  0.0  0.1  0.2 -0.2 -0.1  0.0  0.1]]]
dx = dy * mask  shape (1, 3, 8)
[[[-0.2  0.0  0.0  0.0  0.2  0.0 -0.1  0.0]
  [ 0.1  0.0  0.0  0.0  0.0  0.0  0.0 -0.2]
  [-0.1  0.0  0.1  0.0  0.0 -0.1  0.0  0.1]]]
entries let through: 11 of 24;  smallest |x| = 0.0026 (far from the kink at 0)
dx vs nudging every entry of x                 below 1e-07: True
dx vs torch autograd                           below 1e-10: True
at exactly x = 0: this file's slope = 0.0, torch.relu's slope = 0.0
```

**What it means for learning.** Where the mask is 0 the gradient stops. A hidden unit whose input is negative at every position passes nothing back, so the weights that feed it receive zero gradient for this batch. §8.12 shows two such units in the tiny model.

**A caution about the referee.** The transcript reports the smallest `|x|`. The nudge check moves each input by 1e-5 in both directions; if an input sat closer to zero than that, the two nudges would land on opposite sides of the corner. The referee would then report $(x+h)/(2h)$, a value strictly between 0 and 1 (0.5 at exactly $x = 0$; 0.7 at $x = 4\times10^{-6}$ with $h = 10^{-5}$), where the formula says 0 or 1. That would be a failure of the check, not of the formula.

> **Check yourself.** $x = [-1, 0, 2]$, arriving gradient $[5, 6, 7]$. What do `forward` and `backward` return? *(The mask is `[False, False, True]`. Forward: `[0, 0, 2]`. Backward: `[0, 0, 7]`.)*

---

## 8.12 FeedForward: the chain rule across three modules

<!-- lbl:code/09_transformer_numpy_backprop.py:302-306 -->
```python
# =============================================================================
# FFN (Eq. 2 of the paper): ReLU(x W1 + b1) W2 + b2
# =============================================================================


```

**Say it aloud.** "F-F-N, equation two of the paper: ReLU of x W-one plus b-one, times W-two, plus b-two." The paper's §3.3 writes it $\text{FFN}(x) = \max(0, xW_1 + b_1)W_2 + b_2$ (Eq. 2): a linear layer from D to Dff, a ReLU, a linear layer from Dff back to D, applied to each position separately. Sibling lesson [4](00_transformer_line_by_line_4_feed_forward_residual_norm_encoder.md) reads the PyTorch version.

<!-- lbl:code/09_transformer_numpy_backprop.py:307-312 -->
```python
class FeedForward(Module):
    def __init__(self, d, d_ff, rng):
        super().__init__()
        self.w1 = Linear(d, d_ff, rng)
        self.relu = ReLU()
        self.w2 = Linear(d_ff, d, rng)
```

**Say it aloud.** "Class Feed-forward. Init of self, d, d-f-f, r-n-g: call super's init; self dot w-one equals Linear of d, d-f-f, r-n-g; self dot relu equals ReLU; self dot w-two equals Linear of d-f-f, d, r-n-g."

**What each name holds.** Three sub-modules stored as attributes. `FeedForward` calls `add_param` zero times: its own `params` stays empty. Its parameters are found by `named_parameters` walking into `w1` and `w2` (§8.6). With d = 4 and d_ff = 8 that is 32 + 8 + 32 + 4 = 76 numbers.

<!-- lbl:code/09_transformer_numpy_backprop.py:313-315 -->
```python

    def forward(self, x):
        return self.w2.forward(self.relu.forward(self.w1.forward(x)))
```

**Say it aloud.** "Define forward of self, x. Return self dot w-two dot forward of self dot relu dot forward of self dot w-one dot forward of x."

**How to read a nested call.** From the inside out. First `self.w1.forward(x)`, call the result $a$; then `self.relu.forward(a)`, call it $r$; then `self.w2.forward(r)`, the output $y$:

$$a = xW_1 + b_1,\qquad r = \max(0, a),\qquad y = rW_2 + b_2 .$$

Shapes with the tiny numbers: `x` (1, 3, 4) → `a` (1, 3, 8) → `r` (1, 3, 8) → `y` (1, 3, 4). Each sub-module caches what its own backward needs: `w1` saves `x`, `relu` saves the mask, `w2` saves `r`.

<!-- lbl:code/09_transformer_numpy_backprop.py:316-320 -->
```python

    def backward(self, dy):
        return self.w1.backward(self.relu.backward(self.w2.backward(dy)))


```

**Say it aloud.** "Define backward of self, dee-y. Return self dot w-one dot backward of self dot relu dot backward of self dot w-two dot backward of dee-y."

**The chain rule across the three pieces.** Read it from the inside out again, and notice the order is the **reverse** of forward: `w2` first, `w1` last. The chain is $x \to a \to r \to y \to L$, and the rule of §8.3 says: start with the gradient at the end and multiply by one local slope per step, walking back.

1. `self.w2.backward(dy)` receives $\partial L/\partial y$. It stores $dW_2 = r^\top dy$ and $db_2 = \sum_n dy_n$, and returns $\partial L/\partial r = dy\,W_2^\top$.
2. `self.relu.backward(...)` receives $\partial L/\partial r$ and returns $\partial L/\partial a = \partial L/\partial r \odot \text{mask}$.
3. `self.w1.backward(...)` receives $\partial L/\partial a$. It stores $dW_1 = x^\top\,\partial L/\partial a$ and $db_1$, and returns $\partial L/\partial x = (\partial L/\partial a)\,W_1^\top$.

Put together in one formula:

$$\frac{\partial L}{\partial x} = \Big(\big(dy\,W_2^\top\big)\odot \text{mask}\Big)\,W_1^\top .$$

`FeedForward.backward` contains no gradient formula of its own. It only passes the gradient through its parts in reverse order. For a sequential chain of distinct module instances with intact forward caches, this applies the chain rule. Each backward call must receive the cache for its own forward call (§8.6). Reusing one stateful instance requires separate caches for its uses; adding into `grads` alone cannot recover an overwritten input. The full model in part 10 also needs explicit rules for branches: split the gradient and add contributions where paths meet.

```bash
OMP_NUM_THREADS=4 .venv/bin/python code/transformer_lbl/part8.py ffn
```

[run here]

<!-- part8:ffn -->
```
y = FeedForward.forward(x)  shape (1, 3, 4)
[[[-0.9770 -0.7254  0.0356 -0.4964]
  [-0.4024 -0.3799  0.2120 -0.4273]
  [-0.6732 -0.2501  0.6096 -0.3326]]]
largest difference from the tiny PyTorch model's own FFN module on the same x: below 1e-10: True
dy  shape (1, 3, 4)
[[[-0.2 -0.1  0.0  0.1]
  [ 0.2 -0.2 -0.1  0.0]
  [ 0.1  0.2 -0.2 -0.1]]]
backward, one piece at a time (the order is the reverse of forward):
  d_relu_out = w2.backward(dy)          shape (1, 3, 8)   also stored grads of w2.W (8, 4), w2.b (4,)
  d_w1_out   = relu.backward(d_relu_out) shape (1, 3, 8)   zeroed 13 more entries
  dx         = w1.backward(d_w1_out)     shape (1, 3, 4)   also stored grads of w1.W (4, 8), w1.b (8,)
the one-line backward gives the same dx: True; the same parameter gradients: True
dx  shape (1, 3, 4)
[[[-0.0872  0.0805  0.0090  0.0913]
  [-0.0373  0.0351 -0.0626 -0.0113]
  [ 0.0950  0.0713  0.0985 -0.1167]]]
hidden units that are off at all 3 positions: [1, 3];  their columns of w1.W get gradient exactly 0: True

d w1.W vs nudging                              below 1e-07: True
d w1.b vs nudging                              below 1e-07: True
d w2.W vs nudging                              below 1e-07: True
d w2.b vs nudging                              below 1e-07: True
dx vs nudging                                  below 1e-07: True
d w1.W vs torch autograd (the model's FFN)     below 1e-10: True
d w1.b vs torch autograd (the model's FFN)     below 1e-10: True
d w2.W vs torch autograd (the model's FFN)     below 1e-10: True
d w2.b vs torch autograd (the model's FFN)     below 1e-10: True
dx vs torch autograd (the model's FFN)         below 1e-10: True
```

**What to notice.** The forward output equals the output of the tiny PyTorch model's own `PositionwiseFeedForward` on the same input: the NumPy class and the reference class compute the same function. The step-by-step backward and the one-line backward give identical arrays. Hidden units 1 and 3 are off at all three positions (look at columns 1 and 3 of the mask in §8.11), so their columns of `w1.W` receive a gradient of exactly zero: the ReLU blocked every path through them. The last ten lines are the referees, the PyTorch one being autograd run on the model's own module.

**The mistake on this line.** Write backward in forward order, `self.w2.backward(self.relu.backward(self.w1.backward(dy)))`, and `w1.backward` receives an array whose last axis is 4 where it expects 8. With these sizes NumPy stops with a shape error:

```python
import sys
sys.path.insert(0, "code/transformer_lbl")
import numpy as np
import part8

ff = part8.bp.FeedForward(4, 8, np.random.default_rng(0))
x = np.ones((1, 3, 4))
ff.forward(x)
dy = np.ones((1, 3, 4))
try:
    ff.w2.backward(ff.relu.backward(ff.w1.backward(dy)))      # forward order: wrong
except ValueError as e:
    print("ValueError:", e)
print("right order returns shape", ff.backward(dy).shape)
```

<!-- out -->
```
ValueError: cannot reshape array of size 12 into shape (8)
right order returns shape (1, 3, 4)
```

When D equals Dff the wrong order runs without an error and returns wrong numbers; the referee is the only thing that catches it.

> **Check yourself.** Why must `forward` have been called before `backward`, and on the same input? *(Each part's backward uses what its forward cached: `w1.x`, `relu.mask`, `w2.x`. Without a forward call those attributes do not exist; after a forward call on a different input they hold the wrong values and the gradient is for the other input.)*

---

## 8.13 Softmax followed by cross-entropy: why the gradient is `p − y`

<!-- lbl:code/09_transformer_numpy_backprop.py:347-351 -->
```python
# =============================================================================
# 15.9 (j) Softmax + cross-entropy with an ignore index
# =============================================================================


```

**The setting.** At each position the model outputs V logits, $z_0,\dots,z_{V-1}$. **Softmax** turns them into probabilities:

$$p_k = \frac{e^{z_k}}{\sum_{m} e^{z_m}} .$$

Read it: "p k equals e to the z k over the sum over m of e to the z m". For finite logits in exact arithmetic, every $p_k$ is positive and they sum to 1. Floating-point arithmetic can round a tiny probability to zero; we examine that limit below. Let $c$ be the correct class (the target token id). The **cross-entropy** loss for that position is

$$\ell = -\log p_c ,$$

"minus log of the probability given to the correct class". If $p_c = 1$ the loss is 0; as $p_c$ falls toward 0 the loss grows without bound. $\log$ is the natural logarithm. We want $\partial \ell/\partial z_k$ for every $k$.

**Step 0: simplify before differentiating.** Write $S = \sum_m e^{z_m}$. Then, using $\log(a/b) = \log a - \log b$ and $\log e^{z} = z$:

$$\ell = -\log\frac{e^{z_c}}{S} = -\big(\log e^{z_c} - \log S\big) = -z_c + \log S .$$

Two terms. The first involves only $z_c$. The second involves every logit.

**Two slopes we need.** (i) The slope of $e^{z}$ with respect to $z$ is $e^{z}$ itself; that is the property that defines the number $e$. (ii) The slope of $\log S$ with respect to $S$ is $1/S$. Check both by nudging at $z = 1$ and $S = 2$ if you doubt them: $(e^{1.00001} - e^{0.99999})/0.00002 \approx 2.71828$, while $e^1 \approx 2.71828$ (five decimal places); $(\log 2.00001 - \log 1.99999)/0.00002 \approx 0.5 = 1/2$. These are numerical checks, not the derivations of the slopes. By the chain rule, the slope of $\log S$ with respect to one logit $z_k$ is (slope of $\log S$ in $S$) times (slope of $S$ in $z_k$). $S$ is a sum of exponentials and only the term $e^{z_k}$ contains $z_k$, so the second factor is $e^{z_k}$:

$$\frac{\partial \log S}{\partial z_k} = \frac{1}{S}\cdot e^{z_k} = p_k .$$

The slope of $\log S$ with respect to logit $k$ is the probability of class $k$.

**Case 1: the correct class, $k = c$.** Both terms of $\ell = -z_c + \log S$ depend on $z_c$. The first has slope $-1$. The second has slope $p_c$:

$$\frac{\partial \ell}{\partial z_c} = -1 + p_c = p_c - 1 .$$

This is negative (a probability is below 1): raising the correct logit lowers the loss.

**Case 2: a wrong class, $k \ne c$.** The first term $-z_c$ does not contain $z_k$; its slope is 0. The second has slope $p_k$:

$$\frac{\partial \ell}{\partial z_k} = 0 + p_k = p_k .$$

This is positive: raising a wrong logit raises the loss.

**The combined form.** Define the **one-hot** vector $y$ of the target: $y_c = 1$ and $y_k = 0$ for every other $k$. Then both cases are one formula:

$$\frac{\partial \ell}{\partial z_k} = p_k - y_k \qquad\text{or, as vectors,}\qquad \frac{\partial \ell}{\partial z} = p - y .$$

"Predicted probabilities minus the target." The entries sum to zero, because $\sum_k p_k = 1$ and $\sum_k y_k = 1$.

```bash
OMP_NUM_THREADS=4 .venv/bin/python code/transformer_lbl/part8.py logsoftmax
```

[run here]

<!-- part8:logsoftmax -->
```
probabilities, losses and slopes rounded to 4 decimal places; code uses full precision
logits z = [2.0, 1.0, 0.0]   correct class c = 0
exp(z) = [7.3891 2.7183 1.0000]   sum = 11.1073
p = exp(z) / sum = [0.6652 0.2447 0.0900]
loss = -log p[c] ≈ -log(0.6652) ≈ 0.4076
     = -z[c] + log(sum) ≈ -2.0 + 2.4076 ≈ 0.4076
correct class: d loss / d z[0] = p[0] - 1 ≈ 0.6652 - 1 ≈ -0.3348    by nudging: -0.3348
wrong class:   d loss / d z[1] = p[1]     ≈ 0.2447                  by nudging: 0.2447
wrong class:   d loss / d z[2] = p[2]     ≈ 0.0900                  by nudging: 0.0900
combined:      d loss / d z = p - y ≈ [0.6652 0.2447 0.0900] - [1. 0. 0.] ≈ [-0.3348  0.2447  0.0900]
the three entries sum to 0.0000
```

**Why derive it for the pair and not for softmax alone.** Softmax alone has a V × V table of slopes (every output depends on every input); that table is the softmax Jacobian, and [part 9](00_transformer_line_by_line_9_backward_pass_part_2.md) derives it, because attention uses softmax without a logarithm after it. Here the logarithm cancels the exponential and the result is one subtraction. That is why the file has one class for the pair.

**The mean over positions and the ignore index.** A batch has N = B·T positions. Some should not count: padding, and in part 10's task the prefix positions whose next token is random. Their target is set to a special value, the **ignore index**. Let $C$ be the set of counted positions and $N_C$ their number. The loss is the mean over the counted positions:

$$L = \frac{1}{N_C}\sum_{n\in C}\ell_n .$$

Read it: "L equals one over N-C times the sum, over the counted positions n, of ell n". Note the divisor: it is the number of **counted** positions, not B·T.

Position $n$'s logits appear only in $\ell_n$. For a counted position the slope of $L$ with respect to $\ell_n$ is $1/N_C$; for an ignored position $\ell_n$ is not in the sum, so the slope is 0. By the chain rule:

$$\frac{\partial L}{\partial z_n} = \begin{cases}\dfrac{p_n - y_n}{N_C} & n \text{ counted}\\[2mm] 0 & n \text{ ignored.}\end{cases}$$

That is the formula of Chapter 15 §15.9. Now the code.

<!-- lbl:code/09_transformer_numpy_backprop.py:352-354 -->
```python
class SoftmaxCrossEntropy(Module):
    """loss = mean over counted positions of -log p[target]; positions whose
    target == ignore_index contribute nothing (padding, or prefix tokens)."""
```

**Say it aloud.** "Class Softmax-cross-entropy. Loss equals the mean over counted positions of minus log p at target; positions whose target equals ignore-index contribute nothing."

<!-- lbl:code/09_transformer_numpy_backprop.py:355-359 -->
```python

    def __init__(self, ignore_index=-1):
        super().__init__()
        self.ignore_index = ignore_index
        self.softmax = Softmax()
```

**Say it aloud.** "Define init of self, ignore-index equals minus one. Call super's init. Self dot ignore-index equals ignore-index. Self dot softmax equals Softmax."

**What each name holds.** `ignore_index` is the target value whose positions are excluded from the loss and its gradient. It can be a vocabulary id, such as padding, or a sentinel outside the vocabulary. The default is −1 here, and PyTorch's default is −100 [from docs: [`torch.nn.CrossEntropyLoss`](https://docs.pytorch.org/docs/stable/generated/torch.nn.CrossEntropyLoss.html): the parameter "Specifies a target value that is ignored and does not contribute to the input gradient"]. `Softmax()` is the file's softmax module (lines 207–212, read in part 9). Its forward subtracts each row's largest entry before exponentiating, which changes no probability in exact arithmetic and prevents exponential overflow, then divides each row by its sum. It changes no probability because subtracting a constant $c$ from every logit multiplies every $e^{z_k}$ by the same factor $e^{-c}$, and that factor cancels between the numerator and the sum: $\frac{e^{z_k-c}}{\sum_m e^{z_m-c}} = \frac{e^{-c}e^{z_k}}{e^{-c}\sum_m e^{z_m}} = p_k$. It prevents exponential overflow because the largest exponent becomes 0, and $e^0 = 1$ ([Chapter 2 §2.9](02_math_from_zero.md)). Only its `forward` is used here.

<!-- lbl:code/09_transformer_numpy_backprop.py:360-364 -->
```python
    def forward(self, logits, targets):                     # (B, T, V), (B, T)
        V = logits.shape[-1]
        L = logits.reshape(-1, V)                           # (N, V)
        t = targets.reshape(-1)                             # (N,)
        counted = t != self.ignore_index                    # (N,) bool
```

**Say it aloud.** "Define forward of self, logits, targets. V equals logits dot shape at minus one. L equals logits reshaped to minus one by V. T equals targets reshaped to minus one. Counted equals t not-equal-to self dot ignore-index."

**What each name holds** with the tiny numbers. `logits` has shape (1, 3, 8) and `targets` shape (1, 3). `logits.shape[-1]` is the last axis: V = 8. `L` is the logits as N = 3 rows of 8 (the name `L` here means "logits, flattened", not the loss). `t` is the targets as a flat array of 3 integers. `counted` is a boolean array, `True` where the position counts. The flattening is the same idea as in `Linear.backward`: every position is treated alike, so one axis of positions is enough.

<!-- lbl:code/09_transformer_numpy_backprop.py:365-368 -->
```python
        p = self.softmax.forward(L)                         # (N, V)
        safe_t = np.where(counted, t, 0)
        shifted = L - L.max(axis=-1, keepdims=True)          # (N, V)
        nll = -shifted[np.arange(len(t)), safe_t] + np.log(np.exp(shifted).sum(-1))
```

**Say it aloud.** "P equals self dot softmax dot forward of L. Safe-t equals n-p where counted, t, zero. Shifted equals L minus each row's maximum. N-l-l equals minus the shifted target logit, plus log of the sum of shifted exponentials in that row."

**Line by line.** `p` is (N, V): one row of probabilities per position, kept for backward. `np.where(counted, t, 0)` returns `t` where `counted` is true and 0 elsewhere [from docs: [`numpy.where`](https://numpy.org/doc/stable/reference/generated/numpy.where.html): "Return elements chosen from x or y depending on condition"]. It replaces each ignored target with a valid placeholder index. `L.max(axis=-1, keepdims=True)` keeps one maximum per row, shaped (N, 1), so subtraction broadcasts across its V logits. `shifted[np.arange(len(t)), safe_t]` pairs the row and column indices: it selects one shifted target logit from each row. `np.exp(shifted).sum(-1)` sums the shifted exponentials over the vocabulary. `nll`, the negative log-likelihood, has shape (N,).

**Why the implementation uses shifted logits.** Subtracting the largest logit prevents exponential overflow. It does not prevent a tiny target probability from **underflowing**: rounding to zero before `log` sees it. With logits `[0, -1000]` and target 1, `exp(-1000)` rounds to zero in float64. Taking `-log` of that stored probability gives an infinite loss. Line 368 avoids that route: it computes the loss from the shifted logits, while keeping `p` for backward. The `xent_edges` transcript below compares both routes.

The implementation uses Step 0's algebra to avoid taking the log of an already rounded probability. Set $s_k=z_k-\max_m z_m$. Then

$$\ell = -s_c + \log\sum_k e^{s_k}.$$

Read it as "minus the shifted target logit, plus log of the sum of the shifted exponentials". For the example, it gives $1000+\log(1+0)=1000$ in floating-point arithmetic, matching PyTorch's cross-entropy. That is the formula on line 368. Tiny exponentials may still round to zero, but the target logit remains available without a logarithm of zero. The formula still uses finite-precision arithmetic; it cannot represent a loss larger than the dtype permits.

```python
import numpy as np

p = np.array([[0.7, 0.2, 0.1],
              [0.1, 0.1, 0.8]])
t = np.array([0, 2])
print("np.arange(len(t))       =", np.arange(len(t)))
print("p[np.arange(len(t)), t] =", p[np.arange(len(t)), t], "  <- p[0, 0] and p[1, 2]")
print("-log of them            =", -np.log(p[np.arange(len(t)), t]).round(4))
```

<!-- out -->
```
np.arange(len(t))       = [0 1]
p[np.arange(len(t)), t] = [0.7 0.8]   <- p[0, 0] and p[1, 2]
-log of them            = [0.3567 0.2231]
```

<!-- lbl:code/09_transformer_numpy_backprop.py:369-372 -->
```python
        self.p, self.safe_t, self.counted = p, safe_t, counted
        self.shape = logits.shape
        self.n_counted = max(int(counted.sum()), 1)
        return nll[counted].sum() / self.n_counted
```

**Say it aloud.** "Self dot p, self dot safe-t, self dot counted equal p, safe-t, counted. Self dot shape equals logits dot shape. Self dot n-counted equals the larger of the integer count of counted, and one. Return n-l-l at counted, summed, divided by self dot n-counted."

**Line by line.** Line 369 is promise 1: cache what backward needs, namely the probabilities, the targets and which rows count. Line 370 caches the original shape so that backward can return a gradient shaped like the logits it was given. In line 371, `counted.sum()` counts the `True` entries (True counts as 1); `int(...)` makes it a Python integer; `max(..., 1)` guards the division in the next line when nothing is counted. Line 372: `nll[counted]` selects the entries of counted positions (indexing with a boolean array keeps the entries where it is `True`), `.sum()` adds them, and the division makes it a mean. This line is $L = \frac{1}{N_C}\sum_{n\in C}\ell_n$.

<!-- lbl:code/09_transformer_numpy_backprop.py:373-376 -->
```python

    def backward(self, dloss=1.0):
        dL = self.p.copy()                                  # (N, V)
        dL[np.arange(len(self.safe_t)), self.safe_t] -= 1.0 # p - onehot(target)
```

**Say it aloud.** "Define backward of self, dee-loss equals one point zero. Dee-L equals a copy of self dot p. Dee-L, at rows a-range and columns safe-t, minus-equals one point zero."

**Line by line.** `dloss` is the gradient of the final scalar with respect to this module's output. The output *is* the final loss, so it is 1: the start of the backward walk, $dL/dL = 1$, as in §8.3. Line 375 starts from `p` and takes a copy [from docs: [`ndarray.copy`](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.copy.html)], because the next two lines change the array in place and the cached `self.p` must stay intact. Line 376 subtracts 1 at each row's target column. Together the two lines are $p - y$: "start with $p$, subtract 1 where the one-hot vector has its 1". No one-hot array is ever built. Each row is indexed once, so the in-place `-=` is safe here; the trap of §8.8 needs the same (row, column) pair twice.

<!-- lbl:code/09_transformer_numpy_backprop.py:377-380 -->
```python
        dL *= self.counted[:, None] / self.n_counted        # zero ignored rows; average
        return (dloss * dL).reshape(self.shape)             # (B, T, V)


```

**Say it aloud.** "Dee-L times-equals self dot counted with a new last axis, divided by self dot n-counted. Return dee-loss times dee-L, reshaped to self dot shape."

**Line by line.** `self.counted[:, None]` has shape (N, 1): a column of True/False, one per position. Dividing by `n_counted` turns it into a column holding $1/N_C$ for counted rows and 0 for ignored rows. Multiplying the (N, V) array by that (N, 1) column broadcasts across each row. That one line does both things the formula needs: it zeroes the ignored rows, which also erases the meaningless "−1 at column 0" that the placeholder `safe_t` put there, and it divides the counted rows by $N_C$. Line 378 multiplies by `dloss` and restores the (B, T, V) shape.

```bash
OMP_NUM_THREADS=4 .venv/bin/python code/transformer_lbl/part8.py xent
```

[run here]

<!-- part8:xent -->
```
probabilities, losses and gradients rounded to 4 decimal places; code uses full precision
Chapter 15's example: logits [[[2.0, 1.0, 0.0], [0.0, 0.0, 0.0]]]  targets [[0, -1]]  ignore_index = -1
  counted = [True, False]  safe_t = [0, 0]  n_counted = 1  loss = 0.4076
  dlogits  shape (1, 2, 3)
[[[-0.3348  0.2447  0.0900]
  [ 0.0000  0.0000  0.0000]]]

the tiny model's numbers: logits = FeedForward(x) @ E.T  (B=1, T=3, V=8), targets = [[6, 7, 2]]
logits  shape (1, 3, 8)
[[[-0.8497 -0.9901 -0.5391  0.1974  0.9671  0.9678 -0.7597 -0.4625]
  [-0.4018 -0.4554 -0.2557 -0.0057  0.3849  0.6724 -0.2865 -0.3261]
  [-0.2922 -0.6356 -0.3623 -0.5826  0.3266  0.5484 -0.7514 -0.6328]]]
p = softmax(logits), one row per position; each row sums to 1  shape (3, 8)
[[0.0477 0.0415 0.0651 0.1360 0.2935 0.2937 0.0522 0.0703]
 [0.0839 0.0795 0.0971 0.1247 0.1843 0.2457 0.0942 0.0905]
 [0.1123 0.0796 0.1047 0.0840 0.2085 0.2602 0.0709 0.0799]]
p[n, target[n]] = [0.0522 0.0905 0.1047]   -log of each = [2.9526 2.4021 2.2570]
loss ≈ (2.9526 + 2.4021 + 2.2570) / 3 ≈ 2.5372   (code: 2.5372)
dlogits = (p - onehot(target)) / 3  shape (1, 3, 8)
[[[ 0.0159  0.0138  0.0217  0.0453  0.0978  0.0979 -0.3159  0.0234]
  [ 0.0280  0.0265  0.0324  0.0416  0.0614  0.0819  0.0314 -0.3032]
  [ 0.0374  0.0265 -0.2984  0.0280  0.0695  0.0867  0.0236  0.0266]]]
by hand, dlogits[0,0,6] = (p[0,6] - 1) / 3 ≈ (0.0522 - 1) / 3 ≈ -0.3159
by hand, dlogits[0,0,0] = p[0,0] / 3       ≈ 0.0477 / 3 ≈ 0.0159
each row of dlogits sums to 0: True

dlogits vs nudging, all 3 counted              below 1e-07: True
loss    vs torch F.cross_entropy               below 1e-10: True
dlogits vs torch autograd                      below 1e-10: True

now ignore the middle position: targets = [[6, -1, 2]]
  counted = [True, False, True]  safe_t = [6, 0, 2]  n_counted = 2
  loss ≈ (2.9526 + 2.2570) / 2 ≈ 2.6048   (code: 2.6048)
  dlogits (middle row is all zeros; the other rows are divided by 2, not 3)  shape (1, 3, 8)
[[[ 0.0239  0.0207  0.0325  0.0680  0.1468  0.1469 -0.4739  0.0351]
  [ 0.0000  0.0000  0.0000  0.0000  0.0000  0.0000  0.0000  0.0000]
  [ 0.0561  0.0398 -0.4477  0.0420  0.1042  0.1301  0.0355  0.0399]]]
dlogits vs nudging, one ignored                below 1e-07: True
loss    vs torch, one ignored                  below 1e-10: True
dlogits vs torch autograd, one ignored         below 1e-10: True
```

**Reading the transcript.** The first block is Chapter 15 §15.9's example and reproduces its numbers: loss 0.4076, gradient `[-0.3348, 0.2447, 0.09]`, zeros for the ignored row. The second block uses the tiny model's numbers. The model is untrained, so the probability of each target is near 1/8 or below and the loss, 2.5372, is above $\ln 8 \approx 2.0794$ (four decimal places), the loss of a uniform guess. In the gradient, each row has exactly one negative entry, at the target column: that logit should go up. The third block ignores the middle position: its row of the gradient is zero, and the other rows are divided by 2 and not 3. PyTorch's `F.cross_entropy` with `ignore_index=-1` gives the same loss and, through autograd, the same gradient.

**Why `max(..., 1)` and `safe_t` are there: the edge cases, run.**

```bash
OMP_NUM_THREADS=4 .venv/bin/python code/transformer_lbl/part8.py xent_edges
```

[run here]

<!-- part8:xent_edges -->
```
every position ignored: targets = [[-1, -1, -1]]
  this file : n_counted = max(0, 1) = 1, loss = 0.0, largest |dlogits| = 0.0
  PyTorch   : loss = nan   (0 / 0)
  PyTorch   : gradient has nan: False, largest |gradient| = 0.0
why safe_t exists: index p with the raw targets when ignore_index = 11 and V = 8
  IndexError: index 11 is out of bounds for axis 1 with size 8
  np.where(counted, t, 0) = [6, 0, 2] -> p[np.arange(3), safe_t] = [0.0522 0.0839 0.1047]  (no error; the 0 is a placeholder)
this file's own ignore values are legal columns: index p with the RAW targets, then compare with safe_t
  ignore_index = -1, V =  8, targets = [[6, -1, 2]]: no error; loss and gradient equal to the safe_t version: True
  ignore_index = 11, V = 12, targets = [[6, 11, 2]]: no error; loss and gradient equal to the safe_t version: True
underflow case: logits = [[[0.0, -1000.0]]] target = [[1]]
  explicit softmax target probability = 0.0; -log probability = inf
  shifted log-sum-exp loss = 1000.0; torch F.cross_entropy = 1000.0
  shared class loss = 1000.0; dlogits = [[[1.0, -1.0]]]
```

With every position ignored, the sum is 0 and the count is 0. PyTorch divides and returns `nan` ("not a number"). Be exact about what that `nan` damages. In this case PyTorch's gradient is all zeros, not `nan` (the fourth line of the transcript), so the `nan` does not reach the parameters through the gradient. A running sum or mean that includes the `nan` remains `nan` until reset. The comparison `loss < best_loss` is false for that `nan` loss, but a later finite loss can compare normally if `best_loss` stayed finite. A conditional update of `best_loss` leaves it unchanged when the comparison is false. This file's `max(..., 1)` returns a loss of 0 with a zero gradient.

And when the ignore index is not a valid column, indexing with the raw targets is an `IndexError`; `safe_t` prevents it. The transcript shows 11 with V = 8. PyTorch's default of −100 is another such value for any V below 100. Do not conclude that this file's own choices need the guard to avoid a crash. The default −1 is a legal NumPy index (it means the last column), and part 10's task uses the padding id 11 with V = 12, where column 11 exists. With those two values the raw targets would index a real column without an error, and the result would still be right, because line 372 drops the ignored rows from the sum and line 377 zeroes them in the gradient. The last two lines of the transcript check this: same loss and same gradient with and without `safe_t`, for −1 with V = 8 and for 11 with V = 12. `safe_t` makes indexing safe for any integer ignore index, including one outside the range of columns. Counted targets must still be valid class ids. The final comparison shows the shifted loss remains finite even when the stored target probability is zero.

> **Check yourself.** Logits $z = [0, 0]$, target class 1. Compute $p$, the loss, and the gradient by hand. Then say what the gradient is if this position is one of four counted positions. *($p = [0.5, 0.5]$; loss $= -\log 0.5 \approx 0.6931$ (four decimal places); gradient $p - y = [0.5, -0.5]$. As one of four: divide by 4, giving $[0.125, -0.125]$.)*

---

## 8.14 Adam in NumPy, line by line

The backward pass leaves a gradient next to every parameter. The optimizer uses them to change the parameters. The simplest rule is "move each parameter against its gradient": $\theta \leftarrow \theta - \alpha g$, where $\theta$ (theta) is a parameter, $g$ its gradient and $\alpha$ (alpha) the learning rate. **Adam** (Kingma and Ba, "Adam: A Method for Stochastic Optimization", ICLR 2015) refines this in two ways: it averages recent gradients, and it divides by the typical size of recent gradients, so that every parameter moves at a comparable speed. The paper under study uses it: "We used the Adam optimizer [20] with β1 = 0.9, β2 = 0.98 and ϵ = 10−9" (§5.3). [Chapter 10 §10.4](10_training_and_inference.md) states the formulas and [Chapter 18](18_optimization_deep_dive.md) derives them from SGD; this section matches each formula to its line.

**The formulas** (Algorithm 1 of the Adam paper), for step $t = 1, 2, \dots$ and each parameter entry:

$$m_t = \beta_1 m_{t-1} + (1-\beta_1)\,g_t \qquad\qquad v_t = \beta_2 v_{t-1} + (1-\beta_2)\,g_t^2$$

$$\hat m_t = \frac{m_t}{1-\beta_1^{\,t}} \qquad\qquad \hat v_t = \frac{v_t}{1-\beta_2^{\,t}} \qquad\qquad \theta_t = \theta_{t-1} - \alpha\,\frac{\hat m_t}{\sqrt{\hat v_t}+\epsilon}$$

Every symbol: $g_t$ is the gradient at step $t$. $m_t$ ("m", the first moment) is a running average of gradients. $v_t$ (the second moment) is a running average of squared gradients. $\beta_1$ and $\beta_2$ (beta one, beta two) are numbers below 1 that say how much of the old average to keep. $\hat m_t$ and $\hat v_t$ ("m hat", "v hat") are the averages corrected for their start at zero. $\epsilon$ (epsilon) is a tiny number that prevents division by zero. $m_0 = v_0 = 0$.

<!-- lbl:code/09_transformer_numpy_backprop.py:429-433 -->
```python
# =============================================================================
# 15.11 Adam in NumPy (Chapter 10.4 formulas)
# =============================================================================


```

<!-- lbl:code/09_transformer_numpy_backprop.py:434-437 -->
```python
class Adam:
    def __init__(self, model, lr=1e-3, betas=(0.9, 0.98), eps=1e-9):
        self.model, self.lr, self.b1, self.b2, self.eps = model, lr, betas[0], betas[1], eps
        self.t = 0
```

**Say it aloud.** "Class Adam. Init of self, model, l-r equals one e minus three, betas equals zero point nine and zero point nine eight, e-p-s equals one e minus nine. Self dot model, l-r, b-one, b-two, e-p-s equal model, l-r, betas at zero, betas at one, e-p-s. Self dot t equals zero."

**What each name holds.** `Adam` is not a `Module`: it has no forward or backward. `model` is any `Module`; the optimizer reaches its parameters through `named_parameters()`. Line 436 assigns five attributes in one tuple assignment. The defaults for the betas and epsilon are the paper's §5.3 values, which differ from PyTorch's defaults of `betas=(0.9, 0.999)`, `eps=1e-08` [from docs: [`torch.optim.Adam`](https://docs.pytorch.org/docs/stable/generated/torch.optim.Adam.html)]. `self.t` is the step counter $t$.

<!-- lbl:code/09_transformer_numpy_backprop.py:438-439 -->
```python
        self.m = {n: np.zeros_like(p) for n, p, _ in model.named_parameters()}
        self.v = {n: np.zeros_like(p) for n, p, _ in model.named_parameters()}
```

**Say it aloud.** "Self dot m equals a dictionary from n to n-p zeros-like p, for n, p, underscore in model dot named-parameters. Self dot v equals the same."

**Mechanics.** `{key: value for ... in ...}` is a dictionary comprehension: it builds a table with one entry per loop item. For each parameter name it stores an array of zeros with the parameter's shape. This is $m_0 = v_0 = 0$, one $m$ and one $v$ entry for every parameter entry. An Adam optimizer therefore holds two extra numbers per parameter.

<!-- lbl:code/09_transformer_numpy_backprop.py:440-443 -->
```python

    def step(self, lr=None):
        lr = self.lr if lr is None else lr
        self.t += 1
```

**Say it aloud.** "Define step of self, l-r equals None. L-r equals self dot l-r if l-r is None, else l-r. Self dot t plus-equals one."

**Line by line.** `step` may be given a learning rate for this one step; that is how a schedule (the warmup of the paper's Eq. 3) is applied from outside. `A if condition else B` is Python's conditional expression: use the stored rate when none was passed. Line 443 advances $t$ **before** it is used, so the first step has $t = 1$. With $t = 0$ the bias correction would divide by $1 - \beta^0 = 0$.

<!-- lbl:code/09_transformer_numpy_backprop.py:444-446 -->
```python
        for n, p, g in self.model.named_parameters():
            self.m[n] = self.b1 * self.m[n] + (1 - self.b1) * g
            self.v[n] = self.b2 * self.v[n] + (1 - self.b2) * g * g
```

**Say it aloud.** "For n, p, g in self dot model dot named-parameters: self dot m at n equals b-one times self dot m at n, plus one minus b-one, times g. Self dot v at n equals b-two times self dot v at n, plus one minus b-two, times g times g."

These are the first two formulas. `g * g` is the entry-by-entry square, $g_t^2$. With $\beta_1 = 0.9$, the new $m$ is 90 % the old average and 10 % the new gradient: an **exponential moving average**. With $\beta_2 = 0.98$, $v$ changes more slowly.

<!-- lbl:code/09_transformer_numpy_backprop.py:447-449 -->
```python
            m_hat = self.m[n] / (1 - self.b1 ** self.t)
            v_hat = self.v[n] / (1 - self.b2 ** self.t)
            p -= lr * m_hat / (np.sqrt(v_hat) + self.eps)   # in place
```

**Say it aloud.** "M-hat equals self dot m at n divided by one minus b-one to the power self dot t. V-hat equals self dot v at n divided by one minus b-two to the power self dot t. P minus-equals l-r times m-hat divided by the square root of v-hat plus self dot e-p-s." The comment: in place.

**Why the bias correction, derived.** The averages start at 0, so early on they are too small. Unroll the recursion for $m$: $m_1 = (1-\beta_1)g_1$; $m_2 = \beta_1(1-\beta_1)g_1 + (1-\beta_1)g_2$; in general

$$m_t = (1-\beta_1)\sum_{k=1}^{t}\beta_1^{\,t-k}g_k .$$

Suppose the gradient were the same value $g$ at every step. Then $m_t = (1-\beta_1)\,g\,(1 + \beta_1 + \dots + \beta_1^{\,t-1})$. The bracket is a geometric series with sum $\frac{1-\beta_1^{\,t}}{1-\beta_1}$, so $m_t = (1-\beta_1^{\,t})\,g$. The average of a constant $g$ should be $g$; it comes out too small by the factor $1-\beta_1^{\,t}$. Dividing by that factor repairs it. At $t=1$ the factor is $1 - 0.9 = 0.1$: $m_1 = 0.1\,g$ and $\hat m_1 = g$. As $t$ grows, $\beta_1^{\,t}\to 0$ and the correction fades. The same argument gives $\hat v$.

**The update line.** $\hat m/(\sqrt{\hat v}+\epsilon)$ is "average gradient over typical gradient size". At step 1, $\hat m = g$ and $\hat v = g^2$, so the exact ratio is $g/(|g|+\epsilon)$. The square root of $g^2$ is $|g|$, the size of $g$ without its sign. For nonzero $g$, the parameter moves against its gradient by $\alpha |g|/(|g|+\epsilon)$. That is slightly less than the learning rate when $\epsilon>0$, and approximately the learning rate when $|g|$ is much larger than $\epsilon$. If we neglect epsilon for a nonzero gradient, the ratio becomes $g/|g|=\pm1$. An entry whose gradient is exactly 0 does not move: $0/(0+\epsilon)=0$. Epsilon keeps that division defined.

**The mistake on this line: `p -= …` is not `p = p - …`.** `p` is the array that `named_parameters` yielded, the same object the model stores. `p -= update` writes into that array. `p = p - update` would compute a new array, bind the local name `p` to it, and leave the model unchanged; training would run and the loss would never move. It is the same distinction as `g[...] = 0.0` in §8.6:

```python
import numpy as np

params = {"W": np.array([1.0, 2.0])}

p = params["W"]
p = p - 0.5                 # a NEW array; the stored parameter is untouched
print("after p = p - 0.5:", params["W"])

p = params["W"]
p -= 0.5                    # in place: writes into the stored parameter
print("after p -= 0.5   :", params["W"])
```

<!-- out -->
```
after p = p - 0.5: [1. 2.]
after p -= 0.5   : [0.5 1.5]
```

<!-- lbl:code/09_transformer_numpy_backprop.py:450-451 -->
```python


```

Two blank lines end the class.

**Matched against `torch.optim.Adam`, for five steps.** The test problem is a 2 × 2 linear layer with loss $L=\tfrac12\sum_{n,j}(Y_{nj}-\text{target}_{nj})^2$. This is half the sum of squared errors, not a mean. Its arriving gradient is `dy = Y - target`: the factor 2 from the square cancels the half. The transcript gives the input, initial parameters, targets and first gradient so you can reconstruct the first loss. The gradient comes from `Linear.backward`; the PyTorch side uses autograd and `torch.optim.Adam` with the same `lr`, `betas` and `eps`:

```bash
OMP_NUM_THREADS=4 .venv/bin/python code/transformer_lbl/part8.py adam
```

[run here]

<!-- part8:adam -->
```
X = [[1.0, 2.0], [3.0, -1.0]]   initial W = [[0.5, -0.3], [0.2, 0.8]]   initial b = [0.1, -0.1]
target = [[1.0, 0.0], [0.0, 1.0]] ; loss = 0.5 * sum((Y - target)**2), not a mean
initial Y (rounded to 1 decimal place) = [[ 1.0  1.2]
 [ 1.4 -1.8]]
initial dy = Y - target (rounded to 1 decimal place) = [[ 0.0  1.2]
 [ 1.4 -2.8]]
initial loss ≈ 0.5 * ((0.0)**2 + (1.2)**2 + (1.4)**2 + (-2.8)**2) ≈ 5.62
initial dW[0,0] = sum_n X[n,0] * dy[n,0] ≈ (1.0)*(0.0) + (3.0)*(1.4) ≈ 4.2
Adam(model, lr=0.001, betas=(0.9, 0.98), eps=1e-09);  state keys: m ['W', 'b'], v ['W', 'b'], t = 0
step  loss          W[0,0] NumPy Adam     W[0,0] torch.optim.Adam   all parameters agree
   1  5.6200000000  0.499000000000        0.499000000000            below 1e-10: True
   2  5.5990250000  0.498000077685        0.498000077685            below 1e-10: True
   3  5.5781010764  0.497000284990        0.497000284990            below 1e-10: True
   4  5.5572289363  0.496000673785        0.496000673785            below 1e-10: True
   5  5.5364092772  0.495001295744        0.495001295744            below 1e-10: True
step 1 by hand for W[0,0]:
  g     = 4.200000
  m     = 0.9 * 0 + (1 - 0.9) * g          = 0.420000
  v     = 0.98 * 0 + (1 - 0.98) * g * g    = 0.352800
  m_hat = m / (1 - 0.9**1)                 = 4.200000   (= g)
  v_hat = v / (1 - 0.98**1)                = 17.640000   (= g*g)
  W[0,0] <- 0.5 - 0.001 * 4.200000 / (sqrt(17.640000) + 1e-9) ≈ 0.499000000000  (12 decimal places)
  first-step move: lr * |g| / (|g| + eps), approximately lr = 0.001 when |g| is much larger than eps
```

The two optimizers agree at every step to within 1e-10 on every parameter (with `--exact`: about 1e-17). The hand trace shows `W[0,0]` moving from 0.5 to approximately 0.499. It rounds to `0.499000000000` at twelve decimal places; epsilon makes the move slightly smaller than one learning rate. From step 2 on, $m$ and $v$ also average different gradients, so the move changes further.

> **Check yourself.** $\beta_1 = 0.9$, $\beta_2 = 0.98$, $\alpha = 0.01$, first step, gradient $g = -3$. Compute $m_1$, $v_1$, $\hat m_1$, $\hat v_1$ and the change to the parameter (ignore $\epsilon$). *($m_1 = 0.1\cdot(-3) = -0.3$; $v_1 = 0.02\cdot 9 = 0.18$; $\hat m_1 = -0.3/0.1 = -3$; $\hat v_1 = 0.18/0.02 = 9$; change $= -0.01\cdot(-3)/3 = +0.01$. The parameter rises by one learning rate, because its gradient is negative.)*

---

## 8.15 The whole of this lesson in one table

| Module | Forward | Cached in forward | Parameter gradients (added into `grads`) | Returned (gradient for the input) | Code line |
|---|---|---|---|---|---|
| `Embedding` | `out = W[ids]` | `ids` | row `v` of `dW` = sum of `dout` over positions with id `v` | `None` (integer input) | 83 |
| `SinusoidalPositionalEncoding` | `y = x + P[:T]` | nothing | none | `dout` | 110 |
| `LearnedPositionalEncoding` | `y = x + W[:T]` | `T` | `dW[:T] = dout.sum(axis=0)` | `dout` | 124–125 |
| `Linear` | `y = x @ W + b` | `x` | `dW = X.T @ dY`, `db = dY.sum(axis=0)` | `dy @ W.T` | 152, 154, 155 |
| `ReLU` | `y = x * (x > 0)` | `mask` | none | `dy * mask` | 169 |
| `FeedForward` | `w2(relu(w1(x)))` | (inside its parts) | (inside its parts) | `w1.backward(relu.backward(w2.backward(dy)))` | 318 |
| `SoftmaxCrossEntropy` | mean over counted of `-log p[target]` | `p`, `safe_t`, `counted`, shape, `n_counted` | none | `(p − onehot) · counted / n_counted` | 375–378 |

The checks exercise these rules on the lesson's inputs; `code/transformer_lbl/test_part8.py` asserts their results. Agreement is evidence for those cases, not proof for every input.

### 🔬 Do: an experiment, end to end

**Research move:** calibrate your measuring instrument before you trust it. The referee has one setting, the nudge size `h`. This experiment measures how the referee's own error depends on `h`.

**Hypothesis.** The central difference has two sources of error. The truncation error falls as $h^2$ (§8.2). The rounding error grows as $h$ shrinks, because the two losses are subtracted and then divided by a tiny number. So the difference between formula and nudge should fall, reach a floor, and rise again; the best `h` should be near 1e-5 in 64-bit arithmetic. Write your prediction for the best `h` and for the size of the floor before you run it.

**Design.** The variable is `h`, six values from 1e-1 to 1e-11. The quantity differentiated is the tiny linear layer's `W` under a curved loss, $L = \sum \tanh(y)\odot R$ (a curved loss is needed: for the straight-line loss of §8.7 the truncation error is zero). The control is the formula, which does not depend on `h`. The metric is the largest absolute difference between the formula's `dW` and the nudged `dW`. The variance source is the arriving gradient `R`: five seeds, and the table reports the range across seeds (smallest and largest).

**The changed loss and its control.** The **hyperbolic tangent**, $u=\tanh(y)=(e^y-e^{-y})/(e^y+e^{-y})$, is applied to each entry. Say it as "hyperbolic tangent of y". It bends toward −1 and 1 instead of continuing as a straight line. Its local slope is $1-u^2$. To derive it, call the numerator $a=e^y-e^{-y}$ and denominator $b=e^y+e^{-y}$. Their slopes are $a'=b$ and $b'=a$. A prime means the derivative with respect to $y$. Differentiating a ratio gives $(a/b)'=(a'b-ab')/b^2$: the numerator's change contributes $a'/b$, while the denominator's change contributes $-ab'/b^2$. Substitution gives $(b^2-a^2)/b^2=1-(a/b)^2$.

For $L=\sum_{n,j}u_{nj}R_{nj}$, the arriving gradient at `u` is `R`. The chain rule gives `dy = (1 - np.tanh(y)**2) * R`. Section 8.10 then gives `dW = X.T @ dY`, with `X` and `dY` flattened into token rows. This is the analytic control used by `item_hsweep`; the random `R` arrives at `tanh`'s output, not directly at the linear layer.

```bash
mkdir -p work/day0/transformer_lbl/part8
OMP_NUM_THREADS=4 .venv/bin/python code/transformer_lbl/part8.py hsweep | tee work/day0/transformer_lbl/part8/hsweep.txt
```

Reference output [run here] (the last digits of these error sizes can differ on another machine; the shape of the table should not):

<!-- part8:hsweep -->
```
Linear dW on the tiny numbers: largest |formula - nudge| for 5 random upstream gradients (seeds 0..4)
      h    smallest     largest
  1e-01   1.4e-02     2.9e-02
  1e-03   1.5e-06     2.9e-06
  1e-05   1.3e-10     2.7e-10
  1e-07   9.7e-10     5.0e-09
  1e-09   1.2e-07     4.7e-07
  1e-11   9.7e-06     4.2e-05
the h with the smallest worst-case error: 1e-05
```

**Analysis questions.** (1) Between `h = 1e-1` and `h = 1e-3`, `h` falls by a factor of 100. By what factor does the error fall, and what does $h^2$ predict? *(About 10,000 in both.)* (2) Below `h = 1e-5` the error rises again, and from `h = 1e-7` down it rises by about 100 for every factor of 100 in `h`. Which error source is that? *(Rounding: a fixed absolute rounding error in the loss, divided by `2h`.)* (3) Do the seed ranges of neighbouring rows overlap? *(No: each row's largest value is far below or above its neighbour's smallest, so the trend is not an accident of one `R`.)*

**What would change your mind.** A smaller measured worst-case error below `h = 1e-5` would reject our prediction that `1e-5` is best among the tested settings for this setup. Overlapping seed ranges would weaken the claim that neighbouring settings are clearly separated across seeds. Neither observation alone rejects truncation plus rounding as the explanation: the balance depends on the loss and its curvature, and overlapping ranges can still have different worst-case errors.

**What it does not show.** One layer, one input, one loss shape. The best `h` depends on the size of the loss and its curvature; for a full model, part 10 and Chapter 15 §15.10 repeat the measurement.

### 🛠 Build: the artefact

Write your own backward pass for a linear layer, from the derivation and not from the file. Save it as `work/day0/transformer_lbl/part8/my_backward.py` with one function:

```python
def linear_backward(x, W, dy):
    """x (N, D_in), W (D_in, D_out), dy (N, D_out)  ->  (dW, db, dx)"""
    ...
```

Done when this check passes. All three returned arrays must have the expected shapes, contain only finite numbers, and differ from the numerical gradients by at most `1e-7` in every entry on each tested problem. The check fails on a fresh clone (the file does not exist), calls your function on seeded random arrays, and refuses a file that imports the lesson's code instead of containing your own:

```bash
OMP_NUM_THREADS=4 .venv/bin/python code/transformer_lbl/part8.py --check work/day0/transformer_lbl/part8/my_backward.py && echo BUILD OK
```

Then extend it: add `relu_backward(mask, dy)` and `xent_backward(p, targets, ignore_index)` and check them yourself with `part8.nudge_grad`. Keep the file; part 9 adds attention to it.

### 🗣 Speak: explain it out loud

1. **A 2-minute explanation.** Record yourself with this skeleton. *Claim:* "A backward pass computes the gradient of the loss with respect to every parameter in about the cost of one more forward pass." *Why:* the chain rule; each module multiplies the arriving gradient by its local slope; shared work. *Evidence:* your own numbers from the `linear` and `ffn` transcripts (how many digits the formula and the nudge agree to, and what PyTorch gave). *Caveat:* numerical agreement supports the tested derivative values but does not prove them; the check depends on step size and rounding, and ReLU has a corner at zero where no derivative exists.
2. **Whiteboard task.** From memory, derive `dW`, `db` and `dx` for $y_{nj}=\sum_i x_{ni}W_{ij}+b_j$ with indices, then say where each transpose comes from. Then derive $p - y$ in two cases.
3. **A 150-word abstract** in paper voice about the measured result of the 🔬 Do block: state the claim (where the referee's error is smallest and how large it is), the design (what varied, what was held fixed, how many seeds), the numbers with their range, and one hedge.
4. **The question a senior researcher will ask.** "Your gradient check passes. What bugs can it not see?" *A check through `L = sum(y * R)` tests one module on one input. It cannot see a bug that needs a repeated id unless the input has one; it cannot see a wrong order of modules when the shapes happen to match unless the whole composition is checked; it says nothing at a ReLU corner; and it cannot see a parameter that the optimizer never updates, because that is not a gradient error at all.* A second: "Why does `+=` on a fancy index fail silently, and how would you have found it without being told?" *Because NumPy buffers the read; a gradient check on an input built to contain a repeated id finds it, which is why Chapter 15's checker plants one.*

### 📓 Act: the researcher's log

Copy `code/research/research_log_template.md` to `work/day0/transformer_lbl/part8/log.md` and fill one entry:

- **Date / Question:** how closely does a hand-derived backward pass agree with nudging, and what limits the agreement?
- **Prediction:** the number of digits you wrote in the 🧠 Think block, and your best `h` from the 🔬 Do block.
- **Result:** the `--exact` sizes from `part8.py linear --exact` and your `hsweep.txt` table.
- **Surprise:** anything that differed from the prediction.
- **Next:** one thing you will check in part 9.

**Score the prediction:** hit (you said about 11 digits), near (you said 7), or miss (you said 3). Say in one sentence what you believed about floating-point arithmetic that made you choose it.

**Open questions this lesson leaves.** (1) LayerNorm couples every entry of a row; what does its backward look like? → [part 9](00_transformer_line_by_line_9_backward_pass_part_2.md) and Chapter 15 §15.5. (2) Why does Adam need warmup on this architecture? → Chapter 18. (3) How does PyTorch decide which values to cache? → Chapter 15 §15.13.

**Submit for critique.** Paste your log entry, your abstract and your `hsweep.txt` table into Claude or Codex with `code/research/critique_prompt.md`, which asks for a review against `code/research/rubric.md`. Record the critique and a three-line response in `work/day0/transformer_lbl/part8/critique.md`.

---

## 8.16 What part 9 adds

This lesson covered the modules whose local slope touches one entry at a time (ReLU, the additions) or is a single matrix product (Linear, the embedding lookup), plus the loss and the optimizer. [Part 9](00_transformer_line_by_line_9_backward_pass_part_2.md) reads the remaining lines of the same file (172–301, 321–346, 381–428 and 452–614) and adds exactly four things:

1. **LayerNorm** (lines 172–199). Its output at one entry depends on every entry of the same row, through the mean and the variance. The backward pass is no longer entry-by-entry; part 9 derives the compact form on lines 196–199.
2. **The softmax Jacobian** (lines 207–217). Softmax without a logarithm after it: the V × V table of slopes and the one-line product `p * (dp - sum(dp * p))` that applies it without building the table. It is what replaces the "$p - y$" shortcut of §8.13 when the softmax sits in the middle of the network.
3. **Attention** (lines 220–301): scaled dot-product attention with a causal mask, and the split into heads and the merge back. Its backward combines the Linear rule of §8.10 used twice, the softmax Jacobian, and the fact that one input feeds three projections, so three gradients add (promise 3 of the contract, applied to an input).
4. **The whole graph** (lines 321–346 and 381–428): the residual connection, where the gradient splits into two branches and the branches add; one block; and the decoder-only model whose `backward` is §8.12's one line, longer. Lines 452–614 are the file's own gradient checker, the referee of this lesson in its production form.

[Part 10](00_transformer_line_by_line_10_whole_model_by_hand.md) then runs the whole model by hand, trains it with the Adam of §8.14, and compares every gradient of the full model with PyTorch.

## ✅ Check yourself

1. Say in one sentence what `dy` is in `backward(dy)`. *(The gradient of the loss with respect to this module's output; it has the output's shape.)*
2. Why does the gradient of a scalar loss with respect to `W` have the shape of `W`? *(It holds one answer per entry of `W`: how fast the loss moves when that entry alone is nudged.)*
3. In `dW = X.T @ dY`, which index does the matrix product sum over, and why is `X` transposed? *(The token index n. The sum $\sum_n x_{na}dY_{nb}$ needs n as the inner index, so features must be on the rows of the left factor.)*
4. A bias is added to 12 token rows. Its arriving gradient is a (12, 8) array of ones. What is `db`? *(A vector of 8 twelves: the column sums.)*
5. ids = `[5, 5, 5]`, each arriving row is `[1, 1]`. What does row 5 of the table's gradient hold with `np.add.at`, and with `+=`? *(`[3, 3]` and `[1, 1]`.)*
6. Why does `SinusoidalPositionalEncoding.forward` cache nothing? *(The slope of `x + constant` is 1 everywhere; it depends on no forward value.)*
7. A position has $p = [0.1, 0.6, 0.3]$ and target 2; it is one of two counted positions. Give its row of the gradient. *($(p - y)/2 = [0.05, 0.3, -0.35]$.)*
8. After 1 step of Adam with any nonzero gradients, how far has each parameter moved? *(By the learning rate, up to epsilon, against the sign of its gradient.)*
9. What goes wrong if `zero_grad()` is never called? *(Each backward adds to the last; the gradients grow from step to step and no longer describe the current loss.)*

Next: [The Transformer, line by line 9: the backward pass, part 2 →](00_transformer_line_by_line_9_backward_pass_part_2.md)

---

## Sources

All pages were opened on 2026-12-08. The PyTorch "stable" addresses forwarded to the 2.15 documentation on that day.

**Primary sources**

1. *Attention Is All You Need*, Vaswani et al., 2017, arXiv:1706.03762; local text `paper/attention_is_all_you_need.txt`. §3.3 Eq. 2 (the FFN, §8.12), §3.5 (sinusoids and the learned-position experiment, Table 3 row (E), §8.9), §3.4 (embedding scale, §8.7), §5.3 (Adam's β1, β2, ϵ, §8.14).
2. *Adam: A Method for Stochastic Optimization*, Diederik P. Kingma and Jimmy Ba, submitted 22 Dec 2014, ICLR 2015. <https://arxiv.org/abs/1412.6980>. Algorithm 1 (§8.14).
3. NumPy, `numpy.ufunc.at`. <https://numpy.org/doc/stable/reference/generated/numpy.ufunc.at.html>. Accumulation for repeated indices (§8.8).
4. NumPy, Indexing on ndarrays. <https://numpy.org/doc/stable/user/basics.indexing.html>. Integer-array indexing returns a copy; `+=` with repeated indices increments once (§8.8, §8.13).
5. NumPy, `numpy.zeros_like`. <https://numpy.org/doc/stable/reference/generated/numpy.zeros_like.html> (§8.6, §8.14).
6. NumPy, `numpy.matmul`. <https://numpy.org/doc/stable/reference/generated/numpy.matmul.html>. Stacks of matrices (§8.10).
7. NumPy, Broadcasting. <https://numpy.org/doc/stable/user/basics.broadcasting.html> (§8.9, §8.10, §8.13).
8. NumPy, `numpy.reshape`. <https://numpy.org/doc/stable/reference/generated/numpy.reshape.html>. The −1 dimension (§8.10, §8.13).
9. NumPy, `numpy.where`. <https://numpy.org/doc/stable/reference/generated/numpy.where.html> (§8.13).
10. NumPy, `numpy.ndarray.copy`. <https://numpy.org/doc/stable/reference/generated/numpy.ndarray.copy.html> (§8.13).
11. NumPy, `numpy.random.Generator.normal`. <https://numpy.org/doc/stable/reference/random/generated/numpy.random.Generator.normal.html> (§8.8).
12. PyTorch, Autograd mechanics. <https://docs.pytorch.org/docs/stable/notes/autograd.html>. Graph recording and the chain rule (§8.3); the minimum-norm subgradient rule at a corner such as ReLU at 0 (§8.11).
13. PyTorch, `torch.Tensor.backward`. <https://docs.pytorch.org/docs/stable/generated/torch.Tensor.backward.html>. Gradients accumulate in the leaves (§8.6).
14. PyTorch, `torch.nn.Linear`. <https://docs.pytorch.org/docs/stable/generated/torch.nn.Linear.html>. $y = xA^\top + b$, weight shape (out, in) (§8.7).
15. PyTorch, `torch.nn.CrossEntropyLoss`. <https://docs.pytorch.org/docs/stable/generated/torch.nn.CrossEntropyLoss.html>. `ignore_index`, default −100 (§8.13).
16. PyTorch, `torch.optim.Adam`. <https://docs.pytorch.org/docs/stable/generated/torch.optim.Adam.html>. The update rule and the defaults (§8.14).
17. Python, built-in functions `isinstance` and `super`. <https://docs.python.org/3/library/functions.html> (§8.6, §8.8).
18. Python language reference, yield expressions. <https://docs.python.org/3/reference/expressions.html#yield-expressions>. `yield from` (§8.6).

**Secondary sources to expand with**

- [Chapter 15: Backpropagation through a whole Transformer, by hand](15_backprop_by_hand.md): the same file at chapter pace, with the training run and the memory and compute accounting.
- [Math Foundations 3A: from change to gradient](00_math_foundations_3a_change_to_gradient.md): the derivative, the secant-to-tangent picture and partial derivatives at a slower pace than §8.2.
- CS231n notes, "Backpropagation, intuitions", <https://cs231n.github.io/optimization-2/>: the same local-slope view on small circuits; and "Neural Networks part 3", <https://cs231n.github.io/neural-networks-3/>: practical advice on gradient checks with the centered difference.
- PyTorch tutorial, "A Gentle Introduction to torch.autograd", <https://docs.pytorch.org/tutorials/beginner/blitz/autograd_tutorial.html>: the vector–Jacobian-product view of what `backward` computes.
- The Annotated Transformer, <https://nlp.seas.harvard.edu/annotated-transformer/>: the forward pass of the paper in PyTorch; it adds nothing on the backward pass, which is why this lesson exists.

**Unverified claims**

- The bibliographic details of Rumelhart, Hinton and Williams, "Learning representations by back-propagating errors", *Nature* 323, 533–536 (1986), cited in the 🧠 Think block: the publisher's page redirected to a login screen on 2026-12-08, so title, authors and year are stated from general knowledge and were not confirmed against the source today. **(unverified)**
- The statements quoted from the Python documentation for `isinstance`, `super` and `yield from` were confirmed in substance; the exact wording on the page was not compared character by character. **(unverified wording)**
- Goodfellow, Bengio and Courville, *Deep Learning*, chapter 6 §6.5 (back-propagation) would be a natural textbook reference; the page returned no readable text on 2026-12-08, so it is not listed as a source. **(unverified)**
