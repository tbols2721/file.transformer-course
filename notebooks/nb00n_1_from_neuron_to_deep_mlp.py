# ---
# jupyter:
#   jupytext:
#     cell_metadata_filter: -all
#     formats: ipynb,py:percent
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#       jupytext_version: 1.19.6
#   kernelspec:
#     display_name: Python 3 (ipykernel)
#     language: python
#     name: python3
# ---

# %% [markdown]
# # Notebook 0n-1: From one neuron to a deep MLP, step by step
#
# Companion to [Neural Networks Foundations, Part 1: From the neuron to trainable deep networks](../tutorial/00_nn_foundations_1_from_neuron_to_deep_mlp.md).
# The lesson's code is `code/nn/nn1.py`. This notebook imports it (nothing is copied): its activation table `ACTIVATIONS`, its `MLP` class, its toy task `task2d`, its training helper `fit2d`, its hand-written backward pass `manual_mlp`, and its measured experiments `backprop()` and `initialization()`. Then it rebuilds each idea slowly with numbers you can change.
#
# **What you can tinker with**
# - the inputs, weights and bias of **one neuron**, and which activation it uses
# - the points at which each **activation function** and its slope are evaluated (all eight plotted)
# - a **layer** as one matrix product, with every shape printed
# - the **logits** and the correct class of a cross-entropy loss, computed by hand
# - the weights of the lesson's three-layer hand example and of a **two-layer network** whose backward pass is written out line by line, then checked against autograd and against finite differences with a step size you choose
# - the learning rate, momentum and gradient scale of **SGD, momentum and Adam** on one weight
# - the **initialisation scale** of a 20-layer stack, with activation and gradient size measured at every layer
# - the size, width, learning rate and step count of a **small MLP** trained in about a second, with training and validation curves
#
# Every value you can change is marked `# <- edit me`.
#
# **What is left in the lesson.** The MNIST capstone (§4.2) downloads data and trains for longer; it stays in the lesson. Here the dataset is the lesson's tiny synthetic two-dimensional task.
#
# **Run time:** about ten seconds on a laptop CPU. Nothing is written inside the repository: the lesson's functions save their figures to a temporary folder that this notebook creates.
#
# **How to use each step.** Each code cell is preceded by what it does, a **Say it aloud** line, and a **Predict first** prompt: write the prediction on paper before running. After the cell, **What to notice** says what the output means.

# %% [markdown]
# ## Step 0: import the lesson's code, and point its figure folder at a temp directory
#
# `nn1.py` has one function per lesson section. Most of them draw a figure and save it into `tutorial/figures/nn/` through a helper named `savefig`, which uses the module variable `nn1.FIG`. A notebook must not overwrite the lesson's tracked figures, so we set `nn1.FIG` to a fresh temporary folder before calling anything. Importing `nn1` also switches Matplotlib to a no-window mode, so the line `%matplotlib inline` comes *after* the import to switch plots back on in the notebook.
#
# **Say it aloud:** `nn1.FIG = Path(tempfile.mkdtemp())` is "make a new empty temporary folder and tell the lesson's code to save figures there".

# %%
import sys
sys.path.insert(0, "../code/nn")       # the lesson's script lives here
sys.path.insert(0, ".")

import math
import tempfile
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F
import nn1
import matplotlib.pyplot as plt
# %matplotlib inline

nn1.FIG = Path(tempfile.mkdtemp(prefix="nb00n_1_"))   # figures from nn1's own functions go here, not into tutorial/
nn1.seed(0)
torch.set_printoptions(precision=4, sci_mode=False)

print("lesson sections with a short program:", list(nn1.EXAMPLES))
print("nn1 figures will be written to a temp folder inside:", tempfile.gettempdir())


def show_unit(name):
    """Print one of the lesson's short programs and what it prints (run by the lesson's own run_example)."""
    result = nn1.run_example(name)
    print(f"--- lesson program '{name}' ---")
    print(result["source"], end="")
    print("--- what it prints ---")
    print(result["stdout"], end="")


# %% [markdown]
# **What to notice.** Fourteen names, one per lesson section from §1.1 to §4.2. `show_unit(name)` prints the exact program the lesson shows and its output, so you can compare the lesson with what you build here.

# %% [markdown]
# ## Step 1 (§1.2): one neuron
#
# A **neuron** does three things in order:
# 1. multiply each input by its own **weight**,
# 2. add the products together and add one more number, the **bias**; the result is the **pre-activation**, written `z`,
# 3. pass `z` through an **activation function** to get the output, written `h`.
#
# **Say it aloud:** `z = w[0]*x[0] + w[1]*x[1] + b` is "z equals w-zero times x-zero, plus w-one times x-one, plus b". `h = relu(z)` is "h equals ReLU of z", and ReLU means "keep z if it is positive, otherwise output zero".
#
# **Predict first:** with inputs `(1, 2)`, weights `(2, -1)` and bias `1`, what is `z`? What is `relu(z)`?

# %%
x = [1.0, 2.0]                          # <- edit me (the two inputs)
w = [2.0, -1.0]                         # <- edit me (one weight per input)
b = 1.0                                 # <- edit me (the bias)

products = [w[i] * x[i] for i in range(len(x))]
z = sum(products) + b
print(f"products    : {w[0]} * {x[0]} = {products[0]},   {w[1]} * {x[1]} = {products[1]}")
print(f"weighted sum: {products[0]} + {products[1]} = {sum(products)}")
print(f"add the bias: {sum(products)} + {b} = {z}      <- the pre-activation z")
print(f"relu(z)     = max(0, {z}) = {max(0.0, z)}     <- the neuron's output h")

z_torch = torch.dot(torch.tensor(w), torch.tensor(x)) + b
print(f"the same with torch.dot: z = {z_torch.item()}, relu = {z_torch.relu().item()}")

# %% [markdown]
# **What to notice.** The weighted sum is a **dot product** (multiply matching entries, add). The bias shifts `z` up or down without looking at the input. The activation is applied last, to the single number `z`. With the starting numbers `z` is positive, so ReLU passes it through unchanged; make the bias very negative and the output becomes zero whatever small change you make to the inputs.

# %% [markdown]
# ## Step 2 (§1.2): activation functions and their slopes
#
# The lesson keeps its activation functions in a dictionary, `nn1.ACTIVATIONS`: a name mapped to a function. For each one we evaluate the function at a few inputs and ask autograd for the **slope** (the derivative) at the same inputs. The slope matters because backpropagation multiplies by it: a slope near zero stops the learning signal.
#
# **Say it aloud:** `torch.autograd.grad(y.sum(), x)` is "the derivative of the sum of y with respect to x": because each `y[i]` depends only on `x[i]`, this gives the slope at every point at once.
#
# **Predict first:** the sigmoid squeezes any number into the range 0 to 1. What is its value at 0? Is its slope at 6 large or small?

# %%
points = [-6.0, -1.0, 0.0, 1.0, 6.0]    # <- edit me (inputs at which to evaluate)

xp = torch.tensor(points, dtype=torch.float64, requires_grad=True)
print(f"{'activation':<18}" + "".join(f"{'f(' + str(p) + ')':>10}" for p in points) + "   |" + "".join(f"{'slope@' + str(p):>11}" for p in points))
for name, fun in nn1.ACTIVATIONS.items():
    y = fun(xp)
    slope, = torch.autograd.grad(y.sum(), xp)
    print(f"{name:<18}" + "".join(f"{v:>10.4f}" for v in y.tolist()) + "   |" + "".join(f"{v:>11.4f}" for v in slope.tolist()))

grid = torch.linspace(-6, 6, 601, dtype=torch.float64, requires_grad=True)
fig, axes = plt.subplots(2, 4, figsize=(13, 5.2))
for ax, (name, fun) in zip(axes.flat, nn1.ACTIVATIONS.items()):
    y = fun(grid)
    d, = torch.autograd.grad(y.sum(), grid)
    ax.plot(grid.detach(), y.detach(), label="value")
    ax.plot(grid.detach(), d, label="slope")
    ax.set_title(name, fontsize=10); ax.set_ylim(-1, 2); ax.grid(alpha=.3); ax.legend(fontsize=7)
plt.tight_layout(); plt.show()
print()
show_unit("activations")

# %% [markdown]
# **What to notice.** Read the sigmoid row: the value at zero is one half, and the slope shrinks towards zero far from the origin on both sides. That is **saturation**. `tanh` saturates too, but is centred on zero. ReLU has slope exactly one for positive inputs and exactly zero for negative inputs: it never saturates on the positive side, but a neuron whose `z` is always negative gets no gradient at all. `leaky_relu` and `prelu` keep a small slope on the negative side. GELU and SiLU are smooth relatives of ReLU. The lesson's own program prints the sigmoid value and slope at 0 and at 6; compare them with the first row of your table.

# %% [markdown]
# ## Step 3 (§1.3): a layer is many neurons computed by one matrix product
#
# A **layer** is several neurons that all read the same inputs. Stack each neuron's weights as one **row** of a matrix `W`. With `h` neurons and `d` inputs, `W` has shape `(h, d)` and the bias has shape `(h,)`. A **batch** of `B` examples is a matrix `X` of shape `(B, d)`, one example per row. The whole layer for the whole batch is `Z = X @ W.T + b`, of shape `(B, h)`.
#
# **Say it aloud:** `X @ W.T + b` is "X matmul W-transpose, plus b". `W.T` turns the shape `(h, d)` into `(d, h)` so that `(B, d) @ (d, h)` gives `(B, h)`.
#
# **Predict first:** two examples, two inputs, three neurons. What is the shape of `Z`? How many parameters does the layer have?

# %%
X = torch.tensor([[1., 2.], [-1., 0.]])               # <- edit me (B=2 examples, d=2 inputs each)
W = torch.tensor([[2., -1.], [1., 3.], [-2., 1.]])    # <- edit me (h=3 neurons, one row of d=2 weights each)
bias = torch.tensor([1., 0., -1.])                    # <- edit me (one bias per neuron)

print(f"shapes: X {tuple(X.shape)}  W {tuple(W.shape)}  W.T {tuple(W.T.shape)}  bias {tuple(bias.shape)}")
for i in range(X.shape[0]):
    for j in range(W.shape[0]):
        terms = " + ".join(f"({W[j, k].item():g})*({X[i, k].item():g})" for k in range(X.shape[1]))
        print(f"example {i}, neuron {j}: {terms} + ({bias[j].item():g}) = {(W[j] @ X[i] + bias[j]).item():g}")
Z = X @ W.T + bias
print(f"Z = X @ W.T + bias, shape {tuple(Z.shape)}:\n{Z}")
print(f"relu(Z):\n{Z.relu()}")
print("same as torch's F.linear(X, W, bias)?", torch.equal(Z, F.linear(X, W, bias)))
print(f"parameters: W has {W.numel()} numbers + bias has {bias.numel()} = {W.numel() + bias.numel()}")
print()
show_unit("layers")

# %% [markdown]
# **What to notice.** Each entry of `Z` is one neuron's pre-activation for one example: the row says which example, the column says which neuron. The six printed lines are exactly the six entries of `Z`. The bias has shape `(3,)` but is added to a `(2, 3)` matrix: PyTorch **broadcasts** it, adding the same bias row to every example. PyTorch's `nn.Linear` stores its weight in this same `(out, in)` layout, which is why the formula needs the transpose.

# %% [markdown]
# ## Step 4 (§1.4): the forward pass of an MLP, shape by shape
#
# An **MLP** (multi-layer perceptron) is layers applied one after another: affine map, activation, affine map, activation, ..., and a final affine map with no activation. The lesson's class `nn1.MLP(inp, widths, out)` builds one; its layers sit in `model.net`. We push a batch through one module at a time and print the shape after each.
#
# **Say it aloud:** `nn1.MLP(2, [3, 2], 1)` is "an MLP with two inputs, hidden layers of width three then two, and one output".
#
# **Predict first:** for a batch of five examples, list the shape after each of the five modules. How many parameters in total?

# %%
widths = [3, 2]                         # <- edit me (hidden layer widths)
batch_size = 5                          # <- edit me

nn1.seed(0)
model = nn1.MLP(2, widths, 1)
h = torch.randn(batch_size, 2)
print(f"input                         shape {tuple(h.shape)}")
with torch.no_grad():
    for module in model.net:
        h = module(h)
        print(f"after {str(module):<52} shape {tuple(h.shape)}")

dims = [2] + widths + [1]
by_formula = sum(dims[i] * dims[i + 1] + dims[i + 1] for i in range(len(dims) - 1))
for i in range(len(dims) - 1):
    print(f"layer {i}: {dims[i]} inputs x {dims[i + 1]} outputs + {dims[i + 1]} biases = {dims[i] * dims[i + 1] + dims[i + 1]}")
print(f"total by formula {by_formula}, counted by PyTorch {sum(p.numel() for p in model.parameters())}")

# %% [markdown]
# **What to notice.** Only `Linear` modules change the last dimension; `ReLU` keeps the shape and just zeroes the negative entries. The batch dimension (first) never changes: every example is processed independently. The parameter count is "inputs times outputs plus outputs" for each `Linear`, added up.

# %% [markdown]
# ## Step 5 (§2.1): the loss, and its gradient with respect to the logits
#
# A classifier's last layer outputs one raw score per class, called **logits**. **Softmax** turns logits into probabilities: exponentiate each, divide by the total. The **cross-entropy loss** is minus the natural logarithm of the probability given to the correct class: zero if that probability is one, large if it is small. Its gradient with respect to the logits has a very simple form: probabilities minus the **one-hot** target (a vector that is one at the correct class and zero elsewhere).
#
# **Say it aloud:** `-math.log(p[target])` is "minus the log of the probability of the correct class". `p - onehot` is "the probabilities minus the one-hot target".
#
# **Predict first:** the logits are `(log 2, 0, 0)`, so the exponentials are 2, 1 and 1. What probabilities does softmax give? If class 2 is correct, what is the loss?

# %%
logits = [math.log(2.0), 0.0, 0.0]      # <- edit me (one raw score per class)
target = 2                              # <- edit me (index of the correct class)

exps = [math.exp(v) for v in logits]
total = sum(exps)
p = [e / total for e in exps]
loss_hand = -math.log(p[target])
onehot = [1.0 if k == target else 0.0 for k in range(len(logits))]
grad_hand = [p[k] - onehot[k] for k in range(len(logits))]
print("exponentials      :", [round(e, 4) for e in exps], " total", round(total, 4))
print("probabilities     :", [round(v, 4) for v in p], " (they add to", round(sum(p), 4), ")")
print(f"loss = -ln(p[{target}]) = -ln({p[target]:.4f}) = {loss_hand:.6f}")
print("one-hot target    :", onehot)
print("gradient p-onehot :", [round(g, 4) for g in grad_hand])

zt = torch.tensor([logits], dtype=torch.float64, requires_grad=True)
loss_torch = F.cross_entropy(zt, torch.tensor([target]))
loss_torch.backward()
print(f"F.cross_entropy   : loss {loss_torch.item():.6f}, gradient {[round(g, 4) for g in zt.grad[0].tolist()]}")
print()
show_unit("losses")

# %% [markdown]
# **What to notice.** The hand calculation and `F.cross_entropy` agree, for the loss and for the gradient. Read the gradient's signs: the correct class has a **negative** gradient (raising that logit lowers the loss), every other class a positive one, and the entries add to zero. The second half of the lesson's program is mean squared error on two predictions: its gradient is `2 * (prediction - target) / n`.

# %% [markdown]
# ## Step 6 (§2.2): backpropagation by hand on the lesson's three-layer chain
#
# **Backpropagation** computes the derivative of the loss with respect to every parameter by walking the computation **backwards** and applying the chain rule one step at a time. The lesson's hand example is a chain of three one-neuron layers: `h1 = relu(w1*x + b1)`, `h2 = relu(w2*h1 + b2)`, `out = w3*h2 + b3`, `loss = (out - target)**2 / 2`.
#
# Going backwards, we carry one number per value: "how much the loss changes per unit change of this value" (the lesson calls it the **adjoint** and writes a bar over the name). The rules for `out = w3*h2 + b3` are: the gradient of `w3` is the adjoint of `out` times `h2` (the value `w3` was multiplied by); the gradient of `b3` is the adjoint of `out`; the adjoint of `h2` is the adjoint of `out` times `w3`.
#
# **Say it aloud:** `d_w3 = d_out * h2` is "the gradient of w-three is the output's adjoint times the input that w-three multiplied".
#
# **Predict first:** with `x = 2`, weights `(1, 2, 3)`, biases `(1, -1, 1)` and target `10`: compute `h1`, `h2`, `out` and the loss on paper. Then the six gradients.

# %%
x_in = 2.0                              # <- edit me
w1, w2, w3 = 1.0, 2.0, 3.0              # <- edit me (keep both hidden pre-activations positive)
b1, b2, b3 = 1.0, -1.0, 1.0             # <- edit me
tgt = 10.0                              # <- edit me

# forward: keep every intermediate value, the backward pass needs them
z1 = w1 * x_in + b1; h1 = max(0.0, z1)
z2 = w2 * h1 + b2;   h2 = max(0.0, z2)
out = w3 * h2 + b3
loss = (out - tgt) ** 2 / 2
print(f"forward : z1 = {w1}*{x_in}+{b1} = {z1}, h1 = {h1}")
print(f"          z2 = {w2}*{h1}+{b2} = {z2}, h2 = {h2}")
print(f"          out = {w3}*{h2}+{b3} = {out},  loss = ({out}-{tgt})**2/2 = {loss}")

# backward: from the loss towards the input
d_out = out - tgt                         # derivative of (out-tgt)**2/2 with respect to out
d_w3, d_b3, d_h2 = d_out * h2, d_out, d_out * w3
d_z2 = d_h2 * (1.0 if z2 > 0 else 0.0)    # ReLU slope: 1 if z2 > 0, else 0
d_w2, d_b2, d_h1 = d_z2 * h1, d_z2, d_z2 * w2
d_z1 = d_h1 * (1.0 if z1 > 0 else 0.0)
d_w1, d_b1 = d_z1 * x_in, d_z1
print(f"backward: d_out = {out}-{tgt} = {d_out}")
print(f"          d_w3 = d_out*h2 = {d_w3},  d_b3 = {d_b3},  d_h2 = d_out*w3 = {d_h2}")
print(f"          d_z2 = d_h2*relu'(z2) = {d_z2},  d_w2 = d_z2*h1 = {d_w2},  d_b2 = {d_b2},  d_h1 = d_z2*w2 = {d_h1}")
print(f"          d_z1 = d_h1*relu'(z1) = {d_z1},  d_w1 = d_z1*x = {d_w1},  d_b1 = {d_b1}")

# the same network in autograd
wt = torch.tensor([w1, w2, w3], requires_grad=True)
bt = torch.tensor([b1, b2, b3], requires_grad=True)
o = ((x_in * wt[0] + bt[0]).relu() * wt[1] + bt[1]).relu() * wt[2] + bt[2]
((o - tgt).square() / 2).backward()
print("by hand : weights", [d_w1, d_w2, d_w3], " biases", [d_b1, d_b2, d_b3])
print("autograd: weights", wt.grad.tolist(), " biases", bt.grad.tolist())
print()
show_unit("backprop")

# %% [markdown]
# **What to notice.** Every backward line uses a value saved in the forward pass (`h2`, `h1`, `x`): that is why training has to keep activations in memory. The gradients grow as we move towards the input because each step multiplies by a weight. The hand numbers, autograd and the lesson's printed output all agree. If you change a weight so that a pre-activation becomes negative, that ReLU's slope is zero and every gradient before it becomes zero.

# %% [markdown]
# ## Step 7 (§2.2): backpropagation on a two-layer network with matrices
#
# Now the same thing with a batch and with matrices. The network: two inputs, three `tanh` hidden neurons, one linear output; a batch of two examples; loss = sum of squared errors divided by `2*B`. The three boxed rules of the lesson, for a layer `Z = X @ W.T + b` with adjoint `dZ`:
#
# - weight gradient `dW = dZ.T @ X` (shape `(h, d)`, same as `W`)
# - bias gradient `db = dZ.sum(0)` (sum over the batch)
# - input adjoint `dX = dZ @ W` (shape `(B, d)`, same as `X`)
#
# and for an activation `H = tanh(Z)`: `dZ = dH * (1 - H**2)`, because the slope of tanh is one minus tanh squared.
#
# **Say it aloud:** `dZ.T @ X` is "dZ-transpose matmul X": for each neuron, add up over the batch its adjoint times the input it saw.
#
# **Predict first:** write down the shape of every gradient before running. Each must equal the shape of the thing it is the gradient of.

# %%
init_seed = 7                           # <- edit me (different seed = different starting weights)

gen = torch.Generator().manual_seed(init_seed)
X2 = torch.tensor([[1., 2.], [-1., .5]], dtype=torch.float64)      # (B=2, d=2)   <- edit me
T2 = torch.tensor([[.3], [-.2]], dtype=torch.float64)              # (B=2, 1) targets   <- edit me
W1 = (torch.randn(3, 2, generator=gen, dtype=torch.float64) * .5).requires_grad_()   # (h=3, d=2)
B1 = (torch.randn(3, generator=gen, dtype=torch.float64) * .1).requires_grad_()      # (3,)
W2 = (torch.randn(1, 3, generator=gen, dtype=torch.float64) * .5).requires_grad_()   # (1, h=3)
B2 = (torch.randn(1, generator=gen, dtype=torch.float64) * .1).requires_grad_()      # (1,)
Bsz = X2.shape[0]

with torch.no_grad():
    # forward
    Z1 = X2 @ W1.T + B1                 # (2,3)
    H1 = Z1.tanh()                      # (2,3)
    OUT = H1 @ W2.T + B2                # (2,1)
    LOSS = ((OUT - T2) ** 2).sum() / (2 * Bsz)
    # backward
    dOUT = (OUT - T2) / Bsz             # (2,1)
    dW2 = dOUT.T @ H1                   # (1,3)
    dB2 = dOUT.sum(0)                   # (1,)
    dH1 = dOUT @ W2                     # (2,3)
    dZ1 = dH1 * (1 - H1 ** 2)           # (2,3)
    dW1 = dZ1.T @ X2                    # (3,2)
    dB1 = dZ1.sum(0)                    # (3,)

for label, value in [("Z1 = X @ W1.T + B1", Z1), ("H1 = tanh(Z1)", H1), ("OUT = H1 @ W2.T + B2", OUT)]:
    print(f"{label:<22} shape {tuple(value.shape)}\n{value}")
print(f"LOSS = sum((OUT-T)**2)/(2*{Bsz}) = {LOSS.item():.6f}\n")
for label, value, param in [("dOUT = (OUT-T)/B", dOUT, OUT), ("dW2 = dOUT.T @ H1", dW2, W2), ("dB2 = dOUT.sum(0)", dB2, B2),
                            ("dH1 = dOUT @ W2", dH1, H1), ("dZ1 = dH1*(1-H1**2)", dZ1, Z1),
                            ("dW1 = dZ1.T @ X", dW1, W1), ("dB1 = dZ1.sum(0)", dB1, B1)]:
    print(f"{label:<22} shape {tuple(value.shape)} (matches its variable: {value.shape == param.shape})\n{value}")

# %% [markdown]
# **What to notice.** Every gradient has the shape of its variable, and the code checks that for you. The order matters: `dH1` uses `W2` (the *old* weights) and `dZ1` uses the saved `H1`. Nothing has been updated yet; backpropagation only measures.

# %% [markdown]
# ### Step 7b: check the hand-written gradients three ways
#
# A hand-written backward pass is easy to get subtly wrong, so we check it against three independent routes:
# 1. the lesson's own general routine `nn1.manual_mlp` (same maths, written as a loop over layers),
# 2. **autograd** (`torch.autograd.grad`), which builds the backward pass automatically,
# 3. **central finite differences**: nudge one parameter up by a small step `eps` and down by `eps`, and divide the change in loss by `2*eps`. This uses only the forward pass.
#
# **Say it aloud:** `(loss_plus - loss_minus) / (2 * eps)` is "loss with the parameter nudged up, minus loss with it nudged down, over two epsilon".
#
# **Predict first:** will the finite-difference estimate agree with the hand gradient to all 16 digits? Will a smaller `eps` always agree better?

# %%
eps_list = [1e-2, 1e-3, 1e-4, 1e-5, 1e-6, 1e-7, 1e-8, 1e-10]   # <- edit me (finite-difference steps)

weights, biases = [W1, W2], [B1, B2]
params = [W1, B1, W2, B2]
hand = torch.cat([g.flatten() for g in (dW1, dB1, dW2, dB2)])

loss_lesson, grads_lesson = nn1.manual_mlp(X2, T2, weights, biases)
lesson = torch.cat([g.detach().flatten() for pair in grads_lesson for g in pair])
auto = torch.cat([g.flatten() for g in torch.autograd.grad(loss_lesson, params)])
print(f"number of parameter coordinates: {hand.numel()}")
print(f"loss: ours {LOSS.item():.12f}   nn1.manual_mlp {loss_lesson.item():.12f}")
print(f"max |ours - nn1.manual_mlp| = {(hand - lesson).abs().max().item():.3e}")
print(f"max |ours - autograd|       = {(hand - auto).abs().max().item():.3e}")


def finite_differences(eps):
    """Central difference for every parameter coordinate, restoring each one afterwards."""
    estimates = []
    with torch.no_grad():
        for prm in params:
            flat = prm.view(-1)
            for k in range(flat.numel()):
                original = flat[k].item()
                flat[k] = original + eps; up = nn1.manual_mlp(X2, T2, weights, biases)[0].item()
                flat[k] = original - eps; down = nn1.manual_mlp(X2, T2, weights, biases)[0].item()
                flat[k] = original
                estimates.append((up - down) / (2 * eps))
    return torch.tensor(estimates, dtype=torch.float64)


fd_errors = []
for eps in eps_list:
    numeric = finite_differences(eps)
    err = (hand - numeric).abs().max().item()
    allowance = 1e-8 + 1e-5 * torch.maximum(hand.abs(), numeric.abs())     # the lesson's tolerance
    scaled = ((hand - numeric).abs() / allowance).max().item()
    fd_errors.append(err)
    print(f"eps = {eps:.0e}: max |hand - finite difference| = {err:.3e}   scaled error = {scaled:10.4g}   {'pass' if scaled <= 1 else 'FAIL'}")

fig, ax = plt.subplots(figsize=(5.5, 3.2))
ax.loglog(eps_list, fd_errors, "o-")
ax.set_xlabel("finite-difference step eps"); ax.set_ylabel("max abs error vs hand gradient"); ax.grid(alpha=.3, which="both")
ax.set_title("too big: curvature error; too small: rounding error", fontsize=10)
plt.tight_layout(); plt.show()

# %% [markdown]
# **What to notice.** The hand gradients match the lesson's routine and autograd to around the last digit a 64-bit float can hold. Finite differences agree only to a limited number of digits, and the error is **V-shaped** in `eps`: a large step is inaccurate because the loss curves between the two sample points; a tiny step is inaccurate because subtracting two nearly equal losses loses digits to rounding. The lesson's rule is to fix a middle step before looking and to require the scaled error to be at most one (the `pass`/`FAIL` column). A coarse step can fail that rule even though the gradient is correct.

# %% [markdown]
# ### Step 7c: the lesson's own audit, run from its code
#
# `nn1.backprop()` is the function behind the lesson's audit table: a `2 -> 3 -> 2 -> 1` tanh network with 20 parameter coordinates, the same three-way check, an epsilon sweep, and two **negative controls** (deliberately wrong gradients that the check must reject). It saves a figure, which goes to our temp folder.
#
# **Say it aloud:** a negative control is "a deliberately broken version, to prove the test can fail".
#
# **Predict first:** if the gradient has the wrong sign, will the scaled error be slightly above one, or enormous?

# %%
audit = nn1.backprop()
print("hand example: activations", audit["hand"]["activations"], " loss", audit["hand"]["loss"])
print("              weight gradients", audit["hand"]["weight_gradients"], " bias gradients", audit["hand"]["bias_gradients"])
print(f"              finite-difference max abs error on those six: {audit['hand']['fd_max_abs']:.6g}")
print(f"audit network coordinates: {audit['coordinates']}")
print(f"manual versus autograd, max abs error: {audit['manual_autograd_max_abs']:.6g}")
for row in audit["sweep"]:
    print(f"  eps = {row['epsilon']:.0e}: max abs {row['max_abs']:.6g}   scaled error {row['scaled_error']:.6g}")
print("negative controls (scaled error at the primary step):", {k: round(v, 2) for k, v in audit["negative_controls"].items()})

# %% [markdown]
# **What to notice.** These are the quantities in the lesson's §2.2 table, recomputed on your machine: compare them line by line. The hand example, the coordinate count, the manual-versus-autograd error, the coarse-step failure and both negative controls should match the table. The scaled error at the primary step is a rounding-level quantity (an error of about one part in ten trillion divided by a tiny allowance), so its digits can differ between the lesson's machine and yours while staying far below one. A correct gradient passes with a scaled error far below one; a sign-flipped or half-sized gradient fails by a factor of tens of thousands. A check that cannot fail tells you nothing, so the controls are part of the evidence.

# %% [markdown]
# ## Step 8 (§3.5): SGD, momentum and Adam on one weight
#
# Once we have a gradient `g`, an **optimizer** decides how to change the weight. Three rules, on a single weight `w` with learning rate `lr`:
#
# - **SGD** (stochastic gradient descent): `w = w - lr * g`.
# - **Momentum**: keep a running velocity `v = beta * v + g`, then `w = w - lr * v`. Past gradients keep pushing.
# - **Adam**: keep a running average of the gradient, `m`, and of the squared gradient, `v`; correct both for starting at zero; step by `lr * m_hat / (sqrt(v_hat) + eps)`. Dividing by the gradient's typical size makes the step length roughly `lr` whatever the gradient's scale.
#
# The loss is a one-weight bowl, `L(w) = scale * (w - 3)**2 / 2`, with gradient `scale * (w - 3)`. First, two steps of each rule by hand.
#
# **Say it aloud:** `m_hat = m / (1 - beta1**t)` is "m-hat equals m divided by one minus beta-one to the power t": the correction for `m` having started at zero.
#
# **Predict first:** on the very first step, how far does Adam move the weight? Does the answer depend on `scale`?

# %%
w_start = 0.0                           # <- edit me
lr = 0.1                                # <- edit me (learning rate)
beta = 0.9                              # <- edit me (momentum)
scale = 1.0                             # <- edit me (steepness of the bowl; try 100.0)
beta1, beta2, adam_eps = 0.9, 0.999, 1e-8


def grad_bowl(w_value):
    return scale * (w_value - 3.0)


print("SGD:")
w_sgd = w_start
for t in (1, 2):
    g = grad_bowl(w_sgd)
    print(f"  step {t}: g = {g:.4f}   w = {w_sgd:.4f} - {lr}*{g:.4f} = {w_sgd - lr * g:.4f}")
    w_sgd -= lr * g

print("momentum:")
w_mom, vel = w_start, 0.0
for t in (1, 2):
    g = grad_bowl(w_mom)
    vel_new = beta * vel + g
    print(f"  step {t}: g = {g:.4f}   v = {beta}*{vel:.4f} + {g:.4f} = {vel_new:.4f}   w = {w_mom:.4f} - {lr}*{vel_new:.4f} = {w_mom - lr * vel_new:.4f}")
    vel = vel_new; w_mom -= lr * vel

print("Adam:")
w_adam, m, v = w_start, 0.0, 0.0
for t in (1, 2):
    g = grad_bowl(w_adam)
    m = beta1 * m + (1 - beta1) * g
    v = beta2 * v + (1 - beta2) * g * g
    m_hat, v_hat = m / (1 - beta1 ** t), v / (1 - beta2 ** t)
    step = lr * m_hat / (math.sqrt(v_hat) + adam_eps)
    print(f"  step {t}: g = {g:.4f}   m = {m:.4f}  v = {v:.6f}   m_hat = {m_hat:.4f}  sqrt(v_hat) = {math.sqrt(v_hat):.4f}   step = {step:.4f}   w = {w_adam - step:.4f}")
    w_adam -= step

# the same two steps with PyTorch's optimizers
for name, make in [("SGD", lambda p_: torch.optim.SGD([p_], lr=lr)),
                   ("momentum", lambda p_: torch.optim.SGD([p_], lr=lr, momentum=beta)),
                   ("Adam", lambda p_: torch.optim.Adam([p_], lr=lr, betas=(beta1, beta2), eps=adam_eps))]:
    wp = torch.tensor(w_start, dtype=torch.float64, requires_grad=True)
    opt = make(wp)
    for _ in range(2):
        opt.zero_grad(); (scale * (wp - 3.0) ** 2 / 2).backward(); opt.step()
    print(f"torch.optim {name:<8} after two steps: w = {wp.item():.4f}")
print(f"by hand              after two steps: SGD {w_sgd:.4f}, momentum {w_mom:.4f}, Adam {w_adam:.4f}")

# %% [markdown]
# **What to notice.** The hand values equal PyTorch's. SGD's step is proportional to the gradient: far from the minimum it moves a lot, near it very little. Momentum's second step is bigger than SGD's because the first gradient is still in the velocity. Adam's first step has length `lr` almost exactly: `m_hat` is `g` and `sqrt(v_hat)` is `|g|`, so their ratio is plus or minus one. Change `scale` to `100.0` and re-run: SGD's and momentum's steps become a hundred times larger (and SGD now overshoots), while Adam's first step does not change.

# %% [markdown]
# ### Step 8b: the three optimizers over many steps
#
# The same three rules, run for many steps with PyTorch's optimizers, and plotted. The minimum of the bowl is at `w = 3`.
#
# **Say it aloud:** `opt.zero_grad(); loss.backward(); opt.step()` is "clear the old gradients, compute new ones, take one optimizer step": the three lines at the heart of every training loop.
#
# **Predict first:** which optimizer overshoots the minimum and swings back?

# %%
n_steps = 60                            # <- edit me

histories = {}
for name, make in [("SGD", lambda p_: torch.optim.SGD([p_], lr=lr)),
                   ("momentum", lambda p_: torch.optim.SGD([p_], lr=lr, momentum=beta)),
                   ("Adam", lambda p_: torch.optim.Adam([p_], lr=lr))]:
    wp = torch.tensor(w_start, dtype=torch.float64, requires_grad=True)
    opt = make(wp)
    path = [wp.item()]
    for _ in range(n_steps):
        opt.zero_grad(); (scale * (wp - 3.0) ** 2 / 2).backward(); opt.step()
        path.append(wp.item())
    histories[name] = path
    finite = all(math.isfinite(q) for q in path)
    print(f"{name:<8}: w after {n_steps} steps = {path[-1]:.4f}   largest w on the way = {max(path):.4f}   "
          f"overshoots 3? {max(path) > 3.0}" if finite else f"{name:<8}: diverged (not finite)")

fig, ax = plt.subplots(figsize=(6.5, 3.4))
for name, path in histories.items():
    ax.plot(np.clip(path, -10, 16), label=name)
ax.axhline(3.0, color="gray", ls="--", lw=1, label="minimum")
ax.set_xlabel("step"); ax.set_ylabel("w"); ax.legend(fontsize=8); ax.grid(alpha=.3)
plt.tight_layout(); plt.show()

# %% [markdown]
# **What to notice.** SGD approaches the minimum from one side, slowing down as the gradient shrinks. Momentum arrives sooner, overshoots and oscillates before settling: the velocity it built up does not vanish when the gradient changes sign. Adam moves at a nearly constant speed of about `lr` per step while it is far away, which does not depend on how steep the bowl is; its running averages also carry it a little past the minimum before it turns back.

# %% [markdown]
# ## Step 9 (§3.1): initialisation scale, measured through depth
#
# Before training, weights are random. Their **scale** decides what happens to a signal as it passes through many layers. Take a stack of 20 layers `h = relu(h @ W.T)`, width 128, with each weight drawn from a normal distribution of variance `var`. If `var` is too small the activations shrink layer after layer (**vanishing**); too large and they grow (**exploding**). The same factor applies to the gradients on the way back.
#
# `nn1.initialization()` measures this for four choices: `small` (standard deviation 0.01), `xavier` (variance `1/fan_in`), `he` (variance `2/fan_in`) and `large` (standard deviation 0.3). It returns, for each, the **second moment** (mean of the squares) of the activations at each of the 20 layers and the variance of the gradient reaching each layer.
#
# **Say it aloud:** `var = 2 / fan_in` is "variance equals two over fan-in", where fan-in is the number of inputs each neuron reads. This is **He initialisation**.
#
# **Predict first:** ReLU zeroes about half of its inputs. Which variance keeps the second moment the same from layer to layer: `1/fan_in` or `2/fan_in`?

# %%
rows = nn1.initialization()
print(f"{'init':<8}{'2nd moment layer 1':>20}{'layer 10':>14}{'layer 20':>14}{'ratio per layer':>18}{'grad var layer 1':>19}{'grad var layer 20':>19}")
for r in rows:
    sm, gv = r["second_moment"], r["gradient_variance"]
    per_layer = (sm[-1] / sm[0]) ** (1 / (len(sm) - 1))
    print(f"{r['init']:<8}{sm[0]:>20.4g}{sm[9]:>14.4g}{sm[-1]:>14.4g}{per_layer:>18.4f}{gv[0]:>19.4g}{gv[-1]:>19.4g}")

fig, ax = plt.subplots(1, 2, figsize=(10.5, 3.5))
for r in rows:
    ax[0].semilogy(range(1, 21), r["second_moment"], "o-", ms=3, label=r["init"])
    ax[1].semilogy(range(1, 21), r["gradient_variance"], "o-", ms=3, label=r["init"])
ax[0].set_title("forward: second moment of activations", fontsize=10)
ax[1].set_title("backward: variance of the gradient reaching each layer", fontsize=10)
for a in ax:
    a.set_xlabel("hidden layer"); a.legend(fontsize=8); a.grid(alpha=.3)
plt.tight_layout(); plt.show()
print()
show_unit("initialization")

# %% [markdown]
# **What to notice.** Read the "ratio per layer" column: it is the factor by which the second moment is multiplied at each layer. For `he` it is close to one, so the signal keeps its size through all 20 layers. For `xavier` it is close to one half: the signal halves at every layer, because ReLU throws away half of the second moment and `1/fan_in` does not compensate. `small` collapses towards zero and `large` blows up. The right-hand plot reads from right to left (the gradient starts at layer 20 and travels back to layer 1), and shows the same factor acting on the gradient: with a bad scale, the first layers receive a gradient that is astronomically small or large. The lesson's short program states the rule: gain per layer = `fan * variance / 2`.

# %% [markdown]
# ### Step 9b: your own scale, your own activation
#
# The same measurement written out, with the standard deviation, depth, width and activation as editable values. For each layer we draw a weight matrix, apply it, apply the activation, and record the second moment.
#
# **Say it aloud:** `h.square().mean()` is "the mean of h squared", the second moment: a measure of the typical size of the entries.
#
# **Predict first:** with `tanh` and a standard deviation three times the Xavier value, do the activations explode?

# %%
fan = 128                               # <- edit me (width of every layer)
n_layers = 20                           # <- edit me
activation = "tanh"                     # <- edit me (any key of nn1.ACTIVATIONS, e.g. "relu", "tanh", "gelu")
stds = {"0.3 x xavier": 0.3 / math.sqrt(fan), "xavier": 1 / math.sqrt(fan), "3 x xavier": 3 / math.sqrt(fan)}   # <- edit me

fig, ax = plt.subplots(figsize=(6, 3.3))
for label, std in stds.items():
    nn1.seed(0)
    h = torch.randn(512, fan)
    moments = []
    for _ in range(n_layers):
        Wl = torch.randn(fan, fan) * std
        h = nn1.ACTIVATIONS[activation](h @ Wl.T)
        moments.append(h.square().mean().item())
    saturated = (h.abs() > 0.95).float().mean().item()
    print(f"{label:<13} std {std:.4f}: second moment layer 1 = {moments[0]:.4g}, layer {n_layers} = {moments[-1]:.4g}, "
          f"fraction of |h| > 0.95 at the last layer = {saturated:.3f}")
    ax.semilogy(range(1, n_layers + 1), moments, "o-", ms=3, label=label)
ax.set_xlabel("hidden layer"); ax.set_ylabel(f"second moment after {activation}"); ax.legend(fontsize=8); ax.grid(alpha=.3)
plt.tight_layout(); plt.show()

# %% [markdown]
# **What to notice.** `tanh` cannot explode: its output is always between minus one and one. With too large a scale it does something just as harmful: a large share of the activations sit near plus or minus one (the last column), where the slope `1 - tanh**2` is almost zero, so the *gradient* vanishes even though the activations look healthy. With too small a scale the activations themselves shrink towards zero. Set `activation = "relu"` and the large scale explodes instead.

# %% [markdown]
# ## Step 10 (§1.5, §4.1): train a small MLP in about a second
#
# Everything together. The lesson's toy task `nn1.task2d` draws points uniformly in a square; the label is 1 when the two coordinates have the same sign (top-right and bottom-left quadrants) and 0 otherwise. It is XOR with continuous inputs: no single straight line separates the classes.
#
# We keep **two** datasets: a **training** set that the optimizer sees, and a **validation** set that it never sees, used only to measure. The gap between the two curves tells you whether the model is learning the rule or memorising its training points.
#
# The loop below is the whole of training: forward, loss, clear gradients, backward, step.
#
# **Say it aloud:** `F.cross_entropy(model(x), y)` is "the cross-entropy between the model's logits for x and the correct labels y, averaged over the batch".
#
# **Predict first:** before any training, the model knows nothing and there are two classes. What should the loss be, roughly? (Use Step 5: what is minus the log of one half?)

# %%
n_train = 64                            # <- edit me (training points; try 1024)
hidden = [32, 32]                       # <- edit me (hidden widths)
learning_rate = 0.003                   # <- edit me
steps = 300                             # <- edit me
record_every = 10

x_tr, y_tr = nn1.task2d("cpu", n=n_train, rng_seed=123)
x_va, y_va = nn1.task2d("cpu", n=4096, rng_seed=456)
print(f"training set {tuple(x_tr.shape)}, labels {tuple(y_tr.shape)}; validation set {tuple(x_va.shape)}")
print("first three training points:", x_tr[:3].tolist(), "labels", y_tr[:3].tolist())
print(f"loss of a know-nothing two-class model: -ln(1/2) = {-math.log(0.5):.4f}")

nn1.seed(0)
net = nn1.MLP(2, hidden, 2)
optimizer = torch.optim.Adam(net.parameters(), lr=learning_rate)
curve = []
for step in range(steps):
    loss = F.cross_entropy(net(x_tr), y_tr)        # forward + loss
    if step % record_every == 0:
        with torch.no_grad():
            val = F.cross_entropy(net(x_va), y_va).item()
        curve.append((step, loss.item(), val))
    optimizer.zero_grad()                          # clear old gradients
    loss.backward()                                # backpropagation
    optimizer.step()                               # update the weights

with torch.no_grad():
    final_train = F.cross_entropy(net(x_tr), y_tr).item()
    final_val = F.cross_entropy(net(x_va), y_va).item()
    acc_train = (net(x_tr).argmax(1) == y_tr).float().mean().item()
    acc_val = (net(x_va).argmax(1) == y_va).float().mean().item()
print(f"step 0   : train loss {curve[0][1]:.4f}   validation loss {curve[0][2]:.4f}")
print(f"step {steps:<4}: train loss {final_train:.4f}   validation loss {final_val:.4f}")
print(f"accuracy : train {acc_train:.4f}   validation {acc_val:.4f}   gap {acc_train - acc_val:+.4f}")

# the lesson's own helper on an identical fresh model: it must land on the same numbers
nn1.seed(0)
check = nn1.fit2d(nn1.MLP(2, hidden, 2), x_tr, y_tr, x_va, y_va, steps=steps, lr=learning_rate)
print(f"nn1.fit2d: train loss {check['loss']:.4f}   train accuracy {check['train_accuracy']:.4f}   validation accuracy {check['validation_accuracy']:.4f}")

# %% [markdown]
# **What to notice.** The step-0 loss is close to `-ln(1/2)`: an untrained model spreads its probability about evenly over two classes. Both losses fall. The training loss falls further than the validation loss, and the training accuracy is above the validation accuracy: with few training points the model fits them more closely than it fits the rule. The lesson's helper `nn1.fit2d`, given a model built from the same seed, lands on the same final numbers, so the five-line loop above *is* the lesson's training loop.

# %% [markdown]
# ### Step 10b: the curves and the decision boundary
#
# Two pictures: the training and validation loss against the step, and the model's prediction over the whole square (the **decision boundary**) with the training points on top.
#
# **Say it aloud:** `net(grid_points).softmax(1)[:, 1]` is "the model's probability of class one at every grid point".
#
# **Predict first:** the true rule's boundaries are the two axes. Will the learned boundary be two perfectly straight lines?

# %%
steps_, tr_, va_ = zip(*curve)
t = torch.linspace(-1, 1, 151)
gx, gy = torch.meshgrid(t, t, indexing="xy")
with torch.no_grad():
    prob1 = net(torch.stack([gx.flatten(), gy.flatten()], 1)).softmax(1)[:, 1].reshape(gx.shape)

fig, ax = plt.subplots(1, 2, figsize=(10.5, 3.8))
ax[0].plot(steps_, tr_, label="training loss")
ax[0].plot(steps_, va_, label="validation loss")
ax[0].axhline(-math.log(0.5), color="gray", ls=":", label="know-nothing loss")
ax[0].set_xlabel("update step"); ax[0].set_ylabel("cross-entropy"); ax[0].legend(fontsize=8); ax[0].grid(alpha=.3)
ax[1].contourf(gx, gy, prob1, levels=20, cmap="coolwarm", alpha=.7)
ax[1].contour(gx, gy, prob1, levels=[0.5], colors="k")
ax[1].scatter(x_tr[:, 0], x_tr[:, 1], c=y_tr, cmap="coolwarm", edgecolors="k", s=18)
ax[1].axhline(0, color="gray", lw=.8); ax[1].axvline(0, color="gray", lw=.8)
ax[1].set_title("P(class 1); black line = decision boundary", fontsize=10); ax[1].set_aspect("equal")
plt.tight_layout(); plt.show()
print(f"smallest validation loss recorded: {min(va_):.4f} at step {steps_[int(np.argmin(va_))]}")

# %% [markdown]
# **What to notice.** The boundary (black) follows the two axes only roughly: it bends wherever the training points leave room. The model has only seen the dots, not the rule. Where the validation curve stops falling while the training curve keeps going, further training is fitting the dots, not the rule; the lesson's §3.4 calls stopping at the best validation point **early stopping**.

# %% [markdown]
# ## Try it
#
# Predict on paper first, then change the marked value and re-run. Each exercise is followed by a worked answer cell that runs.
#
# **Try it 1 (Step 1).** Keep the inputs `(1, 2)` and weights `(2, -1)`. Which biases make the ReLU neuron output exactly zero? Then: with bias `-3`, does a small increase of the first input change the output?

# %%
xa, wa = [1.0, 2.0], [2.0, -1.0]
weighted = sum(wi * xi for wi, xi in zip(wa, xa))
print(f"weighted sum = {weighted}; the output is zero whenever weighted sum + b <= 0, that is b <= {0.0 - weighted}")
for b_try in (1.0, 0.0, -3.0):
    print(f"  b = {b_try:>4}: z = {weighted + b_try:>4}, relu(z) = {max(0.0, weighted + b_try)}")
nudged = max(0.0, wa[0] * (xa[0] + 0.1) + wa[1] * xa[1] - 3.0)
print(f"with b = -3 and the first input raised by 0.1: output {nudged} (still zero: a 'dead' neuron passes no signal and gets no gradient)")

# %% [markdown]
# **Try it 2 (Step 7).** Break the backward pass on purpose: forget the tanh slope, so that `dZ1 = dH1` (drop the `* (1 - H1**2)`). Predict: will the check against finite differences at `eps = 1e-5` pass?

# %%
with torch.no_grad():
    dZ1_bad = dH1                                   # the bug: the activation's slope is missing
    bad = torch.cat([(dZ1_bad.T @ X2).flatten(), dZ1_bad.sum(0).flatten(), dW2.flatten(), dB2.flatten()])
numeric = finite_differences(1e-5)
for label, candidate in [("correct", hand), ("tanh slope forgotten", bad)]:
    allowance = 1e-8 + 1e-5 * torch.maximum(candidate.abs(), numeric.abs())
    scaled = ((candidate - numeric).abs() / allowance).max().item()
    print(f"{label:<22}: max abs error {(candidate - numeric).abs().max().item():.3e}   scaled error {scaled:.4g}   {'pass' if scaled <= 1 else 'FAIL'}")
print("coordinates that are still right in the broken version (the last layer's):",
      int(((bad - numeric).abs() < 1e-8).sum().item()), "of", bad.numel())

# %% [markdown]
# **Try it 3 (Step 8).** Multiply the gradient by 1000 (set `scale = 1000.0`). Predict the size of the first step for SGD and for Adam with `lr = 0.1`, starting from `w = 0`.

# %%
for sc in (1.0, 1000.0):
    g0 = sc * (0.0 - 3.0)
    sgd_step = 0.1 * g0
    m1, v1 = (1 - 0.9) * g0, (1 - 0.999) * g0 * g0
    adam_step = 0.1 * (m1 / (1 - 0.9)) / (math.sqrt(v1 / (1 - 0.999)) + 1e-8)
    print(f"scale {sc:>6}: gradient {g0:>8}   SGD moves w by {-sgd_step:>7.1f}   Adam moves w by {-adam_step:.6f}")
print("SGD's step scales with the gradient; Adam's first step is lr times the gradient's sign.")

# %% [markdown]
# **Try it 4 (Step 9).** For a ReLU stack of width 64, which standard deviation keeps the second moment constant? Predict it from `var = 2 / fan_in`, then measure the per-layer ratio for that value, for half of it and for double.

# %%
fan_t = 64
he_std = math.sqrt(2 / fan_t)
print(f"He standard deviation for fan_in {fan_t}: sqrt(2/{fan_t}) = {he_std:.4f}")
for label, std in [("half", he_std / 2), ("He", he_std), ("double", he_std * 2)]:
    nn1.seed(0)
    h = torch.randn(2048, fan_t)
    moments = []
    for _ in range(10):
        h = (h @ (torch.randn(fan_t, fan_t) * std).T).relu()
        moments.append(h.square().mean().item())
    ratio = (moments[-1] / moments[0]) ** (1 / 9)
    print(f"  {label:<6} std {std:.4f}: measured ratio per layer {ratio:.3f}   predicted fan*var/2 = {fan_t * std * std / 2:.3f}")

# %% [markdown]
# **Try it 5 (Step 10).** Set `n_train = 1024`. Predict: does the gap between training and validation accuracy grow or shrink? Does validation accuracy go up?

# %%
for n in (64, 1024):
    xa_, ya_ = nn1.task2d("cpu", n=n, rng_seed=123)
    nn1.seed(0)
    res = nn1.fit2d(nn1.MLP(2, [32, 32], 2), xa_, ya_, x_va, y_va, steps=300, lr=0.003)
    print(f"n_train = {n:>4}: train accuracy {res['train_accuracy']:.4f}   validation accuracy {res['validation_accuracy']:.4f}   "
          f"gap {res['train_accuracy'] - res['validation_accuracy']:+.4f}")
print("More training points leave less room to fit anything but the rule: the gap shrinks.")
