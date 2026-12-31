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
# # Notebook 3: Neural networks from zero, every number printed
#
# Companion to [Chapter 3: Neural networks from zero](../tutorial/03_neural_networks_from_zero.md).
# The worked arithmetic comes from `code/03_affine_examples.py` and the trained XOR network from `code/00_neural_net_numpy.py`, both imported (not copied). This notebook feeds them numbers you can change and prints each intermediate value.
#
# **What you can tinker with**
# - one neuron: its input, weights and bias (§3.1), and four activation functions side by side
# - two affine maps with and without ReLU between them, to watch the stack collapse (§3.2)
# - a layer as one matrix multiply, with the shapes printed, and PyTorch's transposed weight storage (§3.3)
# - XOR: a search that shows no single line fits it, the explicit two-neuron network that does, and its decision-boundary plot (§3.4)
# - the §3.8 tiny network: forward pass, the seven backward chain-rule steps, one update, and a PyTorch autograd check
# - the XOR training script's own forward and backward pass, one step traced with every shape, then the trained network's decision boundary
#
# **How to use it.** Read each text cell, write your prediction, run the code cell (`Shift+Enter`), then read "What to notice". Change a value marked `# <- edit me` and re-run that cell.
#
# **Run time:** about 5 seconds on a laptop CPU (NumPy, plus PyTorch for two checks). It stays on the CPU: the networks have at most 42 parameters.
#
# The chapter's 🔬 experiment (sweeping the gradient-check wiggle size) is not run here: do it from the terminal as the chapter says, after you have written your prediction.

# %% [markdown]
# ## Step 0: load the chapter's code
#
# `load_module` imports a file from `code/` by name (the file names start with a digit, which a plain `import` cannot spell). `ex` holds the §3.1–§3.4 arithmetic functions.
#
# **Say it aloud:** "ex is the module code/03_affine_examples.py."

# %%
import sys
sys.path.insert(0, ".")

import math
import numpy as np
import matplotlib.pyplot as plt
import torch
from nbhelpers import load_module

ex = load_module("03_affine_examples.py")
np.set_printoptions(precision=4, suppress=True)
print("functions from code/03_affine_examples.py:",
      [n for n in ("relu", "neuron", "layer_parameters", "affine", "xor_features") if hasattr(ex, n)])
# %matplotlib inline

# %% [markdown]
# **What to notice.** Every later cell calls these functions, so the numbers here are the numbers the chapter's script prints.

# %% [markdown]
# ## Step 1 (§3.1): one neuron is a weighted vote plus a bias
#
# A neuron multiplies each input by its weight, adds the products, and adds a bias. The result `z` is the **preactivation**. Then an **activation function** turns `z` into the output `a`. Here the activation is ReLU: keep positive values, replace negative values with zero.
#
# **Say it aloud:** "z equals the dot product of w and x plus b; a equals the larger of zero and z."
#
# **Predict first:** with `x = [2, -1]`, `w = [0.5, 1]`, `b = 0.25`, what is each product, what is `z`, and what is `a`?

# %%
x = np.array([2.0, -1.0])      # <- edit me: the input (one example)
w = np.array([0.5, 1.0])       # <- edit me: one weight per input
b = 0.25                       # <- edit me: the bias

products = w * x
print("products w_i * x_i  :", products)
print(f"z = sum + b         : {products.sum():g} + {b:g} = {products.sum() + b:g}")
z, a = ex.neuron(x, w, b)
print(f"ex.neuron(x, w, b)  : z = {z:g}, a = ReLU(z) = {a:g}")

# %% [markdown]
# **What to notice.** The two products cancel, so `z` equals the bias. Change one weight to a negative number: that input now votes against. Change the input to `[2, -2]`: the score goes negative and ReLU outputs exactly 0.

# %% [markdown]
# ### The four activation functions of the chapter's table
#
# The next cell draws ReLU, GELU, sigmoid and tanh on the same axes. GELU uses `z * Phi(z)`, where `Phi` is the standard-normal cumulative distribution; Python's `math.erf` gives `Phi(z) = (1 + erf(z / sqrt 2)) / 2`.
#
# **Say it aloud:** "sigmoid squashes into zero to one, tanh into minus one to one; ReLU and GELU are unbounded above."
#
# **Predict first:** which curves are flat for large negative `z`, and which keep growing for large positive `z`?

# %%
zs = np.linspace(-4, 4, 201)        # <- edit me: the range to plot
acts = {
    "ReLU": ex.relu(zs),
    "GELU": zs * 0.5 * (1 + np.vectorize(math.erf)(zs / math.sqrt(2))),
    "sigmoid": 1 / (1 + np.exp(-zs)),
    "tanh": np.tanh(zs),
}
fig, ax = plt.subplots(figsize=(5.5, 3.5))
for name, v in acts.items():
    ax.plot(zs, v, label=name)
ax.axhline(0, color="k", lw=0.5); ax.axvline(0, color="k", lw=0.5)
ax.set(xlabel="z (preactivation)", ylabel="activation(z)", title="activation functions")
ax.legend(); ax.grid(alpha=0.3); plt.show()
for name, v in acts.items():
    print(f"{name:7}: value at z=-4 is {v[0]:+.4f}, at z=0 is {v[100]:+.4f}, at z=4 is {v[-1]:+.4f}")

# %% [markdown]
# **What to notice.** ReLU is exactly zero on the left and a straight line on the right; its only bend is at 0. GELU is a smooth version that dips slightly below zero. Sigmoid and tanh flatten on both sides, so their slope is near zero for large `|z|`.

# %% [markdown]
# ## Step 2 (§3.2): two affine maps with nothing between them collapse into one
#
# Map 1: `s = 2x + 1`. Map 2: `y = 3s - 4`. Substituting gives `y = 3(2x + 1) - 4 = 6x - 1`: still one multiply and one add. Putting ReLU between them, `y = 3 * max(0, 2x + 1) - 4`, makes a bend that no single affine map has.
#
# **Say it aloud:** "an affine map of an affine map is an affine map; ReLU breaks the collapse."
#
# **Predict first:** for `x = -1, 0, 2`, what are `s`, `y`, and `y` with ReLU?

# %%
inputs = [-1, 0, 2]          # <- edit me
for v in inputs:
    s = 2 * v + 1
    print(f"x = {v:>2}: s = 2x+1 = {s:>2}, y = 3s-4 = {3*s-4:>3}, one map 6x-1 = {6*v-1:>3}, "
          f"with ReLU 3*max(0,s)-4 = {3*ex.relu(s)-4:>3}")

xs = np.linspace(-2, 2, 101)
fig, ax = plt.subplots(figsize=(5, 3))
ax.plot(xs, 6 * xs - 1, label="no ReLU: 6x - 1 (one straight line)")
ax.plot(xs, 3 * ex.relu(2 * xs + 1) - 4, label="with ReLU: 3 max(0, 2x+1) - 4")
ax.set(xlabel="x", ylabel="y"); ax.legend(fontsize=8); ax.grid(alpha=0.3); plt.show()

# %% [markdown]
# **What to notice.** Without ReLU the two-map stack and the single map print the same `y` for every `x`. With ReLU the output is flat at `-4` while `2x + 1 <= 0` and follows `6x - 1` after the bend.

# %% [markdown]
# ### The same collapse with matrices
#
# With row vectors, `(x W1 + b1) W2 + b2 = x (W1 W2) + (b1 W2 + b2)`. The cell builds the combined weight and bias from the chapter's layer parameters and checks that both routes give the same output for any input you type.
#
# **Say it aloud:** "multiply x by W1 times W2, then add b1 times W2 plus b2."
#
# **Predict first:** `W1` is 2×3 and `W2` is 3×1. What shape is `W1 @ W2`?

# %%
W1, b1 = ex.layer_parameters()               # the chapter's layer: (2, 3) and (3,)
W2 = np.array([[2.0], [-1.0], [0.5]])        # <- edit me: output weights (3, 1)
b2 = np.array([0.5])                         # <- edit me: output bias (1,)
x_row = np.array([[2.0, -1.0]])              # <- edit me: one input row (1, 2)

combined_W = W1 @ W2
combined_b = b1 @ W2 + b2
two_maps = ex.affine(ex.affine(x_row, W1, b1), W2, b2)
one_map = ex.affine(x_row, combined_W, combined_b)
print("W1 shape", W1.shape, "@ W2 shape", W2.shape, "-> combined W shape", combined_W.shape)
print("combined W =", combined_W.ravel(), " combined b =", combined_b)
print("two maps, no ReLU:", two_maps.ravel(), "  one combined map:", one_map.ravel())

# %% [markdown]
# **What to notice.** The two outputs agree exactly. Stacking affine maps without an activation adds parameters but not expressive power.

# %% [markdown]
# ## Step 3 (§3.3): a layer is many neurons, computed as one matrix multiply
#
# Put each neuron's weight vector in one **column** of `W`. Put each example in one **row** of `X`. Then `Z = X W + b` computes every neuron on every example at once, and `H = ReLU(Z)` applies the activation to each entry. The bias row is reused for every example (**broadcasting**).
#
# **Say it aloud:** "Z equals X times W plus b; H equals ReLU of Z, entry by entry."
#
# **Predict first:** `X` is 2×2 (two examples, two inputs) and `W` is 2×3. What shapes are `Z` and `H`? How many parameters does the layer have?

# %%
X = np.array([[2.0, -1.0],
              [-1.0, 2.0]])                  # <- edit me: one example per row
W, bvec = ex.layer_parameters()

Z = ex.affine(X, W, bvec)
H = ex.relu(Z)
print("X shape", X.shape, "  W shape", W.shape, "  b shape", bvec.shape)
print("Z = X W + b, shape", Z.shape, "\n", Z)
print("H = ReLU(Z), shape", H.shape, "\n", H)
print("parameters: W has", W.size, "+ b has", bvec.size, "=", W.size + bvec.size)

print("\nneuron by neuron for example 0:")
for j in range(W.shape[1]):
    print(f"  column {j}: {W[0, j]:g}*{X[0, 0]:g} + {W[1, j]:g}*{X[0, 1]:g} + {bvec[j]:g} = {Z[0, j]:g}")

# %% [markdown]
# **What to notice.** Row 0 of `Z` is exactly the three single-neuron calculations printed underneath. The parameter count does not depend on how many examples (rows) you feed in.

# %% [markdown]
# ### PyTorch stores the weight transposed
#
# `torch.nn.Linear(2, 3)` stores its weight with shape (3, 2), output by input, and computes `X @ weight.T + bias`. The cell copies our `W` into an `nn.Linear` and checks the outputs match.
#
# **Say it aloud:** "nn.Linear stores W transposed and applies no activation."
#
# **Predict first:** what is `linear.weight.shape`?

# %%
linear = torch.nn.Linear(2, 3, dtype=torch.float64)
with torch.no_grad():
    linear.weight.copy_(torch.tensor(W.T))
    linear.bias.copy_(torch.tensor(bvec))
    torch_Z = linear(torch.tensor(X)).numpy()
print("our W shape:", W.shape, "  linear.weight shape:", tuple(linear.weight.shape))
print("nn.Linear output equals Z:", np.array_equal(torch_Z, Z))

# %% [markdown]
# **What to notice.** Same numbers, transposed storage. When you read PyTorch code, `weight[j]` is neuron `j`'s weight vector (a row), while in the chapter's maths it is column `j` of `W`.

# %% [markdown]
# ## Step 4 (§3.4): stack layers, then meet XOR
#
# The hidden activations `H` become the inputs of an output neuron: `y = H W2 + b2`.
#
# **Say it aloud:** "the output is a weighted sum of the hidden activations plus the output bias."
#
# **Predict first:** using `H` from Step 3 and `W2 = [2, -1, 0.5]`, `b2 = 0.5`, what is `y` for each example? What would it be without the ReLU?

# %%
y_net = ex.affine(H, W2, b2).ravel()
y_no_relu = ex.affine(Z, W2, b2).ravel()
print("with ReLU   : y =", y_net)
print("without ReLU: y =", y_no_relu)

# %% [markdown]
# **What to notice.** The second example has a negative hidden score. ReLU sets it to zero, so the two outputs differ: the activation changed what the output layer sees.

# %% [markdown]
# ### No single line fits XOR: a brute-force search
#
# XOR outputs 1 exactly when the two binary inputs differ. The chapter proves that no rule "predict 1 when `w1 x1 + w2 x2 + b >= 0`" gets all four corners right. A proof covers every weight; a search can only try many. The cell tries every `(w1, w2, b)` on a grid and reports the best number of corners any of them gets right. That is evidence consistent with the proof, not a proof.
#
# **Say it aloud:** "try every line on the grid and count the corners it classifies correctly."
#
# **Predict first:** what is the best count out of 4 you expect the search to find?

# %%
corners = np.array([[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0]])
xor_target = np.array([0, 1, 1, 0])
grid = np.linspace(-3, 3, 25)        # <- edit me: the values tried for w1, w2 and b

best, best_rule, n_tried = -1, None, 0
for w1_ in grid:
    for w2_ in grid:
        for b_ in grid:
            pred = (corners @ np.array([w1_, w2_]) + b_ >= 0).astype(int)
            correct = int((pred == xor_target).sum())
            n_tried += 1
            if correct > best:
                best, best_rule = correct, (float(w1_), float(w2_), float(b_))
print(f"tried {n_tried} lines; best = {best} of 4 corners correct, e.g. w1, w2, b = {best_rule}")

# %% [markdown]
# **What to notice.** The search never reaches 4. The chapter's two-line contradiction explains why no grid, however fine, ever will.

# %% [markdown]
# ### Two hidden ReLU neurons fit XOR exactly
#
# The chapter's construction: `h1 = max(0, x1 - x2)`, `h2 = max(0, x2 - x1)`, `y = h1 + h2`. `ex.xor_features` computes `[h1, h2]` with hidden weights `[[1, -1], [-1, 1]]` and zero biases.
#
# **Say it aloud:** "h1 keeps how much x1 exceeds x2; h2 keeps how much x2 exceeds x1; y adds them."
#
# **Predict first:** fill in `h1`, `h2` and `y` for the four corners.

# %%
Hx = ex.xor_features(corners)
y_xor = Hx.sum(axis=1)
print("(x1, x2)   h1   h2   y   XOR target")
for (x1, x2), (h1, h2), yy, t in zip(corners, Hx, y_xor, xor_target):
    print(f"({x1:g}, {x2:g})    {h1:g}    {h2:g}    {yy:g}       {t}")
print("matches every target:", bool(np.array_equal(y_xor, xor_target)))

# %% [markdown]
# **What to notice.** The hidden layer turns the inputs into new features on which a plain sum works. That is the job of a hidden layer: build features that make the output layer's task linear.

# %% [markdown]
# ### The decision boundary of the explicit XOR network
#
# A **decision boundary** is where the prediction flips. The cell evaluates `y = h1 + h2` on a grid of points in the plane, thresholds it at 0.5, and colours the two regions. The four corners are drawn on top.
#
# **Say it aloud:** "predict 1 where the absolute difference of the inputs is at least one half."
#
# **Predict first:** what shape will the class-1 region have: one half-plane, or two bands?

# %%
threshold = 0.5                       # <- edit me
g = np.linspace(-0.5, 1.5, 201)
G1, G2 = np.meshgrid(g, g)
pts = np.c_[G1.ravel(), G2.ravel()]
Y = ex.xor_features(pts).sum(axis=1).reshape(G1.shape)

fig, ax = plt.subplots(figsize=(4.2, 4))
ax.contourf(G1, G2, (Y >= threshold).astype(int), levels=[-0.5, 0.5, 1.5], colors=["#dde8f5", "#f5dcd0"])
ax.contour(G1, G2, Y, levels=[threshold], colors="k", linewidths=1)
ax.scatter(corners[:, 0], corners[:, 1], c=["tab:blue" if t == 0 else "tab:red" for t in xor_target], s=90, zorder=3)
for (x1, x2), t in zip(corners, xor_target):
    ax.annotate(f"target {t}", (x1, x2), textcoords="offset points", xytext=(6, 6), fontsize=8)
ax.set(xlabel="x1", ylabel="x2", title=f"explicit XOR net: predict 1 where |x1 - x2| >= {threshold}")
plt.show()

# %% [markdown]
# **What to notice.** The class-1 region is two bands, one on each side of the diagonal. No single straight line can draw two separated regions like this; the hidden ReLU layer made it possible.

# %% [markdown]
# ## Step 5 (§3.5–3.6): logits, softmax, cross-entropy, and the famous gradient
#
# For classification the last layer outputs one score per class (**logits**). **Softmax** turns them into probabilities that sum to 1. **Cross-entropy** loss is `-ln(probability of the correct class)`. Its gradient with respect to the logits is `p - onehot(correct class)`.
#
# **Say it aloud:** "the loss is minus the log of the correct class's probability; its gradient is p minus the one-hot target."
#
# **Predict first:** with probabilities `[0.7, 0.2, 0.1]` and correct class 0, what is the gradient?

# %%
p_example = np.array([0.7, 0.2, 0.1])     # <- edit me: must sum to 1
correct = 0                               # <- edit me
onehot = np.eye(len(p_example))[correct]
print("loss = -ln p[correct] =", round(-math.log(p_example[correct]), 4))
print("gradient p - onehot   =", p_example - onehot)

# check with PyTorch autograd: logits whose softmax is p_example
logits = torch.tensor(np.log(p_example), requires_grad=True)
loss = torch.nn.functional.cross_entropy(logits[None], torch.tensor([correct]))
loss.backward()
print("autograd d loss/d logits:", logits.grad.numpy())

# %% [markdown]
# **What to notice.** The correct class gets a negative gradient (gradient descent pushes its logit up); the others get positive gradients in proportion to their wrong probability. Autograd agrees with the formula.

# %% [markdown]
# ## Step 6 (§3.8): backpropagation by hand on the tiny network
#
# The network: `z = w1 x + b1`, `h = ReLU(z)`, `yhat = w2 h + b2`, loss `L = (yhat - t)^2`. The cell does the **forward pass** left to right and prints each value.
#
# **Say it aloud:** "z equals w1 x plus b1; h equals ReLU of z; y-hat equals w2 h plus b2; L equals y-hat minus t, squared."
#
# **Predict first:** with `x = 2`, `t = 3`, `w1 = 0.5`, `b1 = 0`, `w2 = 1.5`, `b2 = 0`, what are `z`, `h`, `yhat` and `L`?

# %%
x_s, t_s = 2.0, 3.0                          # <- edit me: input and target
w1_s, b1_s, w2_s, b2_s = 0.5, 0.0, 1.5, 0.0  # <- edit me: the four parameters
eta_s = 0.01                                 # <- edit me: learning rate


def forward(w1, b1, w2, b2, verbose=True):
    z = w1 * x_s + b1
    h = max(0.0, z)
    yhat = w2 * h + b2
    L = (yhat - t_s) ** 2
    if verbose:
        print(f"z    = w1*x + b1    = {w1:g}*{x_s:g} + {b1:g} = {z:g}")
        print(f"h    = max(0, z)    = {h:g}")
        print(f"yhat = w2*h + b2    = {w2:g}*{h:g} + {b2:g} = {yhat:g}")
        print(f"L    = (yhat - t)^2 = ({yhat:g} - {t_s:g})^2 = {L:g}")
    return z, h, yhat, L


z_s, h_s, yhat_s, L_s = forward(w1_s, b1_s, w2_s, b2_s)

# %% [markdown]
# **What to notice.** Keep these four numbers: the backward pass reuses every one of them.

# %% [markdown]
# ### The backward pass: seven chain-rule links, right to left
#
# Each line multiplies the gradient arriving from the right by one local slope. The cell prints the local slope and the product, in the chapter's order.
#
# **Say it aloud:** "the gradient of L with respect to a parameter equals the gradient arriving at its output times the local slope of that output with respect to the parameter."
#
# **Predict first:** all four parameter gradients have the same sign. Which sign, and why (is `yhat` too low or too high)?

# %%
dL_dyhat = 2 * (yhat_s - t_s)
print(f"1. dL/dyhat = 2(yhat - t)           = 2({yhat_s:g} - {t_s:g})        = {dL_dyhat:g}")
dL_dw2 = dL_dyhat * h_s
print(f"2. dL/dw2   = dL/dyhat * h          = {dL_dyhat:g} * {h_s:g}          = {dL_dw2:g}")
dL_db2 = dL_dyhat * 1
print(f"3. dL/db2   = dL/dyhat * 1          = {dL_db2:g}")
dL_dh = dL_dyhat * w2_s
print(f"4. dL/dh    = dL/dyhat * w2         = {dL_dyhat:g} * {w2_s:g}          = {dL_dh:g}")
relu_slope = 1.0 if z_s > 0 else 0.0
dL_dz = dL_dh * relu_slope
print(f"5. dL/dz    = dL/dh * ReLU'(z)      = {dL_dh:g} * {relu_slope:g}          = {dL_dz:g}")
dL_dw1 = dL_dz * x_s
print(f"6. dL/dw1   = dL/dz * x             = {dL_dz:g} * {x_s:g}          = {dL_dw1:g}")
dL_db1 = dL_dz * 1
print(f"7. dL/db1   = dL/dz * 1             = {dL_db1:g}")

# %% [markdown]
# **What to notice.** Steps 5, 6 and 7 all start from step 4's number. Backprop computes each shared piece once and reuses it; that reuse is why one backward pass costs about as much as two forward passes.

# %% [markdown]
# ### Check the hand gradients with PyTorch autograd
#
# PyTorch records the forward pass and runs the chain rule for us. If our seven lines are right, `.grad` matches them.
#
# **Say it aloud:** "autograd builds the same chain-rule products automatically."
#
# **Predict first:** should the two columns match exactly or only approximately?

# %%
params = {k: torch.tensor(v, dtype=torch.float64, requires_grad=True)
          for k, v in dict(w1=w1_s, b1=b1_s, w2=w2_s, b2=b2_s).items()}
yhat_t = params["w2"] * torch.relu(params["w1"] * x_s + params["b1"]) + params["b2"]
((yhat_t - t_s) ** 2).backward()
hand = dict(w1=dL_dw1, b1=dL_db1, w2=dL_dw2, b2=dL_db2)
print("param   by hand   autograd")
for k in hand:
    print(f"{k:5} {hand[k]:9g} {params[k].grad.item():10g}")

# %% [markdown]
# **What to notice.** They agree exactly here: the network is tiny and every number is a short binary fraction.

# %% [markdown]
# ### One gradient-descent update, then a new forward pass
#
# Gradient descent moves each parameter a small step **against** its gradient: `new = old - eta * gradient`.
#
# **Say it aloud:** "each parameter becomes itself minus eta times its gradient."
#
# **Predict first:** will the loss go down after this one step? By roughly how much?

# %%
new = {k: v - eta_s * hand[k] for k, v in dict(w1=w1_s, b1=b1_s, w2=w2_s, b2=b2_s).items()}
for k in new:
    print(f"{k}: {dict(w1=w1_s, b1=b1_s, w2=w2_s, b2=b2_s)[k]:g} - {eta_s}*({hand[k]:g}) = {new[k]:.4g}")
print("\nnew forward pass:")
*_, L_new = forward(new["w1"], new["b1"], new["w2"], new["b2"])
print(f"\nloss before {L_s:g} -> after {L_new:.4g}")

# %% [markdown]
# **What to notice.** Compare the two losses on the last line. One step of "move against the gradient" lowered the loss; repeating it is training.

# %% [markdown]
# ## Step 7: the chapter's XOR training script, one step traced
#
# `code/00_neural_net_numpy.py` trains a 2 → 8 → 2 network on the four XOR corners for 2,001 steps. Importing it runs the script exactly as the chapter's terminal command does, so the next cell prints the script's own training log.
#
# **Say it aloud:** "import the script; it trains and prints its log."
#
# **Predict first:** the first logged predictions come from random weights. How many of the four corners do you expect right at step 0?

# %%
nn = load_module("00_neural_net_numpy.py")   # runs the script: prints its training log

# %% [markdown]
# **What to notice.** These lines should match the chapter's §3.8 "Run it" transcript. The script keeps its data and settings as module variables (`nn.X`, `nn.y`, `nn.H`, `nn.lr`) and its trained weights (`nn.W1`, `nn.b1`, `nn.W2`, `nn.b2`).

# %% [markdown]
# ### The script's forward pass, with every shape
#
# The next cell re-creates the script's starting weights (same seed, same order of random draws) and runs **one** forward pass, printing each line's shape. The lines are the script's lines 39–43.
#
# **Say it aloud:** "z1 equals X W1 plus b1; h equals ReLU of z1; logits equal h W2 plus b2; p equals softmax of the logits; the loss is the mean of minus log p of the correct class."
#
# **Predict first:** `X` is 4×2 and the hidden width `H` is 8. What are the shapes of `z1`, `h`, `logits` and `p`?

# %%
seed = 0                     # <- edit me (the script uses 0)
Hn = nn.H                    # hidden width from the script (8)
rng = np.random.default_rng(seed)
W1n = rng.normal(0, 1, (2, Hn)); b1n = np.zeros(Hn)
W2n = rng.normal(0, 1, (Hn, 2)); b2n = np.zeros(2)
Xn, yn = nn.X, nn.y
N = len(Xn)

z1 = Xn @ W1n + b1n
h = np.maximum(0, z1)
logits = h @ W2n + b2n
p = nn.softmax(logits)
loss = -np.log(p[np.arange(N), yn]).mean()
for name, arr in [("X", Xn), ("z1", z1), ("h", h), ("logits", logits), ("p", p)]:
    print(f"{name:7} shape {str(arr.shape):8}")
print("\np (rows = corners, columns = class 0, class 1):\n", p)
print("loss =", round(loss, 4), "| predictions p.argmax(1) =", p.argmax(1), "| targets =", yn)

# %% [markdown]
# **What to notice.** The loss and predictions equal the script's `step 0` line: same seed, same arithmetic. Each row of `p` sums to 1.

# %% [markdown]
# ### The script's backward pass, with every shape
#
# These are the script's lines 48–56. Each gradient has the **same shape as the thing it is the gradient of** (the chapter's shape trick).
#
# **Say it aloud:** "dlogits equals p minus one-hot, divided by four; dW2 equals h transpose times dlogits; dh equals dlogits times W2 transpose; dz1 equals dh where z1 is positive, else zero; dW1 equals X transpose times dz1."
#
# **Predict first:** what shape is `dW1`? What shape is `h.T @ dlogits`?

# %%
dlogits = p.copy()
dlogits[np.arange(N), yn] -= 1
dlogits /= N
dW2 = h.T @ dlogits
db2 = dlogits.sum(axis=0)
dh = dlogits @ W2n.T
dz1 = dh * (z1 > 0)
dW1 = Xn.T @ dz1
db1 = dz1.sum(axis=0)
for name, g_, of_name, of in [("dlogits", dlogits, "logits", logits), ("dW2", dW2, "W2", W2n),
                              ("db2", db2, "b2", b2n), ("dh", dh, "h", h), ("dz1", dz1, "z1", z1),
                              ("dW1", dW1, "W1", W1n), ("db1", db1, "b1", b1n)]:
    print(f"{name:8} shape {str(g_.shape):8} same shape as {of_name:7}: {g_.shape == of.shape}")
print("\nhidden units ReLU switched off (z1 <= 0), per corner:\n", (z1 <= 0).astype(int))

# %% [markdown]
# **What to notice.** Wherever a hidden unit is switched off (a 1 in the last matrix), its `dz1` entry is zero: ReLU passes no gradient through an off unit, so that unit's incoming weights get no update from that corner.

# %% [markdown]
# ### Check one gradient by wiggling the weight
#
# Nudge `W1[0, 0]` up and down by a small `eps`, measure the loss change, divide by `2 eps`. Backprop's `dW1[0, 0]` should agree. (This is the chapter's single-weight check at the starting weights. The chapter's 🔬 experiment varies `eps` across all 16 weights after training; run that one from the terminal.)
#
# **Say it aloud:** "the numerical slope equals loss at w plus eps minus loss at w minus eps, over two eps."
#
# **Predict first:** how many decimal places will agree?

# %%
eps = 1e-5                 # <- edit me
i, j = 0, 0                # <- edit me: which entry of W1 to check


def loss_at(W1_):
    p_ = nn.softmax(np.maximum(0, Xn @ W1_ + b1n) @ W2n + b2n)
    return -np.log(p_[np.arange(N), yn]).mean()


Wp, Wm = W1n.copy(), W1n.copy()
Wp[i, j] += eps; Wm[i, j] -= eps
numeric = (loss_at(Wp) - loss_at(Wm)) / (2 * eps)
print(f"dL/dW1[{i},{j}]: backprop {dW1[i, j]:.8f}   numerical {numeric:.8f}   difference {abs(dW1[i, j] - numeric):.2e}")

# %% [markdown]
# **What to notice.** The two numbers agree to many decimals, so this backward line is right for this weight at this point.

# %% [markdown]
# ### Train with the traced lines and compare with the script
#
# If the cells above really are the script's lines, repeating forward + backward + update 2,001 times from the same start must land on exactly the script's trained weights. The cell does that and compares.
#
# **Say it aloud:** "same start, same steps, same end."
#
# **Predict first:** should the difference be exactly zero, or just small?

# %%
steps = 2001               # <- edit me (the script uses 2001)
lr = nn.lr                 # the script's learning rate (0.5)
rng = np.random.default_rng(seed)
W1t = rng.normal(0, 1, (2, Hn)); b1t = np.zeros(Hn)
W2t = rng.normal(0, 1, (Hn, 2)); b2t = np.zeros(2)
history = []
for step in range(steps):
    z1t = Xn @ W1t + b1t; ht = np.maximum(0, z1t); pt = nn.softmax(ht @ W2t + b2t)
    history.append(-np.log(pt[np.arange(N), yn]).mean())
    dl = pt.copy(); dl[np.arange(N), yn] -= 1; dl /= N
    dz = (dl @ W2t.T) * (z1t > 0)
    W2t -= lr * (ht.T @ dl); b2t -= lr * dl.sum(0)
    W1t -= lr * (Xn.T @ dz); b1t -= lr * dz.sum(0)
if steps == 2001 and seed == 0:
    print("max |our W1 - script W1| =", np.abs(W1t - nn.W1).max())
print(f"loss at step 0 = {history[0]:.4f}, at step {steps - 1} = {history[-1]:.6f}")

fig, ax = plt.subplots(figsize=(5, 3))
ax.semilogy(history); ax.set(xlabel="step", ylabel="cross-entropy loss (log scale)", title="XOR training")
ax.grid(alpha=0.3); plt.show()

# %% [markdown]
# **What to notice.** The difference is exactly zero: the notebook's lines and the script's lines are the same computation. The loss falls by orders of magnitude (note the log scale).

# %% [markdown]
# ### The trained network's decision boundary
#
# The cell evaluates the script's trained network on a grid and colours each point by its probability of class 1.
#
# **Say it aloud:** "colour each point of the plane by the probability the trained network gives to class one."
#
# **Predict first:** will the learned regions look like the explicit network's two bands, or something else?

# %%
P1 = nn.softmax(np.maximum(0, pts @ nn.W1 + nn.b1) @ nn.W2 + nn.b2)[:, 1].reshape(G1.shape)
fig, ax = plt.subplots(figsize=(4.8, 4))
im = ax.contourf(G1, G2, P1, levels=np.linspace(0, 1, 11), cmap="RdBu_r")
ax.contour(G1, G2, P1, levels=[0.5], colors="k", linewidths=1)
ax.scatter(corners[:, 0], corners[:, 1], c=["tab:blue" if t == 0 else "tab:red" for t in xor_target],
           s=90, edgecolors="k", zorder=3)
plt.colorbar(im, ax=ax, label="p(class 1)")
ax.set(xlabel="x1", ylabel="x2", title="trained 2-8-2 network (script's weights)")
plt.show()
print("p(class 1) at the corners:", np.round(nn.softmax(np.maximum(0, corners @ nn.W1 + nn.b1) @ nn.W2 + nn.b2)[:, 1], 3))

# %% [markdown]
# **What to notice.** All four corners are classified correctly, and the black line (p = 0.5) bends because of the ReLUs. Between and beyond the corners the network's choices were never trained: the four corners are the whole XOR domain, so nothing here measures generalisation.

# %% [markdown]
# ## Try it
#
# Cover the answer cell, predict, then run it.
#
# **Try 1 (§3.1).** Keep `w = [0.5, 1]`, `b = 0.25`. Change the input to `[2, -2]`. Then go back to `[2, -1]` and change only the second weight to `0.25`. Which change moves `z` more?

# %%
for label_, xx, ww in [("input [2,-2]", [2.0, -2.0], [0.5, 1.0]), ("weight2 = 0.25", [2.0, -1.0], [0.5, 0.25])]:
    print(label_, "-> (z, a) =", ex.neuron(xx, ww, 0.25))

# %% [markdown]
# **Try 2 (§3.4 practice).** Use input `[-2, 3]` with the §3.3 layer and the output weights of Step 4. Compute the hidden scores, activations and output. Then remove the hidden ReLU.

# %%
xp = np.array([[-2.0, 3.0]])
zp = ex.affine(xp, W, bvec)
print("hidden scores", zp, "-> ReLU", ex.relu(zp))
print("output with ReLU", ex.affine(ex.relu(zp), W2, b2).ravel(), " without ReLU", ex.affine(zp, W2, b2).ravel())

# %% [markdown]
# **Try 3 (§3.4).** Evaluate the explicit XOR network at the real-valued inputs `[0.25, 0.75]` and `[2, 0]`. Are these outputs probabilities? Which inputs did the truth table test?

# %%
real_x = np.array([[0.25, 0.75], [2.0, 0.0]])
print("features", ex.xor_features(real_x).tolist(), "-> y", ex.xor_features(real_x).sum(axis=1).tolist())
print("y can exceed 1, so it is not a probability; the truth table tested only the four binary corners.")

# %% [markdown]
# **Try 4 (§3.8).** In the tiny network, set `w1 = -0.5` (so `z < 0`). Predict which gradients become zero, then run.

# %%
x_s, t_s = 2.0, 3.0
z_ = -0.5 * x_s + 0.0
pt_ = {k: torch.tensor(v, dtype=torch.float64, requires_grad=True) for k, v in dict(w1=-0.5, b1=0.0, w2=1.5, b2=0.0).items()}
((pt_["w2"] * torch.relu(pt_["w1"] * x_s + pt_["b1"]) + pt_["b2"] - t_s) ** 2).backward()
print(f"z = {z_:g} (ReLU off); gradients:", {k: v.grad.item() for k, v in pt_.items()})
print("w1, b1 and w2 get zero gradient: no signal passes back through an off ReLU, and h = 0 multiplies w2's gradient.")

# %% [markdown]
# **Try 5 (training).** In the "train with the traced lines" cell, change `seed` to 1, 2 and 3 (or set `Hn` smaller, for example 2, in the forward-pass cell). Predict: does every seed still reach a tiny loss? The cell below runs three seeds with the script's settings and prints each final loss and prediction.

# %%
for s_ in (1, 2, 3):
    r_ = np.random.default_rng(s_)
    A1 = r_.normal(0, 1, (2, Hn)); c1 = np.zeros(Hn); A2 = r_.normal(0, 1, (Hn, 2)); c2 = np.zeros(2)
    for _ in range(2001):
        zz = Xn @ A1 + c1; hh = np.maximum(0, zz); pp = nn.softmax(hh @ A2 + c2)
        dl = pp.copy(); dl[np.arange(N), yn] -= 1; dl /= N
        dz = (dl @ A2.T) * (zz > 0)
        A2 -= lr * (hh.T @ dl); c2 -= lr * dl.sum(0); A1 -= lr * (Xn.T @ dz); c1 -= lr * dz.sum(0)
    print(f"seed {s_}: final loss {-np.log(pp[np.arange(N), yn]).mean():.5f}, predictions {pp.argmax(1)} (targets {yn})")

# %% [markdown]
# **What to notice.** Read each seed's final loss and predictions. Whatever they show, three seeds are three observations of one training procedure on four points; they show what this setup did, not what every network does.
