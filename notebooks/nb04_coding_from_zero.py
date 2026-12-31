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
# # Notebook 4: Coding from zero: arrays, tensors, autograd and one training loop
#
# Companion to [Chapter 4: Coding from zero: terminal, Python, NumPy, PyTorch](../tutorial/04_coding_from_zero.md).
# The code comes from the chapter's scripts, imported (not copied): `code/04_python_execution.py` (functions, aliasing, classes), `code/04_head_layout.py` (reshape and transpose addresses), `code/04_model_calls.py` (`TinyNet` construction and call trace) and `code/00_neural_net_torch.py` (the XOR training loop).
#
# **What you can tinker with**
# - Python: arguments, defaults, a list passed into a function, an object that stores state (§4.3)
# - NumPy: an array `a`, indexing, `*` versus `@`, the `axis` of a sum, and broadcasting with shapes you choose (§4.4)
# - the head split: reshape plus transpose versus the wrong reshape, checked address by address (§4.4)
# - tensors, dtypes and strides (§4.5)
# - autograd on one tiny expression, with the computation graph printed (§4.6)
# - `nn.Linear` and `nn.Embedding` shapes, parameter counts, and `TinyNet`'s call order (§4.7)
# - the XOR training loop, its first step traced parameter by parameter, then the whole run (§4.8)
#
# **How to use it.** Read the text cell, write your prediction, run the code cell (`Shift+Enter`), read "What to notice". Change a value marked `# <- edit me` and re-run.
#
# **Run time:** about 5 seconds on a laptop CPU. Everything stays on the CPU: the largest model here has 42 parameters.
#
# The chapter's 🧠 question and 🔬 experiment are about what `.backward()` does to `.grad` when it is called twice. This notebook does not run that measurement; do it from the terminal after you have written your prediction.

# %% [markdown]
# ## Step 0: load the chapter's scripts
#
# **Say it aloud:** "load each chapter script as a module; importing them runs nothing heavy."

# %%
import sys
sys.path.insert(0, ".")

import matplotlib.pyplot as plt
import numpy as np
import torch
from torch import nn
from nbhelpers import load_module
# %matplotlib inline

pyx = load_module("04_python_execution.py")     # scale, append_then_rebind, Counter
heads_mod = load_module("04_head_layout.py")     # check_membership, main
calls = load_module("04_model_calls.py")         # TinyNet, set_example_weights, trace
print("torch", torch.__version__, "| numpy", np.__version__, "| device: cpu")

# %% [markdown]
# **What to notice.** Nothing printed except versions: these three scripts keep their work inside functions, so importing them only defines things. (Step 8 imports a fourth script that does run at import, on purpose.)

# %% [markdown]
# ## Step 1 (§4.3): a function call, a default argument, and a returned value
#
# `pyx.scale(x, factor=2)` multiplies and returns. Inside the function, `x` and `product` are **local** names: they exist only during the call.
#
# **Say it aloud:** "call scale with x plus one and factor ten; the caller's x does not change."
#
# **Predict first:** with `x = 3`, what does `scale(x + 1, factor=10)` return, and what is `scale(x)` (the default factor)?

# %%
x = 3                                # <- edit me
result = pyx.scale(x + 1, factor=10)
print("caller's x:", x, "| scale(x + 1, factor=10) =", result, "| scale(x) with the default factor =", pyx.scale(x))

# %% [markdown]
# **What to notice.** `x` is still the same number after the call. A function hands back a value with `return`; it does not change the caller's names.

# %% [markdown]
# ### A list passed into a function: one object, two names
#
# `append_then_rebind(items)` appends `9` to the list it received, then points its local name at a brand-new list `[0]` and returns that.
#
# **Say it aloud:** "append changes the shared object; rebinding a local name changes nothing outside."
#
# **Predict first:** after the call, what is the caller's `values`, and what is `returned`?

# %%
values = [1, 2]                      # <- edit me
returned = pyx.append_then_rebind(values)
print("caller's values:", values, "| returned:", returned, "| same object:", values is returned)

# %% [markdown]
# **What to notice.** The caller's list grew (the append acted on the shared object). The rebinding did not reach the caller. PyTorch tensors behave the same way: an in-place operation (names ending in `_`, such as `add_`) changes the shared tensor.

# %% [markdown]
# ### A class stores state between calls
#
# `Counter(start)` stores `self.value`. Each `add(n)` updates it. Every `nn.Module` is a class like this: its weights are stored attributes.
#
# **Say it aloud:** "the object remembers self.value between calls; a local variable is forgotten."
#
# **Predict first:** `c = Counter(5)`, then `c.add(3)`, then `c.add(-2)`. What does each call return, and what is `c.value` at the end? Does a second counter change?

# %%
c = pyx.Counter(5)                   # <- edit me
other = pyx.Counter(100)
first, second = c.add(3), c.add(-2)
print("returns:", first, second, "| stored:", c.value, other.value, "| local 'updated' stored on c:", hasattr(c, "updated"))

# %% [markdown]
# **What to notice.** Each object has its own `value`. The local name `updated` inside `add` was never stored on the object.

# %% [markdown]
# ## Step 2 (§4.4): an array has a shape; indexing selects by position
#
# **Say it aloud:** "a dot shape is two comma three: two rows, three columns."
#
# **Predict first:** what are `a[0]`, `a[1, 2]`, `a[:, 1]`, `a[-1]` and `a[:, ::2]`?

# %%
a = np.array([[1, 2, 3],
              [4, 5, 6]])            # <- edit me
print("a.shape =", a.shape, "| a.ndim =", a.ndim, "| a.dtype =", a.dtype)
for expr in ["a[0]", "a[1, 2]", "a[:, 1]", "a[-1]", "a[:, ::2]"]:
    print(f"{expr:10} -> {eval(expr).tolist()}")

# %% [markdown]
# **What to notice.** `:` means "every index on this axis". `::2` means "every second index". Negative indices count from the end.

# %% [markdown]
# ### `*` is element by element; `@` is matrix multiplication
#
# **Say it aloud:** "star multiplies matching entries; at-sign multiplies matrices."
#
# **Predict first:** what shape is `a @ a.T`? What happens with `a @ a`?

# %%
print("a * 10 =\n", a * 10)
print("a * a (element-wise) =\n", a * a)
print("a @ a.T, shape", (a @ a.T).shape, "=\n", a @ a.T)
try:
    a @ a
except ValueError:
    print(f"a @ a fails (ValueError): {a.shape} @ {a.shape} has inner sizes {a.shape[1]} and {a.shape[0]}, which differ")

# %% [markdown]
# **What to notice.** `a @ a.T` is (2,3) @ (3,2) → (2,2). `a @ a` fails because the inner sizes (3 and 2) differ. Mixing up `*` and `@` gives a wrong answer silently when the shapes happen to fit.

# %% [markdown]
# ### `axis` says which dimension is collapsed
#
# **Say it aloud:** "sum over axis zero collapses the rows, leaving one number per column."
#
# **Predict first:** what are `a.sum()`, `a.sum(axis=0)`, `a.sum(axis=1)` and the shape of `a.sum(axis=1, keepdims=True)`?

# %%
print("a.sum()          =", a.sum())
print("a.sum(axis=0)    =", a.sum(axis=0), "  (one per column)")
print("a.sum(axis=1)    =", a.sum(axis=1), "  (one per row)")
print("keepdims shape   =", a.sum(axis=1, keepdims=True).shape)

# %% [markdown]
# **What to notice.** The axis you name disappears from the shape (or becomes size 1 with `keepdims=True`). Softmax over each row normalises along `axis=-1`, the last axis.

# %% [markdown]
# ### Broadcasting: compare shapes from the right
#
# Two dimensions are compatible if they are equal or one of them is 1 (a missing dimension counts as 1). The size-1 dimension is stretched.
#
# **Say it aloud:** "a two-by-three plus a length-three adds the row to every row."
#
# **Predict first:** what do `a + [100, 200, 300]` and `a + [[10], [20]]` give? What happens with a length-2 vector?

# %%
row = np.array([100, 200, 300])      # <- edit me: shape (3,)
col = np.array([[10], [20]])         # <- edit me: shape (2, 1)
print(f"a {a.shape} + row {row.shape} =\n", a + row)
print(f"a {a.shape} + col {col.shape} =\n", a + col)
try:
    a + np.array([1, 2])
except ValueError as err:
    print("a (2,3) + (2,) fails:", str(err).split("with")[0].strip())

# %% [markdown]
# **What to notice.** A bias vector of shape `(m,)` adds to every row of a `(B, m)` batch this way, with no copies written by you. The `(2,)` vector fails because, compared from the right, 3 and 2 differ and neither is 1.

# %% [markdown]
# ## Step 3 (§4.4): split features into heads without mixing up addresses
#
# Give every value an address `(batch, token, feature)`. Splitting the feature axis into heads is a reshape followed by a transpose. A single reshape to the same final shape puts the wrong values in each head, and a shape check cannot see it. `heads_mod.check_membership` checks the rule `heads[b, h, t, d] == x[b, t, h*Dk + d]` for every value.
#
# **Say it aloud:** "reshape splits the feature axis; transpose moves the head axis in front of the token axis."
#
# **Predict first** (the chapter's question): what are `heads[1, 1, 0, 0]` and `wrong[1, 1, 0, 0]`?

# %%
B, T, D, Hh = 2, 3, 4, 2             # <- edit me (D must be divisible by Hh)
Dk = D // Hh
x = np.arange(B * T * D).reshape(B, T, D)
heads = x.reshape(B, T, Hh, Dk).transpose(0, 2, 1, 3)    # (B, H, T, Dk)
wrong = x.reshape(B, Hh, T, Dk)                          # same shape, wrong addresses
print("x[0] (tokens of example 0):", x[0].tolist())
print("heads[0, 0]:", heads[0, 0].tolist(), "\nheads[0, 1]:", heads[0, 1].tolist())
print("wrong[0, 0]:", wrong[0, 0].tolist())
print("shapes equal:", heads.shape == wrong.shape)
for name, arr in [("heads", heads), ("wrong", wrong)]:
    try:
        heads_mod.check_membership(x, arr)
        print(f"check_membership(x, {name}): passed")
    except AssertionError:
        print(f"check_membership(x, {name}): FAILED (some value sits at the wrong address)")
if (B, T, D, Hh) == (2, 3, 4, 2):
    print("heads[1, 1, 0, 0] =", heads[1, 1, 0, 0], "| wrong[1, 1, 0, 0] =", wrong[1, 1, 0, 0])

# %% [markdown]
# **What to notice.** Both arrays have the same shape, but only the reshape-then-transpose version keeps each token's features together inside each head. Check addresses, not only shapes.

# %% [markdown]
# ## Step 4 (§4.5): tensors, dtypes and strides
#
# A tensor is a NumPy-like array that can live on a GPU and track gradients. A **stride** says how many stored elements you skip when one axis index grows by 1. `transpose` swaps strides and shares storage; it does not move data.
#
# **Say it aloud:** "transpose returns a view with swapped strides over the same storage."
#
# **Predict first:** what dtype does `torch.tensor([5, 9, 2])` get? What are the strides of `torch.arange(24).view(2, 3, 4)`?

# %%
t = torch.tensor([[1., 2.], [3., 4.]])
ids = torch.tensor([5, 9, 2])
print("t.shape", tuple(t.shape), "t.dtype", t.dtype, "| ids.dtype", ids.dtype)
tx = torch.arange(24).view(2, 3, 4)
th = tx.view(2, 3, 2, 2).transpose(1, 2)
print("tx strides", tx.stride(), "| head-first strides", th.stride())
print("same storage:", th.untyped_storage().data_ptr() == tx.untyped_storage().data_ptr(),
      "| contiguous:", th.is_contiguous())
try:
    th.view(2, 3, 4)
except RuntimeError:
    print("th.view(2, 3, 4): rejected (incompatible strides); undo the transpose first")
print("round trip equal:", torch.equal(th.transpose(1, 2).contiguous().view(2, 3, 4), tx))

# %% [markdown]
# **What to notice.** Integer tensors default to `int64` (what an embedding lookup needs); decimals default to `float32`. The head-first tensor shares memory with the original but is not contiguous, so `view` refuses to merge its axes.

# %% [markdown]
# ### Masked softmax in PyTorch
#
# `masked_fill(~m, -inf)` puts minus infinity where the mask is False; softmax then gives those positions exactly zero weight.
#
# **Say it aloud:** "fill the forbidden scores with minus infinity, then softmax along the last dimension."
#
# **Predict first:** what is row 1's result when only its first entry is allowed?

# %%
s = torch.tensor([[1., 2., 3.], [1., 1., 1.]])                    # <- edit me
m = torch.tensor([[True, True, False], [True, False, False]])     # <- edit me
print(s.masked_fill(~m, float("-inf")).softmax(dim=-1))

# %% [markdown]
# **What to notice.** Each row still sums to 1 and the masked entries are exactly 0. This is the decoder's "no peeking" mask from Chapter 6.

# %% [markdown]
# ## Step 5 (§4.6): autograd on one tiny expression
#
# This is the Chapter 3.8 network again. Tensors created with `requires_grad=True` are **leaves**: PyTorch records every operation on them in a **computation graph**, and `loss.backward()` walks that graph backward applying the chain rule.
#
# **Say it aloud:** "mark the parameters with requires-grad, compute the loss, call backward, read dot-grad."
#
# **Predict first:** Chapter 3 computed these four gradients by hand. What should `w1.grad`, `b1.grad`, `w2.grad`, `b2.grad` be?

# %%
x_val, t_val = 2.0, 3.0                                  # <- edit me
w1 = torch.tensor(0.5, requires_grad=True)               # <- edit me
b1 = torch.tensor(0.0, requires_grad=True)
w2 = torch.tensor(1.5, requires_grad=True)
b2 = torch.tensor(0.0, requires_grad=True)

z = w1 * x_val + b1
h = torch.relu(z)
y_hat = w2 * h + b2
loss = (y_hat - t_val) ** 2
print("z =", z.item(), "| h =", h.item(), "| y_hat =", y_hat.item(), "| loss =", loss.item())
print("loss.grad_fn:", type(loss.grad_fn).__name__)

# walk the recorded graph from the loss back to the leaves
node, depth = loss.grad_fn, 0
while node is not None and depth < 6:
    print("  " * depth + "<-", type(node).__name__)
    nxt = [n for n, _ in node.next_functions if n is not None and type(n).__name__ != "AccumulateGrad"]
    node, depth = (nxt[0] if nxt else None), depth + 1

loss.backward()
print("\ngrads: w1", w1.grad.item(), "| b1", b1.grad.item(), "| w2", w2.grad.item(), "| b2", b2.grad.item())

# %% [markdown]
# **What to notice.** The printed chain (`PowBackward0 ← SubBackward0 ← AddBackward0 ← MulBackward0 ← ReluBackward0 ← …`) is the forward pass read backwards: exactly the order of Chapter 3's seven hand steps. The gradients equal the hand calculation.

# %% [markdown]
# ### No graph under `torch.no_grad()`
#
# Evaluation does not need gradients. Inside `torch.no_grad()` PyTorch records nothing, which saves memory and time.
#
# **Say it aloud:** "inside no-grad, results have no grad-fn."
#
# **Predict first:** what is `requires_grad` of a result computed inside `no_grad`?

# %%
with torch.no_grad():
    y_eval = w2 * torch.relu(w1 * x_val + b1) + b2
print("inside no_grad: requires_grad =", y_eval.requires_grad, "| grad_fn =", y_eval.grad_fn)
print("outside:        requires_grad =", (w2 * 1.0).requires_grad)

# %% [markdown]
# **What to notice.** No `grad_fn`, so `.backward()` on it would fail. Use `no_grad` for evaluation and generation.

# %% [markdown]
# ## Step 6 (§4.7): `nn.Linear` and `nn.Embedding`
#
# `nn.Linear(n, m)` holds `weight` of shape (m, n) and `bias` of shape (m,), and computes `x @ weight.T + bias` on the **last** axis only. `nn.Embedding(V, d)` is a lookup table: integer IDs in, `d`-wide rows out.
#
# **Say it aloud:** "Linear acts on the last dimension and keeps every leading dimension."
#
# **Predict first:** what are the output shapes for `nn.Linear(3, 2)` on a (7, 5, 3) input, and `nn.Embedding(10, 4)` on IDs of shape (2, 3)? How many parameters does `nn.Linear(512, 2048)` have?

# %%
torch.manual_seed(0)
n_in, n_out = 3, 2                                   # <- edit me
lin = nn.Linear(n_in, n_out)
print("weight", tuple(lin.weight.shape), "bias", tuple(lin.bias.shape))
xin = torch.randn(7, 5, n_in)                        # <- edit me: any leading shape
print("input", tuple(xin.shape), "-> output", tuple(lin(xin).shape))
print("x @ W.T + b equals lin(x):", torch.allclose(xin @ lin.weight.T + lin.bias, lin(xin)))
emb = nn.Embedding(10, 4)
ids2 = torch.tensor([[1, 2, 3], [4, 5, 6]])
print("Embedding(10, 4) on ids", tuple(ids2.shape), "->", tuple(emb(ids2).shape),
      "| row for id 1 equals emb.weight[1]:", torch.equal(emb(ids2)[0, 0], emb.weight[1]))
big = nn.Linear(512, 2048)
print("nn.Linear(512, 2048) parameters:", sum(p.numel() for p in big.parameters()), "= 512*2048 + 2048 =", 512 * 2048 + 2048)

# %% [markdown]
# **What to notice.** One `nn.Linear` applies the same weights to every position of every sequence: that is "position-wise" in the paper's feed-forward network.

# %% [markdown]
# ### `TinyNet`: construction stores layers, a call runs them
#
# `calls.trace()` builds a hidden-width-2 `TinyNet` with hand-set weights, attaches hooks that log when each module is entered and left, runs it on two inputs, and checks that calling it changed no weights.
#
# **Say it aloud:** "constructing the model stores the layers once; calling the model runs forward with those layers."
#
# **Predict first:** in what order are `TinyNet`, the first `Linear` and the second `Linear` entered and left?

# %%
calls.trace()

# %% [markdown]
# **What to notice.** The model is entered first and left last; the two layers run inside it, in order. Calling the model twice on the same input gives the same output, and the stored weights are unchanged: a forward call does not learn.

# %% [markdown]
# ## Step 7 (§4.8): the training loop, first step traced
#
# The loop has four lines that matter: forward (`logits = model(X)`), loss, backward (`loss.backward()` after `optimizer.zero_grad()`), update (`optimizer.step()`). Plain SGD's update is `parameter -= lr * parameter.grad` for every parameter.
#
# The cell builds the same `TinyNet` the script builds (seed 0, hidden width 8), runs **one** step, and checks the SGD rule by hand on every parameter.
#
# **Say it aloud:** "forward, loss, zero the gradients, backward, step."
#
# **Predict first:** the starting weights are random. What loss do you expect for two classes when the network is guessing (hint: `-ln 0.5`)?

# %%
seed, lr = 0, 0.5                                    # <- edit me (the script uses 0 and 0.5)
torch.manual_seed(seed)
X = torch.tensor([[0., 0.], [0., 1.], [1., 0.], [1., 1.]])
y = torch.tensor([0, 1, 1, 0])
model = calls.TinyNet(hidden=8)
optimizer = torch.optim.SGD(model.parameters(), lr=lr)
loss_fn = nn.CrossEntropyLoss()

logits = model(X)                                    # 1. forward
loss = loss_fn(logits, y)                            # 2. loss
optimizer.zero_grad()
loss.backward()                                      # 3. backward
before = {k: v.detach().clone() for k, v in model.named_parameters()}
grads = {k: v.grad.detach().clone() for k, v in model.named_parameters()}
optimizer.step()                                     # 4. update

print("logits shape", tuple(logits.shape), "| loss", round(loss.item(), 4), "| -ln 0.5 =", round(float(-np.log(0.5)), 4))
print("predictions", logits.argmax(1).tolist(), "targets", y.tolist())
print("\nparameter         shape     |grad| mean   SGD rule holds")
for k, v in model.named_parameters():
    ok = torch.allclose(v.detach(), before[k] - lr * grads[k])
    print(f"{k:16} {str(tuple(v.shape)):9} {grads[k].abs().mean().item():.5f}       {ok}")

# %% [markdown]
# **What to notice.** Every parameter moved by exactly `-lr * grad`. The optimizer is not magic: it is that one line, applied to every tensor that `model.parameters()` returned.

# %% [markdown]
# ### Run the chapter's script and compare
#
# Importing `code/00_neural_net_torch.py` runs it as the terminal command does: 1,001 steps, a log line every 250 steps. Then the cell continues our model from step 1 to step 1,000 and checks that it ends with exactly the script's weights.
#
# **Say it aloud:** "same seed, same loop, same weights."
#
# **Predict first:** at which logged step will the predictions first equal the targets `[0, 1, 1, 0]`?

# %%
script = load_module("00_neural_net_torch.py")       # runs the script: prints its log
losses = [loss.item()]
for step in range(1, 1001):
    logits = model(X); loss = loss_fn(logits, y)
    optimizer.zero_grad(); loss.backward(); optimizer.step()
    losses.append(loss.item())
same = all(torch.equal(a_, b_) for a_, b_ in zip(model.parameters(), script.model.parameters()))
print("\nour model's weights == script's weights after 1,001 steps:", same if seed == 0 and lr == 0.5 else "(different settings)")
print(f"loss: step 0 {losses[0]:.4f}, step 250 {losses[250]:.4f}, step 1000 {losses[1000]:.4f}")

fig, ax = plt.subplots(figsize=(5, 3))
ax.semilogy(losses); ax.set(xlabel="step", ylabel="loss (log scale)", title="TinyNet on XOR, SGD lr = 0.5")
ax.grid(alpha=0.3); plt.show()

# %% [markdown]
# **What to notice.** The script's log and our loop agree, and the weights match exactly: the traced step above is the script's step. Compare the logged lines with the chapter's §4.8 transcript.

# %% [markdown]
# ## Try it
#
# Cover the answer cell, predict, then run it.
#
# **Try 1 (§4.3).** What do `scale(-2 + 1, factor=3)` and `scale(-2)` return? With `values = []`, what are `values` and `returned` after `append_then_rebind(values)`?

# %%
print(pyx.scale(-2 + 1, factor=3), pyx.scale(-2))
v_ = []
r_ = pyx.append_then_rebind(v_)
print("values after the call:", v_, "| returned:", r_)

# %% [markdown]
# **Try 2 (§4.4, broadcasting).** What are the shapes of `np.ones((4, 1, 3)) + np.ones((5, 1))` and `np.ones((2, 3)) + np.ones((3, 2))`?

# %%
print((np.ones((4, 1, 3)) + np.ones((5, 1))).shape)
try:
    np.ones((2, 3)) + np.ones((3, 2))
except ValueError:
    print("(2,3) + (3,2): incompatible (3 vs 2 on the last axis, neither is 1)")

# %% [markdown]
# **Try 3 (§4.6).** In the autograd cell set `w1 = -0.5` so that `z < 0`. Which gradients become 0? (Answer below, computed.)

# %%
w1n = torch.tensor(-0.5, requires_grad=True); b1n = torch.tensor(0.0, requires_grad=True)
w2n = torch.tensor(1.5, requires_grad=True); b2n = torch.tensor(0.0, requires_grad=True)
((w2n * torch.relu(w1n * 2.0 + b1n) + b2n - 3.0) ** 2).backward()
print({k: v.grad.item() for k, v in dict(w1=w1n, b1=b1n, w2=w2n, b2=b2n).items()})

# %% [markdown]
# **Try 4 (§4.7).** Run `calls.solutions()`: it changes the input, adds to the output bias, builds a width-3 net, and feeds a wrong feature width. Predict which call raises an error.

# %%
calls.solutions()

# %% [markdown]
# **Try 5 (§4.8).** Change `lr` in the first-step cell to `0.05` and re-run both training cells. Predict: will step 250 still show the right predictions? The cell below runs that setting directly.

# %%
torch.manual_seed(0)
m5 = calls.TinyNet(hidden=8); opt5 = torch.optim.SGD(m5.parameters(), lr=0.05)
for step in range(1001):
    lg = m5(X); ls = loss_fn(lg, y); opt5.zero_grad(); ls.backward(); opt5.step()
    if step % 250 == 0:
        print(f"lr 0.05 step {step:4d}  loss {ls.item():.4f}  pred {lg.argmax(1).tolist()}")

# %% [markdown]
# **What to notice.** Read the log against the lr = 0.5 run above. A smaller step size changes how fast the loss falls; it is one run with one seed, so it shows this setup's behaviour, not a general law.
