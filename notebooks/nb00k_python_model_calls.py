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
# # Notebook CS bridge: from a Python call to `model(X)`, one step at a time
#
# Companion to [Python execution to PyTorch model calls](../tutorial/00_cs_foundations_python_model_calls.md).
# The code comes from the lesson's two scripts, imported here and not copied:
# `code/04_python_execution.py` (as `pe`: `scale`, `append_then_rebind`, `Counter`) and
# `code/04_model_calls.py` (as `mc`: `TinyNet`, `set_example_weights`, `snapshot`, `trace`, `solutions`).
#
# The lesson teaches one distinction: **a definition describes work; a call performs work with particular objects**.
# This notebook lets you watch that happen. A small tracer prints, line by line, which names exist inside a call and
# what they refer to, so the lesson's "caller sheet" and "call sheet" become something you can read on the screen.
#
# **What you can tinker with** (look for `# <- edit me`)
# - the caller's `x` and the `factor` of the `scale` call (B.1)
# - the starting list of the rebinding-versus-mutation example (B.2)
# - the start values and the amounts added to two `Counter` instances (B.3)
# - the hidden width of a `TinyNet` and therefore the shape of every parameter (B.4)
# - the input batch `X` of the hand-weighted model, with the arithmetic of every row written out (B.5)
# - a changed input, and a deliberate change of one bias (B.5, B.6)
#
# **Run time:** about 3 seconds on a laptop CPU. No network, no GPU, nothing written to disk.
#
# **How to read this notebook.** Before each code cell a text cell says what the cell does, gives a *Say it aloud*
# line (the key expression in words you could speak) and a *Predict first* prompt. Write your prediction down, then
# run the cell. After it, *What to notice* points at the result. The statements in *What to notice* describe the
# default values; when you edit a value, the printed numbers are the truth.

# %% [markdown]
# ## 0. Setup: import the lesson's two scripts and build a small tracer
#
# The scripts' file names start with a digit, and `import 04_python_execution` is not legal Python. The helper
# `load_module` (from `nbhelpers.py`, next to this notebook) imports a file from `code/` by its file name.
#
# The cell also defines `watch(function, *args)`. It runs the function once and prints one row for every line that
# is about to run inside it, with the function's **local names** at that moment. It uses `sys.settrace`, the hook
# Python debuggers are built on. It only reads; it never changes a value.
#
# **Say it aloud:** "`pe = load_module('04_python_execution.py')` binds the name `pe` to the module object; I reach
# its functions as `pe.scale`."
#
# **Predict first:** importing a module runs its top-level statements. The scripts are full of `def` and `class`
# statements. Will importing them print anything?

# %%
import inspect
import io
import os
import sys
import time
from contextlib import redirect_stdout

sys.path.insert(0, ".")
from nbhelpers import CODE, load_module

import matplotlib.pyplot as plt
import torch
from torch import nn

# %matplotlib inline
torch.set_num_threads(4)
T_START = time.perf_counter()

pe = load_module("04_python_execution.py", "python_execution")
mc = load_module("04_model_calls.py", "model_calls")


def watch(function, *args, **kwargs):
    """Run function(*args, **kwargs); print its local names before each of its lines and at its return."""
    code = function.__code__
    source, first = inspect.getsourcelines(function)
    rows = []

    def describe(value):
        if type(value).__repr__ is object.__repr__:       # an instance with no text form of its own:
            return f"<{type(value).__name__} with attributes {vars(value)}>"   # show its attributes instead
        return repr(value)

    def show(local_names):
        return ", ".join(f"{name} = {describe(value)}" for name, value in local_names.items()) or "(no local names yet)"

    def tracer(frame, event, arg):
        if frame.f_code is not code:
            return None                                   # some other function: do not trace inside it
        if event == "line":
            rows.append((source[frame.f_lineno - first].strip(), show(frame.f_locals)))
        elif event == "return":
            rows.append((f"(return {arg!r})", show(frame.f_locals)))
        return tracer

    previous = sys.gettrace()
    sys.settrace(tracer)
    try:
        result = function(*args, **kwargs)
    finally:
        sys.settrace(previous)
    width = max(len(line) for line, _ in rows)
    print(f"{'about to run':<{width}} | local names inside this call")
    for line, local_names in rows:
        print(f"{line:<{width}} | {local_names}")
    return result


print("imported:", os.path.relpath(pe.__file__, CODE.parent), "and", os.path.relpath(mc.__file__, CODE.parent))
print("names defined by the first script :", [n for n in vars(pe) if not n.startswith("_") and n != "argparse"])
print("names defined by the second script:", [n for n in vars(mc) if not n.startswith("_") and n not in ("argparse", "torch", "nn")])

# %% [markdown]
# **What to notice.** Nothing from the scripts was printed. A `def` statement creates a function object and binds a
# name to it; it does not run the indented body. Each script calls its `main()` only under
# `if __name__ == "__main__":`, which is false when the file is imported.

# %% [markdown]
# ## B.1 A `def` makes an object; a call runs it
#
# First look at the function *before* calling it. `pe.scale` is an object like any other: it has a type, a name, a
# tuple of parameter names and a tuple of default values. `inspect.getsource` shows the text it was made from.
#
# **Say it aloud:** "`scale` is a name bound to a function object. `scale(...)` with parentheses is a call."
#
# **Predict first:** the definition is `def scale(x, factor=2)`. Which names does the function own, and what is the
# default of `factor`?

# %%
print(inspect.getsource(pe.scale))
print("type          :", type(pe.scale).__name__)
print("parameters    :", pe.scale.__code__.co_varnames[:pe.scale.__code__.co_argcount])
print("all local names the body uses:", pe.scale.__code__.co_varnames)
print("default values:", pe.scale.__defaults__, "(for the last parameter, factor)")
print("has the body run yet? There is no 'product' anywhere:", not hasattr(pe.scale, "product"))

# %% [markdown]
# **What to notice.** A **parameter** is a name in the definition (`x`, `factor`). `product` is a third local name
# that will exist only while a call runs. No number has been multiplied yet.

# %% [markdown]
# ### B.1b Watch one call: `result = scale(x + 1, factor=10)`
#
# Python does three things, in this order: it **evaluates the argument expressions** in the caller (`x + 1`), it
# **binds the parameters** in a fresh local context, and it **runs the body** until `return`. The tracer prints the
# local names before each line of the body.
#
# **Say it aloud:** "evaluate x plus one, call scale with that value and factor ten, then bind result to the
# returned value."
#
# **Predict first:** the caller's `x` is 3. Inside the call, what is `x`? What is `result`? After the call, what is
# the caller's `x`?

# %%
x = 3                                            # <- edit me: the caller's x
FACTOR = 10                                      # <- edit me

argument = x + 1                                 # step 1: the caller evaluates the argument expression
print("the caller evaluates x + 1 =", argument, "(this does not assign to x)\n")
result = watch(pe.scale, argument, factor=FACTOR)   # steps 2 and 3: bind parameters, run the body
print("\ncaller:", x, result)

# %% [markdown]
# **What to notice.** Inside the call a name spelled `x` refers to the argument's value, not to the caller's `x`.
# The two names live on different "sheets". `product` appears only after its line has run. When the call returns,
# its sheet is gone, and the caller's `x` is what it was. With the default values this is the lesson's first
# printed line, `caller: 3 40`.

# %% [markdown]
# ### B.1c The default value
#
# `scale(x)` supplies one argument. The parameter `factor` then takes its default.
#
# **Say it aloud:** "call scale with x; factor is not supplied, so it is two."
#
# **Predict first:** what does `scale(x)` return for your `x`?

# %%
default_result = watch(pe.scale, x)
print("\ndefault:", default_result)

buffer = io.StringIO()
with redirect_stdout(buffer):
    pe.function_example()                        # the lesson's own example, exactly as `... 04_python_execution.py function`
print("\nthe lesson's script prints:\n" + buffer.getvalue())

# %% [markdown]
# **What to notice.** This is a second, separate call with its own fresh local names. Nothing was left over from the
# first call. The last two lines are the output of the lesson's command
# `code/04_python_execution.py function`; they use the lesson's fixed `x = 3`.

# %% [markdown]
# ## B.2 Rebinding a name is not the same as changing an object
#
# Passing an argument does **not** copy it. The parameter `items` and the caller's `values` are two names for one
# list. `items.append(9)` **mutates** that list (changes its contents). `items = [0]` **rebinds** the local name to
# a new list and leaves the first list alone. `id(obj)` is a number that identifies an object while it lives; two
# names refer to the same object exactly when their ids are equal, which is what `is` tests.
#
# **Say it aloud:** "`items.append(9)` changes the list that both names refer to. `items = [0]` makes the local name
# refer to a different list."
#
# **Predict first:** after `returned = append_then_rebind(values)`: what is `values`? What is `returned`? Is
# `values is returned` true?

# %%
values = [1, 2]                                  # <- edit me: try []

print(inspect.getsource(pe.append_then_rebind))
id_before = id(values)
returned = watch(pe.append_then_rebind, values)
print("\ncaller list  :", values)
print("returned list:", returned)
print("same object  :", values is returned)
print("the caller's list is still the object it was before the call:", id(values) == id_before)
print("the returned list is a different object:", id(returned) != id_before)

# %% [markdown]
# **What to notice.** Read the trace: after the `append` line the local `items` already shows the extra element,
# and so does the caller's list, because they are one object. After `items = [0]` only the local name moved. With
# the default list this is the lesson's output: `[1, 2, 9]`, `[0]`, `False`.
#
# The same holds for tensors: a function that receives a tensor can change it in place. Always read what a function
# does to its inputs before you assume it left them alone.

# %% [markdown]
# ## B.3 A class, an instance, an attribute, a method
#
# `class Counter:` creates the class. `Counter(5)` creates one **instance** and calls `__init__` on it, which
# stores `start` in the **attribute** `value`. `vars(c)` shows the attributes an instance holds: its persistent
# sheet.
#
# **Say it aloud:** "`c = Counter(5)` constructs an instance; inside `__init__`, `self` is that new instance and
# `self.value = start` stores five on it."
#
# **Predict first:** after `c = Counter(5)` and `other = Counter(100)`, what does `vars(c)` print? Do the two
# instances share anything?

# %%
START, OTHER_START = 5, 100                      # <- edit me

print(inspect.getsource(pe.Counter))
c = pe.Counter(START)
other = pe.Counter(OTHER_START)
print("vars(c)    :", vars(c))
print("vars(other):", vars(other))
print("same class :", type(c) is type(other), "  same object:", c is other)

# %% [markdown]
# **What to notice.** Each instance has its own `value`. The class is shared (it holds the method definitions); the
# state is not.

# %% [markdown]
# ### B.3b A method call: `c.add(3)` is `Counter.add(c, 3)`
#
# Looking up `c.add` gives a **bound method**: the function `Counter.add` together with the instance `c`, which it
# will pass as the first argument, `self`. The tracer shows the method's local names; `self` appears as the instance.
#
# **Say it aloud:** "`c.add(3)`: call add with receiver c and n equal to three. `self.value` is the value attribute
# of this receiver."
#
# **Predict first:** `c` holds 5. `first = c.add(3)`, then `second = c.add(-2)`. What are `first`, `second`,
# `c.value`, `other.value`? Does `c` have an attribute `updated` afterwards?

# %%
ADD_FIRST, ADD_SECOND = 3, -2                    # <- edit me

bound = c.add
print("c.add is a bound method; its receiver is c:", bound.__self__ is c, "; its function is Counter.add:",
      bound.__func__ is pe.Counter.add)
print()
first = watch(pe.Counter.add, c, ADD_FIRST)      # the same work as c.add(ADD_FIRST), written the long way
print()
second = c.add(ADD_SECOND)                       # the usual spelling
print("returns:", first, second)
print("stored:", c.value, other.value)
print("local stored:", hasattr(c, "updated"))
print("first is a plain number, not a live view of c.value:", first, "versus", c.value)

# %% [markdown]
# **What to notice.** In the trace, `self` is the `Counter` object (shown with its attributes at that moment, so
# you can see `value` change on the line after `self.value = updated`) and `n`, `updated` are local to the call.
# `self.value = updated` wrote to the instance, so the change **survived** the call; `updated` itself did not
# become an attribute. The second call read the stored result of the first. `other` was never touched. With the
# default numbers these are the lesson's lines `returns: 8 6`, `stored: 6 100`, `local stored: False`.

# %% [markdown]
# ### B.3c A picture: state survives calls, locals do not
#
# The cell makes a fresh counter, calls `add` several times and records the stored value after every call.
#
# **Predict first:** start at 5 and add 3, −2, 4, −1. What is stored after each call?

# %%
AMOUNTS = [3, -2, 4, -1]                         # <- edit me
demo = pe.Counter(START)
stored = [demo.value]
for amount in AMOUNTS:
    returned_value = demo.add(amount)
    stored.append(demo.value)
    print(f"add({amount:>2}) returned {returned_value:>3}; stored value is now {demo.value}")

fig, ax = plt.subplots(figsize=(6.5, 3))
ax.step(range(len(stored)), stored, where="post", marker="o")
for i, amount in enumerate(AMOUNTS):
    ax.annotate(f"add({amount})", (i + 0.5, max(stored[i], stored[i + 1]) + 0.25), ha="center", fontsize=8)
ax.set_xticks(range(len(stored))); ax.set_xticklabels(["constructed"] + [f"after call {i + 1}" for i in range(len(AMOUNTS))], fontsize=8)
ax.set_ylabel("demo.value (the attribute)"); ax.set_ylim(min(stored) - 1, max(stored) + 1.5)
ax.set_title("the attribute persists between calls; each call's local names are gone", fontsize=9)
plt.tight_layout(); plt.show()

# %% [markdown]
# **What to notice.** Each call starts from what the previous call stored. That is all "state" means: something an
# object keeps between calls. A neural-network layer keeps its weights in exactly this way.

# %% [markdown]
# ## B.4 Construct a `TinyNet` and look at it before giving it any data
#
# `TinyNet` inherits from `nn.Module`, PyTorch's base class for models. Its `__init__` creates two `nn.Linear`
# layers and stores them as attributes. `nn.Linear(a, b)` holds a weight of shape `(b, a)` and a bias of shape
# `(b,)`. **Careful with the word "parameter":** in PyTorch a parameter is a stored tensor that training may
# change; in plain Python a parameter is a name in a `def`.
#
# **Say it aloud:** "`model = TinyNet(hidden=2)` constructs the layers once. No input has been given, so `forward`
# has not run."
#
# **Predict first:** for `hidden = 2`: the four parameter shapes, and the total number of stored numbers. Is there
# an attribute `model.hidden`?

# %%
HIDDEN = 2                                       # <- edit me: try 3 or 8 (the hand-set weights below need 2)

print(inspect.getsource(mc.TinyNet))
torch.manual_seed(0)
model = mc.TinyNet(hidden=HIDDEN)
print("state keys      :", list(model.state_dict()))
print("parameter shapes:", [tuple(p.shape) for p in model.parameters()])
by_formula = (2 * HIDDEN + HIDDEN) + (HIDDEN * 2 + 2)
print("number of stored numbers:", sum(p.numel() for p in model.parameters()),
      f"= layer1 (2*{HIDDEN} + {HIDDEN}) + layer2 ({HIDDEN}*2 + 2) = {by_formula}")
print("has attribute 'hidden':", hasattr(model, "hidden"), "  (hidden was a local name of __init__)")
print("layer1 is an attribute holding a module:", type(model.layer1).__name__)
print("layer1.weight right after construction (random initial values):")
print(model.layer1.weight.data)

# %% [markdown]
# **What to notice.** Construction already created every weight and bias, with random starting values, before any
# data existed. `hidden` chose the sizes and then disappeared with the call to `__init__`; what survived are the
# layers, because the instance holds them.

# %% [markdown]
# ### B.4b Set weights you can compute with by hand
#
# `mc.set_example_weights(model)` copies small whole numbers into a `hidden=2` model. The copies happen under
# `torch.no_grad()`, which only means "do not record these operations for gradients"; it does not prevent the write.
# `mc.snapshot(model)` clones every stored tensor so that we can compare later.
#
# **Say it aloud:** "`copy_` with a trailing underscore changes the tensor in place: same object, new numbers."
#
# **Predict first:** is `model.layer1.weight` the same object before and after `set_example_weights`?

# %%
model = mc.TinyNet(hidden=2)                     # the lesson's worked example uses hidden = 2
weight_object_before = model.layer1.weight
mc.set_example_weights(model)
print("same weight object after copy_:", model.layer1.weight is weight_object_before)
for name, tensor in model.state_dict().items():
    print(f"{name:<14} shape {tuple(tensor.shape)}  values {tensor.tolist()}")
before = mc.snapshot(model)                      # an independent copy of the state, for later comparison
layer1, layer2 = model.layer1, model.layer2      # remember which layer objects the model holds

# %% [markdown]
# **What to notice.** The objects stayed; their contents changed. This was an explicit write that we asked for.
# From here on we only *call* the model.

# %% [markdown]
# ## B.5 `model(X)`, by hand first
#
# A `Linear` layer computes, for each input row, `output_j = sum_i (x_i * weight[j][i]) + bias[j]`. **ReLU**
# replaces every negative number by 0. The cell does that with plain Python lists for every row of `X`, printing
# each product, and only then calls the model.
#
# **Say it aloud:** "row times the first weight row, plus the first bias, gives the first hidden number."
#
# **Predict first:** for the row `(0, 1)`: the two outputs of layer 1, the two after ReLU, the two logits.

# %%
X_ROWS = [[0.0, 1.0], [1.0, 0.0]]                # <- edit me: a batch of rows with two features each

W1, B1 = model.layer1.weight.tolist(), model.layer1.bias.tolist()
W2, B2 = model.layer2.weight.tolist(), model.layer2.bias.tolist()


def linear_by_hand(row, weight, bias, label):
    outputs = []
    for j, (weight_row, b) in enumerate(zip(weight, bias)):
        terms = " + ".join(f"{xi:g}*{wi:g}" for xi, wi in zip(row, weight_row))
        value = sum(xi * wi for xi, wi in zip(row, weight_row)) + b
        print(f"    {label}[{j}] = {terms} + {b:g} = {value:g}")
        outputs.append(value)
    return outputs


hand_logits = []
for row in X_ROWS:
    print("row", row)
    hidden = linear_by_hand(row, W1, B1, "layer1")
    after_relu = [max(0.0, v) for v in hidden]
    print("    relu  :", after_relu)
    hand_logits.append(linear_by_hand(after_relu, W2, B2, "layer2"))

X = torch.tensor(X_ROWS)                         # shape (B, 2): B rows, two features
with torch.no_grad():
    logits = model(X)                            # shape (B, 2)
print("\nby hand:", hand_logits)
print("logits:", logits.tolist())
print("equal :", hand_logits == logits.tolist())

# %% [markdown]
# **What to notice.** Every row used the same weights and biases. The number of rows (the **batch** size) is the
# same going in and coming out; only the feature values change. **Logits** are raw scores, not probabilities. With
# the default batch the result is the lesson's `logits: [[3.0, 4.0], [2.0, 2.0]]`.

# %% [markdown]
# ### B.5b Which code runs, in which order, when you write `model(X)`?
#
# `TinyNet` defines `forward`, not `__call__`. `nn.Module` supplies `__call__`, and that inherited method runs
# `forward`. Inside `forward`, `self.layer1(x)` is again a call to a module. A **hook** is a function that PyTorch
# runs just before or just after a module's computation; here two hooks write down "enter" and "leave" with the
# time order, and we remove them afterwards.
#
# **Say it aloud:** "calling the model enters TinyNet, which enters the first Linear, leaves it, enters the second
# Linear, leaves it, and leaves TinyNet."
#
# **Predict first:** how many "enter" events will one call `model(X)` produce? How deep does the nesting go?

# %%
events = []
names = {id(model): "TinyNet (model)", id(layer1): "Linear (layer1)", id(layer2): "Linear (layer2)"}
handles = []
for module in (model, layer1, layer2):
    handles.append(module.register_forward_pre_hook(lambda m, args: events.append(("enter", names[id(m)], tuple(args[0].shape)))))
    handles.append(module.register_forward_hook(lambda m, args, out: events.append(("leave", names[id(m)], tuple(out.shape)))))
try:
    with torch.no_grad():
        model(X)
finally:
    for handle in handles:
        handle.remove()                          # always take hooks off again

depth, depths = 0, [0]
for kind, name, shape in events:
    if kind == "enter":
        print("  " * depth + f"enter {name}: input shape {shape}")
        depth += 1
    else:
        depth -= 1
        print("  " * depth + f"leave {name}: output shape {shape}")
    depths.append(depth)
print("call order:", " -> ".join(f"{kind} {name.split()[0]}" for kind, name, _ in events))
print("enter events:", sum(kind == "enter" for kind, _, _ in events), "  deepest nesting:", max(depths))

fig, ax = plt.subplots(figsize=(7.5, 2.8))
ax.step(range(len(depths)), depths, where="post", marker="o")
for i, (kind, name, _) in enumerate(events):
    ax.annotate(f"{kind}\n{name.split()[0]}", (i + 0.5, max(depths[i], depths[i + 1]) + 0.12), ha="center", fontsize=8)
ax.set_yticks([0, 1, 2]); ax.set_yticklabels(["caller", "inside TinyNet.forward", "inside a Linear"], fontsize=8)
ax.set_ylim(-0.2, 2.9); ax.set_xlabel("event number"); ax.set_title("call depth during one model(X)", fontsize=9)
plt.tight_layout(); plt.show()

# %% [markdown]
# **What to notice.** One `model(X)` is three module calls, nested two deep. The shapes show the data passing
# through: `(B, 2)` in, `(B, hidden)` between the layers, `(B, 2)` out. No layer was constructed during the call;
# the existing ones were used.

# %% [markdown]
# ### B.5c Change the input, keep the state
#
# Now the lesson's controlled experiment: call the same model on a different input, then on the first input again,
# and check three things: the repeated output is equal, the layers are the same objects, and every stored tensor
# equals the snapshot taken before any call.
#
# **Say it aloud:** "the input changed; the layers and their numbers did not."
#
# **Predict first:** the logits for the single row `(2, 2)`. Will `forward`'s local name `h` exist on the model
# afterwards?

# %%
CHANGED_ROWS = [[2.0, 2.0]]                      # <- edit me

with torch.no_grad():
    changed = model(torch.tensor(CHANGED_ROWS))
    repeat = model(X)
print("changed input:", changed.tolist())
print("repeat equal:", torch.equal(logits, repeat))
print("same layers:", model.layer1 is layer1 and model.layer2 is layer2)
print("state unchanged:", all(torch.equal(before[k], v) for k, v in model.state_dict().items()))
print("local h stored:", hasattr(model, "h"))

print("\nthe lesson's own trace (`code/04_model_calls.py trace`), run now:")
mc.trace()

# %% [markdown]
# **What to notice.** Calling a model is like calling `Counter.add` with one difference: this `forward` only reads
# its stored state. So the same input gives the same output, however many other calls happened in between. The
# second block is the lesson's script itself; its lines are the ones quoted in the lesson's B.5.

# %% [markdown]
# ### B.5d A picture of the data moving through the layers
#
# Each row of the batch is a point with two coordinates. The three panels show the points as given, after
# `layer1` + ReLU (the local `h`), and after `layer2` (the logits).
#
# **Predict first:** ReLU sets negative coordinates to 0. Where must every point lie in the middle panel?

# %%
GRID = [[a, b] for a in (-1.0, 0.0, 1.0, 2.0) for b in (-1.0, 0.0, 1.0, 2.0)]   # <- edit me: more rows to push through

points = torch.tensor(GRID + X_ROWS)
with torch.no_grad():
    hidden_points = torch.relu(model.layer1(points))
    logit_points = model.layer2(hidden_points)

fig, axs = plt.subplots(1, 3, figsize=(11, 3.4))
colors = [row[0] + row[1] for row in points.tolist()]
for ax, data, title in zip(axs, [points, hidden_points, logit_points],
                           ["input rows x", "h = relu(layer1(x))", "logits = layer2(h)"]):
    ax.scatter(data[:, 0], data[:, 1], c=colors, cmap="viridis", s=30)
    ax.scatter(data[len(GRID):, 0], data[len(GRID):, 1], facecolors="none", edgecolors="red", s=140, label="your batch X")
    ax.axhline(0, color="gray", lw=0.5); ax.axvline(0, color="gray", lw=0.5)
    ax.set_title(title, fontsize=9); ax.set_xlabel("first coordinate"); ax.set_ylabel("second coordinate")
axs[0].legend(fontsize=8)
plt.tight_layout(); plt.show()
print("smallest coordinate after ReLU:", float(hidden_points.min()))
print("rows whose hidden pair is (0, 0):", [row for row, h in zip(points.tolist(), hidden_points.tolist()) if h == [0.0, 0.0]])

# %% [markdown]
# **What to notice.** After ReLU no coordinate is negative, so every point is in the upper-right quarter or on its
# edges. Several different inputs land on the same hidden point; the second layer cannot tell them apart, so they
# get the same logits.

# %% [markdown]
# ## Try it
#
# These are the lesson's five reconstruction tasks (B.6). Do each on paper first, then run its answer cell.
#
# 1. **Function transfer.** Caller `x = -2`, explicit factor 3. Predict `scale(x + 1, factor=3)` and `scale(x)`.
# 2. **State reconstruction.** Counters starting at 10 and −4. Add −3 and then 2 to the first, 5 to the second.
#    Predict every return and both final values. Repeat the list example with an empty list.
# 3. **Tensor input transfer.** Keep the hand-set weights. Rows `(-1, 2)`, `(0, 0)`, `(3, -2)`. Compute each layer-1
#    pair, ReLU pair and final pair.
# 4. **Change the state deliberately.** Add `(2, -1)` to `layer2`'s bias. Predict the three outputs.
# 5. **Width and failure.** `TinyNet(hidden=3)`: predict the four parameter shapes and the output shape for three
#    rows. Then give the `hidden=2` model an input with three features.

# %% [markdown]
# **Answer 1.** The argument `x + 1` evaluates to −1 in the caller; the call binds its own `x` to −1. The default
# call uses the caller's −2 and factor 2. The caller's `x` is never reassigned.

# %%
x_task = -2
first_call = watch(pe.scale, x_task + 1, factor=3)
print()
second_call = watch(pe.scale, x_task)
print("\nfunction transfer:", first_call, second_call, "  caller's x is still", x_task)

# %% [markdown]
# **Answer 2.** The two calls on the first counter use fresh local names but read and write the same stored
# attribute. The second counter is independent. With an empty list, `append` changes the caller's list to `[9]` and
# the rebinding returns the separate `[0]`.

# %%
c10, c_minus4 = pe.Counter(10), pe.Counter(-4)
print("counter transfer:", c10.add(-3), c10.add(2), c_minus4.add(5))
print("final state:", c10.value, c_minus4.value)
empty = []
came_back = pe.append_then_rebind(empty)
print("alias transfer:", empty, came_back, "  same object:", empty is came_back)

# %% [markdown]
# **Answer 3.** The arithmetic is printed row by row. A negative input feature does not force a zero hidden
# feature: ReLU looks at the weighted **sum**, not at the sign of each input.

# %%
task_rows = [[-1.0, 2.0], [0.0, 0.0], [3.0, -2.0]]
task_logits = []
for row in task_rows:
    print("row", row)
    hidden = linear_by_hand(row, W1, B1, "layer1")
    after_relu = [max(0.0, v) for v in hidden]
    print("    relu  :", after_relu)
    task_logits.append(linear_by_hand(after_relu, W2, B2, "layer2"))
with torch.no_grad():
    from_model = model(torch.tensor(task_rows)).tolist()
print("\nby hand        :", task_logits)
print("input transfer :", from_model, "  equal:", task_logits == from_model)

# %% [markdown]
# **Answer 4.** The bias is added to every row, so each output moves by `(2, -1)`. This is a write to stored state:
# the object `layer2.bias` now holds different numbers, and every later call sees them. To keep the model above
# unchanged, the cell works on a second, freshly built model.

# %%
second_model = mc.TinyNet(hidden=2)
mc.set_example_weights(second_model)
rows_tensor = torch.tensor(task_rows)
with torch.no_grad():
    before_change = second_model(rows_tensor)
    second_model.layer2.bias.add_(torch.tensor([2.0, -1.0]))       # in place: same object, new numbers
    after_change = second_model(rows_tensor)
print("layer2.bias is now:", second_model.layer2.bias.tolist())
print("before        :", before_change.tolist())
print("bias transfer :", after_change.tolist())
print("difference per row:", (after_change - before_change).tolist())
print("the first model was not touched:", all(torch.equal(before[k], v) for k, v in model.state_dict().items()))

# %% [markdown]
# **Answer 5.** The hidden width changes the shapes inside; the output width stays 2. An input with three features
# is rejected by `layer1`, whose weight has two columns. The batch size is free; the feature width is a contract.
# The last block is the lesson's solution script run as a whole.

# %%
wide = mc.TinyNet(hidden=3)
print("width transfer:", [tuple(p.shape) for p in wide.parameters()])
with torch.no_grad():
    print("width output shape:", tuple(wide(rows_tensor).shape))
    print("a batch of one row is fine:", tuple(model(torch.zeros(1, 2)).shape))
try:
    model(torch.zeros(1, 3))
except RuntimeError as error:
    print("wrong feature width: rejected ->", str(error))

print("\nthe lesson's solution scripts, run now:")
pe.solutions()
mc.solutions()
print(f"\ntotal run time: {time.perf_counter() - T_START:.1f} s")
