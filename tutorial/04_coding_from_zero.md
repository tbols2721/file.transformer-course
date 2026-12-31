# Chapter 4: Coding from zero: terminal, Python, NumPy, PyTorch

> **Level:** 101. Assumes you can open a terminal. Nothing else.
> **Goal:** Learn exactly the programming you need to build a Transformer yourself in Chapter 9: setting up a project, the Python features we use, NumPy arrays, PyTorch tensors, autograd, and `nn.Module`.
> **Prerequisites / deeper math:** prereq lessons 031–036 ([Python](../prereq/lessons/04_python/031_values_names_and_types.md)) and 059–064 ([array storage, shapes, strides and indexing](../prereq/lessons/07_scientific_python/061_array_storage_shapes_strides_and_indexing.md)) explain ownership, contracts and axes.
> **Code:** `code/00_neural_net_torch.py` · notebook: [notebooks/nb04_coding_from_zero.ipynb](../notebooks/nb04_coding_from_zero.ipynb)

Every output shown in this chapter was produced by actually running the code.


### 🧠 Think: the question behind this chapter

When PyTorch computes the gradients (the slopes from Chapter 3.8) for you, where does it put them, and what happens to the old ones? The Transformer paper trains on one batch of examples per update ([paper explainer](../paper/explainers/attention_is_all_you_need_1706.03762.md), §5.3), so each update must use the gradient of exactly that batch, not leftovers from the last one. After Chapter 3 it is natural to picture the backward pass as writing a fresh gradient each time. We will test that picture without training: keep the weights fixed, run the backward pass twice in a row, and look at the stored gradient.

Measure the gradient's overall size by its length (Chapter 2.3: the square root of the sum of squares). Predict: after two identical backward passes with no clearing in between, is the length the same as after one, twice as big, or something else?

Prediction: ____ (write it in your log before continuing)


---

## 4.1 The terminal and a project folder

A **terminal** (shell) is a text interface where you type commands. The handful you need:

| Command | What it does |
|---|---|
| `pwd` | **p**rint **w**orking **d**irectory: where am I? |
| `ls` | list files here |
| `cd folder` | change into a folder (`cd ..` goes up one level) |
| `mkdir name` | make a new folder |
| `python3 file.py` | run a Python file |
| `python3` | open the interactive Python prompt (type `exit()` to leave) |
| Ctrl+C | stop a running program |

## 4.2 Setting up Python and PyTorch (do this once)

**Step 1: check Python exists.** This CPU tutorial was tested with Python 3.13; the Spark used Python 3.12.3 (Chapter 29). Other versions require compatible dependency wheels; “3.9 or newer” is not a verified compatibility promise.
```bash
python3 --version          # e.g. Python 3.12.3
```

**Step 2: make a practice folder and a virtual environment.** A *virtual environment* ("venv") is a private copy of Python for one project, so packages you install don't conflict with other projects. This folder is for practising §§4.3–4.8; Chapter 9 makes a fresh `~/my-transformer` for the lab.
```bash
mkdir ~/py-practice
cd ~/py-practice
python3 -m venv .venv            # creates the .venv folder
source .venv/bin/activate        # "enter" the venv (Windows: .venv\Scripts\activate)
```
Your prompt now starts with `(.venv)`. **Run `source .venv/bin/activate` every time you open a new terminal for this project.** (If `python3 -m venv` fails on Debian/Ubuntu, run `sudo apt install python3-venv` first.)

**Step 3: install packages.**
```bash
pip install numpy matplotlib pytest
# PyTorch, CPU-only build (small, works everywhere; fine for this whole tutorial):
pip install torch --index-url https://download.pytorch.org/whl/cpu
```

How to run the tests, on a laptop or on the Spark under the GPU lock: [`code/README.md`](../code/README.md).

> **Have an NVIDIA GPU, such as a DGX Spark?** Install a CUDA build instead of the CPU one. The DGX Spark is an **Arm (aarch64) Linux** machine with a Blackwell GPU and 128 GB of memory shared by CPU and GPU, so you want the CUDA wheel for aarch64:
> ```bash
> pip install torch --index-url https://download.pytorch.org/whl/cu130    # CUDA 13 wheels (aarch64 supported from torch 2.9)
> python -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0))"
> ```
> If `cuda.is_available()` prints `False`, or no wheel is found for your platform, use NVIDIA's pre-built PyTorch container instead (`nvcr.io/nvidia/pytorch:<yy.mm>-py3`, run with `docker run --gpus all ...`), which is the officially supported route on DGX systems. (The CPU path was verified locally; Spark installation was later measured in Chapter 29 §29.4, with device properties in Chapter 28 §§28.3–5.) Chapter 22 is the full guide to running everything on the Spark. Nothing in this tutorial *needs* a GPU; GPU speedups depend on workload and overhead (Chapter 32).
> The aarch64 CUDA-wheel installation is verified in Chapter 29.4.

**Step 4: verify.**
```bash
python -c "import torch, numpy; print(torch.__version__, numpy.__version__, torch.cuda.is_available())"
# 2.x.x  2.x.x  False   (True if you installed a CUDA build and have a GPU)
```

> **Faster alternative:** `uv` (<https://docs.astral.sh/uv/>) does the same thing quicker: `uv venv && uv pip install numpy torch`.

---

## 4.3 Just enough Python

For a step-by-step execution trace from these examples to model calls, read [Python execution to PyTorch model calls](00_cs_foundations_python_model_calls.md). It links the deeper Python prerequisites and gives changed-input practice.

If you know Python, skim this. If not, type each example into `python3` and see what happens. (In the interactive prompt a blank line ends an indented block. That matters only for the two classes in this chapter (`Counter` below and `TinyNet` in §4.7), which have a blank line between their methods: leave that line out when you type them, or save the code in a file and run it with `python3 file.py`.)

### Variables, numbers, strings, printing
```python
d_model = 512                  # an integer
dropout = 0.1                  # a float (decimal)
name = "transformer"           # a string
print(f"{name} has d_model={d_model}")   # f-string: values inside {} get filled in
# transformer has d_model=512
```

### Lists, indexing, slicing
```python
words = ["the", "cat", "sat", "down"]
words[0]        # 'the'   ← Python counts from 0!
words[-1]       # 'down'  ← negative = from the end
words[1:3]      # ['cat', 'sat']  ← slice: start included, end excluded
words[::2]      # ['the', 'sat']  ← every 2nd element
len(words)      # 4
```

### Dictionaries (look-up tables)
```python
stoi = {"the": 0, "cat": 1, "sat": 2}   # "string to index"
stoi["cat"]                              # 1
```

### Loops and list comprehensions
```python
for i, w in enumerate(words):    # enumerate gives (index, item)
    print(i, w)

ids = [stoi[w] for w in ["the", "cat"]]   # build a list in one line → [0, 1]
```

### Functions
```python
def scale(x, factor=2):        # factor has a default value
    """Docstring: explains what the function does."""
    return x * factor

scale(3)        # 6
scale(3, 10)    # 30

double = lambda x: x * 2       # a tiny one-line anonymous function
```

### Classes: important, since every PyTorch model is one
A **class** is a blueprint that bundles data (*attributes*) with functions (*methods*). The class call constructs an instance; `__init__` initializes it and returns `None`. `self` is the conventional parameter name for the instance supplied to a bound method, not a Python keyword.
```python
class Counter:
    def __init__(self, start):      # runs on Counter(5)
        self.value = start          # store data on the object

    def add(self, n):               # a method
        self.value += n
        return self.value

c = Counter(5)
c.add(3)        # 8
c.value         # 8
```
**Inheritance:** `class MyModel(nn.Module):` means "MyModel is a kind of nn.Module and inherits its behavior." Inside `__init__` we must call `super().__init__()` to set up the parent part.

**`__call__`:** if a class defines `__call__`, its objects can be called like functions: `obj(x)`. PyTorch modules inherit call behavior from `nn.Module`. Use `model(x)` to invoke your `forward` computation through that behavior, including registered hooks.

### Imports and the main guard
```python
import math                     # use as math.sqrt(2)
import numpy as np              # nickname: np.array(...)
from pathlib import Path        # import one name directly

if __name__ == "__main__":      # only runs when you execute this file directly,
    print("running!")           # not when another file imports it
```

---

## 4.4 NumPy: arrays and shapes

NumPy gives you fast **arrays** (vectors, matrices, tensors) and math on them. Chapter 2's math maps directly onto it.

```python
import numpy as np
a = np.array([[1, 2, 3],
              [4, 5, 6]])
a.shape     # (2, 3)   ← 2 rows, 3 columns. THE most important attribute.
a.ndim      # 2
a.dtype     # int64
```

### Creating arrays
```python
np.zeros((2, 3))            # 2×3 of zeros
np.ones((4, 4))
np.arange(5)                # [0 1 2 3 4]
np.random.randn(3, 4)       # 3×4 random normal numbers (mean 0, std 1)
```

### Indexing
```python
a[0]          # [1 2 3]      first row
a[1, 2]       # 6            row 1, column 2
a[:, 1]       # [2 5]        all rows, column 1  (":" = "everything")
a[-1]         # [4 5 6]      last row
a[:, ::2]     # [[1 3] [4 6]]  every 2nd column
```
The paper's positional encoding writes even dimensions with `pe[:, 0::2]` and odd ones with `pe[:, 1::2]`. That's this slicing.

### Element-wise math vs matrix multiplication
```python
a * 10        # [[10 20 30] [40 50 60]]   every element times 10
a + a         # [[ 2  4  6] [ 8 10 12]]   element by element
a @ a.T       # MATRIX multiplication (Chapter 2.6): (2,3) @ (3,2) → [[14 32] [32 77]]
              # '*' is element-wise, '@' is matmul. Mixing them up is a classic bug!
a.T           # transpose → shape (3, 2)
```

### Reductions and the `axis` argument
`axis` says **which dimension gets collapsed**:
```python
a.sum()                       # 21          everything
a.sum(axis=0)                 # [5 7 9]     collapse rows → one value per column
a.sum(axis=1)                 # [ 6 15]     collapse columns → one value per row
a.sum(axis=1, keepdims=True)  # shape (2, 1) keeps the collapsed axis as size 1
```
`axis=-1` means "the last axis." Softmax over each row is `softmax(scores, axis=-1)`, i.e. normalize along the last dimension.

### Broadcasting: how shapes that don't match still combine
When you combine arrays of different shapes, NumPy **stretches size-1 (or missing) dimensions** to match:
```python
a + np.array([100, 200, 300])      # shape (2,3) + (3,)  → added to EVERY row
# [[101 202 303]
#  [104 205 306]]

a + np.array([[10], [20]])         # shape (2,3) + (2,1) → added to every column
# [[11 12 13]
#  [24 25 26]]
```
**Rule:** compare shapes from the right. Two dimensions are compatible if they're equal or one of them is 1. This is how a bias vector gets added to a whole batch, and how one mask gets applied to every attention head.

### Reshape and transpose: rearranging without changing data
A **batch** groups independent examples processed together. A **token** is one item in a sequence; it need not be a whole word. A **feature** is one numeric component describing a token. A **head** is one attention computation with its own projected features; Chapter 6 explains what it computes. Here we only arrange those features for each head.

A **shape** lists the length of each **axis**. An axis is one index position, numbered from zero. In `(B, T, D)`, axis 0 selects the batch example, axis 1 selects the token position, and axis 2 selects the feature. `B`, `T` and `D` stand for those lengths. Splitting `D` into `H` heads of width `Dk` requires `D = H * Dk`. These names are our convention; an array stores lengths, not meanings.

> **Mental model:** Give every value an address: example, token, feature. A reshape regroups a traversal of values. A transpose reorders the axes in their addresses. Check the addresses as well as the shape.

Use consecutive integers as labels, not learned feature values. Run this example line by line:

```python
x = np.arange(24).reshape(2, 3, 4)          # (B, T, D)
split = x.reshape(2, 3, 2, 2)              # (B, T, H, Dk)
heads = split.transpose(0, 2, 1, 3)        # (B, H, T, Dk)
wrong = x.reshape(2, 2, 3, 2)              # same shape as heads, wrong addresses
print(x[0].tolist())
print(heads[0, 0].tolist())
print(heads[0, 1].tolist())
print(wrong[0, 0].tolist())
```

Output **[run here]**, reproduced by `code/04_head_layout.py`:

```text
[[0, 1, 2, 3], [4, 5, 6, 7], [8, 9, 10, 11]]
[[0, 1], [4, 5], [8, 9]]
[[2, 3], [6, 7], [10, 11]]
[[0, 1], [2, 3], [4, 5]]
```

The first row describes token 0 of example 0. Splitting gives that token head 0's features `[0, 1]` and head 1's features `[2, 3]`. Transposing then lets us select one head and see its features for every token. It does not give the head a different token's features. The wrong reshape gives head 0's token 1 the values `[2, 3]`, which belong to token 0. A shape check alone accepts this bug.

The exact address rule is `heads[b, h, t, d] == x[b, t, h * Dk + d]`. The local head feature `d` becomes a full feature index by counting past the preceding heads. Merge by undoing the axis swap **before** combining the head and feature axes:

```python
merged = heads.transpose(0, 2, 1, 3).reshape(2, 3, 4)  # (B, T, D)
assert np.array_equal(merged, x)
for b in range(2):
    for h in range(2):
        for t in range(3):
            for d in range(2):
                assert heads[b, h, t, d] == x[b, t, h * 2 + d]
```

**Predict before running:** What are `heads[1, 1, 0, 0]` and `wrong[1, 1, 0, 0]`? Which original token and feature does each select? Write your answer in your notes first.

<details>
<summary>Solution — open after writing your prediction</summary>

Example 1 starts at label 12. The correct address selects token 0, feature `1 * 2 + 0 = 2`, so its value is 14. The wrong reshape consumes six values for each head. Head 1 starts at label 18, originally token 1, feature 2. Both arrays have shape `(2, 2, 3, 2)`, but these addresses contain different values.

Run `OMP_NUM_THREADS=4 .venv/bin/python code/04_head_layout.py` from the repository root. It prints `prediction values: 14 18`, checks every element address, recovers the original array, and asserts that the wrong layout fails the membership check. It also runs the PyTorch storage checks below. These checks concern arrangement only; they do not test attention or learning.

</details>

In multi-head attention this pattern splits **projected** features into heads, rather than teaching attention by rearrangement alone. Chapter 9 uses the same address rule to test its implementation.

### Masks
```python
np.tril(np.ones((4, 4), dtype=int))   # lower-triangular: the decoder's "no peeking" mask
# [[1 0 0 0]
#  [1 1 0 0]
#  [1 1 1 0]
#  [1 1 1 1]]
scores = np.array([[1.0, 2.0], [3.0, 4.0]])
mask = np.array([[True, False], [True, True]])
np.where(mask, scores, -np.inf)       # keep score where mask is True, else -inf
# [[  1. -inf]
#  [  3.   4.]]
```

---

## 4.5 PyTorch tensors: NumPy plus GPUs plus gradients

A PyTorch **tensor** is like a NumPy array, with two superpowers: it can live on a **GPU**, and it can **track gradients automatically**.

```python
import torch
t = torch.tensor([[1., 2.], [3., 4.]])
t.shape         # torch.Size([2, 2])
t.dtype         # torch.float32
torch.zeros(2, 3); torch.randn(2, 3); torch.arange(5)
```

**Data types matter:** token IDs are integers (`torch.long`, a.k.a. int64), and everything else is floating point (`torch.float32`).
```python
ids = torch.tensor([5, 9, 2])     # dtype torch.int64 (good: used to index embeddings)
```

**The NumPy → PyTorch phrasebook**

| NumPy | PyTorch | notes |
|---|---|---|
| `a.shape` | `t.shape` or `t.size()` | `t.size(-1)` = last dim |
| `a.reshape(...)` | `t.view(...)` / `t.reshape(...)` | `view` needs compatible strides (see below) |
| `a.transpose(0,2,1)` | `t.transpose(1, 2)` / `t.permute(0,2,1)` | `transpose` swaps exactly two dims |
| `a[:, None]` | `t.unsqueeze(1)` | add a size-1 dimension |
| `np.where(m, s, -inf)` | `s.masked_fill(~m, -inf)` | `~` = logical NOT |
| `softmax` (DIY) | `t.softmax(dim=-1)` | PyTorch says `dim` where NumPy says `axis` |
| `a @ b` | `a @ b` | batched over leading dims automatically |

```python
x = torch.randn(2, 5, 8)                        # (batch=2, words=5, features=8)
x.unsqueeze(1).shape                            # torch.Size([2, 1, 5, 8])
x.view(2, 5, 2, 4).transpose(1, 2).shape        # torch.Size([2, 2, 5, 4])  ← 2 heads of 4

s = torch.tensor([[1., 2., 3.], [1., 1., 1.]])
m = torch.tensor([[True, True, False], [True, False, False]])
s.masked_fill(~m, float('-inf')).softmax(dim=-1)
# tensor([[0.2689, 0.7311, 0.0000],
#         [1.0000, 0.0000, 0.0000]])      ← masked positions get exactly 0 weight
```

**Storage, strides and copies.** Storage holds the values in memory. Indexing selects a value from that storage. For the dense tensors here, a **stride** counts how many storage elements you step over when an axis index increases by one. A default **contiguous** tensor stores its values in the order you visit them by varying the last index fastest.

`transpose` swaps axis lengths and strides; it shares the original storage. It does not scramble or move the stored values. In our PyTorch version of the labeled example, input strides are `(12, 4, 1)`, and head-first strides are `(12, 2, 4, 1)` **[run here]**. Increasing the head index steps over two elements; increasing the token index steps over four.

`view` shares storage too. It succeeds only if the requested shape fits the existing strides. When combining adjacent axes, each earlier stride must equal the next stride times the next axis length. Contiguity is sufficient, but a noncontiguous tensor can still support some views. `reshape` returns a view when possible and otherwise copies. Default `.contiguous()` copies values into traversal order if needed; if already contiguous, it returns the same tensor. These rules are **[from docs]**: [view](https://docs.pytorch.org/docs/2.14/generated/torch.Tensor.view.html), [transpose](https://docs.pytorch.org/docs/2.14/generated/torch.transpose.html), [reshape](https://docs.pytorch.org/docs/2.14/generated/torch.Tensor.reshape.html), [contiguous](https://docs.pytorch.org/docs/2.14/generated/torch.Tensor.contiguous.html). See [prerequisite 061](../prereq/lessons/07_scientific_python/061_array_storage_shapes_strides_and_indexing.md) for the storage address model.

```python
x = torch.arange(24).view(2, 3, 4)            # (B, T, D)
heads = x.view(2, 3, 2, 2).transpose(1, 2)    # (B, H, T, Dk)
assert not heads.is_contiguous()
# Splitting the last axis is still a compatible view:
expanded = heads.view(2, 2, 3, 1, 2)         # (B, H, T, 1, Dk)
# heads.view(2, 3, 4) raises RuntimeError: incompatible strides here.
wrong = heads.reshape(2, 3, 4)               # (B, T, D), copies but wrong membership
assert not torch.equal(wrong, x)
merged = heads.transpose(1, 2).contiguous().view(2, 3, 4)  # (B, T, D)
assert torch.equal(merged, x)
```

A successful copy does not fix an address mistake. Undo the transpose first. This round trip needs no copy after undoing it, because it returns to the original layout. An attention result may have a different layout, so Chapter 9 uses `.contiguous()` before merging. `code/04_head_layout.py` verifies shared storage, a compatible noncontiguous view, copies, and the merge on CPU.

**Devices:**
```python
device = "cuda" if torch.cuda.is_available() else "cpu"
x = x.to(device)              # move data
# model = model.to(device)    # (once you have a model, §4.7) moves all its parameters
```
All tensors in one operation must be on the same device.

---

## 4.6 Autograd: backpropagation for free

Remember the hand-computed backward pass in Chapter 3.8? PyTorch does it automatically. Mark the tensors you want gradients for with `requires_grad=True`, compute the loss, and call `.backward()`:

```python
x = torch.tensor(2.0)
t = torch.tensor(3.0)
w1 = torch.tensor(0.5, requires_grad=True)
b1 = torch.tensor(0.0, requires_grad=True)
w2 = torch.tensor(1.5, requires_grad=True)
b2 = torch.tensor(0.0, requires_grad=True)

z = w1 * x + b1
h = torch.relu(z)
y_hat = w2 * h + b2
loss = (y_hat - t) ** 2
print(loss)                  # tensor(2.2500, grad_fn=<PowBackward0>)

loss.backward()              # ← runs the chain rule backward through every operation
print(w1.grad, b1.grad, w2.grad, b2.grad)
# tensor(-9.) tensor(-4.5000) tensor(-3.) tensor(-3.)   ← same as our hand calculation!
```

How it works: every operation on a `requires_grad` tensor records itself in a **computation graph** (that's the `grad_fn=` you see). `.backward()` walks that graph in reverse, applying the chain rule at each node, and **adds** each gradient into the `.grad` attribute of the leaf tensors. Chapter 15 does this by hand for a whole Transformer, so you can see exactly what autograd computes.

Three rules to remember:
1. **Gradients accumulate.** `.backward()` *adds* into `.grad`. You must clear them each step: `optimizer.zero_grad()`.

   This rule answers the 🧠 question in words; score your prediction against it now. A rule in a tutorial is still a claim, though. The 🔬 experiment at the end of this chapter is the measurement that backs it: two backward passes at fixed weights, plus a clearing arm that must restore the first gradient exactly.
2. **`loss` must be a single number** (scalar) to call `.backward()` on it.
3. **Turn tracking off when you don't need it** (evaluation, generation) to save memory and time:
   ```python
   with torch.no_grad():
       predictions = model(x)
   ```

---

## 4.7 `nn.Module`: how PyTorch models are organized

Every model and every layer here is a subclass of `nn.Module`. If construction and execution still blur together, use the [construction-versus-call bridge](00_cs_foundations_python_model_calls.md) before this recipe. `TinyNet()` constructs and stores the layers once; `model(X)` runs the computation with those existing layers and a supplied input. Local `x` and `h` belong to that call. The forward calculation below does not update weights.

```python
import torch
import torch.nn as nn

class TinyNet(nn.Module):
    def __init__(self, hidden=8):
        super().__init__()                  # 1. ALWAYS call this first
        self.layer1 = nn.Linear(2, hidden)  # 2. create sub-layers as attributes
        self.layer2 = nn.Linear(hidden, 2)

    def forward(self, x):                   # 3. describe the computation
        h = torch.relu(self.layer1(x))
        return self.layer2(h)

model = TinyNet()
X = torch.tensor([[0., 0.], [0., 1.], [1., 0.], [1., 1.]])   # 4 examples, 2 features
logits = model(X)                           # calls forward() for you
print(logits.shape)                         # torch.Size([4, 2])
```

Assigning a layer to `self.something` **registers** it. Then `model.parameters()` finds every weight inside it (recursively, through sub-modules of sub-modules), `model.to("cuda")` moves them all, and `model.state_dict()` returns a mapping containing the parameters and persistent buffers. It does not write a file. Its tensor entries share storage with model state; clone them if you need an independent in-memory snapshot.

### The layers you'll use to build a Transformer

| Layer | What it holds | Input → output shape | Used for |
|---|---|---|---|
| `nn.Linear(n, m)` | `weight` (m×n), `bias` (m) | (..., n) → (..., m) | Q/K/V/output projections, FFN |
| `nn.Embedding(V, d)` | `weight` (V×d) table | integer IDs (...) → (..., d) | token embeddings |
| `nn.LayerNorm(d)` | `weight` γ (d), `bias` β (d) | (..., d) → (..., d) | normalization |
| `nn.Dropout(p)` | nothing | same shape | regularization |
| `nn.ModuleList([...])` | a list of modules | — | the stack of N layers |

Note that `nn.Linear` works on **any number of leading dimensions**: (7, 5, 3) → (7, 5, 2). It only cares about the last one. So one `nn.Linear(512, 2048)` applies the same weights to every word in every sentence. That's exactly the "position-wise" in "position-wise feed-forward network."

(`nn.Linear` stores its weight as (out × in) and computes `x @ weight.T + bias`. Same math as the paper's $xW$, just stored transposed.)

```python
lin = nn.Linear(3, 2)
lin.weight.shape, lin.bias.shape           # (torch.Size([2, 3]), torch.Size([2]))
lin(torch.randn(7, 5, 3)).shape            # torch.Size([7, 5, 2])
emb = nn.Embedding(10, 4)
emb(torch.tensor([[1, 2, 3], [4, 5, 6]])).shape   # torch.Size([2, 3, 4])
```

**Counting parameters:** `sum(p.numel() for p in model.parameters())`. For `nn.Linear(512, 2048)`: 512·2048 + 2048 = 1,050,624.

**Train vs eval mode:** `model.train()` turns dropout on; `model.eval()` turns it off. Forgetting `model.eval()` before testing is a classic bug that gives random-looking results.

---

## 4.8 The complete PyTorch training loop

Here is the XOR network from Chapter 3, now in PyTorch (`code/00_neural_net_torch.py`). Compare with the 40-line NumPy version: the whole backward pass is now one line.

```python
import torch
import torch.nn as nn

torch.manual_seed(0)          # reproducible random numbers

X = torch.tensor([[0., 0.], [0., 1.], [1., 0.], [1., 1.]])
y = torch.tensor([0, 1, 1, 0])

model = TinyNet()                                          # (class from §4.7)
optimizer = torch.optim.SGD(model.parameters(), lr=0.5)    # the update rule
loss_fn = nn.CrossEntropyLoss()        # softmax + cross-entropy in one (takes raw logits!)

for step in range(1001):
    logits = model(X)                  # 1. forward
    loss = loss_fn(logits, y)          # 2. loss
    optimizer.zero_grad()              #    clear old gradients
    loss.backward()                    # 3. backward
    optimizer.step()                   # 4. update: w -= lr * w.grad for every parameter
    if step % 250 == 0:
        print(f"step {step:4d}  loss {loss.item():.4f}  pred {logits.argmax(1).tolist()}")
```

(A researcher's question about this loop: would it still learn XOR without the `zero_grad()` line? Maybe, which is exactly why a falling loss cannot tell you the line is needed. The 🔬 experiment answers the narrower question it *can* answer cleanly, what `.backward()` does to `.grad` at fixed weights.)
```
step    0  loss 0.6872  pred [0, 0, 0, 0]
step  250  loss 0.0107  pred [0, 1, 1, 0]
...
step 1000  loss 0.0012  pred [0, 1, 1, 0]
```

**Every training script in this tutorial, including the full Transformer, is this loop.** Only the model, data, loss and optimizer get fancier.

---

## 4.9 Debugging habits that save hours

1. **Print shapes constantly.** 90% of bugs are shape bugs. `print(x.shape)` after every line when something's wrong.
2. **Write the shape in a comment** next to each line: `# (B, H, T, Dk)`. The project code does this everywhere.
3. **Assert your assumptions:** `assert d_model % n_heads == 0`.
4. **Start tiny:** `d_model=32`, 2 layers, batch of 4. Fast to run, easy to inspect.
5. **Overfit one batch first.** If your model can't drive the loss to ~0 on a single repeated batch, there's a bug. (`test_can_overfit_one_batch` in `code/test_transformer.py`.)
6. **Fix the random seed** (`torch.manual_seed(0)`) so runs are reproducible.
7. **Read the error's last line first**, then find the line of *your* code in the traceback.

### The shape vocabulary we'll use from now on

| Letter | Meaning | Paper value |
|---|---|---|
| `B` | batch size (sentences processed together) | varies |
| `S` | source sentence length (tokens) | varies |
| `T` | target sentence length | varies |
| `D` | `d_model`, vector size per token | 512 |
| `H` | number of attention heads | 8 |
| `Dk` | per-head size `D // H` | 64 |
| `V` | vocabulary size | ~37,000 |

---

### 🔬 Do: an experiment, end to end

**Research move: an intervention plus a control that must restore the baseline exactly.** Change one thing (clear or do not clear), freeze everything else (weights, inputs, no randomness), and include an arm whose only job is to prove the setup is clean.

Hypothesis: `.backward()` *adds* into `.grad` (§4.6, rule 1), so a second call without clearing doubles the stored gradient. The script reuses `TinyNet`, the XOR data and the cross-entropy loss from `code/00_neural_net_torch.py`, and first runs that file so its training printout is kept. Then it sets seed 0 and builds a fresh `TinyNet` in 64-bit decimals (`.double()`, more precise than the default 32-bit). The one thing we change (the *variable*) is whether `.grad` is cleared between backward passes: (1) one forward + backward; (2) another forward + backward without clearing; (3) clear with `model.zero_grad()`, then forward + backward again. It never calls `optimizer.step()`, so the weights never change. Arm (1) is the *baseline* we compare against; arm (3) is the *control*: clearing should bring back exactly the baseline. To get one number per arm, the script lines up every parameter's gradient into one long vector and takes its length.

Before running, keep the 🧠 prediction unchanged and write your decision criterion. From the repository root (the `file.transformer` folder of the README quick start, not `~/py-practice`), run on the CPU. Every 🔬 command in this book uses the repository's own `.venv/bin/python`, which already has every package; your practice venv from §4.2 is not involved:

```bash
OMP_NUM_THREADS=4 .venv/bin/python code/research/experiments/ch04_gradient_accumulation.py --out work/chapters/ch04
```

Reference output **[run here]** (x86 CPU, four threads; full reference mode):

```text
[run here] CPU; chapter 04; mode=reference
arm | gradient_norm | max_delta_from_once
once | 0.116303 | 0
twice_no_clear | 0.232606 | 0.0485718
clear_then_once | 0.116303 | 0
```

Copy this results-table template into your log; add one row per printed arm or seed, including failures:

| arm / seed | metric and units | prediction | measured | interpretation / limitation |
|---|---|---|---|---|
| baseline | | | | |
| intervention / control | | | | |

Each row is one *arm* (one version of the procedure). `max_delta_from_once` is the biggest difference between any single gradient entry in that arm and the baseline. Explain why a doubled length alone would not prove that every single entry doubled; then find the line in the script that checks each entry (`assert torch.allclose(second, 2*first, ...)`). If the script had called `optimizer.step()` between the backward passes, the weights would change, so the second gradient would differ for a second reason; why would that spoil the comparison? If clearing failed to bring back the first gradient, suspect changing weights or randomness (such as dropout) before blaming the adding. The metric is the gradient length (`gradient_norm`) and the largest single-entry difference from the baseline (`max_delta_from_once`). Nothing is random once seed 0 is set, so the only variation is rounding in 64-bit decimals (around `1e-16`); the threshold you write before running is "equal within `1e-12`". What would change your mind: entries that did not exactly add up when inputs and weights were held fixed, or a clearing arm that did not return to the baseline.

**What this does not show.** It shows what `.backward()` does to `.grad` on one small network at fixed weights. It does not show how much a forgotten `zero_grad()` hurts a real training run (the weights move between passes, so the leftover gradient is from different weights), and it says nothing about layers that behave randomly, such as dropout.

### 🛠 Build: the artefact

Keep a gradient-buffer lifecycle table and an annotated training-loop sketch showing the reset boundary under `work/chapters/ch04/`. The driver saves `results.json`, `results.md`, `raw.txt` and `metadata.json` (command, environment and source hashes). Add your `log.md`, `abstract.md` and recorded explanation. The author's reference run is in `runs/research/reference/ch04/`; compare with it, do not copy it. Index the item in `work/chapters/README.md` for Chapter 50.

**Done when** this prints `ok`: your own run passes the chapter's checks (the length after two uncleared passes is twice the first within `1e-12`, and clearing brings the first gradient back exactly), you have written `abstract.md`, and your `log.md` holds your scored prediction (the last `grep` rejects the unedited template line). The command cannot read your training-loop sketch, which must mark which examples each update includes; check that yourself.

```bash
.venv/bin/python -c "import json; r={x[0]: x for x in json.load(open('work/chapters/ch04/results.json'))['rows']}; assert abs(r['twice_no_clear'][1] - 2*r['once'][1]) < 1e-12 and r['clear_then_once'][2] == 0" \
  && test -s work/chapters/ch04/abstract.md \
  && grep -E "^Prediction score: *(hit|near|miss)" work/chapters/ch04/log.md | grep -vq "hit / near" && echo ok
```

### 🗣 Speak: explain it out loud

**1. The 2-minute "what `.backward()` does to `.grad`" script.** Fill it in, record it (a phone memo is fine), listen once, and cross out any sentence your own numbers do not support.

- *Claim (20 s):* "`.backward()` ____ into `.grad` instead of replacing it: two backward passes without clearing give ____ the gradient."
- *Why (40 s):* "PyTorch keeps one gradient box (`.grad`) per parameter. Each backward pass ____ its new gradient to what is already in the box; only `zero_grad()` ____ it. The weights did not change, because ____."
- *Evidence (40 s):* "Gradient length after one pass: ____; after two without clearing: ____; after clearing and one more pass: ____. The script also checked every single entry: ____."
- *Caveat (20 s):* "Weights and inputs were held fixed and nothing was random, so this does not show ____." Close with one sentence on what you would test next.

**2. Whiteboard, from memory:** draw the weights and the gradient boxes (`.grad`) as separate boxes; trace forward, backward, `zero_grad()` and `optimizer.step()`, marking which box each step changes. Repeat tomorrow and a week later; keep the prompt and your corrected answer, which `code/research/anki_export.py` turns into flashcards (Chapter 38).

**3. Abstract (150 words, paper voice).** Write your own about your 🔬 result first, using your numbers. Then compare with this reference version:

> We test what .backward() does to an already stored gradient, holding the weights and inputs of the chapter's PyTorch XOR network fixed. On a fresh seed-0 TinyNet in 64-bit decimals, we compute the cross-entropy loss and call backward once, repeat forward and backward without clearing, then clear and repeat once more. The length of all gradients lined up into one vector was 0.116303 after one pass and 0.232606 after two uncleared passes. Clearing brought back the original length, with zero difference from the first gradient in every entry. A check of every entry confirmed the doubling. Here, backward adds to the stored gradient rather than replacing it. Adding gradients is not itself a mistake: combining batches on purpose can be correct when the loss scaling and update moment are stated. No update ran, so changing weights cannot explain the difference. Training must also handle dropout and changing batches.

**4. The senior researcher's follow-up question.** After your 2 minutes, expect: *"Your gradient length doubled. Couldn't that happen even if `.backward()` did something other than adding, say, if each entry changed by a different amount?"* Answer aloud before reading on. *(A good answer agrees that one summary number can hide entry-by-entry differences, then points to the stronger evidence: the script compares every entry with twice the first gradient (`torch.allclose`), and the clearing arm returns the first gradient with zero difference in every entry. It ends with what was not tested: changing weights and random layers.)*

**5. More research-discussion questions** (answer aloud, then read the model answer).

- *"Why not show the bug by training two models?"* *(Training changes the weights too, so two effects get mixed. Holding the weights fixed shows what backward does first; a training run can measure the consequences later.)*
- *"Can adding gradients on purpose stand in for a bigger batch?"* *(If the loss adds up over examples, weight each small batch's gradient by how many examples it holds and update once. Random or batch-dependent layers, such as dropout, can make the two differ.)*

### 📓 Act: the researcher's log

Create `work/chapters/ch04/log.md` with this entry (the fields of [`research_log_template.md`](../code/research/research_log_template.md), the same in every chapter):

```text
# Research log entry: Chapter 4, coding from zero
Date (include timezone):
Question:    After two identical backward passes with no clearing in between, is the gradient's length the same as after one, twice as big, or something else?
Prediction:  (🧠, written before reading on) same / twice / something else: __
Setup:       code/research/experiments/ch04_gradient_accumulation.py --out work/chapters/ch04; CPU, OMP_NUM_THREADS=4; seed 0; 64-bit; no optimizer.step()
Result:      gradient length once __, twice without clearing __, cleared then once __ (reference run: 0.116303, 0.232606, 0.116303); results.md, raw.txt
Interpretation (what you saw, kept separate from why you think it happened):
Surprise:    the number I got most wrong, and why I think I got it wrong
Prediction score: hit / near / miss
Decision:    continue / revise / stop, and why
Next:        one experiment that would tell two explanations apart, and how many minutes it would take
Critique received:
My response (agree / disagree, with evidence / next step):
```

**Score the prediction** before you plan the next experiment, and do not change what counts as success after seeing the output: "hit" if you said *twice*, "near" if you said bigger but not twice, "miss" for the same or smaller. Over months, the pattern of your misses is the log's most useful content. Add the whiteboard task to your flashcards and look back at this prediction in your monthly review ([`MENTOR.md`](../MENTOR.md)).

**Open questions this chapter leaves** (pick one for "Next"):

- How does backprop combine gradients when one value is used in several places in a network? ([Chapter 15](15_backprop_by_hand.md))
- How does adding up gradients interact with training on several GPUs at once? ([Chapter 36](36_experiments_one_gpu_to_many.md))

**Submit for critique.** Fill [`critique_prompt.md`](../code/research/critique_prompt.md) with your log entry, abstract, results table and raw output, and paste it into Claude Code or Codex together with [`rubric.md`](../code/research/rubric.md). The rubric scores five things: how exactly your claim is stated, whether the experiment could have shown you were wrong, whether the numbers support what you say, how clearly you wrote it, and how good your next step is. One command fills the prompt:

```bash
.venv/bin/python code/research/render_template.py code/research/critique_prompt.md \
  LOG_ENTRY=work/chapters/ch04/log.md ABSTRACT=work/chapters/ch04/abstract.md \
  RESULTS=work/chapters/ch04/results.md RAW=work/chapters/ch04/raw.txt > work/chapters/ch04/critique_prompt.txt
```

`critique_prompt.txt` is exactly what you paste; any slot you left unfilled stays visible as `{{SLOT}}` and is named on the terminal. Read the critique, wait at least an hour, then fill in the log's last two lines: the critique (with the model and date) under "Critique received", and three lines under "My response": **agree** / **disagree, with evidence** / **next step**.

## ✅ Check yourself

1. What does `source .venv/bin/activate` do, and when do you need it? *(enters the project's private Python; every new terminal)*
2. `a` has shape (2, 3). What are the shapes of `a.sum(axis=0)`, `a.sum(axis=-1, keepdims=True)`, `a.T`? *((3,), (2,1), (3,2))*
3. Can shapes (4, 1, 5) and (3, 1) broadcast? To what? *(yes → (4, 3, 5))*
4. A tensor has shape (2, 10, 512). Reshape it into 8 heads and put heads before words. Which calls? *(`.view(2, 10, 8, 64).transpose(1, 2)` → (2, 8, 10, 64))*
5. Why call `optimizer.zero_grad()`? *(gradients accumulate)*
6. What does `model.eval()` change? *(turns off dropout)*
7. What shape does `nn.Linear(512, 2048)` produce from input (3, 7, 512)? *((3, 7, 2048))*

**Sources.**

All URLs were opened on 2026-12-08. The library pages describe PyTorch 2.15 and NumPy 2.5, the versions installed here (Python 3.13.5, NumPy 2.5.4, PyTorch 2.15.0+cpu); the Python pages under `docs.python.org/3/` describe the current release. Each library rule cited below was also seen in a local run or in the lesson's own `[run here]` output. The Spark installation in §4.2 is recorded in Chapter 29.4 and is not covered here. The claim-by-claim table is in `runs/review_20261208/cite-a/sources_checked_04_coding.md` (local/historical artifact omitted).

**Primary sources**

- **[1]** *The Python Standard Library: `venv`*, Python Software Foundation, <https://docs.python.org/3/library/venv.html>: "lightweight "virtual environments", each with their own independent set of Python packages"; `python -m venv`; `source <venv>/bin/activate` and `<venv>\Scripts\activate.bat` (§4.2). Accessed 2026-12-08.
- **[2]** PyTorch Foundation, "PyTorch 2.9 Release Blog", <https://pytorch.org/blog/pytorch-2-9/>: "Enablement of Linux aarch64 binary wheel builds across all supported CUDA versions" and CUDA 13 wheels (§4.2). The wheel index <https://download.pytorch.org/whl/cu130/torch/> lists `cu130` wheels for `aarch64`. Accessed 2026-12-08.
- **[3]** NVIDIA, "DGX Spark" product page, <https://www.nvidia.com/en-us/products/workstations/dgx-spark/>: a 20-core Arm CPU and "up to 128 GB of unified system memory" (§4.2). Accessed 2026-12-08.
- **[4]** Astral, *uv* documentation, <https://docs.astral.sh/uv/> and <https://docs.astral.sh/uv/pip/packages/>: "An extremely fast Python package and project manager"; `uv venv`; `uv pip install` (§4.2). Accessed 2026-12-08.
- **[5]** *The Python Tutorial: Classes*, Python Software Foundation, <https://docs.python.org/3/tutorial/classes.html>: "class instantiation automatically invokes `__init__()` for the newly created class instance"; "Often, the first argument of a method is called `self`." [`__main__`](https://docs.python.org/3/library/__main__.html): "Code within this block won't run unless the module is executed in the top-level environment." (§4.3). Accessed 2026-12-08.
- **[6]** *NumPy v2.5 Manual: Broadcasting*, NumPy Developers, <https://numpy.org/doc/stable/user/basics.broadcasting.html>: shapes are compared from the trailing dimension; two dimensions are compatible "when they are equal, or one of them is 1" (§4.4). Accessed 2026-12-08.
- **[7]** *PyTorch 2.15 documentation*, PyTorch Foundation. [`Tensor.view`](https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.view.html): "The returned tensor shares the same data"; the new size "must be compatible with its original size and stride". [`torch.reshape`](https://docs.pytorch.org/docs/2.15/generated/torch.reshape.html): "When possible, the returned tensor will be a view of input. Otherwise, it will be a copy." (§4.5). [`Tensor.backward`](https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.backward.html): "This function accumulates gradients in the leaves" (§4.6, 🔬). [`torch.nn.Module`](https://docs.pytorch.org/docs/2.15/generated/torch.nn.Module.html): `state_dict()` returns "a dictionary containing references to the whole state of the module", with "Both parameters and persistent buffers"; `eval()` (§4.7). [`torch.nn.Linear`](https://docs.pytorch.org/docs/2.15/generated/torch.nn.Linear.html) (§4.7). [`torch.nn.CrossEntropyLoss`](https://docs.pytorch.org/docs/2.15/generated/torch.nn.CrossEntropyLoss.html): "The input is expected to contain the unnormalized logits for each class" (§4.8). Accessed 2026-12-08.

**Secondary sources to expand with**

- *The Python Tutorial: Classes*, <https://docs.python.org/3/tutorial/classes.html>, and the tutorial chapters around it, for §4.3.
- *NumPy: the absolute basics for beginners* (NumPy v2.5 Manual), <https://numpy.org/doc/stable/user/absolute_beginners.html>: "To add the rows or the columns in a 2D array, you would specify the axis." For §4.4.
- *PyTorch Tutorials: Learn the Basics*, <https://docs.pytorch.org/tutorials/beginner/basics/intro.html>: Tensors, Build Model, Automatic Differentiation, Optimization Loop, Save and Load. For §4.5 to §4.8.

**Unverified claims**

- Lists, slicing, dictionaries, loops and default arguments in §4.3, and NumPy slicing, `np.tril` and `np.where` masks in §4.4, were not matched to a documentation page today. The lesson's code blocks and `code/test_python_model_calls.py` exercise them.
- The default integer type `int64` (§4.4) was seen in a local run on Linux; the NumPy page that states the platform rule was not opened.
- The layer table in §4.7 (`nn.Embedding`, `nn.LayerNorm`, `nn.Dropout`, `nn.ModuleList`) was not checked row by row; `nn.Linear` and `nn.LayerNorm` pages were opened for Chapter 3.
- This section uses a bold label and not a `## Sources` heading because `code/test_python_model_calls.py` pins this lesson's list of headings.

Next: [Chapter 5: Sequences before Transformers →](05_sequences_before_transformers.md)
