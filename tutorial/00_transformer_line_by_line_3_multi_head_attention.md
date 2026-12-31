# The Transformer, line by line 3: multi-head attention

> **Level:** 201. Assumes you can run a Python file and have met tensors and their shapes ([Chapter 4](04_coding_from_zero.md)). Everything else is defined here at first use.
> **Goal:** Read lines 72 to 109 of `code/transformer.py` aloud, say what every name holds before and after each line, compute one attention head by hand, and prove with numbers that the batched class equals a loop over separate heads.
> **Code:** [code/transformer_lbl/part3.py](../code/transformer_lbl/part3.py) and [tests](../code/transformer_lbl/test_part3.py); the lines taught are in [code/transformer.py](../code/transformer.py) · notebook: [notebooks/nb00t_3_multi_head_attention.ipynb](../notebooks/nb00t_3_multi_head_attention.ipynb).
> **Time:** Four to six hours over several sittings. One source line per sitting is a normal pace.

This is part 3 of the section "The Transformer, line by line". The section quotes and explains every line of the program's reference implementation of the paper "Attention Is All You Need" (Vaswani et al., 2017, arXiv:1706.03762). The [section map](00_transformer_line_by_line_0_map_and_how_to_read.md) says who teaches which lines. This part owns lines 72 to 109: the class `MultiHeadAttention`.

The part before this one, [attention and masks](00_transformer_line_by_line_2_attention_and_masks.md), teaches the function `scaled_dot_product_attention`. This lesson calls that function and re-teaches it in a few sentences in §3.2. The part after this one is [feed-forward, residual, norm, encoder](00_transformer_line_by_line_4_feed_forward_residual_norm_encoder.md).

Faster treatments of the same ground exist. [Chapter 6](06_attention_intuition.md) gives the intuition for heads. [Chapter 7](07_transformer_architecture.md) places the class in the whole model. [Chapter 8](08_math_deep_dive.md) gives the block-matrix algebra. [Chapter 9](09_build_it_yourself.md) has you type a version yourself. [Chapter 10](10_training_and_inference.md) and [Chapter 15](15_backprop_by_hand.md) cover training and the backward pass. This lesson is the slow version: one line at a time.

## How to use this lesson

Every source line appears in a listing. A listing is a fenced block announced by a comment such as `lbl:code/transformer.py:84-84`. A test compares each listing with the file, so a listing cannot drift from the code.

Under each listing you find the same eight items, in the same order:

1. **Say it aloud**: the line as a spoken English sentence.
2. **What each name holds**: type, shape and real numbers.
3. **The mathematics** the line implements.
4. **The mechanics**: what the Python or PyTorch call does, first on a small example.
5. **Why the line is there**: what breaks without it.
6. **A common mistake** and its real error message or wrong number.
7. **Check yourself**, with a worked answer.
8. Between lines, **How to think** passages: the questions an expert asks while reading.

Every transcript in this lesson is real output. A transcript that follows a `part3:` comment is the output of one named item of the lesson's script. Run any item from the repository root:

**[run here]**

```bash
OMP_NUM_THREADS=4 .venv/bin/python code/transformer_lbl/part3.py list
OMP_NUM_THREADS=4 .venv/bin/python code/transformer_lbl/part3.py fixture
```

A transcript that follows a `part3-output` comment is the output of the Python block directly above it. Each Python block stands alone. Save it as a file in the repository root, or paste it into `OMP_NUM_THREADS=4 .venv/bin/python`. The tests run every block and compare every transcript, so the numbers you read are the numbers the code prints. The author's saved outputs are in runs/transformer_lbl_20261208/part3/ (local/historical artifact omitted).

Printed numbers are rounded to four decimals unless a block states otherwise; scientific notation shows smaller differences. The code computes with more digits. The sign `≈` means "approximately equal": displayed operands and results have been rounded. The script carries full precision between steps. If you add rounded products on paper, your last digit can differ by one.

## 3.1 The shape letters and the tiny model

A **tensor** is a block of numbers with a fixed number of axes. A tensor with one axis is a list of numbers (a **vector**). A tensor with two axes is a table (a **matrix**). The **shape** of a tensor is the length of each axis, written in parentheses. A shape `(1, 4, 4)` means: 1 item along axis 0, 4 along axis 1, 4 along axis 2, so 1 × 4 × 4 = 16 numbers.

`code/transformer.py` names the axis lengths with letters. This lesson uses the same letters, and spells them out here.

| Letter | Say | Meaning | Value in the tiny model |
|---|---|---|---|
| B | "batch size" | number of sentences processed together | 1 |
| S | "source length" | number of token positions in the source sentence | 4 |
| T | "target length", or in this class "the sequence length" | number of positions on the axis in question | 3 for the target, 4 for the source |
| D | "d model" | length of the vector that represents one position, written $d_\text{model}$ in the paper | 4 |
| H | "number of heads" | number of attention computations run side by side, written $h$ in the paper | 2 |
| Dk | "d k" | length of one head's query and key vectors, written $d_k$ in the paper; here Dk = D / H | 2 |
| V | "vocabulary size" | number of distinct tokens | 8 (not needed in this lesson) |
| Tq, Tk | "T q", "T k" | number of query positions, number of key positions | 4 and 4 in the encoder |

A **token** is one unit of text, stored as a whole number called its id. A **position** is a place in the sentence: position 0 is the first token.

Every lesson of the section uses the same small model, built by `common.tiny_model()`, and the same example sentence, `common.tiny_batch()`. The model is untrained: its weights are random numbers drawn with a fixed seed, so every run prints the same values. This lesson studies one module of that model: the self-attention of the single encoder layer. This is the tensor that reaches it, and the mask that goes with it.

<!-- part3:fixture -->
```
the shared tiny model: d_model D = 4, n_heads H = 2, so d_k Dk = 4 // 2 = 2
src token ids: [[3, 5, 4, 0]]   (B = 1 sentence, S = 4 positions, id 0 = <pad>)
module: model.encoder.layers[0].self_attn  ->  MultiHeadAttention
mha.h = 2, mha.d_k = 2

x = pos_enc(src_embed(src)): shape (1, 4, 4)
  [0]
    [+0.3810, +0.5449, -2.2455, -0.0412]
    [+0.8080, -0.8865, +0.2420, -0.7318]
    [-0.5490, -0.6978, -1.0100, +0.3114]
    [+1.1932, -0.8716, +0.9619, +2.2461]
  rows are positions 0..3, columns are the D = 4 features

mask = make_pad_mask(src): shape (1, 1, 1, 4), dtype torch.bool
  [[[[True, True, True, False]]]]
```

Read the transcript slowly.

- `src` holds four token ids. The last id is 0, the padding token. **Padding** fills a short sentence up to the length of the batch. It carries no meaning, so no position may read from it.
- `x` has shape `(1, 4, 4)`: B = 1 sentence, S = 4 positions, D = 4 numbers per position. Row 0 is the vector for position 0. The parts on [embeddings and positions](00_transformer_line_by_line_1_config_embeddings_positions.md) explain how these 16 numbers were produced. Here they are the input.
- `mask` has shape `(1, 1, 1, 4)` and holds `True, True, True, False`. `True` means "this position is a real token, you may read from it". `False` marks the padding position.

> **Mental model.** Multi-head attention takes one vector per position and returns one vector per position, the same shape. First, learned linear layers mix each input vector's features into query, key and value vectors. Each projected vector is then cut into H pieces, so each head can use information from every input feature. Attention runs once per head. The heads' outputs are joined and mixed by an output linear layer.

## 3.2 What the attention function does, in five sentences

The class in this lesson does not compute attention itself. It prepares three tensors and passes them to `scaled_dot_product_attention` (lines 49 to 69, taught in [part 2](00_transformer_line_by_line_2_attention_and_masks.md)). You need this much of it here.

Each position has a **query** vector $q$ (what it is looking for), a **key** vector $k$ (what it offers) and a **value** vector $v$ (what it hands over). The function computes one **score** for each pair of a query position and a key position: the dot product $q \cdot k$ divided by $\sqrt{d_k}$. A **dot product** multiplies two vectors entry by entry and adds the products. Where the mask is `False`, the score is replaced by the most negative number the number type can hold. **Softmax** then turns each query's row of scores into a row of **attention weights**: numbers from 0 to 1 that sum to 1, larger where the score was larger. With the finite scores used here, a masked position gets weight 0 if that query has at least one allowed key. If every key is masked, all scores become the same finite minimum; softmax returns uniform weights over the forbidden keys. Keep at least one allowed key per query in these examples. Before dropout, the output for a query is the weighted average of the value vectors, using those weights. The paper writes this as Equation (1) in §3.2.1:

$$\text{Attention}(Q, K, V) = \text{softmax}\!\left(\frac{QK^\top}{\sqrt{d_k}}\right)V$$

Say it: "attention of Q, K and V equals the softmax of Q times K transpose over the square root of d k, times V." $Q$ is the matrix whose rows are the query vectors, $K$ the matrix of key vectors, $V$ the matrix of value vectors, and $K^\top$ ("K transpose") is $K$ with rows and columns exchanged.

### 🧠 Think: the question behind this chapter

The question this class answers is from §3.2.2 of the paper (Vaswani et al., 2017; see the [explainer](../paper/explainers/attention_is_all_you_need_1706.03762.md)): one attention computation gives each position one set of weights, and so one average. Can a layer look at several things at once with a similar computational cost?

The authors' answer was to learn query, key and value projections, split their outputs into pieces and run one attention per piece. Before that paper, attention in translation models used one set of weights per output step (Bahdanau et al., 2014, as [Chapter 5](05_sequences_before_transformers.md) recounts).

Two predictions. Write them in your log before continuing.

1. The model width D stays fixed. The number of heads goes from one, to two, to four. Does the number of learned parameters of the class go up, go down, or stay the same? Prediction: ____
2. The tiny model is untrained. For the same query position, do its two heads give the same row of attention weights, nearly the same, or clearly different rows? Prediction: ____

§3.13 tests the first prediction and §3.12 the second.

## 3.3 Lines 72 to 81: the banner, the class statement and the docstring

<!-- lbl:code/transformer.py:72-75 -->
```python
# ---------------------------------------------------------------------------
# Sec 3.2.2 -- Multi-Head Attention
# ---------------------------------------------------------------------------
class MultiHeadAttention(nn.Module):
```

**Say it aloud.** Lines 72 to 74: "comment: section three point two point two, multi-head attention." Line 75: "class MultiHeadAttention, which inherits from n n dot Module, colon."

**What each line is.** A line that starts with `#` is a **comment**. Python ignores it. These three comments tell a human reader which section of the paper the next class implements. Line 75 is a **class statement**. A **class** is a recipe for making objects; an object made from a class is an **instance**. The name in parentheses, `nn.Module`, is the **base class**: `MultiHeadAttention` receives every method that `nn.Module` defines. We say `MultiHeadAttention` *inherits from* or *subclasses* `nn.Module`. The name `nn` is the package `torch.nn`, imported on line 19 of the file.

**The mechanics: what `nn.Module` is.** `nn.Module` is PyTorch's base class for anything that holds learnable numbers and computes something with them. **[from docs]** The page [torch.nn.Module](https://docs.pytorch.org/docs/stable/generated/torch.nn.Module.html) says: "Base class for all neural network modules." and "Your models should also subclass this class." A subclass gets these abilities without writing them:

- It keeps a register of every sub-module and every parameter assigned to it as an attribute. A **parameter** is a tensor of numbers that training changes. The docs: "Submodules assigned in this way will be registered, and will also have their parameters converted when you call to(), etc."
- `module.parameters()` lists all of them, so an optimizer can update them.
- `module(inputs)` runs the method named `forward`.
- `module.train()` and `module.eval()` switch between training mode and evaluation mode.

Here is inheritance on a three-line example, before PyTorch.

```python
class Parent:
    def __init__(self):
        self.register = []            # the parent sets up a list
        print("Parent.__init__ ran")

    def add(self, name):
        self.register.append(name)


class Child(Parent):                  # Child inherits from Parent
    def __init__(self):
        super().__init__()            # run Parent.__init__ on this same object
        self.add("first")             # the inherited method works: the list exists


c = Child()
print(c.register)
print(isinstance(c, Parent))
```

<!-- part3-output -->
```
Parent.__init__ ran
['first']
True
```

`Child` never defines `add`, yet `c` has it. `isinstance(c, Parent)` is `True`: a `Child` is also a `Parent`.

**Why the line is there.** Without `(nn.Module)` the four layers made in `__init__` would be plain attributes. `model.parameters()` would not find them, and the optimizer would train nothing in this class.

**A common mistake.** Writing `class MultiHeadAttention:` with no base class. The object can still be built, but it cannot be called:

```python
import torch
import torch.nn as nn


class NoBase:                              # forgot (nn.Module)
    def __init__(self):
        self.layer = nn.Linear(3, 2)

    def forward(self, x):
        return self.layer(x)


m = NoBase()
try:
    m(torch.zeros(3))
except TypeError as err:
    print("TypeError:", err)
print(hasattr(m, "parameters"))
```

<!-- part3-output -->
```
TypeError: 'NoBase' object is not callable
False
```

**Check yourself.** Which three abilities does line 75 buy? *(A register of sub-modules and parameters; calling the object runs `forward`; `train()` and `eval()` switch modes. All come from `nn.Module`.)*

<!-- lbl:code/transformer.py:76-81 -->
```python
    """MultiHead(Q,K,V) = Concat(head_1, ..., head_h) W^O
       head_i = Attention(Q W_i^Q, K W_i^K, V W_i^V)

    The h per-head matrices W_i^Q (D x Dk) are stored side by side as one
    D x D linear layer; splitting its output into H chunks is equivalent.
    """
```

**Say it aloud.** "Docstring. Multi-head of Q, K, V equals the concatenation of head one through head h, times W O. Head i equals attention of Q times W i Q, K times W i K, V times W i V. The h per-head matrices W i Q, each D by D k, are stored side by side as one D by D linear layer; splitting its output into H chunks is equivalent."

**What it is.** A string in triple quotes placed first in a class is its **docstring**. Python stores it as `MultiHeadAttention.__doc__`. It does nothing at run time. It makes two claims. The first two lines copy the paper's equations. The last two lines make an engineering claim: one big matrix replaces h small ones. §3.11 proves that claim with numbers.

**The mathematics.** §3.2.2 of the paper gives two equations:

$$\text{MultiHead}(Q, K, V) = \text{Concat}(\text{head}_1, \ldots, \text{head}_h)\,W^O$$

$$\text{where } \text{head}_i = \text{Attention}(QW_i^Q,\; KW_i^K,\; VW_i^V)$$

and the sizes: "Where the projections are parameter matrices $W_i^Q \in \mathbb{R}^{d_\text{model} \times d_k}$, $W_i^K \in \mathbb{R}^{d_\text{model} \times d_k}$, $W_i^V \in \mathbb{R}^{d_\text{model} \times d_v}$ and $W^O \in \mathbb{R}^{hd_v \times d_\text{model}}$."

Every symbol, defined:

| Symbol | Say | Meaning | Tiny model |
|---|---|---|---|
| $Q$, $K$, $V$ | "Q, K, V" | matrices with one row per position and $d_\text{model}$ columns: the inputs used as queries, keys and values | each 4 × 4 |
| $h$ | "h" | the number of heads | 2 |
| $i$ | "i" | the index of one head, from 1 to $h$ (Python counts from 0) | 1, 2 |
| $d_\text{model}$ | "d model" | width of the model, D | 4 |
| $d_k$ | "d k" | width of one head's queries and keys, Dk | 2 |
| $d_v$ | "d v" | width of one head's values; the paper sets $d_v = d_k$ | 2 |
| $W_i^Q$ | "W i Q" | head $i$'s query projection, a $d_\text{model} \times d_k$ matrix of learned numbers | 4 × 2 |
| $W_i^K$, $W_i^V$ | "W i K", "W i V" | the same for keys and values | 4 × 2 |
| $QW_i^Q$ | "Q times W i Q" | matrix product: every row of $Q$ becomes a row of $d_k$ numbers | 4 × 2 |
| $\in \mathbb{R}^{a \times b}$ | "is a real matrix with a rows and b columns" | | |
| $\text{Attention}$ | | Equation (1), §3.2 above | |
| $\text{head}_i$ | "head i" | the output of attention number $i$: one row of $d_v$ numbers per query position | 4 × 2 |
| $\text{Concat}$ | "concatenate" | place the heads' rows side by side, giving $h \cdot d_v$ columns | 4 × 4 |
| $W^O$ | "W O" | the output projection, $hd_v \times d_\text{model}$ | 4 × 4 |

The word **projection** means "multiply by a matrix that maps a vector to a vector of another length". In the paper a vector is a row and stands on the left of the matrix: $qW$.

**How to think.** An expert reading this docstring asks three questions, in order. Where are the $h$ separate matrices in the code? (There are none: one D × D layer per role.) Does the code have terms the equations lack? (Yes: `nn.Linear` adds a bias vector, §3.6.) Where does the concatenation happen? (Line 106.) Keep these three in mind.

**Check yourself.** In the base model of the paper, $d_\text{model} = 512$ and $h = 8$. What are the sizes of $W_3^Q$ and $W^O$? *($d_k = 512/8 = 64$, so $W_3^Q$ is 512 × 64. $W^O$ is $hd_v \times d_\text{model}$ = 512 × 512. §3.2.2: "we employ h = 8 parallel attention layers, or heads. For each of these we use dk = dv = dmodel/h = 64.")*

## 3.4 Lines 82 to 84: `__init__` and `super().__init__()`

<!-- lbl:code/transformer.py:82-83 -->
```python

    def __init__(self, d_model, n_heads, dropout=0.1):
```

**Say it aloud.** Line 82 is blank. Line 83: "define dunder init, taking self, d model, n heads, and dropout with default zero point one."

**What each name holds.** `__init__` ("dunder init": two underscores each side) is the method Python runs when you build an instance. Writing `MultiHeadAttention(4, 2, 0.0)` creates an empty object and then calls `__init__(self, 4, 2, 0.0)` on it.

- `self`: the instance under construction. Python passes it automatically.
- `d_model`: an `int`, the model width D. The tiny model passes 4.
- `n_heads`: an `int`, the number of heads H. The tiny model passes 2.
- `dropout`: a `float` between 0 and 1. `dropout=0.1` is a **default argument**: a caller who gives only two arguments gets 0.1. The paper's base model uses $P_{drop} = 0.1$ (§5.4). The tiny model passes 0.0.

The blank line 82 separates the docstring from the first method. Python ignores blank lines.

**A common mistake.** Passing the arguments in the wrong order. `MultiHeadAttention(2, 4)` asks for width 2 and 4 heads, and line 85 stops it. Name the arguments when in doubt: `MultiHeadAttention(d_model=4, n_heads=2)`.

<!-- lbl:code/transformer.py:84-84 -->
```python
        super().__init__()
```

**Say it aloud.** "Call super, then call its dunder init." Or in plain words: "run the parent class's set-up first."

**The mechanics.** `super()` returns a stand-in for the parent class, bound to this object. **[from docs]** [Built-in functions: super](https://docs.python.org/3/library/functions.html#super): "Return a proxy object that delegates method calls to a parent or sibling class of type." So `super().__init__()` runs `nn.Module.__init__` on `self`. That method creates the empty registers (`_parameters`, `_modules`, `_buffers`) and sets `self.training = True`. You saw the pattern in the `Parent` and `Child` example of §3.3.

**Why the line is there.** Line 88 assigns a layer to `self.w_q`. `nn.Module` intercepts that assignment and writes the layer into the register `_modules`. The register must exist first. **[from docs]** The Module page: "an `__init__()` call to the parent class must be made before assignment on the child."

**A common mistake: forgetting the line.** Here is the real error, and the working version.

```python
import torch.nn as nn


class Forgot(nn.Module):
    def __init__(self):
        self.layer = nn.Linear(3, 2)       # no super().__init__() before this


try:
    Forgot()
except AttributeError as err:
    print("AttributeError:", err)


class Remembered(nn.Module):
    def __init__(self):
        super().__init__()
        self.layer = nn.Linear(3, 2)


m = Remembered()
print("registered sub-modules:", list(m._modules))
print("parameters:", [(name, tuple(p.shape)) for name, p in m.named_parameters()])
print("training mode:", m.training)
```

<!-- part3-output -->
```
AttributeError: cannot assign module before Module.__init__() call
registered sub-modules: ['layer']
parameters: [('layer.weight', (2, 3)), ('layer.bias', (2,))]
training mode: True
```

Read the error message aloud: "cannot assign module before Module dot dunder init call." It names the cure.

**Check yourself.** Does `super().__init__()` need arguments here? *(No. `nn.Module.__init__` takes none. `d_model` and the others belong to this class, not to the parent.)*

## 3.5 Lines 85 to 87: the assertion and the head size

<!-- lbl:code/transformer.py:85-85 -->
```python
        assert d_model % n_heads == 0, "d_model must be divisible by n_heads"
```

**Say it aloud.** "Assert that d model modulo n heads equals zero; otherwise fail with the message: d model must be divisible by n heads."

**The mechanics.** `%` is the **modulo** operator: the remainder after whole-number division. `7 % 2` is 1 because 7 = 3 × 2 + 1. `==` compares two values and gives `True` or `False`. `assert condition, message` does nothing when the condition is `True` and raises `AssertionError(message)` when it is `False`. **[from docs]** [The assert statement](https://docs.python.org/3/reference/simple_stmts.html#the-assert-statement) gives the equivalent code: `if __debug__: if not expression1: raise AssertionError(expression2)`. **[from docs]** [Binary arithmetic operations](https://docs.python.org/3/reference/expressions.html#binary-arithmetic-operations): "The % (modulo) operator yields the remainder from the division of the first argument by the second."

**The mathematics.** Each head receives $d_k = d_\text{model}/h$ numbers. That must be a whole number, because a vector cannot have 1.33 entries. $d_\text{model}/h$ is whole exactly when the remainder of the division is 0.

**Why the line is there.** Line 98 cuts each D-vector into H pieces of Dk numbers. H × Dk must equal D. Run the check for a width that divides and one that does not, and see what line 98 would do without the assertion.

```python
import sys
sys.path.insert(0, "code")
import torch
from transformer import MultiHeadAttention

for d_model, n_heads in ((4, 2), (4, 3), (512, 8)):
    print(f"{d_model} % {n_heads} = {d_model % n_heads}    {d_model} // {n_heads} = {d_model // n_heads}"
          f"    {n_heads} * {d_model // n_heads} = {n_heads * (d_model // n_heads)}")

try:
    MultiHeadAttention(4, 3)
except AssertionError as err:
    print("AssertionError:", err)

# what line 98 would do if the assertion were missing: 16 numbers cannot fill 1*4*3*1 = 12 slots
x = torch.zeros(1, 4, 4)
try:
    x.view(1, 4, 3, 4 // 3)
except RuntimeError as err:
    print("RuntimeError:", err)
```

<!-- part3-output -->
```
4 % 2 = 0    4 // 2 = 2    2 * 2 = 4
4 % 3 = 1    4 // 3 = 1    3 * 1 = 3
512 % 8 = 0    512 // 8 = 64    8 * 64 = 512
AssertionError: d_model must be divisible by n_heads
RuntimeError: shape '[1, 4, 3, 1]' is invalid for input of size 16
```

With D = 4 and H = 3, floor division gives Dk = 1, and 3 × 1 = 3 is not 4. One number per position would have no head. The assertion reports the cause in words. Without it, the failure appears later, in `view`, with a message about sizes that does not name the cause.

**A common mistake.** Relying on `assert` to check user input in a deployed program. Python removes assertions when it runs with the `-O` option. **[from docs]** The same page: "The current code generator emits no code for an assert statement when optimization is requested at compile time." Here the assertion guards a programmer's choice of two constants, which is the intended use.

**Check yourself.** Which of these pass line 85: (D, H) = (512, 8), (512, 6), (1024, 16), (6, 4)? *(512 % 8 = 0 passes. 512 % 6 = 2 fails. 1024 % 16 = 0 passes. 6 % 4 = 2 fails.)*

<!-- lbl:code/transformer.py:86-87 -->
```python
        self.h = n_heads
        self.d_k = d_model // n_heads
```

**Say it aloud.** "Self dot h gets n heads. Self dot d k gets d model floor-divided by n heads."

**What each name holds.** After these lines the tiny model's module has `self.h = 2` and `self.d_k = 2`, both Python `int`s. They are plain attributes, not parameters: training never changes them. Lines 98 and 106 read them.

**The mechanics.** `=` stores the value on the right under the name on the left. `self.h = ...` stores it on the instance, so other methods can read it later. `//` is **floor division**: divide and drop the fraction. `4 // 2` is `2`, an `int`. `4 / 2` is `2.0`, a `float`, and a float is not allowed as a shape. **[from docs]** [Binary arithmetic operations](https://docs.python.org/3/reference/expressions.html#binary-arithmetic-operations): "floor division of integers results in an integer".

**The mathematics.** §3.2.2: "For each of these we use dk = dv = dmodel/h = 64." The code computes one number, `d_k`, and uses it for the values too, because $d_v = d_k$.

**Why the lines are there.** `d_model` is not stored. The class recovers it as `self.h * self.d_k` on line 106. That product equals `d_model` only because line 85 passed.

**A common mistake.** Writing `self.d_k = d_model / n_heads`. The value is `2.0`, and line 98 then fails:

```python
import torch

x = torch.zeros(1, 4, 4)
d_k = 4 / 2
print(type(d_k).__name__, d_k)
try:
    x.view(1, 4, 2, d_k)
except TypeError as err:
    print("TypeError:", str(err).splitlines()[0])
```

<!-- part3-output -->
```
float 2.0
TypeError: view(): argument 'size' failed to unpack the object at pos 4 with error "type must be tuple of ints,but got float"
```

**Check yourself.** For the paper's "big" model, D = 1024 and H = 16 (Table 3). What does line 87 store? *(`1024 // 16 = 64`. The big model has more heads of the same size as the base model.)*

## 3.6 Lines 88 to 91: the four linear layers

<!-- lbl:code/transformer.py:88-91 -->
```python
        self.w_q = nn.Linear(d_model, d_model)
        self.w_k = nn.Linear(d_model, d_model)
        self.w_v = nn.Linear(d_model, d_model)
        self.w_o = nn.Linear(d_model, d_model)
```

**Say it aloud.** "Self dot w q gets a linear layer from d model inputs to d model outputs." The same sentence for `w_k`, `w_v` and `w_o`. The names stand for $W^Q$, $W^K$, $W^V$ and $W^O$.

**The mechanics: what `nn.Linear` computes.** **[from docs]** [torch.nn.Linear](https://docs.pytorch.org/docs/stable/generated/torch.nn.Linear.html): "Applies an affine linear transformation to the incoming data: $y = xA^T + b$". Say it: "y equals x times A transpose, plus b."

- $x$ is the input: a vector of `in_features` numbers, or any tensor whose last axis has that length. The docs give the input shape as $(*, H_{in})$, "where ∗ means any number of dimensions including none".
- $A$ is the layer's **weight**, a matrix "of shape (out_features, in_features)". It is stored as `layer.weight`.
- $b$ is the layer's **bias**, a vector "of shape (out_features)". It is stored as `layer.bias`.
- Output entry number $c$ is: row $c$ of $A$, dot $x$, plus $b_c$. In symbols, $y_c = \sum_{i} A_{c,i}\,x_i + b_c$.

Read $\sum_i$ as "sum over i". Say the whole formula: "y sub c equals the sum over i of A sub c comma i times x sub i, plus b sub c." Hold $c$ fixed: it selects one output feature. Let $i$ run over all input features, from 0 to `in_features - 1`, and add their contributions. Here $i$ indexes input features, not the heads indexed by $i$ in §3.3.

First on three numbers, with weights chosen by hand so that you can check the arithmetic in your head.

```python
import torch
import torch.nn as nn

layer = nn.Linear(3, 2)                       # in_features = 3, out_features = 2
with torch.no_grad():                         # set the numbers by hand for the example
    layer.weight.copy_(torch.tensor([[1.0, 2.0, 3.0],
                                     [0.0, -1.0, 0.5]]))
    layer.bias.copy_(torch.tensor([10.0, 20.0]))
x = torch.tensor([1.0, 1.0, 2.0])
print("weight shape", tuple(layer.weight.shape), " bias shape", tuple(layer.bias.shape))
print("layer(x)       =", layer(x).tolist())
print("x @ A.T + b    =", (x @ layer.weight.T + layer.bias).tolist())
print("y[0] by hand   =", 1.0 * 1.0 + 2.0 * 1.0 + 3.0 * 2.0 + 10.0)
print("y[1] by hand   =", 0.0 * 1.0 + -1.0 * 1.0 + 0.5 * 2.0 + 20.0)
batch = torch.ones(5, 7, 3)                   # any leading axes are allowed
print("input (5, 7, 3) -> output", tuple(layer(batch).shape))
```

<!-- part3-output -->
```
weight shape (2, 3)  bias shape (2,)
layer(x)       = [19.0, 20.0]
x @ A.T + b    = [19.0, 20.0]
y[0] by hand   = 19.0
y[1] by hand   = 20.0
input (5, 7, 3) -> output (5, 7, 2)
```

`with torch.no_grad():` tells PyTorch not to record the operations inside it for training. The `@` operator is matrix multiplication. `.T` is the transpose. The last line shows the property this class depends on: a linear layer acts on the last axis only and leaves all other axes alone. A `(B, T, D)` tensor goes in, a `(B, T, D)` tensor comes out, and every position is transformed by the same matrix.

**What each name holds.** After line 91 the tiny model's module owns four layers, each with a 4 × 4 weight and a bias of 4 numbers. These are the actual values.

<!-- part3:weights -->
```
mha.w_q.weight: shape (4, 4)
  [+0.8534, -0.5479, +0.1660, -0.0747]
  [-0.1824, -0.1934, +0.5503, +0.0414]
  [-0.8432, -0.5113, -0.2952, +0.4358]
  [-0.5604, +0.8166, -0.1929, -0.1555]
mha.w_q.bias: shape (4,)
  [-0.4660, +0.4442, +0.3802, -0.4988]

mha.w_k.weight: shape (4, 4)
  [+0.6786, +0.4353, +0.7345, +0.5009]
  [-0.2627, -0.5746, -0.0644, +0.7168]
  [-0.2907, -0.8031, +0.3550, +0.8431]
  [-0.2465, -0.7171, -0.7855, +0.2170]
mha.w_k.bias: shape (4,)
  [+0.4704, +0.3369, -0.2180, -0.1258]

mha.w_v.weight: shape (4, 4)
  [-0.0656, -0.4373, +0.1751, +0.3289]
  [+0.6888, +0.6724, -0.1296, -0.7636]
  [-0.7826, +0.8086, +0.3828, +0.3775]
  [-0.7493, +0.8020, +0.8204, +0.7819]
mha.w_v.bias: shape (4,)
  [+0.1962, +0.0300, -0.2440, +0.2366]

mha.w_o.weight: shape (4, 4)
  [-0.7306, -0.3268, -0.5956, +0.8201]
  [-0.3721, -0.3954, +0.4537, -0.4006]
  [-0.4265, -0.0758, -0.0832, -0.6746]
  [+0.7220, -0.3820, +0.3072, +0.7533]
mha.w_o.bias: shape (4,)
  [+0.4736, +0.3175, +0.4747, -0.0362]

named parameters:
  w_q.weight  shape (4, 4)  16 numbers
  w_q.bias    shape (4,)     4 numbers
  w_k.weight  shape (4, 4)  16 numbers
  w_k.bias    shape (4,)     4 numbers
  w_v.weight  shape (4, 4)  16 numbers
  w_v.bias    shape (4,)     4 numbers
  w_o.weight  shape (4, 4)  16 numbers
  w_o.bias    shape (4,)     4 numbers
  total 80
```

Where do these numbers come from? The weights were set by Xavier uniform initialisation when the whole model was built (that line belongs to [part 5](00_transformer_line_by_line_5_decoder_and_full_model.md); the method is from Glorot and Bengio, 2010). The biases keep the default of `nn.Linear`. **[from docs]** The Linear page: "the values are initialized from $\mathcal{U}(-\sqrt{k}, \sqrt{k})$ where $k = \frac{1}{\text{in\_features}}$". Here $k = 1/4$, so every bias lies between −0.5 and +0.5. Check the four bias rows above: they do.

**The mathematics: one layer on the real tensor.** Apply `mha.w_q` to position 0 of `x`, one output entry at a time.

<!-- part3:linear -->
```
mha.w_q(x) is  y = x A^T + b  with A = mha.w_q.weight (4, 4) and b = mha.w_q.bias (4,)
x[0, 0] = [+0.3810, +0.5449, -2.2455, -0.0412]
  y[0, 0, 0] = A[0] . x[0, 0] + b[0]
        ≈ (+0.8534)(+0.3810) + (-0.5479)(+0.5449) + (+0.1660)(-2.2455) + (-0.0747)(-0.0412) + (-0.4660)
        ≈ +0.3252 -0.2986 -0.3728 +0.0031 -0.4660
        ≈ -0.8091
  y[0, 0, 1] = A[1] . x[0, 0] + b[1]
        ≈ (-0.1824)(+0.3810) + (-0.1934)(+0.5449) + (+0.5503)(-2.2455) + (+0.0414)(-0.0412) + (+0.4442)
        ≈ -0.0695 -0.1054 -1.2357 -0.0017 +0.4442
        ≈ -0.9681
  y[0, 0, 2] = A[2] . x[0, 0] + b[2]
        ≈ (-0.8432)(+0.3810) + (-0.5113)(+0.5449) + (-0.2952)(-2.2455) + (+0.4358)(-0.0412) + (+0.3802)
        ≈ -0.3213 -0.2786 +0.6629 -0.0180 +0.3802
        ≈ +0.4253
  y[0, 0, 3] = A[3] . x[0, 0] + b[3]
        ≈ (-0.5604)(+0.3810) + (+0.8166)(+0.5449) + (-0.1929)(-2.2455) + (-0.1555)(-0.0412) + (-0.4988)
        ≈ -0.2135 +0.4450 +0.4331 +0.0064 -0.4988
        ≈ +0.1722
by hand : [-0.8091, -0.9681, +0.4253, +0.1722]
mha.w_q : [-0.8091, -0.9681, +0.4253, +0.1722]
x @ A.T + b equals mha.w_q(x) everywhere: True

mha.w_q(x): shape (1, 4, 4)
  [0]
    [-0.8091, -0.9681, +0.4253, +0.1722]
    [+0.8042, +0.5712, -0.2383, -1.6084]
    [-0.7431, +0.1365, +1.6337, -0.6145]
    [+1.0216, +1.0175, +0.5146, -2.4140]
```

Each printed line is one dot product plus one bias: four multiplications and four additions. The hand result equals the layer's output.

**How the code differs from the paper, and why it is still the same computation.** Three differences matter. State them precisely.

1. *Row convention.* The paper writes $QW_i^Q$ with $W$ of size $d_\text{model} \times d_k$. PyTorch stores $A$ with shape (out, in) and computes $xA^\top$. So the paper's $W$ is the transpose of PyTorch's `weight`.
2. *One matrix for all heads.* The paper has $h$ matrices $W_i^Q$, each $d_\text{model} \times d_k$. Place them side by side and you get one matrix of size $d_\text{model} \times h\,d_k = d_\text{model} \times d_\text{model}$. The code stores that one matrix. In PyTorch's layout head $i$ owns rows $i \cdot Dk$ to $(i+1) \cdot Dk - 1$ of `weight`, where $i$ now counts from 0 as Python does: the paper's head 1 is head 0 here. In the tiny model head 0 owns rows 0 and 1, and head 1 owns rows 2 and 3. §3.11 proves this with numbers.
3. *Bias.* The paper's equations in §3.2.2 contain no bias term. `nn.Linear` adds one by default, and this file keeps it. That adds D numbers per layer. The parameter count in §3.13 includes them.

**Why the lines are there.** Without `w_q` and `w_k`, every head would compare raw slices of `x`. For a fixed input, its scores would have no learned query or key projection. The value projection `w_v` and output projection `w_o` would still be trainable. Earlier layers could also learn to change `x`. Without `w_o` the heads' outputs would stay in separate slots (§3.9 measures the change).

**A common mistake.** Reading `layer.weight` as "in by out". Use a non-square layer to see which is which: `nn.Linear(3, 2).weight.shape` is `(2, 3)`, printed in the example above. Because all four layers here are square, a wrong transpose gives no error, only wrong numbers.

**Check yourself.** `nn.Linear(512, 512)` holds how many numbers? *(512 × 512 = 262,144 weights plus 512 biases = 262,656.)*

## 3.7 Lines 92 to 94: dropout and the stored attention weights

<!-- lbl:code/transformer.py:92-92 -->
```python
        self.dropout = nn.Dropout(dropout)
```

**Say it aloud.** "Self dot dropout gets a dropout layer with probability dropout."

**The mechanics.** **Dropout** is a training aid: it sets randomly chosen entries of a tensor to zero, so the model cannot depend on any single entry (Srivastava et al., 2014). **[from docs]** [torch.nn.Dropout](https://docs.pytorch.org/docs/stable/generated/torch.nn.Dropout.html): "During training, randomly zeroes some of the elements of the input tensor with probability p." and "the outputs are scaled by a factor of $\frac{1}{1-p}$ during training. This means that during evaluation the module simply computes an identity function." On eight ones:

```python
import torch
import torch.nn as nn

torch.manual_seed(0)
drop = nn.Dropout(0.5)
ones = torch.ones(8)
drop.train()                                   # training mode
print("train:", drop(ones).tolist())
drop.eval()                                    # evaluation mode
print("eval: ", drop(ones).tolist())
print("parameters:", len(list(drop.parameters())))
```

<!-- part3-output -->
```
train: [0.0, 0.0, 2.0, 0.0, 0.0, 0.0, 2.0, 2.0]
eval:  [1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0]
parameters: 0
```

In training mode some entries are 0 and the survivors are 1 / (1 − 0.5) = 2. In evaluation mode nothing changes. The layer has no parameters.

**What it holds here.** The tiny model passes `dropout=0.0`, and `common.tiny_model()` calls `model.eval()`. Either fact alone makes this layer do nothing, so every number in this lesson is repeatable. Line 104 hands this layer to the attention function, which applies it to the attention weights (lines 65 to 68, taught in [part 2](00_transformer_line_by_line_2_attention_and_masks.md)).

**Why the line is there.** A layer made in `__init__` and stored on `self` is registered, so `model.eval()` reaches it. A dropout layer created inside `forward` on every call would always be in training mode.

**A common mistake.** Testing a model without calling `model.eval()`. With p above 0, two calls on the same input then give different outputs.

<!-- lbl:code/transformer.py:93-94 -->
```python
        self.attn = None  # last attention weights, kept for visualisation

```

**Say it aloud.** "Self dot attn gets None. Comment: last attention weights, kept for visualisation." Line 94 is blank and ends the method.

**What it holds.** `None` is Python's value for "nothing yet". Line 104 replaces it on every call with a tensor of shape (B, H, Tq, Tk). It is a plain attribute and not a parameter. It is not in `state_dict()`, the dictionary of tensors that a checkpoint stores, so a saved and reloaded model starts with `attn = None` again.

```python
import sys
sys.path.insert(0, "code/transformer_lbl")
import part3

mha, x, mask = part3.fixture()
mha.attn = None                                # as it is straight after __init__
print("before any call:", mha.attn)
out = mha(x, x, x, mask)                       # calling the module runs forward
print("after one call: ", tuple(mha.attn.shape))
out2 = mha(x[:, :2], x, x, mask)               # only 2 query positions this time
print("after another:  ", tuple(mha.attn.shape), "(the earlier weights are gone)")
```

<!-- part3-output -->
```
before any call: None
after one call:  (1, 2, 4, 4)
after another:   (1, 2, 2, 4) (the earlier weights are gone)
```

**Why the line is there.** It declares the attribute in one visible place, so that reading `module.attn` before the first call gives `None` and not an `AttributeError`. [Chapter 20](20_inside_a_trained_transformer.md) studies the attention weights of a trained model.

**A common mistake.** Reading `.attn` and assuming it belongs to the call you care about. It holds the weights of the *last* call only, as the third printed line shows. During training it also keeps a reference to that tensor and its history until the next call.

**Check yourself.** After `mha(x, x, x, mask)` on the tiny model, what is `mha.attn.shape` and what does `mha.attn[0, 1, 2]` mean? *(`(1, 2, 4, 4)`. Sentence 0, head 1, query position 2: a row of four weights, one per key position. The row sums to 1 here, because the tiny model is in evaluation mode. In training mode with dropout above 0 it does not: see line 104 in §3.9.)*

Here are lines 83 to 93 again in two pieces, now that each has been taught.

<!-- lbl:code/transformer.py:83-87 -->
```python
    def __init__(self, d_model, n_heads, dropout=0.1):
        super().__init__()
        assert d_model % n_heads == 0, "d_model must be divisible by n_heads"
        self.h = n_heads
        self.d_k = d_model // n_heads
```

<!-- lbl:code/transformer.py:88-93 -->
```python
        self.w_q = nn.Linear(d_model, d_model)
        self.w_k = nn.Linear(d_model, d_model)
        self.w_v = nn.Linear(d_model, d_model)
        self.w_o = nn.Linear(d_model, d_model)
        self.dropout = nn.Dropout(dropout)
        self.attn = None  # last attention weights, kept for visualisation
```

**How to think.** Reading an `__init__`, an expert sorts each line into one of three bins. *Learned numbers* (the four linear layers: 80 numbers in the tiny model). *Fixed settings* (`h`, `d_k`, the dropout probability). *Scratch space* (`attn`). Only the first bin is trained.

## 3.8 Lines 95 to 98: `_split`, one operation at a time

<!-- lbl:code/transformer.py:95-97 -->
```python
    def _split(self, x):
        # (B, T, D) -> (B, H, T, Dk)
        B, T, _ = x.shape
```

**Say it aloud.** "Define underscore split, taking self and x. Comment: B, T, D becomes B, H, T, D k. B, T and underscore get x dot shape."

**What each name holds.** `_split` is a method. The leading underscore is a Python convention for "internal helper: call it from inside the class". `x` is a tensor of shape (B, T, D). The comment on line 96 is the method's contract: what goes in and what comes out.

Line 97 is **tuple unpacking**. `x.shape` is a sequence of three whole numbers. Writing three names on the left gives one number to each. The name `_` is an ordinary variable that programmers use for "a value I will not use". Here it receives D, which the method does not need, because it already has `self.h` and `self.d_k`.

```python
import torch

x = torch.zeros(1, 4, 4)
print(x.shape, "has", len(x.shape), "entries")
B, T, _ = x.shape
print("B =", B, " T =", T, " _ =", _)
try:
    B, T = x.shape                             # two names, three values
except ValueError as err:
    print("ValueError:", err)
```

<!-- part3-output -->
```
torch.Size([1, 4, 4]) has 3 entries
B = 1  T = 4  _ = 4
ValueError: too many values to unpack (expected 2)
```

**Why the line is there.** B and T differ from call to call (the batch size and the sentence length change). The method reads them from the tensor it is given. The **common mistake** is the one printed above: the number of names must equal the number of axes.

<!-- lbl:code/transformer.py:98-98 -->
```python
        return x.view(B, T, self.h, self.d_k).transpose(1, 2)
```

**Say it aloud.** "Return x viewed as B by T by h by d k, then transposed on axes one and two." With the tiny numbers: "x viewed as one by four by two by two, then swap axis one with axis two."

This line holds two operations. Take them one at a time, each first on six numbers.

### Operation 1: `view`

**[from docs]** [torch.Tensor.view](https://docs.pytorch.org/docs/stable/generated/torch.Tensor.view.html): "Returns a new tensor with the same data as the self tensor but of a different shape." A tensor's numbers lie in memory in one long row. The shape only says how to group that row. `view` changes the grouping and moves no number.

```python
import torch

a = torch.arange(6)                            # the numbers 0..5 in one row
print("a            ", a.tolist())
print("a.view(2, 3) ", a.view(2, 3).tolist())
print("a.view(3, 2) ", a.view(3, 2).tolist())
print("a.view(-1, 2)", a.view(-1, 2).tolist(), "  shape", tuple(a.view(-1, 2).shape))
try:
    a.view(4, -1)                              # 6 numbers cannot fill rows of 4
except RuntimeError as err:
    print("RuntimeError:", err)
b = a.view(2, 3)
b[0, 0] = 99                                   # write through the view
print("a after writing to the view:", a.tolist())
```

<!-- part3-output -->
```
a             [0, 1, 2, 3, 4, 5]
a.view(2, 3)  [[0, 1, 2], [3, 4, 5]]
a.view(3, 2)  [[0, 1], [2, 3], [4, 5]]
a.view(-1, 2) [[0, 1], [2, 3], [4, 5]]   shape (3, 2)
RuntimeError: shape '[4, -1]' is invalid for input of size 6
a after writing to the view: [99, 1, 2, 3, 4, 5]
```

Three facts to take from this. Reading order never changes: left to right, the last axis moves fastest. The total count must match: 2 × 3 = 3 × 2 = 6. A view shares memory with the original: writing 99 through `b` changed `a`.

**What −1 means.** One entry of the shape may be −1. PyTorch then computes that entry from the others: 6 numbers in groups of 2 gives 3 rows. **[from docs]** The example on the `view` page carries the comment "the size -1 is inferred from other dimensions". Line 98 does not use −1; it passes T, which line 97 read from the shape. You will meet the same line written as `x.view(B, -1, self.h, self.d_k)` in other implementations. The two are equal, as the next block shows on the real tensor.

```python
import sys
sys.path.insert(0, "code/transformer_lbl")
import torch
import part3

mha, x, mask = part3.fixture()
with torch.no_grad():
    t = mha.w_q(x)                             # (1, 4, 4)
B, T, _ = t.shape
explicit = t.view(B, T, mha.h, mha.d_k)
inferred = t.view(B, -1, mha.h, mha.d_k)
print(tuple(explicit.shape), tuple(inferred.shape), torch.equal(explicit, inferred))
print("16 numbers / (1 * 2 * 2) =", t.numel() // (B * mha.h * mha.d_k))
```

<!-- part3-output -->
```
(1, 4, 2, 2) (1, 4, 2, 2) True
16 numbers / (1 * 2 * 2) = 4
```

### Operation 2: `transpose`

**[from docs]** [torch.transpose](https://docs.pytorch.org/docs/stable/generated/torch.transpose.html): "Returns a tensor that is a transposed version of input. The given dimensions dim0 and dim1 are swapped." and "the resulting out tensor shares its underlying storage with the input tensor". So `transpose` also moves no number. It changes the rule for *finding* a number.

That rule is the **stride**. **[from docs]** [torch.Tensor.stride](https://docs.pytorch.org/docs/stable/generated/torch.Tensor.stride.html): "Stride is the jump necessary to go from one element to the next one in the specified dimension dim." For a (2, 3) tensor the stride is (3, 1): one step down a column jumps 3 memory slots, one step along a row jumps 1. The element at index [i, j] lives in memory slot 3·i + 1·j.

```python
import torch

a = torch.arange(6).view(2, 3)
t = a.transpose(0, 1)                          # swap axis 0 and axis 1
print("a          ", a.tolist(), " shape", tuple(a.shape), " stride", a.stride())
print("a.transpose", t.tolist(), " shape", tuple(t.shape), " stride", t.stride())
print("t[2, 1] =", t[2, 1].item(), "  memory slot 1*2 + 3*1 =", 1 * 2 + 3 * 1)
print("contiguous:", a.is_contiguous(), t.is_contiguous())
print("same memory:", a.data_ptr() == t.data_ptr())
try:
    t.view(6)
except RuntimeError as err:
    print("RuntimeError:", err)
print("t.contiguous().view(6):", t.contiguous().view(6).tolist())
print("t.reshape(6):          ", t.reshape(6).tolist())
```

<!-- part3-output -->
```
a           [[0, 1, 2], [3, 4, 5]]  shape (2, 3)  stride (3, 1)
a.transpose [[0, 3], [1, 4], [2, 5]]  shape (3, 2)  stride (1, 3)
t[2, 1] = 5   memory slot 1*2 + 3*1 = 5
contiguous: True False
same memory: True
RuntimeError: view size is not compatible with input tensor's size and stride (at least one dimension spans across two contiguous subspaces). Use .reshape(...) instead.
t.contiguous().view(6): [0, 3, 1, 4, 2, 5]
t.reshape(6):           [0, 3, 1, 4, 2, 5]
```

After the transpose the shape is (3, 2) and the stride is (1, 3). Reading `t` in its own order (0, 3, 1, 4, 2, 5) now jumps back and forth in memory. A tensor whose reading order equals its memory order is **contiguous**. `t` is not. `view` needs to regroup the memory row as it lies, so it refuses, with the error printed above. `.contiguous()` copies the numbers into a fresh row in the tensor's own reading order; then `view` works. **[from docs]** [torch.Tensor.contiguous](https://docs.pytorch.org/docs/stable/generated/torch.Tensor.contiguous.html): "Returns a contiguous in memory tensor containing the same data as self tensor." **[from docs]** [Tensor Views](https://docs.pytorch.org/docs/stable/tensor_view.html): "Taking a view of contiguous tensor could potentially produce a non-contiguous tensor. [...] transpose() is a common example." `reshape` does both steps when needed. **[from docs]** [torch.reshape](https://docs.pytorch.org/docs/stable/generated/torch.reshape.html): "When possible, the returned tensor will be a view of input. Otherwise, it will be a copy."

The exact rule `view` applies is on its docs page: a new axis may span several old axes only if they satisfy "stride[i] = stride[i+1] × size[i+1]". For `t`, stride[0] = 1 but stride[1] × size[1] = 3 × 2 = 6. The rule fails, so `view(6)` fails.

Read the rule with care: `view` does not demand a contiguous tensor. It demands that each *group of old axes that you join* lies in memory in one unbroken run. A tensor that is not contiguous can still be viewed when the axes you regroup pass the rule. Example: a (3, 2, 4) tensor with stride (4, 12, 1) is not contiguous, and `view(3, 2, 2, 2)` works on it, because that view only cuts the last axis in two and joins nothing across the broken axes. **[run here]** The output is saved in part3_check_output.txt (local/historical artifact omitted), section 5.

### Both operations on the tiny model's real tensor

The tensor is `t = mha.w_q(x)`, the projected queries of §3.6.

<!-- part3:split -->
```
t = mha.w_q(x): shape (1, 4, 4)  (B = 1, T = 4, D = 4)
the 16 numbers in memory order (t.flatten()):
  memory slot  0: -0.8091   position 0, feature 0   -> head 0, slot 0 of that head
  memory slot  1: -0.9681   position 0, feature 1   -> head 0, slot 1 of that head
  memory slot  2: +0.4253   position 0, feature 2   -> head 1, slot 0 of that head
  memory slot  3: +0.1722   position 0, feature 3   -> head 1, slot 1 of that head
  memory slot  4: +0.8042   position 1, feature 0   -> head 0, slot 0 of that head
  memory slot  5: +0.5712   position 1, feature 1   -> head 0, slot 1 of that head
  memory slot  6: -0.2383   position 1, feature 2   -> head 1, slot 0 of that head
  memory slot  7: -1.6084   position 1, feature 3   -> head 1, slot 1 of that head
  memory slot  8: -0.7431   position 2, feature 0   -> head 0, slot 0 of that head
  memory slot  9: +0.1365   position 2, feature 1   -> head 0, slot 1 of that head
  memory slot 10: +1.6337   position 2, feature 2   -> head 1, slot 0 of that head
  memory slot 11: -0.6145   position 2, feature 3   -> head 1, slot 1 of that head
  memory slot 12: +1.0216   position 3, feature 0   -> head 0, slot 0 of that head
  memory slot 13: +1.0175   position 3, feature 1   -> head 0, slot 1 of that head
  memory slot 14: +0.5146   position 3, feature 2   -> head 1, slot 0 of that head
  memory slot 15: -2.4140   position 3, feature 3   -> head 1, slot 1 of that head

step 1  t.view(B, T, H, Dk) = t.view(1, 4, 2, 2): shape (1, 4, 2, 2)
        same 16 numbers, same order; only the grouping changes
  position 0: head 0 [-0.8091, -0.9681]   head 1 [+0.4253, +0.1722]
  position 1: head 0 [+0.8042, +0.5712]   head 1 [-0.2383, -1.6084]
  position 2: head 0 [-0.7431, +0.1365]   head 1 [+1.6337, -0.6145]
  position 3: head 0 [+1.0216, +1.0175]   head 1 [+0.5146, -2.4140]

step 2  .transpose(1, 2): shape (1, 2, 4, 2) = (B, H, T, Dk)
  head 0: a (4, 2) matrix, one row per position
    position 0: [-0.8091, -0.9681]
    position 1: [+0.8042, +0.5712]
    position 2: [-0.7431, +0.1365]
    position 3: [+1.0216, +1.0175]
  head 1: a (4, 2) matrix, one row per position
    position 0: [+0.4253, +0.1722]
    position 1: [-0.2383, -1.6084]
    position 2: [+1.6337, -0.6145]
    position 3: [+0.5146, -2.4140]

strides (how many memory slots to jump when an index grows by one):
  t                              shape (1, 4, 4)     stride (16, 4, 1)     contiguous True
  t.view(B, T, H, Dk)            shape (1, 4, 2, 2)  stride (16, 4, 2, 1)  contiguous True
  t.view(B, T, H, Dk).transpose  shape (1, 2, 4, 2)  stride (16, 2, 4, 1)  contiguous False
  same memory: True
mha._split(t) equals the two steps: True
```

Read the transcript in three passes.

*Pass 1, the memory row.* Slots 0 to 3 are position 0's four features. Slots 4 to 7 are position 1's. Within one position, features 0 and 1 will belong to head 0 and features 2 and 3 to head 1. This is where "head i owns columns i·Dk to (i+1)·Dk − 1" comes from.

*Pass 2, the view.* `view(1, 4, 2, 2)` cuts each position's four numbers into two pairs. Nothing moves. The axes are now (B, T, H, Dk): sentence, position, head, slot.

*Pass 3, the transpose.* Axes 1 and 2 swap. The axes are now (B, H, T, Dk): sentence, head, position, slot. Head 0 has become a (4, 2) matrix with one row per position: exactly a matrix of query vectors, as Equation (1) wants. The stride changed from (16, 4, 2, 1) to (16, 2, 4, 1), the tensor is no longer contiguous, and no number moved.

**The mathematics.** In symbols, for sentence $b$, head $i$, position $t$ and slot $c$ (all counted from 0):

$$\text{split}(x)[b, i, t, c] = x[b,\; t,\; i \cdot d_k + c]$$

Check one entry: head 1, position 2, slot 0 should be `t[0, 2, 1·2 + 0] = t[0, 2, 2]`, memory slot 10, value +1.6337. The transcript's "head 1, position 2" row starts with +1.6337.

**Why the head axis must come before the time axis.** The attention function multiplies `q @ k.transpose(-2, -1)`. **[from docs]** [torch.matmul](https://docs.pytorch.org/docs/stable/generated/torch.matmul.html): "The first N-2 dimensions of each argument, the batch dimensions, are broadcast [...]. The last 2, the matrix dimensions, are handled as in the matrix-matrix product." So PyTorch treats the last two axes as a matrix and every axis before them as "do this separately for each". With (B, H, T, Dk) the matrix is (T, Dk): all positions of one head. That gives one T × T table of scores per sentence and per head, which is what attention needs. Leave the axes as (B, T, H, Dk) and the matrix is (H, Dk): all heads of one position.

```python
import sys
sys.path.insert(0, "code/transformer_lbl")
import torch
import part3

mha, x, mask = part3.fixture()
with torch.no_grad():
    q = mha.w_q(x).view(1, 4, 2, 2)            # (B, T, H, Dk): not yet transposed
    k = mha.w_k(x).view(1, 4, 2, 2)
right = q.transpose(1, 2) @ k.transpose(1, 2).transpose(-2, -1)
wrong = q @ k.transpose(-2, -1)
print("head axis first: scores", tuple(right.shape), "= (B, H, Tq, Tk): position against position")
print("time axis first: scores", tuple(wrong.shape), "= (B, T, H, H):  head against head")
```

<!-- part3-output -->
```
head axis first: scores (1, 2, 4, 4) = (B, H, Tq, Tk): position against position
time axis first: scores (1, 4, 2, 2) = (B, T, H, H):  head against head
```

The second result compares the heads of *one* position with each other: entry [h, g] of each 2 × 2 table is head h's query dotted with head g's key at the same position (for example head 0's query with head 1's key). No position ever looks at another position. The shape is even (1, 4, 2, 2) again, so no error would warn you.

**A common mistake: one `view` and no `transpose`.** It is tempting to write `x.view(B, self.h, T, self.d_k)` and get the wanted shape in one step.

<!-- part3:wrongsplit -->
```
right: t.view(B, T, H, Dk).transpose(1, 2)   shape (1, 2, 4, 2)
wrong: t.view(B, H, T, Dk)                   shape (1, 2, 4, 2)   (no error)

right, head 0:
    row 0: [-0.8091, -0.9681]
    row 1: [+0.8042, +0.5712]
    row 2: [-0.7431, +0.1365]
    row 3: [+1.0216, +1.0175]
wrong, head 0:
    row 0: [-0.8091, -0.9681]
    row 1: [+0.4253, +0.1722]
    row 2: [+0.8042, +0.5712]
    row 3: [-0.2383, -1.6084]

in the wrong version head 0 holds all four features of positions 0 and 1,
and head 1 holds all four features of positions 2 and 3.
same shape: True; same numbers: False
```

The shape is right and the numbers are wrong. `view` cannot reorder; it only regroups the memory row. The first eight slots are positions 0 and 1, so "head 0" receives two whole positions. §3.9 measures how far this bug moves the output. The lesson to keep: **a correct shape is not evidence of a correct tensor.** Check one entry by index.

**Check yourself.** A tensor has shape (2, 5, 6) and the class has H = 3. Give the shape after `view`, the shape after `transpose(1, 2)`, and the source index of `split[1, 2, 4, 1]`. *(Dk = 6 // 3 = 2. After view: (2, 5, 3, 2). After transpose: (2, 3, 5, 2). Entry [b=1, head=2, position=4, slot=1] comes from x[1, 4, 2·2 + 1] = x[1, 4, 5].)*

Here is the whole method again.

<!-- lbl:code/transformer.py:95-98 -->
```python
    def _split(self, x):
        # (B, T, D) -> (B, H, T, Dk)
        B, T, _ = x.shape
        return x.view(B, T, self.h, self.d_k).transpose(1, 2)
```

## 3.9 Lines 99 to 109: `forward`, line by line

<!-- lbl:code/transformer.py:99-100 -->
```python

    def forward(self, query, key, value, mask=None):
```

**Say it aloud.** Line 99 is blank. Line 100: "define forward, taking self, query, key, value, and mask with default None."

**What each name holds.**

- `query`: a tensor (B, Tq, D). One row per position that asks.
- `key`: a tensor (B, Tk, D). One row per position that can be read from.
- `value`: a tensor (B, Tk, D). Same positions as `key`.
- `mask`: `None`, or a tensor of `True`/`False` that broadcasts to exactly (B, H, Tq, Tk), without expanding the scores to a larger shape. `True` means "may read". Each query must have an allowed key (§3.2).

In the encoder all three tensors are the same `x` of §3.1, with Tq = Tk = S = 4. §3.14 shows the other two uses.

**The mechanics.** `forward` is the name `nn.Module` looks for. You do not call it directly. You call the module, `mha(x, x, x, mask)`, and `nn.Module.__call__` runs `forward`. **[from docs]** The Module page: "one should call the Module instance afterwards instead of this since the former takes care of running the registered hooks while the latter silently ignores them." A **hook** is a function that a tool attaches to a module to observe its inputs or outputs.

**A common mistake.** Passing the tensors in the order (key, query, value). In self-attention all three are the same tensor, so the bug is invisible there. In cross-attention there are two cases. When the lengths differ (3 target positions, 4 source positions), swapping query and key gives scores with 3 key columns. With the original 4-column source mask, masking fails on line 63. Without a mask, the matrix product on line 69 fails: the weights have one column per target position while `v` has one row per source position. **[run here]** Both failure locations are recorded in findings_before.txt (local/historical artifact omitted), F8. When the two lengths happen to be equal, there is no error and the numbers are wrong; the earlier part3_check_output.txt (local/historical artifact omitted), section 8, shows that case. Keep the rule in your head: the output has one row per *query* position, and keys and values always come from the same positions.

<!-- lbl:code/transformer.py:101-103 -->
```python
        q = self._split(self.w_q(query))
        k = self._split(self.w_k(key))
        v = self._split(self.w_v(value))
```

**Say it aloud.** "q gets: split of w q applied to query. k gets: split of w k applied to key. v gets: split of w v applied to value."

**What each name holds.** Read each line from the inside out. `self.w_q(query)` is the projection of §3.6: (B, Tq, D) in, (B, Tq, D) out. `self._split(...)` is the regrouping of §3.8: (B, Tq, D) in, (B, H, Tq, Dk) out. For the tiny model: (1, 4, 4) → (1, 4, 4) → (1, 2, 4, 2). The full values are in the ledger below.

**The mathematics.** These three lines compute $QW_i^Q$, $KW_i^K$ and $VW_i^V$ for every head $i$ at once. `q[b, i]` is the matrix $QW_i^Q$ (plus the bias) for sentence $b$: Tq rows of $d_k$ numbers.

**Why three separate projections.** A position plays three roles: it asks, it is matched, and it supplies content. One learned matrix per role lets a position look for one thing and offer another.

<!-- lbl:code/transformer.py:104-104 -->
```python
        out, self.attn = scaled_dot_product_attention(q, k, v, mask, self.dropout)
```

**Say it aloud.** "out and self dot attn get the two results of scaled dot product attention of q, k, v, mask, and self dot dropout."

**The mechanics.** The function returns two tensors. Tuple unpacking (§3.8) gives the first to the local name `out` and the second to the attribute `self.attn`, replacing the `None` of line 93.

**What each name holds.** `out` has shape (B, H, Tq, Dk) = (1, 2, 4, 2): for every head, one weighted average of value vectors per query position. `self.attn` has shape (B, H, Tq, Tk) = (1, 2, 4, 4): the attention weights.

**Which weights, exactly.** The function applies dropout to the weights (line 68) *before* it returns them (line 69). So `self.attn` holds the weights *after* dropout: the same numbers that multiplied `v`. In evaluation mode, or with dropout 0.0 as in the tiny model, dropout changes nothing and every row sums to 1. In training mode with dropout above 0, some weights are set to 0 and the others are divided by 1 − p, so a stored row need not sum to 1. With p = 0.5 on a random module, the eight stored rows summed to values from 0.3569 to 2.0 in training mode and to 1.0 in evaluation mode. **[run here]** The output is saved in part3_check_output.txt (local/historical artifact omitted), section 6. [Part 2](00_transformer_line_by_line_2_attention_and_masks.md) shows the same effect inside the function. The rule to keep: call `model.eval()` before you read `.attn` for a plot.

**The mask and the head axis.** The scores inside the function have shape (B, H, Tq, Tk). The mask has shape (B, 1, 1, Tk). They differ, and PyTorch **broadcasts**: it stretches every axis of length 1 to the needed length. **[from docs]** [Broadcasting semantics](https://docs.pytorch.org/docs/stable/notes/broadcasting.html): "When iterating over the dimension sizes, starting at the trailing dimension, the dimension sizes must either be equal, one of them is 1, or one of them does not exist."

<!-- part3:mask -->
```
align the shapes from the right:
  scores  (1, 2, 4, 4)   (B, H, Tq, Tk)
  mask    (1, 1, 1, 4)   (B, 1,  1, Tk)
  axis 3: 4 and 4 are equal         -> one mask value per key position
  axis 2: 4 and 1                   -> the mask row is repeated for every query
  axis 1: 2 and 1                   -> the same mask is repeated for every head
  axis 0: 1 and 1 are equal         -> one mask per sentence
mask.expand_as(scores): shape (1, 2, 4, 4)
  head 0: [1, 1, 1, 0] [1, 1, 1, 0] [1, 1, 1, 0] [1, 1, 1, 0]
  head 1: [1, 1, 1, 0] [1, 1, 1, 0] [1, 1, 1, 0] [1, 1, 1, 0]

head 0 scores, then after the mask (column 3 is the <pad> key):
    query 0: [+0.3761, -0.3183, -0.3482, -2.9818]  ->  [+0.3761, -0.3183, -0.3482,    MIN]
    query 1: [-0.3846, +0.2904, +0.0225, +2.3907]  ->  [-0.3846, +0.2904, +0.0225,    MIN]
    query 2: [+0.3736, -0.2242, +0.5290, -1.2358]  ->  [+0.3736, -0.2242, +0.5290,    MIN]
    query 3: [-0.4805, +0.3882, +0.2701, +3.4646]  ->  [-0.4805, +0.3882, +0.2701,    MIN]
head 1 scores, then after the mask (column 3 is the <pad> key):
    query 0: [-0.3413, -0.0865, +0.2890, +0.7051]  ->  [-0.3413, -0.0865, +0.2890,    MIN]
    query 1: [-1.0323, +0.0894, -1.6275, -0.3275]  ->  [-1.0323, +0.0894, -1.6275,    MIN]
    query 2: [-2.3437, -0.2975, -0.1267, +2.7656]  ->  [-2.3437, -0.2975, -0.1267,    MIN]
    query 3: [-2.5352, -0.0336, -2.1923, +0.9702]  ->  [-2.5352, -0.0336, -2.1923,    MIN]
MIN = torch.finfo(torch.float32).min ≈ -3.4028e+38
```

The length-1 axis in place 1 is the head axis. It is why one mask serves every head: the mask says which *positions* are real, and that does not depend on the head. After the mask, column 3 of every head and every query holds the most negative float32, and softmax gives that column weight 0.

**A common mistake: a mask without the head axis.** Suppose the mask arrives as (B, 1, Tk). Aligned from the right, its B axis lands under the *head* axis.

<!-- part3:maskbug -->
```
B = 2, H = 2: good mask (2, 1, 1, 3), bad mask (2, 1, 3)
  bad mask: no error
  sentence 0 has no padding. good: head 1 weight on key 2 = 0.3428; bad: 0.0000
  sentence 1 pads key 2.     good: head 0 weight on key 2 = 0.0000; bad: 0.3290
  the bad mask was read as (1, H, 1, Tk): sentence b's padding was applied to head b
B = 3, H = 2: good mask (3, 1, 1, 3), bad mask (3, 1, 3)
  bad mask: RuntimeError: The size of tensor a (3) must match the size of tensor b (2) at non-singleton dimension 1
```

With B = 3 and H = 2 the sizes clash and PyTorch raises an error. With B = H = 2 there is no error: sentence 1's padding is applied to head 1 of every sentence. Sentence 0, which has no padding, loses a real key in head 1, and sentence 1 reads its padding in head 0. This is why `make_pad_mask` returns four axes.

<!-- lbl:code/transformer.py:105-105 -->
```python
        B, _, T, _ = out.shape
```

**Say it aloud.** "B, underscore, T and underscore get out dot shape."

**What each name holds.** `out.shape` is (B, H, Tq, Dk) = (1, 2, 4, 2). So `B = 1` and `T = 4`. The two `_` receive H and Dk, which the class already stores. Note which T this is: the number of *query* positions, read from `out`. In cross-attention it differs from the number of key positions.

<!-- lbl:code/transformer.py:106-106 -->
```python
        out = out.transpose(1, 2).contiguous().view(B, T, self.h * self.d_k)  # concat
```

**Say it aloud.** "out gets: out transposed on axes one and two, made contiguous, then viewed as B by T by h times d k. Comment: concat."

**What each name holds, step by step.** This line undoes `_split`.

1. `out.transpose(1, 2)`: (B, H, T, Dk) → (B, T, H, Dk). Each position again holds its heads next to each other.
2. `.contiguous()`: copies the numbers into that new reading order. (It copies only when it must. **[from docs]** The [contiguous](https://docs.pytorch.org/docs/stable/generated/torch.Tensor.contiguous.html) page: "If self tensor is already in the specified memory format, this function returns the self tensor.")
3. `.view(B, T, self.h * self.d_k)`: joins the last two axes. `self.h * self.d_k` is 2 × 2 = 4 = D. The result is (B, T, D).

<!-- part3:contiguous -->
```
out:                 shape (1, 2, 4, 2), stride (16, 8, 2, 1), contiguous True
out.transpose(1, 2): shape (1, 4, 2, 2), stride (16, 2, 8, 1), contiguous False
without .contiguous(): RuntimeError: view size is not compatible with input tensor's size and stride (at least one dimension spans across two contiguous subspaces). Use .reshape(...) instead.
after .contiguous():  stride (16, 4, 2, 1), contiguous True, same memory as before: False
then .view(B, T, D):  shape (1, 4, 4)
.reshape(B, T, D) gives the same numbers: True
```

The first two lines show the strides before and after the transpose. The third is the real error when `.contiguous()` is left out. The rule from §3.8 explains it: the new last axis must span the old axes H and Dk, which needs stride[H] = stride[Dk] × size[Dk] = 1 × 2 = 2, but stride[H] is 8. After `.contiguous()` the stride is (16, 4, 2, 1), the memory is a new block, and the view works.

**A boundary case: one head.** "The transpose makes the tensor non-contiguous" is true for H = 2 and is not a law. With H = 1 the head axis has length 1. Swapping an axis of length 1 with its neighbour changes no reading order, so PyTorch still reports the tensor as contiguous, `.contiguous()` returns the same tensor without a copy, and `view` would work even without it. The same holds when T = 1. The line keeps `.contiguous()` because it must work for every H and T. **[run here]** The output is saved in part3_check_output.txt (local/historical artifact omitted), section 5.

**The mathematics.** This is the paper's $\text{Concat}(\text{head}_1, \ldots, \text{head}_h)$. For each position, the Dk numbers of head 0 are followed by the Dk numbers of head 1:

$$\text{merged}[b, t, i \cdot d_k + c] = \text{out}[b, i, t, c]$$

**Why `_split` needs no `contiguous()` and this line does.** In `_split` the `view` comes *first*, on a contiguous tensor, and the `transpose` comes after. Here the `transpose` comes first, and the `view` must follow it.

**A common mistake.** Dropping the transpose and writing `out.reshape(B, T, D)`. `reshape` does not complain here, because the count of numbers matches (it raises an error only when the count is wrong). It regroups the memory row as it lies: head 0's rows for positions 0 and 1 become "position 0", and so on. The ablation below measures the damage.

<!-- lbl:code/transformer.py:107-109 -->
```python
        return self.w_o(out)


```

**Say it aloud.** "Return w o applied to out." Lines 108 and 109 are blank; two blank lines separate top-level definitions in Python style.

**What it returns.** A tensor (B, T, D) = (1, 4, 4): one new vector per query position. `self.w_o` is the fourth linear layer, the paper's $W^O$.

**Why the line is there.** After the concatenation, each head's numbers sit in their own Dk slots. $W^O$ mixes them: every output number is a weighted sum of all heads' numbers, plus a bias. The next sub-layer then receives one combined vector and not H separate pieces.

### The shape ledger

A **shape ledger** is a list of every tensor's shape after every line. Write one whenever you read tensor code. Here is this method's ledger with the real tensors.

<!-- part3:ledger -->
```
line 100  query, key, value = x, x, x (self-attention)   each (1, 4, 4) = (B, S, D);  mask (1, 1, 1, 4)
line 101  self.w_q(query) (1, 4, 4) -> q (1, 2, 4, 2) = (B, H, Tq, Dk)
line 102  self.w_k(key)   (1, 4, 4) -> k (1, 2, 4, 2) = (B, H, Tk, Dk)
line 103  self.w_v(value) (1, 4, 4) -> v (1, 2, 4, 2) = (B, H, Tk, Dk)
line 104  out (1, 2, 4, 2) = (B, H, Tq, Dk);  self.attn (1, 2, 4, 4) = (B, H, Tq, Tk)
line 105  B = 1, T = 4
line 106  transpose(1, 2) (1, 4, 2, 2) -> contiguous -> view(B, T, H*Dk) (1, 4, 4) = (B, T, D)
line 107  self.w_o(out) (1, 4, 4) = (B, T, D)

q (line 101): shape (1, 2, 4, 2)
  [0][0]
    [-0.8091, -0.9681]
    [+0.8042, +0.5712]
    [-0.7431, +0.1365]
    [+1.0216, +1.0175]
  [0][1]
    [+0.4253, +0.1722]
    [-0.2383, -1.6084]
    [+1.6337, -0.6145]
    [+0.5146, -2.4140]
k (line 102): shape (1, 2, 4, 2)
  [0][0]
    [-0.7039, +0.0389]
    [+0.4440, +0.0938]
    [-0.7917, +1.1704]
    [+2.7323, +2.0722]
  [0][1]
    [-1.5983, +1.1445]
    [-0.2720, -0.0383]
    [+0.4060, +1.3709]
    [+2.3702, -0.0631]
v (line 103): shape (1, 2, 4, 2)
  [0][0]
    [-0.4737, +0.9813]
    [+0.3326, +0.5179]
    [+0.4630, -0.9243]
    [+1.4062, -1.5741]
  [0][1]
    [-0.9768, -1.4865]
    [-1.7767, -1.4534]
    [-0.6477, -0.4968]
    [-0.6663, +1.1889]
self.attn (line 104): shape (1, 2, 4, 4)
  [0][0]
    [+0.5040, +0.2517, +0.2443, +0.0000]
    [+0.2239, +0.4397, +0.3364, +0.0000]
    [+0.3679, +0.2023, +0.4297, +0.0000]
    [+0.1817, +0.4333, +0.3850, +0.0000]
  [0][1]
    [+0.2399, +0.3095, +0.4506, +0.0000]
    [+0.2164, +0.6643, +0.1193, +0.0000]
    [+0.0558, +0.4319, +0.5123, +0.0000]
    [+0.0684, +0.8351, +0.0964, +0.0000]
out (line 104): shape (1, 2, 4, 2)
  [0][0]
    [-0.0419, +0.3992]
    [+0.1959, +0.1366]
    [+0.0920, +0.0686]
    [+0.2363, +0.0469]
  [0][1]
    [-1.0761, -1.0303]
    [-1.4689, -1.3464]
    [-1.1536, -0.9651]
    [-1.6131, -1.3634]
out after line 106: shape (1, 4, 4)
  [0]
    [-0.0419, +0.3992, -1.0761, -1.0303]
    [+0.1959, +0.1366, -1.4689, -1.3464]
    [+0.0920, +0.0686, -1.1536, -0.9651]
    [+0.2363, +0.0469, -1.6131, -1.3634]
returned by line 107: shape (1, 4, 4)
  [0]
    [+0.1698, +0.0998, +1.2470, -1.3256]
    [+0.0566, +0.0636, +1.4114, -1.4123]
    [+0.2796, +0.1194, +1.1774, -1.0774]
    [+0.1283, +0.0254, +1.4244, -1.4061]
equal to mha(x, x, x, mask): True
every row of self.attn sums to 1: True
```

Check three things in the values. Row 0 of "out after line 106" is head 0's row 0 followed by head 1's row 0. Column 3 of every attention row is 0: nobody reads the padding. Row 3 of the output is not zero: the padding position still *asks* and receives an output. The source mask stops other positions from reading it, and the loss in [part 6](00_transformer_line_by_line_6_loss_schedule_training_step.md) ignores padded targets.

Here is the method again in two pieces.

<!-- lbl:code/transformer.py:100-104 -->
```python
    def forward(self, query, key, value, mask=None):
        q = self._split(self.w_q(query))
        k = self._split(self.w_k(key))
        v = self._split(self.w_v(value))
        out, self.attn = scaled_dot_product_attention(q, k, v, mask, self.dropout)
```

<!-- lbl:code/transformer.py:105-107 -->
```python
        B, _, T, _ = out.shape
        out = out.transpose(1, 2).contiguous().view(B, T, self.h * self.d_k)  # concat
        return self.w_o(out)
```

### What breaks when a line changes

Each experiment changes one line and compares the output with the correct one on the tiny model. "Largest change" is the largest absolute difference over the 16 output numbers. The outputs themselves lie between about −1.4 and +1.4.

<!-- part3:ablate -->
```
reference: mha(x, x, x, mask) on the tiny model
(a) _split as x.view(B, H, T, Dk), no transpose: no error, largest change in the output 1.6023
(b) line 106 without transpose(1, 2), out.reshape(B, T, D): no error, largest change 1.5243
(c) no output projection (return the concatenation): largest change 3.0375
(d) the same 80 weights read as ONE head (h = 1, d_k = 4): largest change 0.3871, attention shape (1, 1, 4, 4)
(e) loop over heads vs the batched class: largest change 1.2e-07
```

- (a) and (b) are the two silent reshape bugs. Neither raises an error. Both move the output by more than 1.5.
- (c) shows that $W^O$ is not optional decoration: without it the result differs by 3.0.
- (d) reads the *same 80 weights* as one head of width 4. Nothing fails, and the output differs by 0.39. The number of heads is stored in no weight. It determines how `view` groups the projected vectors and sets their width Dk = D/H. The attention function divides each dot product by the square root of that width, so both the grouping and the score divisor change.
- (e) is the equivalence that §3.11 proves.

**How to think.** For any reshape in tensor code, ask in this order. Which axis moves fastest in memory? Does this operation regroup (`view`), or re-index (`transpose`)? After it, what does index [0, 1, 2] *mean*? Then test one entry by hand, as the formula in §3.8 did.

**Check yourself.** In cross-attention the query has 3 positions and the key has 4. Give the shapes of `q`, `k`, `self.attn`, and the returned tensor for the tiny model. *(`q` (1, 2, 3, 2); `k` (1, 2, 4, 2); `self.attn` (1, 2, 3, 4); returned (1, 3, 4). Line 105 reads T = 3 from `out`.)*

## 3.10 One head, one position, by hand

This is the complete calculation for head 0 and query position 0. Every multiplication is written out. Work through it with a calculator once; it is the whole class in arithmetic.

The plan, in symbols. Let $x_j$ be row $j$ of `x`, the vector of position $j$. Let $A^Q$, $A^K$, $A^V$, $A^O$ be the four `weight` matrices in PyTorch's layout (out, in), and $b^Q$, $b^K$, $b^V$, $b^O$ the four biases. Head 0 uses rows 0 and 1 of $A^Q$, $A^K$, $A^V$. The subscript $0{:}2$ is Python slice notation: "rows 0 up to but not including 2", so rows 0 and 1. Say $A^Q_{0:2}$ as "A Q, rows zero and one". It is a 2 × 4 matrix. Here the matrix stands on the left of the vector, $A\,x$: each row of $A$ is dotted with $x$. That is the same arithmetic as the paper's $xW$ with $W = A^\top$ (§3.6, difference 1).

Say step 1 aloud: "q equals A Q rows zero and one, times x zero, plus b Q entries zero and one." Say step 3: "s j equals q dot k j, divided by the square root of d k." Say step 5: "a j equals e to the s j, divided by the sum over m of e to the s m." Say step 7: "the sum over j of a j times v j."

1. Query: $q = A^Q_{0:2}\,x_0 + b^Q_{0:2}$ (2 numbers).
2. Keys: $k_j = A^K_{0:2}\,x_j + b^K_{0:2}$ for $j = 0, 1, 2, 3$.
3. Scores: $s_j = (q \cdot k_j)/\sqrt{d_k}$ with $d_k = 2$.
4. Mask: position 3 is padding, so $s_3$ is replaced by the most negative float32.
5. Weights: $a_j = e^{s_j} / \sum_m e^{s_m}$, where $e^{s}$ is the exponential function, defined just below. The sum runs over all key positions $m$ after masking.
6. Values: $v_j = A^V_{0:2}\,x_j + b^V_{0:2}$.
7. Head output: $\sum_j a_j v_j$ (2 numbers).
8. Compare with the tensors.
9. Concatenate with head 1's output and apply $y = A^O\,\text{concat} + b^O$.

The constant $e \approx 2.71828$ is the base of the exponential function. Read $e^s$ as "e to the power s". For a positive integer exponent, it means repeated multiplication by $e$; the exponential function extends this rule to real exponents. Use the $e^x$ key on a calculator or `math.exp(s)` in Python. The result is positive in exact arithmetic, and larger scores give larger results. Dividing each result by their sum makes weights that sum to 1. **[from docs]** Python's [math.exp](https://docs.python.org/3/library/math.html#math.exp) returns $e$ raised to the given power (opened 2026-12-08).

```python
import math

print(f"e ≈ {math.e:.5f} (five decimals)")
print(f"exp(0.3761) ≈ {math.exp(0.3761):.4f} (four decimals)")
```

<!-- part3-output -->
```
e ≈ 2.71828 (five decimals)
exp(0.3761) ≈ 1.4566 (four decimals)
```

<!-- part3:hand -->
```
head 0, query position 0   (H = 2 heads, Dk = 2 numbers per head)
head 0 owns output columns 0..1 of W_Q, W_K and W_V

x[0] = [+0.3810, +0.5449, -2.2455, -0.0412]

STEP 1  the query vector of this head
  q[0][0] = row 0 of the weight . x[0] + bias[0]
        ≈ (+0.8534)(+0.3810) + (-0.5479)(+0.5449) + (+0.1660)(-2.2455) + (-0.0747)(-0.0412) + (-0.4660)
        ≈ +0.3252 -0.2986 -0.3728 +0.0031 -0.4660
        ≈ -0.8091
  q[0][1] = row 1 of the weight . x[0] + bias[1]
        ≈ (-0.1824)(+0.3810) + (-0.1934)(+0.5449) + (+0.5503)(-2.2455) + (+0.0414)(-0.0412) + (+0.4442)
        ≈ -0.0695 -0.1054 -1.2357 -0.0017 +0.4442
        ≈ -0.9681
  q = [-0.8091, -0.9681]

STEP 2  the key vector of this head at every source position
  k[0][0] = row 0 of the weight . x[0] + bias[0]
        ≈ (+0.6786)(+0.3810) + (+0.4353)(+0.5449) + (+0.7345)(-2.2455) + (+0.5009)(-0.0412) + (+0.4704)
        ≈ +0.2586 +0.2372 -1.6493 -0.0207 +0.4704
        ≈ -0.7039
  k[0][1] = row 1 of the weight . x[0] + bias[1]
        ≈ (-0.2627)(+0.3810) + (-0.5746)(+0.5449) + (-0.0644)(-2.2455) + (+0.7168)(-0.0412) + (+0.3369)
        ≈ -0.1001 -0.3131 +0.1447 -0.0296 +0.3369
        ≈ +0.0389
  k[1][0] = row 0 of the weight . x[1] + bias[0]
        ≈ (+0.6786)(+0.8080) + (+0.4353)(-0.8865) + (+0.7345)(+0.2420) + (+0.5009)(-0.7318) + (+0.4704)
        ≈ +0.5483 -0.3859 +0.1778 -0.3666 +0.4704
        ≈ +0.4440
  k[1][1] = row 1 of the weight . x[1] + bias[1]
        ≈ (-0.2627)(+0.8080) + (-0.5746)(-0.8865) + (-0.0644)(+0.2420) + (+0.7168)(-0.7318) + (+0.3369)
        ≈ -0.2123 +0.5094 -0.0156 -0.5246 +0.3369
        ≈ +0.0938
  k[2][0] = row 0 of the weight . x[2] + bias[0]
        ≈ (+0.6786)(-0.5490) + (+0.4353)(-0.6978) + (+0.7345)(-1.0100) + (+0.5009)(+0.3114) + (+0.4704)
        ≈ -0.3726 -0.3037 -0.7418 +0.1560 +0.4704
        ≈ -0.7917
  k[2][1] = row 1 of the weight . x[2] + bias[1]
        ≈ (-0.2627)(-0.5490) + (-0.5746)(-0.6978) + (-0.0644)(-1.0100) + (+0.7168)(+0.3114) + (+0.3369)
        ≈ +0.1442 +0.4010 +0.0651 +0.2232 +0.3369
        ≈ +1.1704
  k[3][0] = row 0 of the weight . x[3] + bias[0]
        ≈ (+0.6786)(+1.1932) + (+0.4353)(-0.8716) + (+0.7345)(+0.9619) + (+0.5009)(+2.2461) + (+0.4704)
        ≈ +0.8097 -0.3794 +0.7065 +1.1252 +0.4704
        ≈ +2.7323
  k[3][1] = row 1 of the weight . x[3] + bias[1]
        ≈ (-0.2627)(+1.1932) + (-0.5746)(-0.8716) + (-0.0644)(+0.9619) + (+0.7168)(+2.2461) + (+0.3369)
        ≈ -0.3135 +0.5008 -0.0620 +1.6099 +0.3369
        ≈ +2.0722
  k[0] = [-0.7039, +0.0389]
  k[1] = [+0.4440, +0.0938]
  k[2] = [-0.7917, +1.1704]
  k[3] = [+2.7323, +2.0722]

STEP 3  scores: (q . k[j]) / sqrt(Dk), with sqrt(2) ≈ 1.4142
  q . k[0] ≈ (-0.8091)(-0.7039) + (-0.9681)(+0.0389)
        ≈ +0.5695 -0.0376
        ≈ +0.5319
  score[0] ≈ +0.5319 / 1.4142 ≈ +0.3761
  q . k[1] ≈ (-0.8091)(+0.4440) + (-0.9681)(+0.0938)
        ≈ -0.3592 -0.0909
        ≈ -0.4501
  score[1] ≈ -0.4501 / 1.4142 ≈ -0.3183
  q . k[2] ≈ (-0.8091)(-0.7917) + (-0.9681)(+1.1704)
        ≈ +0.6406 -1.1330
        ≈ -0.4924
  score[2] ≈ -0.4924 / 1.4142 ≈ -0.3482
  q . k[3] ≈ (-0.8091)(+2.7323) + (-0.9681)(+2.0722)
        ≈ -2.2108 -2.0060
        ≈ -4.2169
  score[3] ≈ -4.2169 / 1.4142 ≈ -2.9818

STEP 4  the mask: a False entry replaces the score with the most negative float32
  position 0: mask True  -> keep   +0.3761
  position 1: mask True  -> keep   -0.3183
  position 2: mask True  -> keep   -0.3482
  position 3: mask False -> replace -2.9818 with -3.4028e+38

STEP 5  softmax over the four scores
  exp(+0.3761) ≈ 1.4566
  exp(-0.3183) ≈ 0.7274
  exp(-0.3482) ≈ 0.7060
  exp(-3.4028e+38) ≈ 0.0000
  sum ≈ 1.4566 + 0.7274 + 0.7060 + 0.0000 ≈ 2.8900
  weight[0] ≈ 1.4566 / 2.8900 ≈ 0.5040
  weight[1] ≈ 0.7274 / 2.8900 ≈ 0.2517
  weight[2] ≈ 0.7060 / 2.8900 ≈ 0.2443
  weight[3] ≈ 0.0000 / 2.8900 ≈ 0.0000

STEP 6  the value vector of this head at every source position
  v[0][0] = row 0 of the weight . x[0] + bias[0]
        ≈ (-0.0656)(+0.3810) + (-0.4373)(+0.5449) + (+0.1751)(-2.2455) + (+0.3289)(-0.0412) + (+0.1962)
        ≈ -0.0250 -0.2383 -0.3931 -0.0136 +0.1962
        ≈ -0.4737
  v[0][1] = row 1 of the weight . x[0] + bias[1]
        ≈ (+0.6888)(+0.3810) + (+0.6724)(+0.5449) + (-0.1296)(-2.2455) + (-0.7636)(-0.0412) + (+0.0300)
        ≈ +0.2624 +0.3664 +0.2911 +0.0315 +0.0300
        ≈ +0.9813
  v[1][0] = row 0 of the weight . x[1] + bias[0]
        ≈ (-0.0656)(+0.8080) + (-0.4373)(-0.8865) + (+0.1751)(+0.2420) + (+0.3289)(-0.7318) + (+0.1962)
        ≈ -0.0530 +0.3877 +0.0424 -0.2407 +0.1962
        ≈ +0.3326
  v[1][1] = row 1 of the weight . x[1] + bias[1]
        ≈ (+0.6888)(+0.8080) + (+0.6724)(-0.8865) + (-0.1296)(+0.2420) + (-0.7636)(-0.7318) + (+0.0300)
        ≈ +0.5565 -0.5960 -0.0314 +0.5589 +0.0300
        ≈ +0.5179
  v[2][0] = row 0 of the weight . x[2] + bias[0]
        ≈ (-0.0656)(-0.5490) + (-0.4373)(-0.6978) + (+0.1751)(-1.0100) + (+0.3289)(+0.3114) + (+0.1962)
        ≈ +0.0360 +0.3052 -0.1768 +0.1024 +0.1962
        ≈ +0.4630
  v[2][1] = row 1 of the weight . x[2] + bias[1]
        ≈ (+0.6888)(-0.5490) + (+0.6724)(-0.6978) + (-0.1296)(-1.0100) + (-0.7636)(+0.3114) + (+0.0300)
        ≈ -0.3781 -0.4692 +0.1309 -0.2378 +0.0300
        ≈ -0.9243
  v[3][0] = row 0 of the weight . x[3] + bias[0]
        ≈ (-0.0656)(+1.1932) + (-0.4373)(-0.8716) + (+0.1751)(+0.9619) + (+0.3289)(+2.2461) + (+0.1962)
        ≈ -0.0782 +0.3812 +0.1684 +0.7387 +0.1962
        ≈ +1.4062
  v[3][1] = row 1 of the weight . x[3] + bias[1]
        ≈ (+0.6888)(+1.1932) + (+0.6724)(-0.8716) + (-0.1296)(+0.9619) + (-0.7636)(+2.2461) + (+0.0300)
        ≈ +0.8218 -0.5860 -0.1247 -1.7152 +0.0300
        ≈ -1.5741
  v[0] = [-0.4737, +0.9813]
  v[1] = [+0.3326, +0.5179]
  v[2] = [+0.4630, -0.9243]
  v[3] = [+1.4062, -1.5741]

STEP 7  the head's output: the weighted average of the value vectors
  out[0] ≈ (+0.5040)(-0.4737) + (+0.2517)(+0.3326) + (+0.2443)(+0.4630) + (+0.0000)(+1.4062)
        ≈ -0.2388 +0.0837 +0.1131 +0.0000
        ≈ -0.0419
  out[1] ≈ (+0.5040)(+0.9813) + (+0.2517)(+0.5179) + (+0.2443)(-0.9243) + (+0.0000)(-1.5741)
        ≈ +0.4946 +0.1304 -0.2258 -0.0000
        ≈ +0.3992
  head 0 output at position 0 = [-0.0419, +0.3992]

STEP 8  compare with the tensors the class computed
  hand weights   [+0.5040, +0.2517, +0.2443, +0.0000]
  mha.attn[0, 0, 0] [+0.5040, +0.2517, +0.2443, +0.0000]
  hand output    [-0.0419, +0.3992]
  out[0, 0, 0]      [-0.0419, +0.3992]
  largest difference: weights 3.6e-08, output 1.5e-08

STEP 9  concatenate the heads at this position and apply W_O
  head 0: [-0.0419, +0.3992]   (computed by hand above)
  head 1: [-1.0761, -1.0303]   (taken from the tensor)
  concat = [-0.0419, +0.3992, -1.0761, -1.0303]
  y[0] = row 0 of W_O's weight . concat + bias[0]
        ≈ (-0.7306)(-0.0419) + (-0.3268)(+0.3992) + (-0.5956)(-1.0761) + (+0.8201)(-1.0303) + (+0.4736)
        ≈ +0.0306 -0.1304 +0.6409 -0.8449 +0.4736
        ≈ +0.1698
  y[1] = row 1 of W_O's weight . concat + bias[1]
        ≈ (-0.3721)(-0.0419) + (-0.3954)(+0.3992) + (+0.4537)(-1.0761) + (-0.4006)(-1.0303) + (+0.3175)
        ≈ +0.0156 -0.1578 -0.4882 +0.4128 +0.3175
        ≈ +0.0998
  y[2] = row 2 of W_O's weight . concat + bias[2]
        ≈ (-0.4265)(-0.0419) + (-0.0758)(+0.3992) + (-0.0832)(-1.0761) + (-0.6746)(-1.0303) + (+0.4747)
        ≈ +0.0179 -0.0302 +0.0896 +0.6951 +0.4747
        ≈ +1.2470
  y[3] = row 3 of W_O's weight . concat + bias[3]
        ≈ (+0.7220)(-0.0419) + (-0.3820)(+0.3992) + (+0.3072)(-1.0761) + (+0.7533)(-1.0303) + (-0.0362)
        ≈ -0.0303 -0.1525 -0.3306 -0.7761 -0.0362
        ≈ -1.3256
  hand y          = [+0.1698, +0.0998, +1.2470, -1.3256]
  mha(x, x, x, mask)[0, 0] = [+0.1698, +0.0998, +1.2470, -1.3256]
  largest difference: 3.8e-08
```

Three things to notice. In step 3, $s_3 \approx -2.9818$ was the lowest score anyway, but the mask does not care: a padding key with the *highest* score is removed just the same. In step 5, $e^{-3.4 \times 10^{38}}$ rounds to 0 in floating point, so the padding gets weight 0 and the three real weights sum to 1. The direct exponentials are safe for these small unmasked scores. PyTorch's softmax first subtracts the largest score in each row for numerical stability. If every score were the finite mask minimum, that subtraction would make them all equal to zero and give uniform weights, as §3.2 warns. In steps 8 and 9, the hand values agree with the class to about $10^{-8}$; that gap is the difference between Python's 64-bit arithmetic and the model's 32-bit arithmetic, not an error.

**Check yourself.** Redo step 3 for query position 0 and key 1 from the printed vectors. *(Use q ≈ [−0.8091, −0.9681], k[1] ≈ [+0.4440, +0.0938]. First product: (−0.8091)(+0.4440) ≈ −0.3592. Second product: (−0.9681)(+0.0938) ≈ −0.0908. Here we keep four decimals at each step. Sum of the rounded products: −0.3592 − 0.0908 = −0.4500. Divide by the rounded square root: −0.4500 / 1.4142 ≈ −0.3182. The transcript prints −0.0909, −0.4501 and −0.3183, because the script multiplies the unrounded numbers and rounds only for display. Your last digit differs by one. That is the rounding effect the introduction warned about, not a mistake of yours.)*

## 3.11 "One big projection, reshaped" equals "a loop over separate heads"

The docstring claims that storing the $h$ per-head matrices side by side "as one D x D linear layer" and "splitting its output into H chunks is equivalent". Here is the reason, then the numeric proof.

**The reason.** Output entry $c$ of a linear layer is row $c$ of the weight, dot the input, plus bias $c$ (§3.6). It uses no other row. So entries 0 and 1 of `w_q(x)` depend only on rows 0 and 1 of the weight: they are what a separate 2 × 4 layer with those rows would compute. Entries 2 and 3 depend only on rows 2 and 3. `_split` hands entries 0–1 to head 0 and entries 2–3 to head 1. The attention function then treats the head axis as a batch axis (§3.8), so the heads never interact inside it. They meet only in $W^O$.

**The proof by numbers.** The function `per_head_loop` in `part3.py` uses no `view`, no head axis and no swap of the head and time axes. It still transposes the projection weights and the key matrix for matrix multiplication. It is the paper's equations as a Python loop: for each head, slice the weight rows, project, score, mask, softmax, average; then concatenate and apply $W^O$.

<!-- part3:equiv -->
```
one D x D weight, cut into H = 2 blocks of Dk = 2 rows:
  head 0: rows 0..1 of mha.w_q.weight (shape (2, 4); the paper's W_1^Q is its transpose, 4 x 2)
      [+0.8534, -0.5479, +0.1660, -0.0747]
      [-0.1824, -0.1934, +0.5503, +0.0414]
  head 1: rows 2..3 of mha.w_q.weight (shape (2, 4); the paper's W_2^Q is its transpose, 4 x 2)
      [-0.8432, -0.5113, -0.2952, +0.4358]
      [-0.5604, +0.8166, -0.1929, -0.1555]

head 0: attention from the loop vs mha.attn[:, 0]  largest difference 6.0e-08
head 1: attention from the loop vs mha.attn[:, 1]  largest difference 6.0e-08
loop over heads, then concat, then W_O: shape (1, 4, 4)
  [0]
    [+0.1698, +0.0998, +1.2470, -1.3256]
    [+0.0566, +0.0636, +1.4114, -1.4123]
    [+0.2796, +0.1194, +1.1774, -1.0774]
    [+0.1283, +0.0254, +1.4244, -1.4061]
mha(x, x, x, mask): shape (1, 4, 4)
  [0]
    [+0.1698, +0.0998, +1.2470, -1.3256]
    [+0.0566, +0.0636, +1.4114, -1.4123]
    [+0.2796, +0.1194, +1.1774, -1.0774]
    [+0.1283, +0.0254, +1.4244, -1.4061]
largest difference: 1.2e-07
torch.allclose(loop, batched, atol=1e-6): True
```

The loop and the batched class agree to $1.2 \times 10^{-7}$, the size of float32 rounding. The per-head attention weights agree too. The batched form exists for speed: one large matrix multiplication replaces H small ones, and hardware runs one large operation faster than a Python loop.

**Check yourself.** Which rows of `mha.w_v.weight` does head 1 use in the tiny model, and which in the base model for head 3 (counting from 0)? *(Tiny: rows 2 and 3. Base: Dk = 64, so rows 192 to 255.)*

## 3.12 Why several heads and not one

**What the paper says.** §3.2.2: "Multi-head attention allows the model to jointly attend to information from different representation subspaces at different positions. With a single attention head, averaging inhibits this."

Unpack the two sentences. A **subspace** here is a subset of the vector's coordinates after projection: head 0's two numbers, head 1's two numbers. "Averaging inhibits this" means: one head produces, for each query, *one* row of weights, and applies that same row to every coordinate of the value vectors. It cannot take some coordinates from one position and other coordinates from another. Two heads can. On two made-up value vectors:

<!-- part3:averaging -->
```
v1 = [1.0, 2.0, 3.0, 4.0], v2 = [5.0, 6.0, 7.0, 8.0]
two heads: head 0 reads features 0-1 from position 1, head 1 reads features 2-3 from position 2
  concat = [1.0, 2.0, 7.0, 8.0]
one head: a single weight a on position 1 and (1 - a) on position 2, for all four features
  best a on a grid of 101 values: a = 0.50 gives [3.0, 4.0, 5.0, 6.0]
  largest miss: 2.00   (features 0-1 need a = 1, features 2-3 need a = 0)
```

The two-head result [1, 2, 7, 8] takes features 0–1 from position 1 and features 2–3 from position 2. A single weight $a$ would need to be 1 for the first pair and 0 for the second. No single number is both. The best compromise misses by 2.

**What the paper measured.** Table 3, rows (A), varies the number of heads at constant computation. §6.2: "While single-head attention is 0.9 BLEU worse than the best setting, quality also drops off with too many heads." BLEU is a translation-quality score; higher is better. That is evidence from trained translation models, and this lesson does not reproduce it.

**What we can measure here.** The tiny model is untrained, so its heads cannot have *learned* different jobs. They can still differ, because each head has its own random rows of $W^Q$ and $W^K$. Measure it.

The metric is the **total-variation distance** between two rows of weights $p$ and $r$: $\text{TV}(p, r) = \tfrac{1}{2}\sum_j |p_j - r_j|$. Say it: "half the sum of the absolute differences." It is 0 when the rows are identical and 1 when they put all their weight on different positions. The table reports its mean over the four query rows, for ten models that differ only in their seed. The control gives head 1 a copy of head 0's rows of $W^Q$ and $W^K$ *and* of head 0's two entries of each bias; identical weights and biases must give distance 0. The biases matter: a control that copies only the weight rows leaves the two heads with different biases, and its distance is not 0: it lies between 0.0304 and 0.2906 over the same ten seeds. **[run here]** The output is saved in part3_check_output.txt (local/historical artifact omitted), section 10.

<!-- part3:heads -->
```
seed 0, encoder self-attention weights (rows = query position, columns = key position)
  head 0
    query 0: [+0.5040, +0.2517, +0.2443, +0.0000]
    query 1: [+0.2239, +0.4397, +0.3364, +0.0000]
    query 2: [+0.3679, +0.2023, +0.4297, +0.0000]
    query 3: [+0.1817, +0.4333, +0.3850, +0.0000]
  head 1
    query 0: [+0.2399, +0.3095, +0.4506, +0.0000]
    query 1: [+0.2164, +0.6643, +0.1193, +0.0000]
    query 2: [+0.0558, +0.4319, +0.5123, +0.0000]
    query 3: [+0.0684, +0.8351, +0.0964, +0.0000]
  |head 0 - head 1|
    query 0: [+0.2641, +0.0578, +0.2063, +0.0000]   half the row sum ≈ 0.2641
    query 1: [+0.0075, +0.2246, +0.2171, +0.0000]   half the row sum ≈ 0.2246
    query 2: [+0.3121, +0.2295, +0.0826, +0.0000]   half the row sum ≈ 0.3121
    query 3: [+0.1133, +0.4018, +0.2885, +0.0000]   half the row sum ≈ 0.4018

metric: mean over the 4 query rows of the total-variation distance between the heads
seed   TV distance   control (head 1 given head 0's W_Q, W_K rows and biases)
   0   0.3007        0.0000
   1   0.1389        0.0000
   2   0.4312        0.0000
   3   0.3092        0.0000
   4   0.1843        0.0000
   5   0.1851        0.0000
   6   0.4747        0.0000
   7   0.3960        0.0000
   8   0.2779        0.0000
   9   0.4240        0.0000
mean 0.3122, SD 0.1174, range 0.1389 to 0.4747 over 10 seeds
largest control distance: 0.0000
```

![Attention weights of the two heads of the tiny encoder layer. Head 0 gives query 0 its largest weight on key 0; head 1 gives the same query its largest weight on key 2.](figures/tlbl3_heads.png)

The heads differ in every one of the ten seeds: the smallest distance is 0.1389 and the mean is 0.3122 with a standard deviation of 0.1174. That is the *sample* standard deviation: the script divides the sum of squared deviations by n − 1 = 9, not by n = 10 (dividing by 10 gives 0.1113). The control is exactly 0. For seed 0, query 0 puts weight 0.5040 on key 0 in head 0 and 0.4506 on key 2 in head 1.

**What this does and does not show.** It shows that the two heads of this class computed different attention patterns in all ten seeds, where their weight rows and biases differ, and identical patterns when the rows and the bias entries are made equal. Ten seeds are an observation, not a proof of "whenever": two different sets of weights can give the same pattern by coincidence. It does not show that training makes heads *usefully* different. For trained models, see [Chapter 20](20_inside_a_trained_transformer.md) and the two papers in "Open questions" below: one finds heads with identifiable roles, the other finds that many heads can be removed after training.

## 3.13 Parameter count and cost

**Derivation.** One `nn.Linear(D, D)` holds a D × D weight and a bias of D numbers: $D^2 + D$. The class has four such layers and nothing else that is learned (dropout has no parameters; `h`, `d_k` and `attn` are not parameters). So

$$\text{parameters} = 4\,(D^2 + D)$$

The number of heads H does not appear in the parameter count. H sets how line 98 groups the projected outputs and sets Dk = D/H, the width used in the score divisor. Neither operation adds parameters.

<!-- part3:params -->
```
tiny model: D = 4
  one nn.Linear(D, D): D*D + D = 4*4 + 4 = 20
  four of them: 4 * (D*D + D) = 4 * 20 = 80
  counted from the module: 80

the count does not depend on the number of heads:
  D =   4, H =  1, Dk =   4:        80 parameters   formula        80
  D =   4, H =  2, Dk =   2:        80 parameters   formula        80
  D =   4, H =  4, Dk =   1:        80 parameters   formula        80
  D = 512, H =  1, Dk = 512: 1,050,624 parameters   formula 1,050,624
  D = 512, H =  2, Dk = 256: 1,050,624 parameters   formula 1,050,624
  D = 512, H =  4, Dk = 128: 1,050,624 parameters   formula 1,050,624
  D = 512, H =  8, Dk =  64: 1,050,624 parameters   formula 1,050,624
  D = 512, H = 16, Dk =  32: 1,050,624 parameters   formula 1,050,624
  D = 512, H = 64, Dk =   8: 1,050,624 parameters   formula 1,050,624

nn.Dropout holds no parameters: 0
```

Compare with your first prediction of the Think block. The base model's 1,050,624 per attention module agrees with the table in [Chapter 8](08_math_deep_dive.md).

**Cost.** §3.2.2: "Due to the reduced dimension of each head, the total computational cost is similar to that of single-head attention with full dimensionality." Count scalar multiplications for self-attention over T positions.

- Projections: three layers, each T positions × D outputs × D inputs: $3TD^2$. No H.
- Scores: for each of H heads, T × T dot products of length Dk: $H \cdot T^2 \cdot D_k = T^2 D$, because $H \cdot D_k = D$. With one head of width D: $1 \cdot T^2 \cdot D$. The same.
- Weighted averages: again $H \cdot T^2 \cdot D_k = T^2 D$.
- Output projection: $TD^2$.
- Softmax: one exponential per score, and there are $H \cdot T^2$ scores. The division by $\sqrt{d_k}$ and the mask are also applied once per score. This per-score work is the only part that grows with H. The count below lists it as "softmax entries" and keeps it out of the multiplication total.

This implementation also stores $H \cdot T^2$ attention weights per sentence in `self.attn`. Both the per-score work and that storage grow with H, even though the matrix-product multiplication count stays fixed. This count is not a wall-clock timing model.

<!-- part3:cost -->
```
scalar multiplications for self-attention over T = 50 positions, D = 512
step                              H = 1 (Dk = 512)   H = 8 (Dk = 64)
project q, k, v (3 matrices)            39,321,600        39,321,600
scores q @ k^T                           1,280,000         1,280,000
weights @ v                              1,280,000         1,280,000
output projection W_O                   13,107,200        13,107,200
softmax entries                              2,500            20,000
matrix-product multiplications          54,988,800        54,988,800

tiny model (T = 4, D = 4): H = 1 -> {'project q, k, v (3 matrices)': 192, 'scores q @ k^T': 64, 'weights @ v': 64, 'output projection W_O': 64, 'softmax entries': 16}
tiny model (T = 4, D = 4): H = 2 -> {'project q, k, v (3 matrices)': 192, 'scores q @ k^T': 64, 'weights @ v': 64, 'output projection W_O': 64, 'softmax entries': 32}
```

The multiplication totals are equal for 1 head and 8 heads. Eight heads compute 8 times as many softmax entries, 20,000 against 2,500, which is small beside 55 million multiplications. That is the content of the paper's word "similar".

A wall-clock check on this laptop, base-model width. Timings change from run to run, so the test suite does not compare this transcript; your numbers will differ.

**[run here]**

```bash
OMP_NUM_THREADS=4 .venv/bin/python code/transformer_lbl/part3.py time
```

<!-- part3-unchecked:time -->
```
median wall time of 15 forward calls, B = 8, T = 64, D = 512, CPU, no gradient
  H = 1: median 3.69 ms, range 3.43 to 3.95 ms
  H = 8: median 3.64 ms, range 3.36 to 4.20 ms
```

**Check yourself.** How many parameters does the attention module of the "big" model have (D = 1024, H = 16)? *(4 × (1024² + 1024) = 4 × 1,049,600 = 4,198,400. H plays no part.)*

## 3.14 One class, three uses

§3.2.3 of the paper: "The Transformer uses multi-head attention in three different ways". The file builds three separate `MultiHeadAttention` modules per layer pair and calls each with different arguments. The call sites are on lines 158, 191 and 193; those lines belong to [part 4](00_transformer_line_by_line_4_feed_forward_residual_norm_encoder.md) and [part 5](00_transformer_line_by_line_5_decoder_and_full_model.md), which quote them. This transcript finds them by line number and reports what each call passes and what attention shape results.

<!-- part3:callsites -->
```
src (1, 4) = (B, S), tgt_in (1, 3) = (B, T)
line 158  EncoderLayer.self_attn: self-attention
    query, key, value = x, x, x
    mask = source padding mask (B, 1, 1, S)
    stored .attn shape (1, 2, 4, 4) = (B, H, Tq, Tk)
line 191  DecoderLayer.self_attn: masked self-attention
    query, key, value = y, y, y
    mask = target mask (B, 1, T, T): padding AND causal
    stored .attn shape (1, 2, 3, 3) = (B, H, Tq, Tk)
line 193  DecoderLayer.cross_attn: cross-attention
    query, key, value = y, memory, memory
    mask = source padding mask (B, 1, 1, S)
    stored .attn shape (1, 2, 3, 4) = (B, H, Tq, Tk)

decoder masked self-attention, head 0 (.attn[0, 0]): shape (3, 3)
  [+1.0000, +0.0000, +0.0000]
  [+0.4186, +0.5814, +0.0000]
  [+0.0979, +0.1375, +0.7646]
decoder cross-attention, head 0 (.attn[0, 0]): shape (3, 4)
  [+0.0344, +0.4418, +0.5238, +0.0000]
  [+0.0160, +0.4336, +0.5505, +0.0000]
  [+0.0296, +0.4450, +0.5254, +0.0000]
three separate modules: 3
tgt mask shape: (1, 1, 3, 3)
```

| Use | Line | query | key | value | mask | Who reads whom |
|---|---|---|---|---|---|---|
| Encoder self-attention | 158 | encoder input `x` | `x` | `x` | source padding (B, 1, 1, S) | every source position reads every real source position |
| Decoder masked self-attention | 191 | decoder input `y` | `y` | `y` | target mask (B, 1, T, T) | each target position reads itself and earlier target positions |
| Cross-attention | 193 | decoder `y` | encoder output `memory` | `memory` | source padding (B, 1, 1, S) | each target position reads every real source position |

Here `memory` is the encoder's output, shape (B, S, D). Three points.

- **Self-attention** means query, key and value are the same tensor. The class does not know this; it applies three different projections to the three arguments either way.
- The **masked** case differs only in the mask. The decoder's stored weights above are lower-triangular: row 0 is [1, 0, 0], so position 0 reads only itself. The mask has shape (1, 1, 3, 3): the head axis still has length 1 and broadcasts, and the query axis now has length T because each query row has its own allowed keys.
- In **cross-attention** the attention matrix is not square: (1, 2, 3, 4), 3 target queries by 4 source keys. Column 3, the source padding, is 0.

The three modules share code and no weights: each has its own 80 numbers.

**Check yourself.** Why can the cross-attention mask be the *source* padding mask although the queries come from the target? *(The mask marks which keys may be read. The keys are the source positions. Its shape (B, 1, 1, S) broadcasts over heads and over the T query rows.)*

### 🔬 Do: an experiment, end to end

**Research move:** a controlled comparison with a negative control, repeated over seeds.

**Question.** Do the heads of an untrained `MultiHeadAttention` compute different attention patterns, and is the difference due to their weights?

**Hypothesis.** The two heads differ in every seed, because each head has its own rows of $W^Q$ and $W^K$. Copy head 0's rows into head 1 and the difference becomes exactly 0. Write your prediction for the mean distance over ten seeds in your log before running.

**Design.** Variable: the seed of `common.tiny_model(seed)`, 0 to 9. Fixed: the input sentence, the layer, D = 4, H = 2. Metric: the mean total-variation distance between the two heads' attention rows (§3.12), a number from 0 to 1. Control: head 1 given head 0's query and key weights and biases. Variance source: the seed; report the mean, the standard deviation and the range across the ten seeds.

**Run it.** The output file goes under `work/`, your own tree.

**[run here]**

```bash
mkdir -p work/day0/transformer_lbl/part3
OMP_NUM_THREADS=4 .venv/bin/python code/transformer_lbl/part3.py heads --seeds 10 \
  --out work/day0/transformer_lbl/part3/heads.json
```

The printed table is the one in §3.12. The author's copy of the output is in runs/transformer_lbl_20261208/part3/ (local/historical artifact omitted).

**Results table to fill in.**

| Quantity | Your run |
|---|---|
| Mean distance over 10 seeds | |
| Standard deviation | |
| Smallest and largest | |
| Largest control distance | |

**Analysis questions.** Is the smallest distance clearly above 0? Is the spread across seeds large compared with the mean? Which seed would you have picked to make the heads look most different, and why is reporting only that seed misleading?

**What would change your mind.** The hypothesis is wrong if any seed gives a distance of 0 without the control, or if the control gives a distance above 0. The first would mean that distinct weights can give identical heads here; the second would mean the difference has a source other than $W^Q$ and $W^K$.

**What it does not show.** The model is untrained, the sentence has four tokens, and D is 4. The experiment says nothing about whether trained heads specialise, or about models of realistic size. Change one thing to probe further: replace `--seeds 10` with `--seeds 30` in the command above. Both the printed table and the saved JSON then use 30 seeds. Use at least two seeds, because the summary includes a sample standard deviation. You can instead edit a copy of the script under `work/` to use H = 4.

### 🛠 Build: the artefact

Write your own multi-head attention as a loop over heads, without the class. Save it as `work/day0/transformer_lbl/part3/my_mha.py`. It must define one function:

```python
def multi_head(query, key, value, mask, weights, n_heads):
    """query (B, Tq, D); key and value (B, Tk, D); mask (B, 1, 1, Tk) of True/False.

    weights is a dict with eight tensors: "w_q.weight", "w_q.bias", "w_k.weight",
    "w_k.bias", "w_v.weight", "w_v.bias", "w_o.weight", "w_o.bias".
    Return a tensor (B, Tq, D). Use a for-loop over the heads.
    """
    raise NotImplementedError("your code: slice the rows for each head, attend, concatenate, apply w_o")
```

Work from the nine steps of §3.10. Do not copy the author's file `runs/transformer_lbl_20261208/part3/reference_my_mha.py`; the check rejects a copy of it, and it rejects a file that mentions the class name. Write your own, then compare with the reference afterwards if you wish.

**Done when** this prints `ok`. The check loads your file and compares its output with the class on three random modules, including one with 3 heads, one with a single head, and a cross-attention shape with 3 queries and 5 keys. On a fresh clone it fails, because the file does not exist.

```bash
OMP_NUM_THREADS=4 .venv/bin/python code/transformer_lbl/part3.py check work/day0/transformer_lbl/part3/my_mha.py \
  && test -s work/day0/transformer_lbl/part3/heads.json && echo ok
```

### 🗣 Speak: explain it out loud

**1. The 2-minute explanation.** Record yourself. Fill this skeleton with your own words and your own numbers.

- *Claim:* "Multi-head attention is one projection per role, cut into H pieces, with attention run once per piece, and ____."
- *Why:* "A single head gives each query one set of weights, so ____."
- *Evidence:* "On the tiny model my loop over heads matched the class to ____, and the heads' attention rows differed by ____ on average over ten seeds."
- *Caveat:* "The model was untrained, so this shows ____ and does not show ____."

**2. Whiteboard task.** From memory, draw the 16 memory slots of a (1, 4, 4) tensor. Mark which slots head 0 owns. Write the shape and the stride after `view(1, 4, 2, 2)` and after `transpose(1, 2)`. Then derive why `view(1, 4, 4)` fails on the transposed tensor.

**3. Abstract (150 words at most).** Write the measured result of §3.11 and §3.12 in paper voice: what was compared, on what model, the size of the agreement, the mean and spread of the head distance, and the limit of the claim.

**4. Senior-researcher follow-up questions.**

- "Your loop matches the class to 1e-7. Why not exactly?" *The loop multiplies by a 2 × 4 slice and the class by the 4 × 4 matrix, and softmax and the matrix products run in a different order of float32 operations. Rounding differs in the last bit. An exact match is not expected; a difference near 1e-7 for numbers near 1 is float32 rounding.*
- "If the parameter count and matrix-product multiplication count stay fixed, why not use 512 heads of width 1?" *Each head's score would be a product of two single numbers, so a head could only compare one learned direction. Table 3 rows (A) of the paper report that quality drops with too many heads. Scaling, masking and softmax process H·T² scores, and this implementation stores H·T² attention weights per sentence. More heads therefore add per-score work and storage while reducing the width of each head.*
- "How would you test whether trained heads are redundant?" *Remove one head at a time from a trained model and measure the change in the task score, with several seeds; Michel et al. (2019) did this.*

### 📓 Act: the researcher's log

Add an entry to `work/day0/transformer_lbl/part3/log.md` in the format of [research_log_template.md](../code/research/research_log_template.md).

```text
Date:
Question: Do the heads of an untrained multi-head attention differ, and does H change the parameter count?
Prediction (written before §3.3): count ____ ; heads ____ ; mean distance ____
Result: parameters for H = 1, 2, 4 at D = 4: ____ ; mean distance ____ ± ____ over 10 seeds; control ____
Surprise:
Prediction score: hit / near / miss
Next:
```

Score the prediction honestly: a hit needs the right direction for both predictions of the Think block.

**Open questions.**

- Do trained heads take distinct roles? Read the [explainer for Voita et al. (2019)](../paper/explainers/voita_analyzing_multihead_attention_1905.09418.md) and Chapter 20.
- Can most heads be removed after training? Michel, Levy and Neubig (2019), "Are Sixteen Heads Really Better than One?".
- Why does the split need equal head sizes? Nothing in the mathematics requires it. [Chapter 12](12_after_the_paper.md) describes grouped-query attention, which gives queries and keys different numbers of heads.

**Submit for critique.** Paste your log entry, your abstract and your results table into Claude or Codex with [critique_prompt.md](../code/research/critique_prompt.md), which reviews them against [rubric.md](../code/research/rubric.md). Record the critique and a three-line response in the log.

## ✅ Check yourself

1. Say line 98 aloud and give the shape after each of its two operations for a (2, 7, 512) input with 8 heads. *("Return x viewed as B by T by h by d k, then transposed on axes one and two." (2, 7, 8, 64), then (2, 8, 7, 64).)*
2. What error appears when `super().__init__()` is missing, and at which line of `__init__`? *(`AttributeError: cannot assign module before Module.__init__() call`, raised at line 88, the first assignment of a layer.)*
3. Why is line 85 written with `%` and line 87 with `//`? *(`%` gives the remainder, which must be 0 for the split to be possible. `//` gives the whole-number quotient, the size of each head, as an `int` usable in a shape.)*
4. `t` has shape (1, 2, 4, 2) and stride (16, 2, 4, 1). Is it contiguous? What stride would a contiguous tensor of that shape have? *(No. Contiguous means stride[i] = stride[i+1] × size[i+1] from the right: (16, 8, 2, 1).)*
5. Which entry of the cost table grows with the number of heads, and what else shares that growth? *(The number of softmax entries, H·T². Score scaling and masking also act on these entries, and `self.attn` stores H·T² weights per sentence.)*
6. A colleague's mask has shape (B, Tk). What goes wrong, and what is the fix? *(Aligned from the right, it becomes (1, 1, B, Tk), with B under Tq. Four cases. B and Tq differ and both exceed 1: an error. Tq = 1 and B > 1: broadcasting expands the query axis to B, producing extra output rows. B = Tq > 1: sentence b's padding is applied to query row b of every sentence, giving wrong numbers if the sentence masks differ. B = 1: it happens to work, but this does not validate a larger batch. Fix: `mask[:, None, None, :]`, shape (B, 1, 1, Tk).)*
7. Transfer: change the tiny model to H = 4. Which numbers of this lesson change? *(Dk becomes 1 and the score divisor becomes √1 = 1; `q`, `k`, `v` become (1, 4, 4, 1); `attn` becomes (1, 4, 4, 4); the output values change. The parameter count stays 80 and the matrix-product multiplication count stays the same. Per-score work and attention storage increase.)*

## Sources

All URLs were opened on 2026-12-08. The PyTorch "stable" pages resolved to the 2.15 documentation, the version installed in this repository's environment. The exact phrases checked are in sources_checked.md (local/historical artifact omitted).

**Primary sources**

1. Vaswani, Shazeer, Parmar, Uszkoreit, Jones, Gomez, Kaiser, Polosukhin. "Attention Is All You Need." NIPS 2017. arXiv:1706.03762 (v7, 2 Aug 2023). <https://arxiv.org/abs/1706.03762>. Local text: [paper/attention_is_all_you_need.txt](../paper/README.md). Used in §3.2 (Eq. 1, §3.2.1), §3.3, §3.5, §3.6 (§3.2.2), §3.12 (§3.2.2, §6.2, Table 3 rows A), §3.13 (§3.2.2), §3.14 (§3.2.3), §3.4 (§5.4).
2. PyTorch documentation, `torch.nn.Module`. <https://docs.pytorch.org/docs/stable/generated/torch.nn.Module.html>. §3.3, §3.4, §3.9.
3. PyTorch documentation, `torch.nn.Linear`. <https://docs.pytorch.org/docs/stable/generated/torch.nn.Linear.html>. §3.6.
4. PyTorch documentation, `torch.nn.Dropout`. <https://docs.pytorch.org/docs/stable/generated/torch.nn.Dropout.html>. §3.7.
5. PyTorch documentation, `torch.Tensor.view`. <https://docs.pytorch.org/docs/stable/generated/torch.Tensor.view.html>. §3.8, §3.9.
6. PyTorch documentation, `torch.transpose`. <https://docs.pytorch.org/docs/stable/generated/torch.transpose.html>. §3.8.
7. PyTorch documentation, `torch.Tensor.stride`. <https://docs.pytorch.org/docs/stable/generated/torch.Tensor.stride.html>. §3.8.
8. PyTorch documentation, `torch.Tensor.contiguous`. <https://docs.pytorch.org/docs/stable/generated/torch.Tensor.contiguous.html>. §3.8, §3.9.
9. PyTorch documentation, "Tensor Views". <https://docs.pytorch.org/docs/stable/tensor_view.html>. §3.8.
10. PyTorch documentation, `torch.reshape`. <https://docs.pytorch.org/docs/stable/generated/torch.reshape.html>. §3.8.
11. PyTorch documentation, `torch.matmul`. <https://docs.pytorch.org/docs/stable/generated/torch.matmul.html>. §3.8.
12. PyTorch documentation, "Broadcasting semantics". <https://docs.pytorch.org/docs/stable/notes/broadcasting.html>. §3.9.
13. Python documentation, built-in function `super`. <https://docs.python.org/3/library/functions.html#super>. §3.4.
14. Python documentation, "The assert statement". <https://docs.python.org/3/reference/simple_stmts.html#the-assert-statement>. §3.5.
15. Python documentation, "Binary arithmetic operations". <https://docs.python.org/3/reference/expressions.html#binary-arithmetic-operations>. §3.5.
16. Srivastava, Hinton, Krizhevsky, Sutskever, Salakhutdinov. "Dropout: A Simple Way to Prevent Neural Networks from Overfitting." Journal of Machine Learning Research 15(56):1929–1958, 2014. <https://jmlr.org/papers/v15/srivastava14a.html>. §3.7.
17. Glorot, Bengio. "Understanding the difficulty of training deep feedforward neural networks." AISTATS 2010, PMLR 9:249–256. <https://proceedings.mlr.press/v9/glorot10a.html>. §3.6.
18. Voita, Talbot, Moiseev, Sennrich, Titov. "Analyzing Multi-Head Self-Attention: Specialized Heads Do the Heavy Lifting, the Rest Can Be Pruned." ACL 2019, pages 5797–5808. <https://aclanthology.org/P19-1580/>. §3.12, Act block.
19. Michel, Levy, Neubig. "Are Sixteen Heads Really Better than One?" NeurIPS 2019. arXiv:1905.10650. <https://arxiv.org/abs/1905.10650>. §3.12, Speak and Act blocks.

**Secondary sources to expand with**

- "The Annotated Transformer" (original: Sasha Rush; v2022: Huang, Subramanian, Sum, Almubarak, Biderman). <https://nlp.seas.harvard.edu/annotated-transformer/>. A second complete PyTorch implementation of the paper to compare with this file line by line.
- PyTorch documentation, `torch.nn.MultiheadAttention`. <https://docs.pytorch.org/docs/stable/generated/torch.nn.MultiheadAttention.html>. The library's own class; its `num_heads` entry states that "embed_dim will be split across num_heads".
- Zhang, Lipton, Li, Smola. "Dive into Deep Learning", section 10.3.3 "Multi-Head Attention". <https://d2l.ai/chapter_attention/multihead-attention.html#multi-head-attention>. The same reshapes written as two helper functions, with exercises.
- Jurafsky and Martin. "Speech and Language Processing", 3rd edition draft (released 19 August 2026), chapter 7 "Transformers and Pretraining". <https://web.stanford.edu/~jurafsky/slp3/7.pdf>. A textbook treatment of attention heads in prose and diagrams.

**Unverified claims**

- The statement in §3.8 that other implementations write the split with −1 is from general experience; no specific file was opened today.
- The statement in §3.11 that the batched form is faster than a Python loop was not timed in this lesson.
- §3.2 attributes single-weight attention before 2017 to Bahdanau et al. (2014) through [Chapter 5](05_sequences_before_transformers.md); that paper was not reopened today.
- The Jurafsky and Martin chapter title was read from the book's index page, not from the PDF.

Next: [The Transformer, line by line 4: feed-forward, residual, norm, encoder →](00_transformer_line_by_line_4_feed_forward_residual_norm_encoder.md)
