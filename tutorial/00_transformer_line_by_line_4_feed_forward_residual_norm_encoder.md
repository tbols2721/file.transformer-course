# The Transformer, line by line 4: feed-forward, residual, normalisation and the encoder

> **Level:** 201. Assumes you can read a Python class and a matrix product ([Chapter 4](04_coding_from_zero.md), [Chapter 2](02_math_from_zero.md)); everything else is defined here at first use.
> **Goal:** Read lines 110 to 175 of `code/transformer.py` aloud, say what every name holds before and after each line, and recompute one number of the encoder's output with a pencil.
> **Code:** [code/transformer.py](../code/transformer.py) lines 110–175 (the lines taught) · [code/transformer_lbl/part4.py](../code/transformer_lbl/part4.py) (prints every transcript below) · [tests](../code/transformer_lbl/test_part4.py) · shared tiny model: [code/transformer_lbl/common.py](../code/transformer_lbl/common.py) · notebook: [notebooks/nb00t_4_ffn_residual_norm_encoder.ipynb](../notebooks/nb00t_4_ffn_residual_norm_encoder.ipynb).
> **Time:** four to six sittings. One class per sitting is a good pace.

---

This is Part 4 of the eleven-part section that reads the program's reference Transformer one line at a time. Part 3 ([multi-head attention](00_transformer_line_by_line_3_multi_head_attention.md)) ended with a module that takes three tensors and a mask and returns one tensor. This part teaches the four classes that turn that module into an encoder:

| class | lines | what it is |
|---|---|---|
| `PositionwiseFeedForward` | 110–124 | two linear layers with a ReLU between them, applied to every position separately |
| `SublayerConnection` | 125–144 | the wrapper that adds a sublayer's output back to its input and normalises |
| `EncoderLayer` | 145–160 | self-attention, then feed-forward, each inside one wrapper |
| `Encoder` | 161–175 | N encoder layers, one after another |

The faster treatments of the same ground are [Chapter 6](06_attention_intuition.md) (attention versus feed-forward roles), [Chapter 7 §7.5 and §7.12](07_transformer_architecture.md) (the encoder layer; post-LN versus pre-LN), [Chapter 8 §8.6, §8.10 and §8.11](08_math_deep_dive.md) (the proofs), [Chapter 9](09_build_it_yourself.md) (typing a simpler version yourself), [Chapter 10](10_training_and_inference.md) (training) and [Chapter 15 §15.4, §15.5 and §15.8](15_backprop_by_hand.md) (the gradients of these same pieces). Read this lesson when you want every step written out.

## 4.0 What you need from the earlier parts

**The shape letters.** A *tensor* is a block of numbers arranged along one or more axes; its *shape* is the tuple of axis lengths. The file uses these letters (its lines 9 to 11), and so does this lesson:

| letter | spoken | meaning | value in the tiny model |
|---|---|---|---|
| `B` | "batch" | number of sentences processed together | 1 |
| `S` | "source length" | number of positions (tokens) in each source sentence | 4 |
| `D` | "d model" | length of the vector that represents one position, $d_\text{model}$ | 4 |
| `H` | "heads" | number of attention heads | 2 |
| `d_ff` | "d f f" | length of the hidden vector inside the feed-forward network, $d_\text{ff}$ | 8 |

A *position* is one slot of the sentence. A *token* is the integer id of the word piece sitting in that slot. The *vector at a position* is the row of `D` numbers the model currently holds for that slot.

**The tiny model.** Every lesson in this section uses the same seeded model, `common.tiny_model()`, and the same batch, `common.tiny_batch()`: one source sentence of four tokens, `[3, 5, 4, 0]`, where id `0` is padding (a filler that makes sentences the same length; it carries no word). Part 1 ([configuration, embeddings and positions](00_transformer_line_by_line_1_config_embeddings_positions.md)) turned those four ids into a `(1, 4, 4)` tensor: one sentence, four positions, four numbers per position. Part 2 ([attention and masks](00_transformer_line_by_line_2_attention_and_masks.md)) built the mask that stops any position from attending to the padding. This is where this part starts:

**[run here]**

```bash
OMP_NUM_THREADS=4 .venv/bin/python code/transformer_lbl/part4.py input
```

```text
src token ids       [[3, 5, 4, 0]]  shape (1, 4) (B, S)
src_mask            [[[[True, True, True, False]]]]  shape (1, 1, 1, 4) (B, 1, 1, S)
x0 = pos_enc(src_embed(src)), the encoder's input  shape (1, 4, 4)
  [0][0] [ 0.3810,  0.5449, -2.2455, -0.0412]
  [0][1] [ 0.8080, -0.8865,  0.2420, -0.7318]
  [0][2] [-0.5490, -0.6978, -1.0100,  0.3114]
  [0][3] [ 1.1932, -0.8716,  0.9619,  2.2461]
```

Read the mask aloud: "true, true, true, false: the first three keys are real tokens, the fourth is padding". Read `x0` aloud: "x zero, shape one by four by four; row zero is the vector for position zero".

**How this lesson is laid out.** Each piece of source code appears in a *listing* that states its line numbers; a test proves the listing equals the file. Under each listing you will find the same headings in the same order: **Say it aloud**, **What each name holds**, **The mathematics**, **The mechanics**, **Why it is there**, **A common mistake**, **Check yourself**. Commands marked **[run here]** were run on the author's CPU workstation on 2026-12-08 and their output pasted unchanged; statements marked **[from docs]** quote an official documentation page opened the same day (the PyTorch pages are the 2.15 edition that the `stable` links currently serve; the installed library is `torch` 2.15.0, and every documented behaviour used here was also measured on it).

### 🧠 Think: the question behind this chapter

By 2015 it was known that very deep networks were hard to train: adding layers to a plain stack could make the *training* error go up. He, Zhang, Ren and Sun (2015) proposed the residual connection for image networks ([explainer](../paper/explainers/he_resnet_1512.03385.md)), and Ba, Kiros and Hinton (2016) proposed layer normalisation for recurrent networks ([explainer](../paper/explainers/ba_layer_normalization_1607.06450.md)). Vaswani et al. (2017) put both around every sublayer of the Transformer in one sentence of their §3.1, without an experiment that isolates either. The question this lesson answers by measurement is: **what does each of the two do to the size of the numbers flowing through a stack of layers, and does it matter whether the normalisation comes before or after the addition?**

Here is the one prediction to write down. Take twelve encoder layers at initialisation (no training). Feed the same input through the stack twice: once as written, once with every layer normalisation removed so that only `x + Sublayer(x)` remains. A measure of the size of the numbers is the root mean square, the square root of the average squared entry. With normalisation it will be close to 1 after every layer. Without it, after twelve layers, will the root mean square be about the same as at the input, about ten times larger, or hundreds of times larger?

Prediction: ____ (write it in your log before continuing)

---

## 4.1 `PositionwiseFeedForward`: the header (lines 110–114)

<!-- lbl:code/transformer.py:110-112 -->
```python
# ---------------------------------------------------------------------------
# Sec 3.3 -- Position-wise Feed-Forward Network, Eq. (2)
# ---------------------------------------------------------------------------
```

**Say it aloud.** "Comment. Section three point three: position-wise feed-forward network, equation two."

**What each name holds.** Nothing: a line that starts with `#` is a *comment*. Python skips it. These three lines are a signpost for the reader, and the middle one tells you where to look in the paper.

**The mathematics.** The signpost points at §3.3 of the paper, whose whole definition is:

> "In addition to attention sub-layers, each of the layers in our encoder and decoder contains a fully connected feed-forward network, which is applied to each position separately and identically. This consists of two linear transformations with a ReLU activation in between." (§3.3)

$$\text{FFN}(x) = \max(0,\; xW_1 + b_1)\,W_2 + b_2 \qquad \text{(Eq. 2)}$$

Every symbol, defined:

- $x$ is the vector at **one** position: a row of $d_\text{model}$ numbers ($D = 4$ here).
- $W_1$ is a matrix (a rectangular table of numbers) with $d_\text{model}$ rows and $d_\text{ff}$ columns, so that the row vector $x$ times $W_1$ is a row of $d_\text{ff}$ numbers.
- $b_1$ is a row of $d_\text{ff}$ numbers, the *bias*, added after the multiplication.
- $\max(0, \cdot)$ is applied to each of the $d_\text{ff}$ numbers separately: a negative number becomes 0, anything else stays. This function is called ReLU, "rectified linear unit".
- $W_2$ has $d_\text{ff}$ rows and $d_\text{model}$ columns and brings the vector back to $d_\text{model}$ numbers; $b_2$ is a row of $d_\text{model}$ numbers.

Say Eq. 2 aloud: "F F N of x equals the maximum of zero and x W one plus b one, all times W two, plus b two."

**Why it is there.** Attention (Parts 2 and 3) mixes information *between* positions. Once its weights are computed, its output is a weighted average, which is linear in the values. The feed-forward network works *within* one position and applies a fixed non-linear function, the ReLU, to each hidden number. It is not the only non-linear operation in the layer: the softmax that makes the attention weights and the division inside layer normalisation (§4.8) are non-linear too. It is the layer's only *activation function*: a non-linear function applied to each number alone. §4.4 below measures what is lost without it.

<!-- lbl:code/transformer.py:113-114 -->
```python
class PositionwiseFeedForward(nn.Module):
    """FFN(x) = max(0, x W1 + b1) W2 + b2, applied to each position separately."""
```

**Say it aloud.** "Class Positionwise Feed Forward, which inherits from n n dot Module. Its docstring: F F N of x equals max of zero and x W one plus b one, times W two plus b two, applied to each position separately."

**What each name holds.** After Python executes the complete class definition, lines 113–123, the name `PositionwiseFeedForward` holds a *class*: a recipe for making objects. Python executes the class body first, then creates and binds the class object; `__init__` runs later when you create an instance ([class definitions](https://docs.python.org/3/reference/compound_stmts.html#class-definitions), checked 2026-12-08). No tensor exists yet. `nn.Module` in the parentheses is the *parent class*: the new class inherits everything `nn.Module` can do (find its parameters, move to a device, switch between training and evaluation mode). Line 114 is a *docstring*: a string placed first in a class body, which Python stores as `PositionwiseFeedForward.__doc__` and `help()` prints.

**The mechanics.** `nn.Module` is PyTorch's base class for layers and models. What inheriting from it buys is registration: **[from docs]** "Submodules assigned in this way will be registered, and will also have their parameters converted when you call `to()`, etc." ([torch.nn.Module](https://docs.pytorch.org/docs/stable/generated/torch.nn.Module.html)). "Assigned in this way" means written as `self.name = some_module` inside `__init__`, which is what lines 118 to 120 do.

**A common mistake.** Writing `class PositionwiseFeedForward:` with no parent. Two things break. First, the object can no longer be called like a function: `ffn(x)` raises `TypeError: 'Plain' object is not callable` (for a class named `Plain`), because the rule "calling the object runs `forward`" is something `nn.Module` supplies. Only the explicit `ffn.forward(x)` still computes. Second, `model.parameters()` on the surrounding model does not find its weights, so an optimiser would never update them. This item shows both failures. It builds such a class (named `Plain`), and a surrounding module that holds one `Plain(4, 8)` and one `nn.Linear(4, 4)`:

**[run here]**

```bash
OMP_NUM_THREADS=4 .venv/bin/python code/transformer_lbl/part4.py no_parent
```

```text
plain(x):          TypeError: 'Plain' object is not callable
plain.forward(x):  works, output shape (4,)
parameters the surrounding module reports: 20 (the 20 of `other`; the 76 of `ffn` are missing)
```

The surrounding module reports 20 parameters. That is the 20 of the `nn.Linear` alone ($4 \cdot 4 + 4$). The 76 numbers of `Plain` ($4 \cdot 8 + 8 + 8 \cdot 4 + 4$) are not counted. §4.16 produces the second failure with a plain list.

**Check yourself.** Which words of the docstring are not in Eq. 2 itself? *("applied to each position separately". The equation is written for one position's vector $x$; the docstring adds the promise, taken from the sentence above the equation in §3.3, that the same function is used at every position. §4.5 tests the promise.)*

## 4.2 The constructor (lines 115–120)

<!-- lbl:code/transformer.py:115-117 -->
```python

    def __init__(self, d_model, d_ff, dropout=0.1):
        super().__init__()
```

**Say it aloud.** "Define dunder init, taking self, d model, d f f, and dropout which defaults to zero point one. Call the parent's dunder init."

**What each name holds.**

- `__init__` ("dunder init", for the *d*ouble *under*scores) is the method Python runs when you write `PositionwiseFeedForward(4, 8)`. It builds the object.
- `self` is the object being built.
- `d_model` is an integer, $D$; `d_ff` an integer, $d_\text{ff}$; `dropout` a float, a probability between 0 and 1. In the tiny model they are `4`, `8` and `0.0`.
- `dropout=0.1` in the signature is a *default*: the value used when the caller gives none. 0.1 is the paper's base-model rate ("we use a rate of $P_{drop} = 0.1$", §5.4).

**The mechanics.** `super().__init__()` runs `nn.Module`'s own constructor on `self`. **[from docs]** `super()` returns "a proxy object that delegates method calls to a parent or sibling class" ([built-in functions: super](https://docs.python.org/3/library/functions.html#super)). `nn.Module.__init__` creates the empty registries (dictionaries named `_parameters`, `_modules`, `_buffers`) in which the next three lines will record the layers.

**Why it is there, and the mistake.** **[from docs]** "an `__init__()` call to the parent class must be made before assignment on the child" ([torch.nn.Module](https://docs.pytorch.org/docs/stable/generated/torch.nn.Module.html)). Leave line 117 out and the first assignment of a layer fails. The real messages for this and five other mistakes in this lesson are printed by one command; keep it for reference:

**[run here]**

```bash
OMP_NUM_THREADS=4 .venv/bin/python code/transformer_lbl/part4.py mistakes
```

```text
1. forgetting super().__init__()
   AttributeError: cannot assign module before Module.__init__() call
2. w_2 built as nn.Linear(d_model, d_model) instead of nn.Linear(d_ff, d_model)
   RuntimeError: addmm: mat1 and mat2 shapes cannot be multiplied (4x8 and 4x4)
3. passing the RESULT of the attention call instead of a function
   TypeError: 'Tensor' object is not callable
4. passing self_attn itself: it needs query, key and value, the wrapper gives it one
   TypeError: MultiHeadAttention.forward() missing 2 required positional arguments: 'key' and 'value'
5. nn.LayerNorm(8) applied to vectors of length 4
   RuntimeError: Given normalized_shape=[8], expected input with shape [*, 8], but got input of size[1, 4, 4]
6. ReLU moved to the end, relu(w_2(w_1(x))): no error, but
   smallest output entry = 0.0000; the sublayer could then only ADD to x, never subtract
```

Mistake 1 is the missing `super().__init__()`.

**Check yourself.** Line 115 is blank. Does it matter? *(Not to Python. By convention a blank line separates the docstring from the first method.)*

<!-- lbl:code/transformer.py:118-119 -->
```python
        self.w_1 = nn.Linear(d_model, d_ff)
        self.w_2 = nn.Linear(d_ff, d_model)
```

**Say it aloud.** "Self dot w one is a linear layer from d model to d f f. Self dot w two is a linear layer from d f f to d model."

**What each name holds.** After these lines `self.w_1` and `self.w_2` are `nn.Linear` objects. Each owns two tensors of trainable numbers, a `weight` and a `bias`. In the tiny model:

**[run here]**

```bash
OMP_NUM_THREADS=4 .venv/bin/python code/transformer_lbl/part4.py ffn_params
```

```text
PositionwiseFeedForward(
  (w_1): Linear(in_features=4, out_features=8, bias=True)
  (w_2): Linear(in_features=8, out_features=4, bias=True)
  (dropout): Dropout(p=0.0, inplace=False)
)
w_1.weight (d_ff rows, D columns)  shape (8, 4)
  [ 0.3566,  0.1001,  0.6016,  0.0951]
  [-0.3271,  0.6689,  0.1674, -0.6899]
  [-0.2013, -0.4817,  0.6200, -0.1168]
  [-0.6445, -0.0445,  0.4441,  0.1837]
  [ 0.2236,  0.0657,  0.2636, -0.1723]
  [-0.2813, -0.6609, -0.5327,  0.3065]
  [-0.4187,  0.1014,  0.2257,  0.0501]
  [-0.4585,  0.6762, -0.4112,  0.5816]
w_1.bias  shape (8,)
  [-0.0577, -0.2232,  0.3998, -0.4040,  0.0537, -0.1047,  0.3571,  0.1396]
w_2.weight (D rows, d_ff columns)  shape (4, 8)
  [-0.5625, -0.1701,  0.3846, -0.2889,  0.5940, -0.4866, -0.5938, -0.3188]
  [ 0.1143,  0.6511, -0.3376,  0.2529, -0.1773, -0.1533,  0.5199, -0.5480]
  [ 0.0751,  0.6650, -0.0972,  0.5490, -0.2178,  0.5692, -0.6840, -0.1019]
  [-0.1242,  0.2292,  0.2774,  0.5429, -0.1053, -0.0280,  0.4842, -0.1913]
w_2.bias  shape (4,)
  [-0.2766, -0.1853,  0.2855, -0.2869]
```

Look at the shapes. `w_1.weight` is `(8, 4)`: eight rows, four columns, that is `(d_ff, D)`. That is the *transpose* (rows and columns swapped) of the paper's $W_1$, which has $D$ rows and $d_\text{ff}$ columns.

**The mechanics.** **[from docs]** `nn.Linear(in_features, out_features)` "Applies an affine linear transformation to the incoming data: $y = xA^T + b$"; its weight has "shape (out_features, in_features)"; its input has shape $(*, H_{in})$ "where ∗ means any number of dimensions including none" and its output $(*, H_{out})$ "where all but the last dimension are the same shape as the input" ([torch.nn.Linear](https://docs.pytorch.org/docs/stable/generated/torch.nn.Linear.html)). Three consequences:

1. PyTorch stores $A$ = `weight` and multiplies by its transpose $A^\top$. So the paper's $W_1$ equals `w_1.weight` transposed, and one output number is `pre[j] = sum over i of weight[j, i] * x[i] + bias[j]`: **row `j` of the stored weight produces output number `j`.**
2. The star in $(*, H_{in})$ is the whole reason this network is position-wise: only the **last** axis is transformed, and whatever axes come before it (batch, position) are carried along untouched.
3. The numbers you see were not drawn by `nn.Linear`'s own default rule. The full model's `_init_weights` (Part 1) redraws these two feed-forward weight matrices with Xavier initialisation. Embedding matrices instead use a normal distribution with mean zero and standard deviation $D^{-1/2}$; the biases keep `nn.Linear`'s default, uniform between $-\sqrt{k}$ and $\sqrt{k}$ with $k = 1/\text{in\_features}$ (same docs page).

A three-number example of a linear layer before the real one. Type it:

```python
import torch
import torch.nn as nn

lin = nn.Linear(3, 2)                      # 3 numbers in, 2 numbers out
with torch.no_grad():                      # set the weights by hand so we can check
    lin.weight.copy_(torch.tensor([[1.0, 0.0, 2.0],
                                   [0.0, -1.0, 1.0]]))
    lin.bias.copy_(torch.tensor([10.0, 20.0]))
x = torch.tensor([3.0, 4.0, 5.0])
print(lin(x).tolist())                     # [1*3 + 0*4 + 2*5 + 10, 0*3 - 1*4 + 1*5 + 20]
print(lin.weight.shape, lin.bias.shape)
```

```text
[23.0, 21.0]
torch.Size([2, 3]) torch.Size([2])
```

By hand: $1\cdot3 + 0\cdot4 + 2\cdot5 + 10 = 23$ and $0\cdot3 + (-1)\cdot4 + 1\cdot5 + 20 = 21$.

**Why the inner width is larger.** The paper states the sizes and no reason: "The dimensionality of input and output is $d_\text{model} = 512$, and the inner-layer has dimensionality $d_\text{ff} = 2048$" (§3.3), four times wider. BLEU (Bilingual Evaluation Understudy) measures translation quality by matching words and short word sequences against human reference translations, with a penalty for translations that are too short. Higher is better on the same test set and scoring setup; it is not a percentage of correct translations ([Papineni et al., §§2.1–2.2](https://aclanthology.org/P02-1040.pdf); [Chapter 10 §10.9](10_training_and_inference.md)). What the paper does give is a measurement: in Table 3 rows (C), with everything else at the base setting, $d_\text{ff} = 1024$ scored 25.4 BLEU with 53 million parameters and $d_\text{ff} = 4096$ scored 26.2 with 90 million, against the base model's 25.8; the text reads this as "as expected, bigger models are better" (§6.2). A common interpretation of *why* wider helps, which is not a claim of the paper: each hidden unit computes one feature of the position's vector (one "is this pattern present?" detector, switched on or off by the ReLU), and a wide hidden layer gives the layer many such detectors to choose from before compressing back to $D$ numbers ([Chapter 8 §8.11](08_math_deep_dive.md) develops the key–value-memory reading). What can be said exactly is in §4.4: without the ReLU the width would buy nothing at all.

**A common mistake.** Giving `w_2` the wrong input size, `nn.Linear(d_model, d_model)`. Mistake 2 in the transcript above shows the message: `mat1 and mat2 shapes cannot be multiplied (4x8 and 4x4)`. Read it as: "I have 4 rows of 8 numbers (four positions, `d_ff` each) and you gave me a matrix that wants 4 numbers in."

**Check yourself.** `w_2.weight` has shape `(4, 8)`. Which number of it multiplies hidden unit 7 when output number 0 is computed? *(`w_2.weight[0, 7]`, which is −0.3188: row = output index, column = input index.)*

<!-- lbl:code/transformer.py:120-120 -->
```python
        self.dropout = nn.Dropout(dropout)  # common practice, not in paper text
```

**Say it aloud.** "Self dot dropout is a dropout layer with probability dropout. Comment: common practice, not in the paper text."

**What each name holds.** `self.dropout` is an `nn.Dropout` object. It owns no trainable numbers. It stores one float, `p`, here `0.0`.

**The mathematics.** *Dropout* (Srivastava, Hinton, Krizhevsky, Sutskever and Salakhutdinov, 2014; [explainer](../paper/explainers/srivastava_dropout_web.md)) is a training-time rule: each number is, independently, replaced by 0 with probability $p$, and the survivors are multiplied by $1/(1-p)$. The multiplication keeps the *expected* value unchanged: a number $v$ becomes $0$ with probability $p$ and $v/(1-p)$ with probability $1-p$, so its average over many draws is $p\cdot 0 + (1-p)\cdot\frac{v}{1-p} = v$.

**The mechanics.** **[from docs]** "During training, randomly zeroes some of the elements of the input tensor with probability p"; the outputs are scaled by a factor of $\frac{1}{1-p}$ during training; "during evaluation the module simply computes an identity function" ([torch.nn.Dropout](https://docs.pytorch.org/docs/stable/generated/torch.nn.Dropout.html)). On eight ones:

**[run here]**

```bash
OMP_NUM_THREADS=4 .venv/bin/python code/transformer_lbl/part4.py dropout
```

```text
train mode, p=0.5: [0.0, 0.0, 2.0, 0.0, 0.0, 0.0, 2.0, 2.0]
eval mode,  p=0.5: [1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0]
train mode, p=0.0: [1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0]  (the tiny model's setting)
tiny ffn.dropout(hidden) is hidden: True

hidden vector after ReLU and dropout (train, p=0.5):
  [ 0.0000,  0.1957,  0.0000,  0.0000,  0.0000,  2.5957,  0.0000,  0.0762]
  zeros in it: 5 of 8
```

With $p = 0.5$ the survivors became $1/(1-0.5) = 2$. In evaluation mode, and with $p = 0$, nothing changes. The tiny model uses $p = 0$ so that every number in this section can be reproduced; this is why dropout lines are *read* here but leave no trace in the numbers.

**Why it is there, and what the paper says.** The comment is honest. The paper's §5.4 names two places for dropout: "We apply dropout [33] to the output of each sub-layer, before it is added to the sub-layer input and normalized. In addition, we apply dropout to the sums of the embeddings and the positional encodings". A dropout *inside* the feed-forward network, on the hidden vector, is not in that list. The file adds it because the authors' released code and most reimplementations do, and says so. (In the authors' tensor2tensor library the function is `dense_relu_dense` in `layers/common_layers.py`: a dense layer with ReLU, then dropout on the hidden vector when its rate is not 0, then the second dense layer. The rate argument defaults to 0.0 there; source 18.) The paper's own dropout, on the sublayer's output, is line 137 (§4.9).

**Check yourself.** With `p = 0.1`, what does a surviving number get multiplied by? *($1/(1-0.1) = 1/0.9 \approx 1.111$.)*

## 4.3 `forward`: the whole network in one line (lines 121–123)

<!-- lbl:code/transformer.py:121-123 -->
```python

    def forward(self, x):
        return self.w_2(self.dropout(F.relu(self.w_1(x))))
```

**Say it aloud.** "Define forward, taking self and x. Return w two of dropout of relu of w one of x." Read nested calls from the inside out when you explain them: "first w one, then relu, then dropout, then w two".

**What each name holds.** `forward` is the method PyTorch runs when the object is *called*: `ffn(x)` runs `ffn.forward(x)` (through `nn.Module.__call__`, which also runs any registered hooks). `x` is a float tensor of shape `(B, S, D)` = `(1, 4, 4)`. Four operations run in order, and the last result is returned. With `p = 0`, dropout returns the ReLU tensor itself; it creates no extra tensor (the identity check in §4.2):

| expression | shape, letters | shape, tiny model | what it is |
|---|---|---|---|
| `x` | `(B, S, D)` | `(1, 4, 4)` | the input: one vector per position |
| `self.w_1(x)` | `(B, S, d_ff)` | `(1, 4, 8)` | $xW_1 + b_1$ |
| `F.relu(...)` | `(B, S, d_ff)` | `(1, 4, 8)` | negatives replaced by 0 |
| `self.dropout(...)` | `(B, S, d_ff)` | `(1, 4, 8)` | unchanged here ($p = 0$) |
| `self.w_2(...)` | `(B, S, D)` | `(1, 4, 4)` | the output |

`F` is `torch.nn.functional`, imported on line 20 of the file: the module that holds layer operations as plain functions with no stored state.

**The mathematics, one position by hand.** In the encoder the feed-forward network does not receive `x0`. It receives the output of the first sublayer, called `x1` in this lesson (§4.14 shows where it comes from). Position 0 of `x1` is the vector `[0.9367, 1.0409, −0.7843, −1.1933]`. Here is every multiplication and addition that turns it into four output numbers. The code computes with unrounded values and displays four decimal places; `≈` marks rounded operands and results:

**[run here]**

```bash
OMP_NUM_THREADS=4 .venv/bin/python code/transformer_lbl/part4.py ffn_hand
```

```text
input: x1[0, 0] = [ 0.9367,  1.0409, -0.7843, -1.1933]  (position 0, the token with id 3)

step 1  pre[j] = sum_i w_1.weight[j, i] * x[i] + w_1.bias[j]      (8 numbers)
  pre[0] ≈ (0.3566)(0.9367) + (0.1001)(1.0409) + (0.6016)(-0.7843) + (0.0951)(-1.1933) + (-0.0577) ≈ -0.2047
  pre[1] ≈ (-0.3271)(0.9367) + (0.6689)(1.0409) + (0.1674)(-0.7843) + (-0.6899)(-1.1933) + (-0.2232) ≈ 0.8587
  pre[2] ≈ (-0.2013)(0.9367) + (-0.4817)(1.0409) + (0.6200)(-0.7843) + (-0.1168)(-1.1933) + (0.3998) ≈ -0.6370
  pre[3] ≈ (-0.6445)(0.9367) + (-0.0445)(1.0409) + (0.4441)(-0.7843) + (0.1837)(-1.1933) + (-0.4040) ≈ -1.6215
  pre[4] ≈ (0.2236)(0.9367) + (0.0657)(1.0409) + (0.2636)(-0.7843) + (-0.1723)(-1.1933) + (0.0537) ≈ 0.3303
  pre[5] ≈ (-0.2813)(0.9367) + (-0.6609)(1.0409) + (-0.5327)(-0.7843) + (0.3065)(-1.1933) + (-0.1047) ≈ -1.0041
  pre[6] ≈ (-0.4187)(0.9367) + (0.1014)(1.0409) + (0.2257)(-0.7843) + (0.0501)(-1.1933) + (0.3571) ≈ -0.1663
  pre[7] ≈ (-0.4585)(0.9367) + (0.6762)(1.0409) + (-0.4112)(-0.7843) + (0.5816)(-1.1933) + (0.1396) ≈ 0.0425

step 2  hid[j] = max(0, pre[j])                                   (8 numbers)
  hid[0] = max(0, -0.2047) = 0.0000
  hid[1] = max(0, 0.8587) = 0.8587
  hid[2] = max(0, -0.6370) = 0.0000
  hid[3] = max(0, -1.6215) = 0.0000
  hid[4] = max(0, 0.3303) = 0.3303
  hid[5] = max(0, -1.0041) = 0.0000
  hid[6] = max(0, -0.1663) = 0.0000
  hid[7] = max(0, 0.0425) = 0.0425
  units that stay on: [1, 4, 7]   units set to zero: [0, 2, 3, 5, 6]

step 3  out[k] = sum_j w_2.weight[k, j] * hid[j] + w_2.bias[k]    (4 numbers; zero terms left out)
  out[0] ≈ (-0.1701)(0.8587) + (0.5940)(0.3303) + (-0.3188)(0.0425) + (-0.2766) ≈ -0.2400
  out[1] ≈ (0.6511)(0.8587) + (-0.1773)(0.3303) + (-0.5480)(0.0425) + (-0.1853) ≈ 0.2919
  out[2] ≈ (0.6650)(0.8587) + (-0.2178)(0.3303) + (-0.1019)(0.0425) + (0.2855) ≈ 0.7803
  out[3] ≈ (0.2292)(0.8587) + (-0.1053)(0.3303) + (-0.1913)(0.0425) + (-0.2869) ≈ -0.1331

by hand : [-0.2400,  0.2919,  0.7803, -0.1331]
the code: [-0.2400,  0.2919,  0.7803, -0.1331]  = ffn(x1)[0, 0]
largest |difference| below 1e-6: True
```

Do the first line yourself. $0.3566 \times 0.9367 \approx 0.3340$; $0.1001 \times 1.0409 \approx 0.1042$; $0.6016 \times (-0.7843) \approx -0.4718$; $0.0951 \times (-1.1933) \approx -0.1135$. Their sum is $0.3340 + 0.1042 - 0.4718 - 0.1135 = -0.1471$, and adding the bias $-0.0577$ gives $-0.2048$. The transcript says $-0.2047$: the hand products were each rounded to four decimals and the code keeps about seven significant digits, so the last digit can differ by one. That is the size of disagreement to expect from four-decimal hand arithmetic, and no larger.

Then notice what ReLU did: five of the eight hidden numbers were negative and became 0. Only units 1, 4 and 7 pass anything on, so each output number is a sum of just three products and a bias.

**Why dropout sits where it does.** Read the nesting: `self.dropout` wraps the ReLU's result. It acts on the **hidden** vector of `d_ff` numbers, after the ReLU and before `w_2`. The second half of the `dropout` transcript in §4.2 shows a hidden vector with five zeros of eight: some put there by the ReLU, some by dropout.

**A common mistake.** Moving the ReLU to the end, `F.relu(self.w_2(self.w_1(x)))`. Nothing crashes. Mistake 6 in the transcript shows the symptom: the smallest output is exactly 0, so the network can no longer produce a negative number, and since its output is *added* to `x` (§4.9) it could only ever push each feature up.

**Check yourself.** Compute `out[3]` from the three surviving hidden units. *($0.2292\times0.8587 \approx 0.1968$; $-0.1053\times0.3303 \approx -0.0348$; $-0.1913\times0.0425 \approx -0.0081$; sum $0.1539$; plus the bias $-0.2869$ gives $-0.1330$, against the code's $-0.1331$.)*

## 4.4 ReLU, and what happens without it

**The function.** $\text{ReLU}(v) = \max(0, v)$. **[from docs]** `torch.nn.ReLU` applies the function element-wise, and the page gives the formula $\text{ReLU}(x) = (x)^+ = \max(0, x)$ ([torch.nn.ReLU](https://docs.pytorch.org/docs/stable/generated/torch.nn.ReLU.html); the page for [torch.nn.functional.relu](https://docs.pytorch.org/docs/stable/generated/torch.nn.functional.relu.html) refers to it). "Element-wise" means each number is treated alone: the shape never changes.

**Why it is there: a derivation.** Suppose the ReLU were removed. Then, for one position,

$$\text{FFN}_\text{no relu}(x) = (xW_1 + b_1)W_2 + b_2 .$$

Multiply out the bracket. Matrix multiplication distributes over addition, so $(xW_1 + b_1)W_2 = xW_1W_2 + b_1W_2$. Therefore

$$\text{FFN}_\text{no relu}(x) = x\,(W_1W_2) + (b_1W_2 + b_2) = xM + c,$$

with $M = W_1W_2$, a single $D\times D$ matrix, and $c = b_1W_2 + b_2$, a single row of $D$ numbers. Say it aloud: "without the ReLU, F F N of x equals x times M, plus c, where M is W one times W two." Two linear layers with nothing between them are exactly **one** linear layer. The $d_\text{ff}$ hidden numbers, however many, buy nothing: a $D \times D$ matrix has $D^2$ numbers whether $d_\text{ff}$ is 8 or 2048. (In PyTorch's stored layout, where the weights are the transposes, the same matrix is `w_2.weight @ w_1.weight` and is applied as `x @ M.T`.)

**Check it numerically.** The *rank* of a matrix is the number of independent directions its outputs can span. Here `M` maps to $D$ output features, so its rank cannot exceed $D$, however wide the hidden layer is. The bias shifts the outputs but does not add an independent direction of change.

**[run here]**

```bash
OMP_NUM_THREADS=4 .venv/bin/python code/transformer_lbl/part4.py relu
```

```text
F.relu(tensor([-2., 0., 3.])) = [0.0, 0.0, 3.0]
torch.clamp(v, min=0)         = [0.0, 0.0, 3.0]

M = w_2.weight @ w_1.weight  shape (4, 4)
  [ 0.6283, -0.2577,  0.1561, -0.5007]
  [-0.2302,  0.3702,  0.4584, -0.6616]
  [-0.4008, -0.0541, -0.1330, -0.2210]
  [-0.6557, -0.0855,  0.5518, -0.1800]
c = w_2.weight @ w_1.bias + w_2.bias  shape (4,)
  [-0.1093, -0.4587, -0.4577, -0.2959]

without ReLU: max |w_2(w_1(x)) - (x M^T + c)| below 1e-6: True
with ReLU:    max |ffn(x)      - (x M^T + c)|            = 1.3015
rank of M: 4  (at most D = 4, whatever d_ff is)
```

Without the ReLU, the two-layer computation and the one-layer formula agree to rounding. With the ReLU they differ by as much as 1.3015 on numbers whose typical size is about 1: the ReLU is what makes the network something a single matrix cannot be. The reason is that ReLU is not *linear*. A linear function $g$ satisfies $g(u + v) = g(u) + g(v)$ (say: "g of a sum is the sum of the g's"). ReLU fails the test: $\max(0, 1) + \max(0, -1) = 1 + 0 = 1$, while $\max(0, 1 + (-1)) = \max(0, 0) = 0$.

Be exact about one word. With a bias, $g(x) = xM + c$ fails that test too: $g(u+v) = (u+v)M + c$ but $g(u) + g(v) = (u+v)M + 2c$, one extra $c$. A matrix product plus a constant is called *affine*; PyTorch (and this lesson) still say "linear layer" for it. The test an affine function passes is $g(u + v) + g(0) = g(u) + g(v)$: both sides hold $(u+v)M + 2c$. ReLU fails this one as well, with the same numbers: $\max(0, 0) + \max(0, 0) = 0$ on the left and $1$ on the right. So ReLU is neither linear nor affine, and no choice of $M$ and $c$ can imitate it. (Measured on the tiny model's $M$ and $c$: the first test misses by 0.4587, which is the largest entry of $c$ in size, and the second holds to rounding; `runs/review_20261208/review-tlbl-a/part4_check_output.txt`, section 3.)

**Check yourself.** What is `F.relu` of `[-1, 2, -3]`? *(`[0, 2, 0]`; the last transcript of the lesson, `exercises`, prints it.)*

## 4.5 "Position-wise", proven by experiment

The claim in §3.3 is that the network "is applied to each position separately and identically". *Separately* means the output at a position depends on the input at that position only. *Identically* means the same $W_1, b_1, W_2, b_2$ are used at every position. Three tests, each of which could fail:

**[run here]**

```bash
OMP_NUM_THREADS=4 .venv/bin/python code/transformer_lbl/part4.py positionwise
```

```text
x1: the feed-forward network's input (the output of the first sublayer)  shape (1, 4, 4)
  [0][0] [ 0.9367,  1.0409, -0.7843, -1.1933]
  [0][1] [ 0.6622, -0.4817,  1.1969, -1.3773]
  [0][2] [ 0.2610, -0.6140,  1.4979, -1.1449]
  [0][3] [ 0.3397, -1.5196,  1.2531, -0.0732]
ffn(x1): the whole sequence at once  shape (1, 4, 4)
  [0][0] [-0.2400,  0.2919,  0.7803, -0.1331]
  [0][1] [ 0.0833, -0.3307,  0.1455,  0.1378]
  [0][2] [ 0.0111, -0.3394, -0.0725,  0.3205]
  [0][3] [ 0.0284, -0.6411, -0.0933,  0.2663]

ffn(x1[0, 0]) alone         [-0.2400,  0.2919,  0.7803, -0.1331]  matches row 0 to 1e-6: True
ffn(x1[0, 1]) alone         [ 0.0833, -0.3307,  0.1455,  0.1378]  matches row 1 to 1e-6: True
ffn(x1[0, 2]) alone         [ 0.0111, -0.3394, -0.0725,  0.3205]  matches row 2 to 1e-6: True
ffn(x1[0, 3]) alone         [ 0.0284, -0.6411, -0.0933,  0.2663]  matches row 3 to 1e-6: True

positions reordered to [2, 0, 3, 1], then ffn; row 1 of the result is old position 0:
                              [-0.2400,  0.2919,  0.7803, -0.1331]  matches row 0 to 1e-6: True
positions 1, 2, 3 overwritten with 100.0, then ffn; row 0 of the result:
                              [-0.2400,  0.2919,  0.7803, -0.1331]  matches row 0 to 1e-6: True
```

1. **One position alone.** Hand the network a single vector of shape `(4,)` with no sentence around it. The result matches the corresponding row of the whole-sequence result, for all four positions.
2. **Reorder.** Shuffle the positions, apply the network, and old position 0, now sitting in row 1, has the same output as before. The network does not know where a vector sits.
3. **Wreck the neighbours.** Overwrite positions 1, 2 and 3 with the number 100 and position 0's output does not move.

A precise word on "matches". The comparison is to within $10^{-6}$, not bit-for-bit. A computer adds 32-bit floating-point numbers in whatever order the matrix routine chooses, and a different order for a `(4,)` input than for a `(1, 4, 4)` input can change the seventh significant digit. The mathematics says the results are equal; the experiment establishes agreement to rounding on this model; the reason they must agree for every input is the star in `nn.Linear`'s input shape $(*, H_{in})$ (§4.2) together with ReLU being element-wise.

The paper adds: "Another way of describing this is as two convolutions with kernel size 1" (§3.3). A convolution with kernel size 1 looks at one position at a time and uses the same weights at each; that is the same statement in the vocabulary of convolutional networks.

Contrast this with attention. There, position 0's output does depend on position 2's vector, because position 0 attends to position 2. A derivative says how much an output moves when an input is nudged, and it makes the contrast a number. The item below adds up the four entries of position 0's output and takes the derivative of that sum with respect to the input vector at each position $p$. It prints the largest entry of each derivative, in size:

**[run here]**

```bash
OMP_NUM_THREADS=4 .venv/bin/python code/transformer_lbl/part4.py position_derivative
```

```text
largest |entry| of d(sum of position 0's output) / d(input vector at position p)
  feed-forward network: p=0 0.7192  p=1 0.0000  p=2 0.0000  p=3 0.0000
  self-attention     : p=0 0.7260  p=1 0.3534  p=2 0.4574  p=3 0.0000
position 3 is padding: the mask hides it from attention
```

For the tiny model's feed-forward network, the derivative of position 0's output with respect to the vectors at positions 1, 2 and 3 is exactly 0. For its attention module, the derivative of position 0's output with respect to position 2's vector has entries as large as 0.4574, and with respect to the padded position 3 it is exactly 0 (the mask). In an encoder layer, attention is the only place where positions exchange information.

## 4.6 Counting the parameters

A *parameter* is one trainable number. Derive the count before asking PyTorch.

- `w_1.weight` has one number for each (hidden unit, input feature) pair: $d_\text{ff} \times D$.
- `w_1.bias` has one number per hidden unit: $d_\text{ff}$.
- `w_2.weight` has one number for each (output feature, hidden unit) pair: $D \times d_\text{ff}$.
- `w_2.bias` has one number per output feature: $D$.
- Dropout has none.

Total: $d_\text{ff}D + d_\text{ff} + D\,d_\text{ff} + D = 2\,D\,d_\text{ff} + d_\text{ff} + D$. Say it aloud: "two times D times d f f, plus d f f, plus D: two weight matrices of the same size, and one bias for each layer."

**[run here]**

```bash
OMP_NUM_THREADS=4 .venv/bin/python code/transformer_lbl/part4.py ffn_count
```

```text
w_1.weight   shape (8, 4)    32 numbers
w_1.bias     shape (8,)       8 numbers
w_2.weight   shape (4, 8)    32 numbers
w_2.bias     shape (4,)       4 numbers
counted by PyTorch: 76
formula 2*D*d_ff + d_ff + D with D=4, d_ff=8: 2*4*8 + 8 + 4 = 76
base model, D=512, d_ff=2048: formula 2,099,712   counted 2,099,712
dropout layer parameters: 0
```

For the base model that is 2,099,712 numbers in each feed-forward network: $2 \times 512 \times 2048 = 2{,}097{,}152$, plus $2048$, plus $512$.

**Check yourself.** The paper's "big" model has $D = 1024$ and $d_\text{ff} = 4096$ (Table 3). How many parameters in one of its feed-forward networks? *($2 \times 1024 \times 4096 + 4096 + 1024 = 8{,}388{,}608 + 5{,}120 = 8{,}393{,}728$.)*

**How to think** when you meet a feed-forward block in unfamiliar code. Ask, in this order: What is the last-axis size going in and coming out (must be equal, or the residual addition will fail)? What is the hidden size? Which non-linear function sits between the two layers? Where is dropout? Is there anything that looks at more than one position (if so, it is not position-wise)?

---

## 4.7 `SublayerConnection`: the header (lines 124–132)

<!-- lbl:code/transformer.py:124-128 -->
```python


# ---------------------------------------------------------------------------
# Sec 3.1 + 5.4 -- Residual connection, dropout, layer normalisation
# ---------------------------------------------------------------------------
```

**Say it aloud.** "Two blank lines. Comment: sections three point one and five point four: residual connection, dropout, layer normalisation."

**What each name holds.** Nothing; the blank lines visually separate top-level definitions, and the banner names three ideas. Blank lines do not end a class in a Python file. The next nonblank, non-comment statement ends this class body by returning to the outer indentation level ([Python lexical rules](https://docs.python.org/3/reference/lexical_analysis.html#indentation), checked 2026-12-08). This class contains no attention and no feed-forward network. It is the *wrapper* that goes around either one. A *sublayer* is the paper's word for one of the two working parts of a layer: the attention, or the feed-forward network.

<!-- lbl:code/transformer.py:129-132 -->
```python
class SublayerConnection(nn.Module):
    """Paper (post-LN):  LayerNorm(x + Dropout(Sublayer(x)))
       Modern (pre-LN):  x + Dropout(Sublayer(LayerNorm(x)))
    """
```

**Say it aloud.** "Class Sublayer Connection, inheriting from n n dot Module. Docstring: paper, post L N: layer norm of x plus dropout of sublayer of x. Modern, pre L N: x plus dropout of sublayer of layer norm of x."

**The mathematics.** The paper's sentence, quoted in full because the whole class implements it:

> "We employ a residual connection [11] around each of the two sub-layers, followed by layer normalization [1]. That is, the output of each sub-layer is LayerNorm(x + Sublayer(x)), where Sublayer(x) is the function implemented by the sub-layer itself. To facilitate these residual connections, all sub-layers in the model, as well as the embedding layers, produce outputs of dimension $d_\text{model} = 512$." (§3.1)

Reference [11] is He, Zhang, Ren and Sun, "Deep Residual Learning for Image Recognition" (2015); reference [1] is Ba, Kiros and Hinton, "Layer Normalization" (2016). Three ideas are packed into the docstring's first formula. Take them one at a time.

**1. The residual connection, $x + \text{Sublayer}(x)$.** Instead of replacing $x$ by $\text{Sublayer}(x)$, the layer *adds* the sublayer's output to its own input. The sublayer therefore computes only a *change* to $x$ (the "residual"), and if it outputs zeros the sum is $x$ itself. (In the paper's arrangement that sum then goes through the layer normalisation, so what leaves the wrapper is $\text{LayerNorm}(x)$ and not the raw $x$; in the pre-LN arrangement of §4.10 the raw $x$ leaves.) He et al. introduced this for deep image networks, observing that plain deep stacks became harder to optimise as layers were added, and that letting each block learn a change to its input removed that difficulty in their experiments. The addition requires both tensors to have the same shape, which is why the paper's last quoted sentence fixes every sublayer's output size at $d_\text{model}$: that is the constraint that forced `w_2` to map back from `d_ff` to `d_model`.

**2. Dropout on the sublayer's output.** The docstring writes `Dropout(Sublayer(x))` where the paper's formula writes `Sublayer(x)`. The paper states the dropout separately: "We apply dropout [33] to the output of each sub-layer, before it is added to the sub-layer input and normalized" (§5.4). The docstring merges the two sentences into one formula.

**3. Layer normalisation** is the subject of §4.8.

The second docstring line describes a different arrangement that the paper does not use; §4.10 and §4.11 treat it.

**Check yourself.** If a sublayer returned a tensor of shape `(1, 4, 8)` for an input of shape `(1, 4, 4)`, which operation would fail? *(The addition `x + ...`: the last axes, 4 and 8, cannot be matched.)*

## 4.8 Layer normalisation, derived (line 136)

<!-- lbl:code/transformer.py:133-136 -->
```python

    def __init__(self, d_model, dropout, pre_norm=False):
        super().__init__()
        self.norm = nn.LayerNorm(d_model)
```

**Say it aloud.** "Define dunder init taking self, d model, dropout, and pre norm defaulting to false. Call the parent's init. Self dot norm is a layer norm over d model features."

**What each name holds.** `d_model` is the integer $D$ (4). `dropout` is a float with **no default** here: the caller must supply it. `pre_norm` is a *boolean* (`True` or `False`) whose default, `False`, selects the paper's arrangement. After line 136, `self.norm` is an `nn.LayerNorm` object that owns two trainable vectors of length $D$.

**The mathematics.** Layer normalisation takes **one position's vector** $v = (v_1, \dots, v_D)$ and returns a vector of the same length:

$$\mu = \frac{1}{D}\sum_{i=1}^{D} v_i, \qquad \sigma^2 = \frac{1}{D}\sum_{i=1}^{D}(v_i-\mu)^2, \qquad y_i = \gamma_i\,\frac{v_i-\mu}{\sqrt{\sigma^2+\varepsilon}} + \beta_i .$$

Every symbol:

- $\mu$ ("mu") is the *mean* of the $D$ numbers: add them, divide by $D$.
- $\sigma^2$ ("sigma squared") is their *variance*: the mean of the squared distances from $\mu$. Its square root $\sigma$ is the *standard deviation*, the typical distance from the mean.
- $\varepsilon$ ("epsilon") is a small positive constant, $10^{-5}$ by default. It keeps the division defined when all $D$ numbers are equal and $\sigma^2 = 0$.
- $\gamma$ ("gamma"), the *gain*, and $\beta$ ("beta"), the *bias*, are two trainable vectors of length $D$. They start at all ones and all zeros, so at initialisation they change nothing; training can move them to give each feature its own scale and offset back.

Say it aloud, one formula at a time. "Mu equals one over D times the sum, for i from one to D, of v sub i." "Sigma squared equals one over D times the sum, for i from one to D, of v sub i minus mu, squared." "y sub i equals gamma sub i times v sub i minus mu, over the square root of sigma squared plus epsilon, plus beta sub i." Two details to say clearly when you explain it: the variance divides by $D$ and not by $D - 1$, and the $\varepsilon$ is added **inside** the square root, to the variance.

In words: subtract the mean, so the numbers are centred on 0; divide by the square root of variance plus epsilon, so their standard deviation is close to 1 when the variance is much larger than epsilon; then apply the learned scale and offset. The statistics are taken **over the last axis only**: each position of each sentence is normalised by its own $D$ numbers, and no other position or sentence is consulted.

**One position by hand.** The vector entering the first normalisation at position 0 is `s1[0, 0]`, the sum of the layer's input and the attention output (§4.14 shows the addition):

**[run here]**

```bash
OMP_NUM_THREADS=4 .venv/bin/python code/transformer_lbl/part4.py layernorm_hand
```

```text
input: s1[0, 0] = x0[0, 0] + a[0, 0] = [ 0.5508,  0.6447, -0.9985, -1.3668]
1. mean      ≈ (0.5508 + 0.6447 + (-0.9985) + (-1.3668)) / 4 ≈ -1.1698 / 4 ≈ -0.2925
2. deviation = each entry minus the mean
      0.5508 - (-0.2925) ≈  0.8433    squared ≈ 0.7111
      0.6447 - (-0.2925) ≈  0.9372    squared ≈ 0.8783
     -0.9985 - (-0.2925) ≈ -0.7061    squared ≈ 0.4985
     -1.3668 - (-0.2925) ≈ -1.0744    squared ≈ 1.1543
3. variance  ≈ (0.7111 + 0.8783 + 0.4985 + 1.1543) / 4 ≈ 3.2422 / 4 ≈ 0.8106
4. add eps and take the square root: sqrt(0.8106 + 0.00001) ≈ 0.9003
5. divide each deviation by that number
      0.8433 / 0.9003 ≈  0.9367
      0.9372 / 0.9003 ≈  1.0409
     -0.7061 / 0.9003 ≈ -0.7843
     -1.0744 / 0.9003 ≈ -1.1933
6. multiply by the gain and add the bias:  gain = [1.0, 1.0, 1.0, 1.0]  bias = [0.0, 0.0, 0.0, 0.0]
   by hand : [ 0.9367,  1.0409, -0.7843, -1.1933]
   the code: [ 0.9367,  1.0409, -0.7843, -1.1933]  = sub1.norm(s1)[0, 0] = x1[0, 0]
   largest |difference| below 1e-6: True
check: the result has mean 0.0000 and variance 1.0000
```

One warning before you check it with a pencil. The transcript computes with the unrounded numbers and rounds only what it prints. If you subtract the printed four-decimal numbers you get $-0.9985 + 0.2925 = -0.7060$ and $-1.3668 + 0.2925 = -1.0743$, where the transcript prints $-0.7061$ and $-1.0744$. A difference of one in the last digit is rounding, as in §4.3, and not an error of yours.

Redo step 1 with a pencil: $0.5508 + 0.6447 = 1.1955$; $1.1955 - 0.9985 = 0.1970$; $0.1970 - 1.3668 = -1.1698$; divided by 4 is $-0.29245$, printed as $-0.2925$. Step 4: $\sqrt{0.81061} \approx 0.9003$ (check: $0.9003^2 \approx 0.8105$). The last line of the transcript is the property that gives the operation its name: the output has mean 0 and variance 1 (to four decimals; the $\varepsilon$ makes the variance very slightly less than 1).

**The mechanics: `nn.LayerNorm`'s defaults.** **[from docs]** The signature is `torch.nn.LayerNorm(normalized_shape, eps=1e-05, elementwise_affine=True, bias=True, device=None, dtype=None)`; "The mean and standard-deviation are calculated over the last D dimensions" (that D is the number of axes named in `normalized_shape`, one here, not our $d_\text{model}$); "The variance is calculated via the biased estimator, equivalent to torch.var(input, correction=0)"; for the weight "The values are initialized to 1" and for the bias "The values are initialized to 0" ([torch.nn.LayerNorm](https://docs.pytorch.org/docs/stable/generated/torch.nn.LayerNorm.html)). Measured on the installed library:

**[run here]**

```bash
OMP_NUM_THREADS=4 .venv/bin/python code/transformer_lbl/part4.py layernorm_defaults
```

```text
LayerNorm((4,), eps=1e-05, elementwise_affine=True, bias=True)
normalized_shape: (4,)
eps: 1e-05
weight (the gain, gamma): [1.0, 1.0, 1.0, 1.0]  requires_grad: True
bias   (beta):            [0.0, 0.0, 0.0, 0.0]  requires_grad: True
parameters: 8 = 2 * D

v = [1.0, 2.0, 3.0, 6.0]
biased variance   (divide by 4): 3.5000
unbiased variance (divide by 3): 4.6667
LayerNorm(v)                 : [-1.0690, -0.5345,  0.0000,  1.6036]
(v - mean)/sqrt(biased + eps): [-1.0690, -0.5345,  0.0000,  1.6036]
LayerNorm([5, 5, 5, 5])      : [ 0.0000,  0.0000,  0.0000,  0.0000]  (variance 0; eps keeps the division defined)
LayerNorm(10 * v) equals LayerNorm(v) to 1e-5: True
```

Four things to take from this transcript. (1) `nn.LayerNorm(4)` means "normalise over a last axis of length 4". (2) "Biased estimator" means divide by $D$, not by $D - 1$: for `[1, 2, 3, 6]` that is 3.5, not 4.6667, and the layer's output matches the divide-by-$D$ formula. (3) A constant vector has variance 0 and comes out as zeros, not as an error: that is the $\varepsilon$ at work. (4) Multiplying this input by 10 changes the output by less than the stated tolerance: layer normalisation approximately discards a positive scale factor when the variance dominates epsilon. Point 4 is what §4.12 measures through a deep stack.

Point 4 has a limit, and the limit is the $\varepsilon$. Multiply $v$ by a positive number $k$: the deviations are multiplied by $k$ and the variance by $k^2$, so the output is $k(v_i - \mu)/\sqrt{k^2\sigma^2 + \varepsilon}$. When $k^2\sigma^2$ is much larger than $\varepsilon = 10^{-5}$ the $k$ approximately cancels. When it is not, it does not. This item measures it (the final lines compare the two variance divisors):

**[run here]**

```bash
OMP_NUM_THREADS=4 .venv/bin/python code/transformer_lbl/part4.py layernorm_limits
```

```text
LayerNorm(v)          : [-1.0690, -0.5345,  0.0000,  1.6036]
LayerNorm(0.001 * v)  : [-0.5443, -0.2722,  0.0000,  0.8165]
  variance of 0.001 * v = 3.5e-06, eps = 1e-05
divide by D - 1 instead of D: [-0.9258, -0.4629,  0.0000,  1.3887]
  ratio to LayerNorm(v) = 0.8660; sqrt(3/4) = 0.8660
  for 0.001 * v: ratio = 0.9594; epsilon-aware factor = 0.9594
```

`LayerNorm(0.001 * v)` for the same `v` gives `[-0.5443, -0.2722, 0.0000, 0.8165]`, about half the size of `[-1.0690, -0.5345, 0.0000, 1.6036]`, because there $k^2\sigma^2 = 3.5 \times 10^{-6}$ is smaller than $\varepsilon$. Say it this way: "layer normalisation approximately ignores positive rescaling when both the original and rescaled variances are large compared with epsilon."

**The difference from batch normalisation.** Batch normalisation (Ioffe and Szegedy, 2015) also subtracts a mean and divides by a standard deviation, but takes them **down the batch**: for each feature, over all the examples in the mini-batch. **[from docs]** For `BatchNorm1d`, "The mean and standard-deviation are calculated per-dimension over the mini-batches", and running estimates are kept "which are then used for normalization during evaluation" ([torch.nn.BatchNorm1d](https://docs.pytorch.org/docs/stable/generated/torch.nn.BatchNorm1d.html)). On a 3-by-4 table of numbers, three examples with four features each:

**[run here]**

```bash
OMP_NUM_THREADS=4 .venv/bin/python code/transformer_lbl/part4.py batchnorm_vs
```

```text
x (3 examples, 4 features)  shape (3, 4)
  [ 1.0000,  2.0000,  3.0000,  6.0000]
  [ 0.0000,  4.0000,  4.0000,  0.0000]
  [ 5.0000,  0.0000, -1.0000,  2.0000]
LayerNorm(x): statistics along each ROW  shape (3, 4)
  [-1.0690, -0.5345,  0.0000,  1.6036]
  [-1.0000,  1.0000,  1.0000, -1.0000]
  [ 1.5275, -0.6547, -1.0911,  0.2182]
  row means   : [ 0.0000,  0.0000,  0.0000]  row variances   : [ 1.0000,  1.0000,  1.0000]
BatchNorm1d(x), train mode: statistics down each COLUMN  shape (3, 4)
  [-0.4629,  0.0000,  0.4629,  1.3363]
  [-0.9258,  1.2247,  0.9258, -1.0690]
  [ 1.3887, -1.2247, -1.3887, -0.2673]
  column means: [ 0.0000,  0.0000,  0.0000,  0.0000]  column variances: [ 1.0000,  1.0000,  1.0000,  1.0000]

now change example 2 only and look at example 0:
  LayerNorm  row 0 before [-1.0690, -0.5345,  0.0000,  1.6036]  after [-1.0690, -0.5345,  0.0000,  1.6036]  same: True
  BatchNorm  row 0 before [-0.4629,  0.0000,  0.4629,  1.3363]  after [-0.6856,  0.6131, -0.9806,  0.2673]  same: False
BatchNorm1d parameters and buffers: ['weight', 'bias', 'running_mean', 'running_var', 'num_batches_tracked']
LayerNorm   parameters and buffers: ['weight', 'bias']
```

At the default gain and bias, layer normalisation made every **row** have mean 0 and variance that rounds to 1 here. Batch normalisation did the same for every **column**. The last experiment is the practical difference: change example 2 only, and example 0's layer-normalised row is untouched while its batch-normalised row changes completely. With layer normalisation a sentence's result does not depend on which other sentences share its batch, there is nothing to estimate over a batch (so a batch of one works, and padding in other sentences cannot leak in), and the layer behaves identically in training and evaluation. Batch normalisation carries three extra stored tensors (`running_mean`, `running_var`, `num_batches_tracked`) for its evaluation-time statistics; layer normalisation has none. Ba, Kiros and Hinton proposed layer normalisation for exactly the setting where batch statistics are awkward: sequences of varying length processed by recurrent networks.

**A common mistake.** Building the norm for the wrong size. Mistake 5: `Given normalized_shape=[8], expected input with shape [*, 8], but got input of size[1, 4, 4]`.

**A second common mistake**, when you write layer normalisation yourself to check a number: using a variance that divides by $D - 1$. `torch.var(v)` and `v.var()` do that unless you pass `correction=0` (or the older `unbiased=False`); NumPy's `v.var()` divides by $D$. For `[1, 2, 3, 6]` the divide-by-$(D-1)$ version gives `[-0.9258, -0.4629, 0.0000, 1.3887]`, not the layer's `[-1.0690, -0.5345, 0.0000, 1.6036]` (the `layernorm_limits` transcript above, line "divide by D - 1 instead of D"). No error is raised. Before gain and bias, the divide-by-$(D-1)$ version multiplies each nonzero normalised entry by

$$r = \sqrt{\frac{\sigma^2+\varepsilon}{D\sigma^2/(D-1)+\varepsilon}}, \qquad D > 1.$$

Here $\sigma^2$ is the divide-by-$D$ variance. The sum of squared deviations is $D\sigma^2$, so dividing that sum by $D-1$ gives the denominator's other variance. Say it aloud: "r equals the square root of: variance plus epsilon, divided by D times variance over D minus one, plus epsilon." Only when variance dominates epsilon does this approach $\sqrt{(D-1)/D}$, about $0.8660$ for $D = 4$. For `0.001 * v` the measured factor is $0.9594$, as the final transcript line shows. If all entries are equal, both versions give zero before gain and bias; there is no nonzero entry whose ratio to take. The divide-by-$(D-1)$ formula is undefined for $D = 1$.

**Check yourself.** Normalise `[2, 4, 4, 6]` by hand with $\gamma = 1$, $\beta = 0$. *(Mean $16/4 = 4$. Deviations $-2, 0, 0, 2$; squares $4, 0, 0, 4$; variance $8/4 = 2$; $\sqrt{2.00001} \approx 1.4142$. Result $[-1.4142, 0, 0, 1.4142]$. The `exercises` transcript at the end confirms it.)*

## 4.9 The rest of the constructor (lines 137–138)

<!-- lbl:code/transformer.py:137-138 -->
```python
        self.dropout = nn.Dropout(dropout)
        self.pre_norm = pre_norm
```

**Say it aloud.** "Self dot dropout is a dropout layer with probability dropout. Self dot pre norm is pre norm."

**What each name holds.** `self.dropout`: an `nn.Dropout` (see §4.2), $p = 0.0$ in the tiny model. This is the paper's "Residual Dropout" of §5.4, the one that *is* in the paper. `self.pre_norm`: a plain Python boolean, `False` in the tiny model. It is not a tensor and not a parameter; it is a switch remembered for `forward` to read.

**The mechanics.** Assigning an `nn.Module` to an attribute of a module registers it: **[from docs]** "Submodules assigned in this way will be registered, and will also have their parameters converted when you call `to()`, etc." ([torch.nn.Module](https://docs.pytorch.org/docs/stable/generated/torch.nn.Module.html)). Assigning a boolean registers nothing; it is stored like any Python attribute. So this class has exactly $2D = 8$ parameters in the tiny model, the gain and the bias of its `LayerNorm`.

**Check yourself.** How many parameters does one `SublayerConnection` have in the base model ($D = 512$)? *($2 \times 512 = 1024$.)*

## 4.10 `forward`: a function that receives a function (lines 139–143)

<!-- lbl:code/transformer.py:139-141 -->
```python

    def forward(self, x, sublayer):
        if self.pre_norm:
```

**Say it aloud.** "Define forward taking self, x and sublayer. If self dot pre norm:"

**What each name holds.** `x` is the tensor entering the layer, shape `(B, S, D)`. `sublayer` is **not a tensor**. It is a *callable*: something you can put parentheses after. `forward` will call it with one tensor and expects one tensor of the same shape back. The `if` reads the switch stored on line 138.

**The mechanics: functions are values.** In Python a function is an object like any other. It can be stored in a variable, put in a list, and passed to another function as an argument. Type this and run it:

```python
def apply_twice(v, fn):      # fn is a parameter that will hold a function
    return fn(fn(v))

def add_three(v):
    return v + 3

print(apply_twice(10, add_three))        # add_three, no parentheses: the function itself
print(apply_twice(10, lambda v: v * 2))  # a function written on the spot
```

```text
16
40
```

`apply_twice(10, add_three)` passes the function *itself*; `add_three(10)` with parentheses would call it and pass the number 13. That difference is the most common mistake on this line (mistake 3 in §4.2's transcript: `'Tensor' object is not callable`). A few more facts, measured:

**[run here]**

```bash
OMP_NUM_THREADS=4 .venv/bin/python code/transformer_lbl/part4.py function_arg
```

```text
apply_twice(10, add_three)        = 16
apply_twice(10, lambda v: v * 2)  = 40
type(add_three)                   = function
type(lambda v: v * 2)             = function
callable(add_three), callable(7)  = True False
callable(nn.Linear(2, 2))         = True  (a module is called like a function)
```

The last line matters here: an `nn.Module` object is callable, so a whole layer such as `self.ffn` can be passed wherever a function is expected.

**Why it is there.** `SublayerConnection` is written once and used for attention and for the feed-forward network (and, in Part 5, for the decoder's third sublayer). It can be written once only because it does not know *which* sublayer it wraps: the caller hands that in.

<!-- lbl:code/transformer.py:142-142 -->
```python
            return x + self.dropout(sublayer(self.norm(x)))
```

**Say it aloud.** "Return x plus dropout of sublayer of norm of x." Inside out: "normalise x; give that to the sublayer; apply dropout; add the original x."

**What each name holds.** `self.norm(x)`: `(B, S, D)`, each position normalised. `sublayer(...)`: `(B, S, D)`. `self.dropout(...)`: `(B, S, D)`. The sum: `(B, S, D)`. This is the **pre-LN** branch: $x + \text{Dropout}(\text{Sublayer}(\text{LayerNorm}(x)))$. Notice which `x` is added at the end: the *un-normalised* one. Nothing on this path normalises the output.

<!-- lbl:code/transformer.py:143-143 -->
```python
        return self.norm(x + self.dropout(sublayer(x)))
```

**Say it aloud.** "Return norm of x plus dropout of sublayer of x." Inside out: "give x to the sublayer; apply dropout; add x; normalise the sum."

**What each name holds.** `sublayer(x)`: `(B, S, D)`. `self.dropout(...)`: same. `x + ...`: same; an *element-wise* addition, entry `[b, s, d]` of one tensor added to entry `[b, s, d]` of the other. `self.norm(...)`: same shape. This is the **post-LN** branch, the paper's $\text{LayerNorm}(x + \text{Sublayer}(x))$ with §5.4's dropout in its stated place: after the sublayer, before the addition. There is no `else`: line 142 *returns*, which leaves the function, so line 143 runs only when the switch is `False`.

**Both branches on four numbers.** Take $x = [1, 2, 3, 6]$ and a stand-in sublayer that doubles its input:

**[run here]**

```bash
OMP_NUM_THREADS=4 .venv/bin/python code/transformer_lbl/part4.py prenorm
```

```text
x                         = [ 1.0000,  2.0000,  3.0000,  6.0000]
Sublayer(y) = 2 * y

post-LN branch (line 143): norm(x + dropout(sublayer(x)))
  sublayer(x)             = [ 2.0000,  4.0000,  6.0000, 12.0000]
  x + sublayer(x)         = [ 3.0000,  6.0000,  9.0000, 18.0000]
  norm(that)              = [-1.0690, -0.5345,  0.0000,  1.6036]
  SublayerConnection      = [-1.0690, -0.5345,  0.0000,  1.6036]

pre-LN branch (line 142):  x + dropout(sublayer(norm(x)))
  norm(x)                 = [-1.0690, -0.5345,  0.0000,  1.6036]
  sublayer(norm(x))       = [-2.1381, -1.0690,  0.0000,  3.2071]
  x + that                = [-1.1381,  0.9310,  3.0000,  9.2071]
  SublayerConnection      = [-1.1381,  0.9310,  3.0000,  9.2071]

post-LN output: mean 0.0000, variance 1.0000  (gain 1, bias 0; variance rounds to 1 for this input)
pre-LN output:  mean 3.0000, variance 14.9833  (x passes through untouched)
```

Follow the post-LN branch: doubling gives $[2, 4, 6, 12]$; adding $x$ gives $[3, 6, 9, 18]$; normalising that gives the same result to four decimals as normalising $[1, 2, 3, 6]$ itself, because $[3, 6, 9, 18]$ is $3x$ and both variances dominate epsilon (§4.8, point 4). Follow the pre-LN branch: normalise first, $[-1.0690, -0.5345, 0, 1.6036]$; double; add the original $x$: first entry $1 + (-2.1381) = -1.1381$. The two outputs are different vectors. The post-LN output has mean 0 and variance that rounds to 1 here; the pre-LN output does not, because $x$ itself is passed along untouched.

Read the transcript's mean and variance with three conditions in mind. Epsilon makes the variance slightly less than 1 for this input. First, it holds while the gain is all ones and the bias all zeros, as the transcript says. That is true at initialisation; the next transcript deliberately changes them. Training moves the gain and the bias, and then the post-LN output is $\gamma$ times a normalised vector plus $\beta$. Second, if the sum $x + \text{Sublayer}(x)$ has all its entries equal, the output is all zeros (variance 0, the constant-vector case of §4.8). A sublayer that returns $-x$ does this. This item measures both cases:

**[run here]**

```bash
OMP_NUM_THREADS=4 .venv/bin/python code/transformer_lbl/part4.py layernorm_gain
```

```text
gain = [ 2.0000,  2.0000,  0.5000,  1.0000]  bias = [ 1.0000,  0.0000,  0.0000, -1.0000]
LayerNorm(x)          = [-1.1381, -1.0690,  0.0000,  0.6036]
  mean -0.4009, variance 0.5399
a second default LayerNorm: [-1.0033, -0.9093,  0.5456,  1.3670]
  largest change: 0.7635
post-LN with Sublayer(y) = -y (gain 1, bias 0): [ 0.0000,  0.0000,  0.0000,  0.0000]
  mean 0.0000, variance 0.0000
```

With a gain of `[2, 2, 0.5, 1]` and a bias of `[1, 0, 0, -1]`, the input $[1, 2, 3, 6]$ comes out with mean $-0.4009$ and variance $0.5399$, not 0 and 1. With the gain at 1, the bias at 0 and a sublayer that returns $-x$, the sum is all zeros and so is the output. What is always true of the post-LN branch is narrower: the last operation is a layer normalisation.

**A common mistake.** Passing a sublayer that needs more than one argument. `self.self_attn` needs a query, a key, a value and a mask; line 142 or 143 gives it one tensor. Mistake 4: `MultiHeadAttention.forward() missing 2 required positional arguments: 'key' and 'value'`. §4.13 shows the fix.

**Check yourself.** For $x = [2, 4, 4, 6]$ and the doubling sublayer, what do the two branches return? *(Post-LN: $x + 2x = 3x$, and normalising $3x$ gives the same four-decimal result as normalising $x$: $[-1.4142, 0, 0, 1.4142]$ from §4.8's exercise. Pre-LN: $x + 2\cdot[-1.4142, 0, 0, 1.4142] = [-0.8284, 4, 4, 8.8284]$.)*

## 4.11 Post-LN and pre-LN: what the paper says and what later work found

The paper's wording leaves no choice: "the output of each sub-layer is LayerNorm(x + Sublayer(x))" (§3.1). That is line 143, and it is what `pre_norm=False`, the default on line 37 of the file, selects. Pre-LN is a later arrangement; the file's own comment calls it "modern". Xiong et al. (2020), "On Layer Normalization in the Transformer Architecture" ([explainer](../paper/explainers/xiong_on_layer_normalization_2002.04745.md)), analysed the difference at initialisation: their abstract says that for the "original-designed Post-LN Transformer" the expected gradients of the parameters near the output layer are large, and that if the layer normalisation is put inside the residual blocks, "the gradients are well-behaved at initialization".

A *gradient* is the list of numbers that says, for each parameter, how much the loss would change if that parameter were nudged; training moves each parameter against its gradient ([Chapter 3](03_neural_networks_from_zero.md)). The *norm* of a gradient is its length: the square root of the sum of its squared entries. If the gradient norms of different layers differ a great deal at the start, one learning rate cannot suit them all. Here is that measurement on this program's model: six encoder and six decoder layers, nothing trained, the norm of the gradient of the loss with respect to each layer's `ffn.w_2.weight`:

**[run here]**

```bash
OMP_NUM_THREADS=4 .venv/bin/python code/transformer_lbl/part4.py gradnorm
```

```text
norm of the gradient of the loss with respect to ffn.w_2.weight, layers 1..6, at initialisation
(6 encoder + 6 decoder layers, d_model 64, d_ff 256, 4 heads, batch 64, no training)
decoder stack
seed  variant   L1      L2      L3      L4      L5      L6      L6/L1
0     post-LN   0.1714  0.3957  0.7557  0.7421  0.7542  1.2019    7.01
1     post-LN   0.2925  0.4393  0.7705  0.9959  1.4479  2.0250    6.92
2     post-LN   0.2520  0.3468  0.4191  0.5361  0.9104  1.8339    7.28
3     post-LN   0.1815  0.3201  0.4996  0.6472  1.0442  1.2425    6.84
4     post-LN   0.2795  0.4185  0.7049  0.9304  1.4979  2.1494    7.69
0     pre-LN    1.1359  1.0727  0.9599  1.0060  0.9070  0.8775    0.77
1     pre-LN    0.6481  0.6034  0.5163  0.4653  0.4628  0.4205    0.65
2     pre-LN    0.5488  0.5624  0.5225  0.4312  0.3716  0.4242    0.77
3     pre-LN    0.5272  0.4951  0.4925  0.4669  0.4383  0.3842    0.73
4     pre-LN    0.6172  0.5513  0.5789  0.5890  0.5894  0.4840    0.78
encoder stack
seed  variant   L1      L2      L3      L4      L5      L6      L6/L1
0     post-LN   0.8843  0.8221  0.7873  1.1986  1.0663  1.1570    1.31
1     post-LN   1.0292  1.1203  1.0845  1.1986  1.6886  1.7652    1.72
2     post-LN   1.0367  1.0858  1.1805  1.1518  1.1716  1.4034    1.35
3     post-LN   1.3164  1.1300  1.5620  1.3194  1.4212  1.0166    0.77
4     post-LN   1.8015  1.6153  1.7796  1.6299  1.9977  2.2382    1.24
0     pre-LN    1.3569  1.0880  1.0168  0.9195  0.7332  0.7321    0.54
1     pre-LN    0.7413  0.6170  0.5883  0.5121  0.4886  0.4244    0.57
2     pre-LN    0.7984  0.6255  0.5275  0.4374  0.4227  0.4575    0.57
3     pre-LN    1.0283  0.8681  0.6245  0.6144  0.4962  0.4252    0.41
4     pre-LN    1.0616  0.8968  0.7566  0.6360  0.5693  0.5483    0.52
```

Read the last column, the ratio of layer 6's gradient norm to layer 1's.

- **Decoder stack, post-LN:** the gradient grows with depth (in four seeds of five at every step; in seed 0 it is flat from layer 3 to layer 5 and then rises), and layer 6's is 6.84 to 7.69 times layer 1's over five seeds. **Pre-LN:** 0.65 to 0.78. The two ranges are far apart, and the direction agrees with Xiong et al. and with [Chapter 18 §18.5](18_optimization_deep_dive.md), which measured 4.9× on a 6-layer post-LN decoder with a different batch and averaging.
- **Encoder stack**, the one this lesson builds: post-LN 0.77 to 1.72, pre-LN 0.41 to 0.57. The ranges still do not overlap, but the post-LN growth is much weaker and one seed of five goes the other way. The encoder's parameters receive their gradient only through the decoder's cross-attention (Part 5), from all six decoder layers at once, which is a different path from the one the decoder's own layers sit on.

What this establishes: on this model, at initialisation, with five seeds, pre-LN gives a flatter-to-falling profile and post-LN a rising one, strongly in the decoder. What it does not establish: anything about trained models, about other widths or depths, or about which arrangement reaches a better final loss. The 🔬 block below makes this your own experiment.

## 4.12 What normalisation does to the scale of activations through a deep stack

The 🧠 prediction asked what happens to the size of the numbers through twelve layers with and without normalisation. An *activation* is any intermediate number a layer produces. The measure is the root mean square (RMS): square every entry, average, take the square root. Say it aloud: "R M S: the root of the mean of the squares." For a vector with mean 0 and variance 1, the RMS is 1. LayerNorm approximately has these statistics before its gain and bias, when the input variance dominates epsilon. The step that is usually left out: the variance is the mean of the squared *distances from the mean*, and when the mean is 0 those distances are the entries themselves, so the variance is the mean of the squared entries. That mean is 1, and its square root is 1. (In general, mean of squares = variance + mean squared.)

**[run here]**

```bash
OMP_NUM_THREADS=4 .venv/bin/python code/transformer_lbl/part4.py scale
```

```text
RMS of the activations entering layer 1 and leaving layers 1, 2, 4, 8, 12
(d_model 16, d_ff 32, 2 heads, 12 post-LN encoder layers, 4 sentences of 10 tokens)
seed  norm      input     L1      L2      L4      L8       L12
0     LayerNorm   1.237   1.000   1.000   1.000   1.000   1.000
1     LayerNorm   1.116   1.000   1.000   1.000   1.000   1.000
2     LayerNorm   1.319   1.000   1.000   1.000   1.000   1.000
0     none        1.237   2.013   2.997   9.774  53.795 471.364
1     none        1.116   1.578   2.724   8.934  75.116 535.805
2     none        1.319   2.559   4.430  19.396 135.651 1356.568
```

With layer normalisation, the RMS is 1.000 after every layer, in every seed: each layer's output is normalised by construction (with the gain at 1 and the bias at 0, as they are before training). With the normalisation removed, leaving only `x + Sublayer(x)`, the RMS grows at every layer: after twelve layers it is 471 to 1357 across the three seeds. Divide by the input's RMS: $471.364/1.237 \approx 381$, $535.805/1.116 \approx 480$ and $1356.568/1.319 \approx 1028$, so several hundred to a thousand times the input's (an independent re-run with the additions written out by hand gave the same table; `runs/review_20261208/review-tlbl-a/part4_check_output.txt`, section 11). A plausible reading, not separately tested: each layer adds something to `x` whose size grows with the size of `x`, so the growth compounds. Numbers of that size are not an error in themselves, but everything downstream (the attention's softmax in particular, Part 2) behaves very differently when its inputs are hundreds of times larger than at the first layer. Score your prediction now.

**How to think** when you read a residual wrapper. Ask: Where is the normalisation relative to the addition (before = pre, after = post)? Which tensor is on the "skip" path, and is it ever normalised? Where is dropout relative to the addition? If the block is pre-LN, where does the stack get its final normalisation (§4.18)?

---

## 4.13 `EncoderLayer`: the constructor (lines 144–155)

<!-- lbl:code/transformer.py:144-148 -->
```python


# ---------------------------------------------------------------------------
# Sec 3.1 -- Encoder layer and stack
# ---------------------------------------------------------------------------
```

**Say it aloud.** "Blank lines; comment: section three point one, encoder layer and stack."

<!-- lbl:code/transformer.py:149-151 -->
```python
class EncoderLayer(nn.Module):
    def __init__(self, cfg: TransformerConfig):
        super().__init__()
```

**Say it aloud.** "Class Encoder Layer, inheriting from n n dot Module. Define init taking self and c f g, annotated as a Transformer Config. Call the parent's init."

**What each name holds.** `cfg` is the configuration object from Part 1: a small record of named settings. `cfg: TransformerConfig` is a *type annotation*: a note to the reader and to tools that `cfg` is meant to be a `TransformerConfig`. Python does not check it when the program runs. For the tiny model, `cfg.d_model = 4`, `cfg.n_heads = 2`, `cfg.d_ff = 8`, `cfg.dropout = 0.0`, `cfg.pre_norm = False`. This class has no docstring; the banner above it is its description.

<!-- lbl:code/transformer.py:152-153 -->
```python
        self.self_attn = MultiHeadAttention(cfg.d_model, cfg.n_heads, cfg.dropout)
        self.ffn = PositionwiseFeedForward(cfg.d_model, cfg.d_ff, cfg.dropout)
```

**Say it aloud.** "Self dot self attn is a multi-head attention with d model, n heads and dropout from the config. Self dot f f n is a position-wise feed-forward with d model, d f f and dropout from the config."

**What each name holds.** `self.self_attn`: the `MultiHeadAttention` module of Part 3, with four `D`-by-`D` linear layers. `self.ffn`: the network of §4.1 to §4.6. These are the paper's two sublayers: "Each layer has two sub-layers. The first is a multi-head self-attention mechanism, and the second is a simple, position-wise fully connected feed-forward network" (§3.1).

**Where `cfg.dropout` goes.** The same rate is handed to four objects on lines 152 to 155, and it ends up in three *kinds* of place. (1) Inside the attention, on the attention weights after the softmax (line 68 of the file, Part 2): not in the paper's text. (2) Inside the feed-forward network, on the hidden vector (line 120, §4.2): not in the paper's text. (3) In each of the two wrappers, on the sublayer's output before the addition (line 137, §4.9): the paper's "Residual Dropout" (§5.4). `named_modules()` on one encoder layer lists exactly these four `nn.Dropout` objects: `self_attn.dropout`, `ffn.dropout`, `sub1.dropout`, `sub2.dropout` (`runs/review_20261208/review-tlbl-a/part4_check_output.txt`, section 4). All four switch off together under `model.eval()`.

<!-- lbl:code/transformer.py:154-155 -->
```python
        self.sub1 = SublayerConnection(cfg.d_model, cfg.dropout, cfg.pre_norm)
        self.sub2 = SublayerConnection(cfg.d_model, cfg.dropout, cfg.pre_norm)
```

**Say it aloud.** "Self dot sub one and self dot sub two are sublayer connections with d model, dropout and pre norm from the config."

**What each name holds.** Two **separate** `SublayerConnection` objects, each with its own `LayerNorm` and so its own gain and bias. They are built from the same three arguments but share no numbers: the normalisation after attention and the one after the feed-forward network learn independently. The whole layer, counted:

**[run here]**

```bash
OMP_NUM_THREADS=4 .venv/bin/python code/transformer_lbl/part4.py counts
```

```text
self_attn  MultiHeadAttention        80 parameters
ffn        PositionwiseFeedForward   76 parameters
sub1       SublayerConnection         8 parameters
sub2       SublayerConnection         8 parameters
total                               172   counted by PyTorch: 172
formula: attention 4*(D*D + D) = 80, feed-forward 2*D*d_ff + d_ff + D = 76, two norms 2*(2*D) = 16
names in encoder.state_dict():
  layers.0.self_attn.w_q.weight    (4, 4)
  layers.0.self_attn.w_q.bias      (4,)
  layers.0.self_attn.w_k.weight    (4, 4)
  layers.0.self_attn.w_k.bias      (4,)
  layers.0.self_attn.w_v.weight    (4, 4)
  layers.0.self_attn.w_v.bias      (4,)
  layers.0.self_attn.w_o.weight    (4, 4)
  layers.0.self_attn.w_o.bias      (4,)
  layers.0.ffn.w_1.weight          (8, 4)
  layers.0.ffn.w_1.bias            (8,)
  layers.0.ffn.w_2.weight          (4, 8)
  layers.0.ffn.w_2.bias            (4,)
  layers.0.sub1.norm.weight        (4,)
  layers.0.sub1.norm.bias          (4,)
  layers.0.sub2.norm.weight        (4,)
  layers.0.sub2.norm.bias          (4,)
```

The attention count: four linear layers, each with a $D \times D$ weight and $D$ biases, $4(D^2 + D) = 4 \times 20 = 80$. The names in the second half are how PyTorch addresses each tensor: `layers.0.ffn.w_1.weight` is "attribute `layers`, element 0, attribute `ffn`, attribute `w_1`, tensor `weight`". Those names come from the attribute names on lines 88 to 91 (`w_q`, `w_k`, `w_v`, `w_o`, Part 3), 118 to 119, 136, 152 to 155 and 165.

**A common mistake.** Reusing one wrapper for both sublayers, `self.sub2 = self.sub1`. The code runs and the two normalisations silently share one gain and one bias; the layer would have 164 parameters, not 172.

**Check yourself.** How many parameters would the tiny encoder have with `n_layers = 3`? *($3 \times 172 = 516$; the encoder's own final `norm` adds none in the post-LN setting, §4.18.)*

## 4.14 `EncoderLayer.forward`: `lambda`, closures, and the shape ledger (lines 156–159)

<!-- lbl:code/transformer.py:156-158 -->
```python

    def forward(self, x, src_mask):
        x = self.sub1(x, lambda y: self.self_attn(y, y, y, src_mask))
```

**Say it aloud.** "Define forward taking self, x and source mask. x becomes sub one of x and a lambda: given y, return self attn of y, y, y and the source mask."

**What each name holds.**

- `x` on entry: `(B, S, D)` = `(1, 4, 4)`, the tensor `x0` of §4.0.
- `src_mask`: a boolean tensor `(B, 1, 1, S)` = `(1, 1, 1, 4)`, `True` where the key is a real token (Part 2).
- `lambda y: self.self_attn(y, y, y, src_mask)`: a function of **one** argument.
- `x` after the line: `(1, 4, 4)`, the output of the first sublayer, which this lesson calls `x1`.

**The mechanics: `lambda`.** **[from docs]** "Small anonymous functions can be created with the lambda keyword"; "Like nested function definitions, lambda functions can reference variables from the containing scope" ([Python tutorial, lambda expressions](https://docs.python.org/3/tutorial/controlflow.html#lambda-expressions)). The language reference adds that `lambda parameters: expression` yields a function object that behaves like one defined with `def <lambda>(parameters): return expression` ([expressions: lambda](https://docs.python.org/3/reference/expressions.html#lambda)). So line 158 means the same as:

```text
def attend(y):
    return self.self_attn(y, y, y, src_mask)
x = self.sub1(x, attend)
```

The small example. `attend` here takes four arguments, like `self_attn`; the lambda turns it into a function of one. Put the example inside `demo` so `attend` and `mask` belong to an enclosing function, as they do in `item_lambda()`:

```python
def demo():
    mask = "MASK"
    attend = lambda q, k, v, m: f"attend({q}, {k}, {v}, {m})"  # four arguments
    one_arg = lambda y: attend(y, y, y, mask)                 # one argument
    print(one_arg("x"))
    print(one_arg.__code__.co_freevars)

demo()
```

```text
attend(x, x, x, MASK)
('attend', 'mask')
```

**Closures.** `mask` is not a parameter of `one_arg`, yet `one_arg` uses it. A *closure* retains access to variables in an enclosing function scope. Here it closes over `attend` and `mask`. At module level, the same assignments would use globals: `co_freevars` would be empty and `__closure__` would be `None` ([Python glossary](https://docs.python.org/3/glossary.html#term-closure-variable), checked 2026-12-08). In line 158 the lambda closes over two names, `self` and `src_mask`. One detail worth knowing, shown on the last line of this transcript: the closure looks the name up when it is **called**, not when it is written.

**[run here]**

```bash
OMP_NUM_THREADS=4 .venv/bin/python code/transformer_lbl/part4.py lambda
```

```text
one_arg('x')            = attend(x, x, x, MASK)
one_arg.__name__        = <lambda>
names it closes over    = ('attend', 'mask')
after mask = 'NEW MASK' = attend(x, x, x, NEW MASK)
```

In line 158 that detail is harmless: the lambda is created, used inside `self.sub1(...)` and discarded, all in the same statement, and `src_mask` does not change in between.

**Why the encoder passes a lambda.** `SublayerConnection.forward` calls `sublayer(...)` with exactly one tensor (lines 142 and 143). The attention module wants four things. The lambda is the adapter: it receives the one tensor and supplies it three times, as query, key and value, with the mask as the fourth argument. And the tensor it receives is whatever the wrapper chooses to give it: `x` in the post-LN branch, `self.norm(x)` in the pre-LN branch. That is why the arguments are written `y, y, y` and not `x, x, x`: with `x, x, x` the lambda would ignore its argument, and in a pre-LN model the normalisation would silently be skipped.

**The mathematics.** With query = key = value this is *self*-attention: every position asks its question of, and reads its answer from, the same sequence it belongs to. The mask's `False` in the fourth place means no position reads from the padding. In the paper's notation the line computes, in the post-LN setting,

$$x^{(1)} = \text{LayerNorm}\big(x^{(0)} + \text{MultiHead}(x^{(0)}, x^{(0)}, x^{(0)})\big).$$

Say it aloud: "x one equals layer norm of: x zero plus multi-head of x zero, x zero, x zero." The raised number in brackets is a label for the stage, not a power.

<!-- lbl:code/transformer.py:159-159 -->
```python
        return self.sub2(x, self.ffn)
```

**Say it aloud.** "Return sub two of x and self dot f f n."

**What each name holds.** `x` is now `x1`. `self.ffn` is passed **without parentheses and without a lambda**: the feed-forward module already takes exactly one tensor, so it is itself the one-argument function the wrapper wants (§4.10: a module is callable). The returned tensor, `(1, 4, 4)`, is the layer's output, `x2` here:

$$x^{(2)} = \text{LayerNorm}\big(x^{(1)} + \text{FFN}(x^{(1)})\big).$$

Say it aloud: "x two equals layer norm of: x one plus F F N of x one."

**The shape ledger.** The token ids, mask and named stages used to trace one call of `EncoderLayer.forward` on the tiny batch, in order. The ids, mask and `x0` already exist on entry; the table does not list each attention-internal tensor or a separate dropout result at `p = 0`:

**[run here]**

```bash
OMP_NUM_THREADS=4 .venv/bin/python code/transformer_lbl/part4.py encoder_layer
```

```text
name   what it is                     letters        numbers
src    token ids                      (B, S)         (1, 4)
mask   src_mask                       (B, 1, 1, S)   (1, 1, 1, 4)
x0     x on entry                     (B, S, D)      (1, 4, 4)
a      self_attn(x, x, x, src_mask)   (B, S, D)      (1, 4, 4)
s1     x + a                          (B, S, D)      (1, 4, 4)
x1     sub1 output = norm(x + a)      (B, S, D)      (1, 4, 4)
h_pre  ffn.w_1(x1)                    (B, S, d_ff)   (1, 4, 8)
h      relu(...)                      (B, S, d_ff)   (1, 4, 8)
f      ffn.w_2(...) = ffn(x1)         (B, S, D)      (1, 4, 4)
s2     x1 + f                         (B, S, D)      (1, 4, 4)
x2     sub2 output = norm(x1 + f)     (B, S, D)      (1, 4, 4)

attention weights kept in layer.self_attn.attn: (1, 2, 4, 4) (B, H, S, S)
weight every position gives to the padded position 3, head 0: ['0.0000', '0.0000', '0.0000', '0.0000']
```

The last line confirms the mask did its job: every position gives the padded position 3 a weight of 0.0000.

**A common mistake.** Writing `self.sub2(x, self.ffn(x))`. That *calls* the network and passes its result, a tensor; the wrapper then tries to call a tensor (mistake 3).

**Check yourself.** In a pre-LN model, what tensor does the lambda's `y` hold when line 158 runs? *(`self.sub1.norm(x)`: line 142 calls `sublayer(self.norm(x))`.)*

## 4.15 One entry followed through the whole layer

Follow the number at sentence 0, position 0, feature 0 from the layer's input to the layer's output. The attention output `a` is taken as given here: Parts 2 and 3 compute it by hand.

**[run here]**

```bash
OMP_NUM_THREADS=4 .venv/bin/python code/transformer_lbl/part4.py sublayer_hand
```

```text
follow entry [0, 0, 0]: sentence 0, position 0 (token id 3), feature 0
x0[0, 0]  (the layer's input at position 0)  shape (4,)
  [ 0.3810,  0.5449, -2.2455, -0.0412]
a[0, 0]   (self-attention output at position 0; Parts 2 and 3 compute it)  shape (4,)
  [ 0.1698,  0.0998,  1.2470, -1.3256]
residual 1: s1[0,0,0] = x0[0,0,0] + a[0,0,0] ≈ 0.3810 + (0.1698) ≈ 0.5508
s1[0, 0]  shape (4,)
  [ 0.5508,  0.6447, -0.9985, -1.3668]
norm 1:     mean -0.2925, variance 0.8106, sqrt(variance + eps) 0.9003
            x1[0,0,0] ≈ (0.5508 - (-0.2925)) / 0.9003 ≈ 0.9367
x1[0, 0]  shape (4,)
  [ 0.9367,  1.0409, -0.7843, -1.1933]
f[0, 0]   (feed-forward output at position 0; computed by hand in `ffn_hand`)  shape (4,)
  [-0.2400,  0.2919,  0.7803, -0.1331]
residual 2: s2[0,0,0] = x1[0,0,0] + f[0,0,0] ≈ 0.9367 + (-0.2400) ≈ 0.6967
s2[0, 0]  shape (4,)
  [ 0.6967,  1.3329, -0.0040, -1.3264]
norm 2:     mean 0.1748, variance 0.9748, sqrt(variance + eps) 0.9873
            x2[0,0,0] ≈ (0.6967 - 0.1748) / 0.9873 ≈ 0.5286
the model:  model.encode(src, src_mask)[0, 0, 0] = 0.5286
by hand equals the model to 1e-5: True
```

The steps, in words. (1) *Residual 1:* the input's 0.3810 plus the attention's 0.1698 is 0.5508. (2) *Normalisation 1:* that position's four sums have mean −0.2925 and variance 0.8106 (§4.8 did this by hand), so the entry becomes $(0.5508 + 0.2925)/0.9003 \approx 0.9367$. (3) *Feed-forward:* §4.3 computed the first output number for this position, −0.2400. (4) *Residual 2:* $0.9367 - 0.2400 = 0.6967$. (5) *Normalisation 2:* mean 0.1748, variance 0.9748, so $(0.6967 - 0.1748)/0.9873 \approx 0.5286$. The model's own `encode` returns 0.5286 at that entry.

Check normalisation 2 with a pencil. The four numbers are $0.6967, 1.3329, -0.0040, -1.3264$. Sum: $0.6967 + 1.3329 = 2.0296$; $2.0296 - 0.0040 = 2.0256$; $2.0256 - 1.3264 = 0.6992$; mean $0.1748$. Deviations: $0.5219, 1.1581, -0.1788, -1.5012$. Squares, rounded to four decimals: $0.2724, 1.3412, 0.0320, 2.2536$; sum $3.8992$; variance $0.9748$. $\sqrt{0.97481} \approx 0.9873$. First entry: $0.5219/0.9873 \approx 0.5286$.

Notice that one entry of the output needed **all four** features of its position twice (for the two means and variances) and, through attention, all three unmasked positions. Sort the four operations by what they mix. Attention mixes positions. Normalisation mixes the features of one position (through the mean and the variance) and no positions. The feed-forward network also mixes the features of one position and no positions. The residual addition mixes nothing: entry `[b, s, d]` is added to entry `[b, s, d]`.

---

## 4.16 `Encoder`: the header and constructor (lines 160–166)

<!-- lbl:code/transformer.py:160-164 -->
```python


class Encoder(nn.Module):
    def __init__(self, cfg: TransformerConfig):
        super().__init__()
```

**Say it aloud.** "Class Encoder, inheriting from n n dot Module. Define init taking self and c f g. Call the parent's init."

**What each name holds.** As in §4.13. The paper: "The encoder is composed of a stack of N = 6 identical layers" (§3.1). $N$ is `cfg.n_layers`: 6 in the base model, 1 in the tiny one.

<!-- lbl:code/transformer.py:165-166 -->
```python
        self.layers = nn.ModuleList(
            [copy.deepcopy(EncoderLayer(cfg)) for _ in range(cfg.n_layers)])
```

**Say it aloud.** "Self dot layers is a module list of: a deep copy of a new encoder layer built from c f g, for underscore in range of c f g dot n layers."

**What each name holds.** Read it from the inside.

- `range(cfg.n_layers)` produces the integers 0, 1, …, N − 1.
- `for _ in range(...)` repeats once per integer. The name `_` is a convention for "a loop variable I will not use".
- `[ ... for _ in range(...)]` is a *list comprehension*: it builds a Python list with one element per repetition.
- `EncoderLayer(cfg)` builds a new encoder layer: it runs lines 150 to 155, which draw fresh random weights.
- `copy.deepcopy(...)` makes an independent copy of that layer.
- `nn.ModuleList([...])` wraps the list so that PyTorch can see the layers.

After the line, `self.layers` is an `nn.ModuleList` of `cfg.n_layers` encoder layers.

**The mechanics: `nn.ModuleList`, and what goes wrong with a plain list.** **[from docs]** `nn.ModuleList` "Holds submodules in a list"; it "can be indexed like a regular Python list, but modules it contains are properly registered, and will be visible by all Module methods" ([torch.nn.ModuleList](https://docs.pytorch.org/docs/stable/generated/torch.nn.ModuleList.html)). Here is the same two-layer model written both ways:

**[run here]**

```bash
OMP_NUM_THREADS=4 .venv/bin/python code/transformer_lbl/part4.py modulelist
```

```text
WithList
  parameters found : 0
  state_dict keys  : []
  after m.double() : torch.float32
  optimizer        : ValueError: optimizer got an empty parameter list
WithModuleList
  parameters found : 40
  state_dict keys  : ['layers.0.weight', 'layers.0.bias', 'layers.1.weight', 'layers.1.bias']
  after m.double() : torch.float64
  optimizer        : built
```

With a plain list the model *computes* correctly, and that is what makes the bug hard to find. But PyTorch looks for layers only among registered attributes, and a Python list is not one. So: `parameters()` finds 0 numbers; `state_dict()`, which is what gets saved to disk, is empty; `.double()` (and likewise `.to(device)`) converts nothing, so the layers stay behind when the model moves to a GPU; and the optimiser refuses to start, `optimizer got an empty parameter list`. In a larger model, where other parameters exist, there would be no error at all: the listed layers would keep their initial random weights for the whole of training.

**The mechanics: `copy.deepcopy`.** **[from docs]** "A shallow copy constructs a new compound object and then (to the extent possible) inserts references into it to the objects found in the original. A deep copy constructs a new compound object and then, recursively, inserts copies into it of the objects found in the original." ([copy](https://docs.python.org/3/library/copy.html)). A *reference* is a second name for the same object. Three experiments:

**[run here]**

```bash
OMP_NUM_THREADS=4 .venv/bin/python code/transformer_lbl/part4.py deepcopy
```

```text
A. copy.deepcopy of ONE layer, twice (the Annotated Transformer's `clones`)
   same numbers  : True
   same object   : False
   after adding 1 to copy 0's first weight, still the same numbers: False

B. lines 165-166 as written: EncoderLayer(cfg) is called once per layer
   same numbers  : False
   largest |difference| between layer 0 and layer 1 weights: 0.9659
   same seed, built WITHOUT copy.deepcopy, every parameter equal: True

C. on a nested list: a = [1, [2, 3]]; b = copy.copy(a); c = copy.deepcopy(a); a[1].append(4)
   a = [1, [2, 3, 4]]   b = [1, [2, 3, 4]]   c = [1, [2, 3]]
```

Read **C** first: after `a[1].append(4)`, the shallow copy `b` shows the 4 as well, because `b[1]` and `a[1]` are the same inner list; the deep copy `c` does not, because it has its own.

**A** is the textbook use of `deepcopy` for layers: build **one** layer and copy it N times. The copies start with **identical weights** (`same numbers: True`) held in **separate storage** (`same object: False`): changing one copy does not change the other. What identical starts imply: at initialisation every layer computes the same function, but the layers are not tied together. Each has its own parameters and receives its own gradient, so the copies move apart from the first training step. A well-known reimplementation, The Annotated Transformer, builds its stacks this way: its helper is `def clones(module, N)` and returns `nn.ModuleList([copy.deepcopy(module) for _ in range(N)])`, and its `make_model` then redraws every parameter with more than one axis with `nn.init.xavier_uniform_` (read in the project's source file on 2026-12-08; source 19). That file's `SublayerConnection` is the pre-LN line, `x + self.dropout(sublayer(self.norm(x)))`, with a final norm in its `Encoder`: the same arrangement as this file's `pre_norm=True`, not the paper's.

**B** is what lines 165 to 166 of *this* file do, and it is different. `EncoderLayer(cfg)` sits **inside** the comprehension, so it runs once per repetition, and each run draws new random weights. The two layers of a 2-layer encoder differ (largest difference 0.9659). The `deepcopy` then copies an object that nothing else refers to, so it changes nothing: built from the same seed without it, every parameter is equal. On this line `copy.deepcopy` is harmless and redundant. Either way the model matches the paper, whose "identical layers" means identical in structure: §3.3 says the feed-forward networks "use different parameters from layer to layer". And in the full model the question is settled a second time, because `Transformer._init_weights` (Part 1) redraws every weight matrix after the stacks are built.

**A common mistake.** `[EncoderLayer(cfg)] * n` or `[layer] * n`. List multiplication repeats **references**: all N entries are one and the same layer, so the "stack" applies one set of weights N times and has the parameter count of a single layer.

**Check yourself.** In experiment A, why did adding 1 to copy 0's weight not change copy 1? *(A deep copy recursively copies the objects inside; each copy owns its own weight tensor.)*

## 4.17 The loop over the layers (lines 169–173)

The constructor has one more pair of lines, 167 and 168; they make sense only after `forward`, so read `forward` first.

<!-- lbl:code/transformer.py:169-172 -->
```python

    def forward(self, x, src_mask):
        for layer in self.layers:
            x = layer(x, src_mask)
```

**Say it aloud.** "Define forward taking self, x and source mask. For layer in self dot layers: x becomes layer of x and source mask."

**What each name holds.** `x` on entry: `(B, S, D)`, the embedded and position-encoded source (`x0`). `layer` is each `EncoderLayer` in turn. Each pass replaces `x` by that layer's output, same shape. Two things stay fixed through the loop: the shape `(B, S, D)`, and `src_mask`, which every layer receives unchanged (padding is padding at every depth).

**The mathematics.** With $N$ layers, $x^{(n)} = \text{Layer}_n(x^{(n-1)}, \text{mask})$ for $n = 1, \dots, N$: a composition of $N$ functions, each with its own parameters. Say it aloud: "x n equals layer n of x n minus one and the mask, for n from one to capital N."

**Why it is there.** One layer lets each position gather information from the others once. Stacking lets a position gather from positions that have themselves already gathered. The paper measured the depth: Table 3 rows (C) include $N = 2$, 4 and 8, scoring 23.7, 25.3 and 25.5 BLEU on the development set, against the base model's 25.8 at $N = 6$.

<!-- lbl:code/transformer.py:173-175 -->
```python
        return self.norm(x)


```

**Say it aloud.** "Return self dot norm of x." The two blank lines visually separate definitions. The next class statement returns to the outer indentation level, which ends this class body.

**What each name holds.** The returned tensor has shape `(B, S, D)`. The rest of the model calls it `memory`: Part 5's decoder reads it through cross-attention. What `self.norm` is depends on the next two lines.

## 4.18 The final normalisation, and when it exists (lines 167–168)

<!-- lbl:code/transformer.py:167-168 -->
```python
        # Pre-LN stacks need one final LayerNorm; post-LN already ends normed.
        self.norm = nn.LayerNorm(cfg.d_model) if cfg.pre_norm else nn.Identity()
```

**Say it aloud.** "Comment: pre L N stacks need one final layer norm; post L N already ends normed. Self dot norm is a layer norm over d model if the config says pre norm, else an identity."

**What each name holds.** The right-hand side is a *conditional expression*, `A if condition else B`: its value is `A` when the condition is true and `B` otherwise. So `self.norm` is an `nn.LayerNorm(D)` when `cfg.pre_norm` is `True`, and an `nn.Identity()` when it is `False`. **[from docs]** `nn.Identity` is "A placeholder identity operator that is argument-insensitive" ([torch.nn.Identity](https://docs.pytorch.org/docs/stable/generated/torch.nn.Identity.html)): it returns its input unchanged and has no parameters. Using it lets line 173 be written once, `return self.norm(x)`, with no `if`.

**Why, by reading the code.** Look at what the last layer's last sublayer returns in each setting.

- Post-LN, line 143: `self.norm(x + ...)`. The last thing done is a normalisation. The paper's post-LN stack has no additional final normalisation because its final sublayer already includes one. Adding another generally changes the function. The learned-gain example in §4.10 measures that change: a second default LayerNorm changes an entry by as much as 0.7635. Even at the default gain and bias, epsilon prevents exact idempotence: applying LayerNorm twice need not equal applying it once.
- Pre-LN, line 142: `x + self.dropout(sublayer(self.norm(x)))`. The last thing done is an **addition** of the un-normalised `x`. Nothing has normalised the stack's output.

Measured on a six-layer stack:

**[run here]**

```bash
OMP_NUM_THREADS=4 .venv/bin/python code/transformer_lbl/part4.py final_norm
```

```text
pre_norm=False  encoder.norm = Identity()
   after the last layer: per-position variance from 1.0000 to 1.0000
   after encoder.norm  : per-position variance from 1.0000 to 1.0000
pre_norm=True   encoder.norm = LayerNorm((16,), eps=1e-05, elementwise_affine=True, bias=True)
   after the last layer: per-position variance from 2.1645 to 13.9133
   after encoder.norm  : per-position variance from 1.0000 to 1.0000
nn.Identity()(t) is t: True   parameters: 0
```

In the post-LN stack every position's variance is already 1.0000 and the identity leaves it there. In the pre-LN stack the positions leave the last layer with variances from 2.1645 to 13.9133, and the final `LayerNorm` brings each to 1.0000 before the decoder reads them.

**A common mistake.** Switching a model to pre-LN by changing only the wrapper and forgetting the final normalisation. Nothing crashes; the decoder simply receives un-normalised numbers whose scale grows with depth.

**Check yourself.** In the tiny model, which class is `encoder.norm`, and how many parameters does it add? *(`nn.Identity`, because `pre_norm=False`; none.)*

## 4.19 The encoder's full output for the tiny batch

**[run here]**

```bash
OMP_NUM_THREADS=4 .venv/bin/python code/transformer_lbl/part4.py encoder_output
```

```text
encoder.layers: ModuleList of length 1
encoder.norm  : Identity()
memory = model.encode(src, src_mask)  shape (1, 4, 4)
  [0][0] [ 0.5286,  1.1730, -0.1811, -1.5205]
  [0][1] [ 0.6903, -0.7698,  1.2497, -1.1701]
  [0][2] [ 0.3041, -0.9713,  1.5044, -0.8371]
  [0][3] [ 0.3859, -1.6555,  1.0250,  0.2446]
step-by-step x2 equals memory: True
mean of each position's 4 numbers    : [ 0.0000,  0.0000,  0.0000,  0.0000]
variance of each position's 4 numbers: [ 1.0000,  1.0000,  1.0000,  1.0000]
```

Sixteen numbers: four positions, four features. `x2`, computed one call at a time in this lesson, equals what the model returns, bit for bit. Each row has mean 0 and variance that rounds to 1 here, because the last operation was a layer normalisation with gain 1 and bias 0. Row 3 is the padded position: it has an output like any other position (the mask stops others from *reading* it; it does not stop it from being computed), and Part 5's decoder will be given the same mask so that it does not read it either. Entry `[0][0][0]` is the 0.5286 followed by hand in §4.15.

## 4.20 Without positional encodings the encoder is permutation-equivariant

A *permutation* is a reordering. A function $f$ on sequences is *permutation-equivariant* if reordering the input reorders the output in the same way and changes nothing else: $f(\text{permute}(x)) = \text{permute}(f(x))$. The claim: **the encoder built in this lesson is permutation-equivariant in its input vectors; word order enters the model only through the positional encoding of Part 1.**

Why, from what this lesson established. The feed-forward network treats each position alone (§4.5). Layer normalisation uses one position's numbers only (§4.8). The residual addition is entry by entry. Attention computes, for each position, a weighted sum over the *set* of all unmasked positions (itself included) with weights that depend on the vectors and not on where they sit, and the padding mask is computed from the tokens, so it moves with them. No operation refers to a position's index. [Chapter 8 §8.6](08_math_deep_dive.md) writes the proof for attention; here is the experiment on the tiny model. The source is reordered with the permutation `[2, 0, 3, 1]` (new position 0 holds old position 2, and so on):

**[run here]**

```bash
OMP_NUM_THREADS=4 .venv/bin/python code/transformer_lbl/part4.py equivariance
```

```text
src           = [[3, 5, 4, 0]]    permutation = [2, 0, 3, 1]    src permuted = [[4, 3, 0, 5]]

A. no positional encoding: encoder(embed(src))  shape (1, 4, 4)
  [0][0] [ 0.4482,  0.5490,  0.7263, -1.7234]
  [0][1] [ 0.0816, -0.3556,  1.5207, -1.2467]
  [0][2] [-1.2690,  0.9413,  1.0153, -0.6876]
  [0][3] [-0.2224, -0.5406,  1.6790, -0.9160]
   encoder(embed(src permuted))  shape (1, 4, 4)
  [0][0] [-1.2690,  0.9413,  1.0153, -0.6876]
  [0][1] [ 0.4482,  0.5490,  0.7263, -1.7234]
  [0][2] [-0.2224, -0.5406,  1.6790, -0.9160]
  [0][3] [ 0.0816, -0.3556,  1.5207, -1.2467]
   largest |encoder(permuted) - permuted(encoder)| below 1e-5: True

B. with positional encoding: encoder(pos_enc(embed(src)))  shape (1, 4, 4)
  [0][0] [ 0.5286,  1.1730, -0.1811, -1.5205]
  [0][1] [ 0.6903, -0.7698,  1.2497, -1.1701]
  [0][2] [ 0.3041, -0.9713,  1.5044, -0.8371]
  [0][3] [ 0.3859, -1.6555,  1.0250,  0.2446]
   encoder(pos_enc(embed(src permuted)))  shape (1, 4, 4)
  [0][0] [-1.4640,  1.0390,  0.7985, -0.3735]
  [0][1] [ 1.5116,  0.2557, -0.6740, -1.0933]
  [0][2] [ 0.3002, -1.7080,  0.6763,  0.7315]
  [0][3] [ 0.7436, -1.5294,  1.0250, -0.2392]
   largest |encoder(permuted) - permuted(encoder)| = 2.0103

seed  no_positions below 1e-5  with_positions
0     True                     2.0103
1     True                     0.4215
2     True                     0.2288
```

**A.** With the positional encoding left out, compare the two blocks row by row: new row 0 equals old row 2, new row 1 equals old row 0, new row 2 equals old row 3, new row 3 equals old row 1. The outputs are the same vectors, reordered; the largest difference is below $10^{-5}$ (rounding). **B.** With the positional encoding, the outputs are different vectors: the largest difference is 2.0103 for this seed, and 0.4215 and 0.2288 for two other seeds. The paper states the consequence: "Since our model contains no recurrence and no convolution, in order for the model to make use of the order of the sequence, we must inject some information about the relative or absolute position of the tokens in the sequence" (§3.5).

What the experiment establishes: equivariance to rounding for one permutation and three seeds of an untrained one-layer model. (A wider check for this lesson ran all 23 non-trivial reorderings of the four positions for the same three seeds: without positions the largest error was below $10^{-6}$, and with positions the outputs differed for every reordering; `runs/review_20261208/review-tlbl-a/part4_check_output.txt`, section 14.) What needs the argument above: that it holds for every permutation, every input and every depth.

### 🔬 Do: an experiment, end to end

**Question.** At initialisation, does the gradient reaching a layer depend on the layer's depth differently in a post-LN and a pre-LN Transformer?

**Hypothesis.** In the post-LN model the gradient norm of the feed-forward weights grows from the first decoder layer to the last; in the pre-LN model it does not. Write your prediction for the ratio (layer 6 over layer 1, decoder stack) for each variant before running. Use the hit/near/miss rule in 📓 Act below; choose it before seeing your results.

**Design.** The variable is `pre_norm` (`False`, `True`). Held fixed: six encoder and six decoder layers, $d_\text{model}$ 64, $d_\text{ff}$ 256, four heads, dropout 0, one batch of 64 random sentences, the plain cross-entropy loss, no training step. The metric is the ratio of gradient norms of `ffn.w_2.weight`, last layer over first, reported for the decoder stack (the primary metric) and the encoder stack. The variance source is the seed: five seeds, 0 to 4, each changing both the weights and the batch; the range across seeds is the error bar. Decide before running: you will call the hypothesis supported if the two decoder ranges do not overlap and the post-LN range lies above 2.

```bash
OMP_NUM_THREADS=4 .venv/bin/python code/transformer_lbl/part4.py experiment --out work/day0/transformer_lbl/part4
```

Reference output **[run here]** (the author's run printed to the terminal; it wrote no file):

```text
variant  seed  decoder L6/L1  encoder L6/L1
post-LN  0      7.01           1.31
post-LN  1      6.92           1.72
post-LN  2      7.28           1.35
post-LN  3      6.84           0.77
post-LN  4      7.69           1.24
pre-LN   0      0.77           0.54
pre-LN   1      0.65           0.57
pre-LN   2      0.77           0.57
pre-LN   3      0.73           0.41
pre-LN   4      0.78           0.52
post-LN decoder: ratio from 6.84 to 7.69 over seeds 0-4, mean 7.15
post-LN encoder: ratio from 0.77 to 1.72 over seeds 0-4, mean 1.28
pre-LN decoder: ratio from 0.65 to 0.78 over seeds 0-4, mean 0.74
pre-LN encoder: ratio from 0.41 to 0.57 over seeds 0-4, mean 0.52
```

Copy this table into your log and fill it from your own run:

| variant | stack | prediction (ratio L6/L1) | measured range over seeds | interpretation |
|---|---|---|---|---|
| post-LN | decoder | | | |
| pre-LN | decoder | | | |
| post-LN | encoder | | | |
| pre-LN | encoder | | | |

**Analysis questions.** Why is the encoder's post-LN range (0.77 to 1.72) so much closer to 1 than the decoder's (6.84 to 7.69)? Which seed would have misled you had you run only one? **What would change your mind:** decoder ranges that overlap, or a post-LN decoder ratio near 1, would count as evidence against the hypothesis; so would the effect vanishing when you change the batch size or the width in `grad_config` (try it: a claim that survives only one configuration is a claim about that configuration). **What this does not show:** nothing here trains a model, so it says nothing about final quality or about whether warm-up is needed; [Chapter 18 §18.4 and §18.5](18_optimization_deep_dive.md) run that experiment.

### 🛠 Build: the artefact

Keep two things under `work/day0/transformer_lbl/part4/`: the `results.json` written by the command above, and `ledger.md`, your own shape ledger of one encoder layer written from memory (every tensor from `x` on entry to the layer's output, with letters and with the tiny model's numbers), followed by your hand computation of one entry of the encoder output **other than** `[0, 0, 0]`. The transcripts in this lesson are the author's; compare with them after you finish, do not copy them.

**Done when** the following automated check prints `ok` **and** you complete the manual check below. The command checks five rows per variant, non-overlapping decoder ranges with the post-LN range above 2, a nonempty ledger, and the literal text `(1, 4, 8)`. It does not check the named shapes, the hand calculation or whether the work is your own.

```bash
OMP_NUM_THREADS=4 .venv/bin/python -c "import json; r=json.load(open('work/day0/transformer_lbl/part4/results.json'))['rows']; post=[x['decoder_ratio_L6_over_L1'] for x in r if x['variant']=='post-LN']; pre=[x['decoder_ratio_L6_over_L1'] for x in r if x['variant']=='pre-LN']; assert len(post)==len(pre)==5 and min(post) > max(pre) and min(post) > 2" \
  && test -s work/day0/transformer_lbl/part4/ledger.md \
  && grep -Fq "(1, 4, 8)" work/day0/transformer_lbl/part4/ledger.md && echo ok
```

**Manual check.** After writing from memory, compare all eleven names (`src`, `mask`, `x0`, `a`, `s1`, `x1`, `h_pre`, `h`, `f`, `s2`, `x2`) and both shape columns against §4.14. Check your chosen output entry against the model, including both residual sums, both means and variances, and the feed-forward steps. A copied reference or a file containing only `(1, 4, 8)` is not a completed artefact.

### 🗣 Speak: explain it out loud

1. **A 2-minute explanation.** Record yourself, using this skeleton. *Claim:* "An encoder layer is two sublayers, attention and a position-wise feed-forward network, each wrapped as LayerNorm of x plus Sublayer of x." *Why:* say what each of the three wrapper parts is for. *Evidence:* quote two numbers you measured: the RMS after twelve layers with and without normalisation, and the largest difference in the permutation test with and without positions. *Caveat:* all of it is at initialisation on small models; say what that leaves open.
2. **Whiteboard task.** From memory, draw one encoder layer as boxes and arrows for post-LN and again for pre-LN, mark where dropout sits in each, and derive why two linear layers without a ReLU are one linear layer.
3. **A 150-word abstract** of the measured result, in paper voice. A model: *We measure the scale of activations and the depth profile of gradients in the reference Transformer at initialisation. In a twelve-layer post-LN encoder, the root mean square of the activations is 1.000 after every layer; with layer normalisation removed and the residual additions kept, it reaches 471 to 1357 after twelve layers (three seeds). In a six-plus-six-layer model, the gradient norm of the last decoder layer's feed-forward weights is 6.84 to 7.69 times the first layer's under post-LN and 0.65 to 0.78 times under pre-LN (five seeds); in the encoder the contrast is weaker (0.77 to 1.72 against 0.41 to 0.57). The measurements use one width, random tokens and no training; they describe the starting point of optimisation, not its outcome.* Write your own from your own numbers.
4. **Research-discussion questions**, in the voice of a senior researcher. *"You removed the normalisation and the activations grew. Is that the normalisation's doing, or would any rescaling do?"* (*The measurement cannot tell: it compares LayerNorm with nothing. A control that divides each layer's output by a fixed constant, with no per-position statistics, would separate "keeps the scale bounded" from "normalises each position".*) *"Why does the encoder show a weaker gradient effect than the decoder?"* (*A hypothesis, not a result: every encoder layer's gradient arrives through the decoder's six cross-attentions and then passes back down the encoder, so the encoder profile mixes two paths. Testing it means measuring an encoder-only model with a loss on the encoder output.*) *"What would you check before telling someone pre-LN is better?"* (*Final loss after training with matched tuning for each variant, several seeds; Chapter 18 has the single-seed version.*)

### 📓 Act: the researcher's log

Copy into `work/day0/transformer_lbl/part4/log.md` and fill in (the format of `code/research/research_log_template.md`):

```text
Date:
Question:    what do the residual connection and layer normalisation do to activation scale
             and gradient profile, and does pre- versus post-LN matter at initialisation?
Prediction:  RMS after 12 layers without normalisation: ____ ; decoder ratio L6/L1 post-LN ____, pre-LN ____
Result:      RMS ____ to ____ ; post-LN ____ to ____ ; pre-LN ____ to ____   (results.json)
Prediction score: hit / near / miss
Surprise:
Next:
```

Scoring the prediction: a *hit* if you wrote "hundreds of times larger" for the 🧠 question, *near* if "about ten times", *miss* otherwise. Score each positive decoder-ratio prediction $p$ separately against its measured range $[a,b]$: *hit* if $a \le p \le b$; *near* if it is outside that range but $a/2 \le p \le 2b$; *miss* otherwise (including nonpositive predictions). The factor-of-two margin is a scoring convention (my estimate), not an error bar. Use the unrounded ratios in `results.json`.

Open questions this lesson leaves, each with where it is taken up: how the gradient passes *backward* through a layer normalisation and a residual addition (the sibling lessons [8](00_transformer_line_by_line_8_backward_pass_part_1.md) and [9](00_transformer_line_by_line_9_backward_pass_part_2.md), and Chapter 15 §15.5 and §15.8); whether post-LN really needs learning-rate warm-up (Chapter 18 §18.4); what replaced LayerNorm and ReLU in later models (Chapter 12).

**Submit for critique.** Paste your log entry, your abstract and your results table into Claude or Codex with the fixed prompt in `code/research/critique_prompt.md`, which asks for a review against `code/research/rubric.md`. Record the critique and your response in `work/day0/transformer_lbl/part4/log.md`.

## ✅ Check yourself

Answers to the numeric questions are printed by one command; attempt each on paper first.

**[run here]**

```bash
OMP_NUM_THREADS=4 .venv/bin/python code/transformer_lbl/part4.py exercises
```

```text
1. LayerNorm([2, 4, 4, 6]): mean 4.0000  variance 2.0000  sqrt(variance + eps) 1.4142
   result [-1.4142,  0.0000,  0.0000,  1.4142]   nn.LayerNorm: [-1.4142,  0.0000,  0.0000,  1.4142]
2. feed-forward parameters, big model (D=1024, d_ff=4096): 8,393,728
3. F.relu([-1, 2, -3]) = [0.0, 2.0, 0.0]
4. x = [2, 4, 4, 6], Sublayer(y) = 2y
   post-LN: [-1.4142,  0.0000,  0.0000,  1.4142]
   pre-LN : [-0.8284,  4.0000,  4.0000,  8.8284]
5. position 1 through the feed-forward network
   input x1[0, 1]: [ 0.6622, -0.4817,  1.1969, -1.3773]
   pre   : [ 0.7194,  0.3885,  1.4014, -0.5310,  0.7229, -1.0322,  0.2321, -1.7829]
   hidden: [ 0.7194,  0.3885,  1.4014,  0.0000,  0.7229,  0.0000,  0.2321,  0.0000]
   out   : [ 0.0833, -0.3307,  0.1455,  0.1378]  the code: [ 0.0833, -0.3307,  0.1455,  0.1378]
6. tiny configuration with n_layers = 3: encoder parameters = 516 = 3 * 172
```

1. Normalise `[2, 4, 4, 6]` by hand. *(Line 1 of the transcript; working in §4.8.)*
2. Count the feed-forward parameters of the big model. *(Line 2; working in §4.6.)*
3. Push position **1** of `x1` through the feed-forward network by hand: which hidden units does the ReLU switch off? *(Units 3, 5 and 7, whose pre-activations are −0.5310, −1.0322 and −1.7829; line 5.)* This is the changed-input version of §4.3: same weights, a different position, and a different set of units switched off, which is the sense in which the network is non-linear.
4. Without running anything: a model is built with `pre_norm=True` and `n_layers=2`. List, in order, every layer normalisation a position's vector passes through in the encoder. *(`layers[0].sub1.norm`, `layers[0].sub2.norm`, `layers[1].sub1.norm`, `layers[1].sub2.norm`, each applied to the sublayer's input, then `encoder.norm` on the stack's output: five. In the post-LN model there are four and the last sits at the end of `layers[1].sub2`.)*
5. Explain to someone why `self.sub2(x, self.ffn)` needs no lambda and `self.sub1(...)` does. *(The wrapper calls its `sublayer` with one tensor. `self.ffn` takes one tensor. `self.self_attn` takes query, key, value and mask, so a one-argument adapter is needed.)*
6. Transfer: in the permutation experiment, suppose the mask were built once from the *original* `src` and reused for the permuted input. Would case A still show equivariance? *(No. The mask would block new position 3, which now holds a real token, and allow new position 2, which is the padding. The mask must be permuted with the tokens; in `part4.py` it is recomputed from the permuted tokens.)*

You are ready for Part 5 when you can, without looking: write `SublayerConnection.forward` for both settings; state where each of the three dropouts in this lesson's lines sits and which of them the paper names; and explain why the encoder's final `norm` is an `Identity` in the paper's setting.

Next: [The Transformer, line by line 5: the decoder and the full model →](00_transformer_line_by_line_5_decoder_and_full_model.md)

## Sources

All accessed 2026-12-08. The PyTorch `stable` links served the 2.15 edition of each page on that date.

**Primary sources**

1. Vaswani, Shazeer, Parmar, Uszkoreit, Jones, Gomez, Kaiser, Polosukhin. "Attention Is All You Need." arXiv:1706.03762 (v7, 2 Aug 2023). <https://arxiv.org/abs/1706.03762>; text on disk at `paper/attention_is_all_you_need.txt`. Relied on by §4.1 to §4.3 (§3.3, Eq. 2), §4.2 (Table 3 rows (C), §6.2, §5.4), §4.7 to §4.11 (§3.1, §5.4), §4.13, §4.16, §4.20 (§3.5).
2. He, Zhang, Ren, Sun. "Deep Residual Learning for Image Recognition." arXiv:1512.03385 (10 Dec 2015). <https://arxiv.org/abs/1512.03385>. §4.7, 🧠.
3. Ba, Kiros, Hinton. "Layer Normalization." arXiv:1607.06450 (21 Jul 2016). <https://arxiv.org/abs/1607.06450>. §4.8, 🧠.
4. Ioffe, Szegedy. "Batch Normalization: Accelerating Deep Network Training by Reducing Internal Covariate Shift." arXiv:1502.03167 (11 Feb 2015). <https://arxiv.org/abs/1502.03167>. §4.8.
5. Srivastava, Hinton, Krizhevsky, Sutskever, Salakhutdinov. "Dropout: A Simple Way to Prevent Neural Networks from Overfitting." Journal of Machine Learning Research 15(56):1929–1958, 2014. <https://jmlr.org/papers/v15/srivastava14a.html>. §4.2.
6. Xiong, Yang, He, Zheng, Zheng, Xing, Zhang, Lan, Wang, Liu. "On Layer Normalization in the Transformer Architecture." arXiv:2002.04745 (12 Feb 2020). <https://arxiv.org/abs/2002.04745>. §4.11, 🔬.
7. PyTorch documentation, `torch.nn.Linear`. <https://docs.pytorch.org/docs/stable/generated/torch.nn.Linear.html>. §4.2, §4.5.
8. PyTorch documentation, `torch.nn.Dropout`. <https://docs.pytorch.org/docs/stable/generated/torch.nn.Dropout.html>. §4.2, §4.9.
9. PyTorch documentation, `torch.nn.ReLU` and `torch.nn.functional.relu`. <https://docs.pytorch.org/docs/stable/generated/torch.nn.ReLU.html>, <https://docs.pytorch.org/docs/stable/generated/torch.nn.functional.relu.html>. §4.4.
10. PyTorch documentation, `torch.nn.LayerNorm`. <https://docs.pytorch.org/docs/stable/generated/torch.nn.LayerNorm.html>. §4.8.
11. PyTorch documentation, `torch.nn.BatchNorm1d`. <https://docs.pytorch.org/docs/stable/generated/torch.nn.BatchNorm1d.html>. §4.8.
12. PyTorch documentation, `torch.nn.Module` (registration of submodules, the `__init__` rule, `parameters()`, `double()`). <https://docs.pytorch.org/docs/stable/generated/torch.nn.Module.html>. §4.1, §4.2, §4.9, §4.16.
13. PyTorch documentation, `torch.nn.ModuleList`. <https://docs.pytorch.org/docs/stable/generated/torch.nn.ModuleList.html>. §4.16.
14. PyTorch documentation, `torch.nn.Identity`. <https://docs.pytorch.org/docs/stable/generated/torch.nn.Identity.html>. §4.18.
15. Python documentation, `copy`. <https://docs.python.org/3/library/copy.html>. §4.16.
16. Python documentation, tutorial §4.9.6 "Lambda Expressions" and language reference "Lambdas". <https://docs.python.org/3/tutorial/controlflow.html#lambda-expressions>, <https://docs.python.org/3/reference/expressions.html#lambda>. §4.14.
17. Python documentation, built-in function `super`. <https://docs.python.org/3/library/functions.html#super>. §4.2.
18. tensor2tensor (the paper authors' library), `tensor2tensor/layers/common_layers.py`, function `dense_relu_dense`. <https://github.com/tensorflow/tensor2tensor/blob/master/tensor2tensor/layers/common_layers.py>. §4.2.
19. Huang, Suriyakumar, Rush, et al., "The Annotated Transformer", source file `the_annotated_transformer.py` (`clones`, `SublayerConnection`, `Encoder`, `make_model`). <https://github.com/harvardnlp/annotated-transformer/blob/master/the_annotated_transformer.py>. §4.16.

20. Python documentation, language reference, “Class definitions”. <https://docs.python.org/3/reference/compound_stmts.html#class-definitions>. §4.1; opened 2026-12-08.
21. Python documentation, language reference, “Blank lines” and “Indentation”. <https://docs.python.org/3/reference/lexical_analysis.html#blank-lines>. §4.7, §4.17; opened 2026-12-08.
22. Python documentation, glossary, “closure variable”. <https://docs.python.org/3/glossary.html#term-closure-variable>. §4.14; opened 2026-12-08.
23. Papineni, Roukos, Ward, Zhu. “BLEU: a Method for Automatic Evaluation of Machine Translation.” ACL 2002, §§2.1–2.2. <https://aclanthology.org/P02-1040.pdf>. §4.2; opened 2026-12-08.

**Secondary sources to expand with**

- Huang, Suriyakumar, Rush, et al., "The Annotated Transformer" (Harvard NLP), <https://nlp.seas.harvard.edu/annotated-transformer/>: the same model as a runnable notebook, with the `clones` helper and a `SublayerConnection` to compare line by line with this file's.
- Zhang, Lipton, Li, Smola, *Dive into Deep Learning*, the chapters on residual networks, normalisation and the Transformer, <https://d2l.ai/>: the same pieces with runnable code in several frameworks.
- Goodfellow, Bengio, Courville, *Deep Learning* (MIT Press, 2016), chapters 6 to 8, <https://www.deeplearningbook.org/>: feed-forward networks, ReLU, dropout and batch normalisation as textbook material.
- Stanford CS224N, the lecture and notes on self-attention and Transformers, <https://web.stanford.edu/class/cs224n/>: a lecture-length treatment of why each component is present.
- In this program: Chapter 7 §7.5 and §7.12, Chapter 8 §8.6, §8.10, §8.11, Chapter 15 §15.4, §15.5, §15.8 and Chapter 18 §18.4, §18.5.

**Unverified claims**

- The Annotated Transformer's rendered page returned no readable content on 2026-12-08; the description in §4.16 was checked against the project's source file instead (source 19).
- The author list of The Annotated Transformer's current edition, and the secondary-source URLs above, were not opened on 2026-12-08.
- The quotations from the Python language reference on `lambda` and from the built-in `super` entry were confirmed from a machine summary of those pages, not from their verbatim text. The same holds for the readings of sources 18 and 19 and for the re-check of the tutorial's lambda section (4.9.6 in the 3.15 edition served on 2026-12-08).
- The interpretation of why a wider hidden layer helps (§4.2) and of why the encoder's gradient profile is weaker than the decoder's (§4.11, 🗣) are interpretations, labelled as such where they appear; neither was tested.
- He et al.'s findings are summarised from the paper's abstract-level claims; its experiments were not re-read line by line for this lesson.
