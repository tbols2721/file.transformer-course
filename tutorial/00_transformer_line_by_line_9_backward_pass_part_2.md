# The Transformer, line by line 9: the backward pass, part 2

> **Level:** 301. Assumes [part 8 of this section](00_transformer_line_by_line_8_backward_pass_part_1.md) (the chain rule, the Module contract, Linear, ReLU, Embedding, softmax with cross-entropy). Section 9.2 repeats what you need from it.
> **Goal:** Derive, entry by entry, the backward pass of LayerNorm, softmax, masked scaled dot-product attention, the head split and merge, multi-head self-attention, the pre-LN block and the whole decoder-only model; read every line of code that implements it; and check the implementation against finite differences and PyTorch autograd on the tested inputs.
> **Code:** `code/09_transformer_numpy_backprop.py` lines 172–301, 321–346, 381–428 and 452–614 (read, never edited); [part9.py](../code/transformer_lbl/part9.py) prints every transcript below; [tests](../code/transformer_lbl/test_part9.py) · notebook: [notebooks/nb00t_9_backward_pass_part_2.ipynb](../notebooks/nb00t_9_backward_pass_part_2.ipynb)
> **Time:** Five or six sittings. One numbered section per sitting is a good pace. Work each derivation on paper before you read the code that implements it.

This lesson is the slow version of [Chapter 15](15_backprop_by_hand.md) §15.5–15.10 and of [Chapter 8](08_math_deep_dive.md) §8.3, §8.5 and §8.10. Those chapters state the same results at chapter pace. Here each result is derived one index at a time, then written as a matrix, then matched to the line of code, then checked twice. The lesson quotes every line it owns. A test proves that no line is skipped.

Every transcript is produced by a named item of `part9.py`. This command lists the items:

**[run here]**

```bash
OMP_NUM_THREADS=4 .venv/bin/python code/transformer_lbl/part9.py --list
```

Each transcript in this lesson was printed on the CPU laptop of this program on 2026-12-08 (Python 3.13, NumPy 2.5.4, PyTorch 2.15.0 CPU build, float64). The author's copies are in `runs/transformer_lbl_20261208/part9/`.

The repaired transcripts and checks are in `runs/transformer_lbl_20261208/part9/outside_review_20261208/`. Displayed decimal values are rounded to the shown digits. Calculations use the full arrays; `≈` marks a rounded arithmetic step.

## Reading route

- 9.1 The tiny model and the notation
- 9.2 What part 8 established (a short repeat)
- 9.3 The gradient through a sum: the residual connection
- 9.4 LayerNorm forward, line by line
- 9.5 LayerNorm backward: the derivation in four stages
- 9.6 Softmax: the Jacobian and the vector-Jacobian product
- 9.7 The causal mask and the attention forward pass
- 9.8 Attention backward: five formulas, indices first
- 9.9 What the causal mask does in the backward pass
- 9.10 Split and merge heads: permutations
- 9.11 Multi-head self-attention: three paths add
- 9.12 The pre-LN block
- 9.13 The whole model: backward is forward in reverse
- 9.14 Gradient checking: the central difference and its error
- 9.15 The code of the gradient check
- 9.16 The check suite, run for real
- 9.17 The numbers that matter

---

### 🧠 Think: the question behind this lesson

How do you know that a hand-written backward pass is right? Autograd automates the chain rule for the computation that ran, using each operation's backward rule. It does not check that this is the function you intended. Its results also depend on floating-point arithmetic and the rules chosen at points without a derivative, such as ReLU at zero. A hand-written backward pass is a set of formulas that a person derived, and a person makes errors. [Ba, Kiros and Hinton (2016)](../paper/explainers/ba_layer_normalization_1607.06450.md) introduced layer normalisation, where every output of a row depends on every input of that row; a derivation that follows only the direct path gives a wrong gradient that still looks plausible. [He, Zhang, Ren and Sun (2015)](../paper/explainers/he_resnet_1512.03385.md) introduced the residual connection so that gradients reach the early layers of a deep network. Both ideas are in every Transformer block, and both change the backward pass.

The derivations establish the formulas under their stated assumptions. Finite differences and an independent autograd implementation check particular inputs; neither comparison proves correctness for every input.

The standard answer to the question is a gradient check: compare the formula with a difference quotient that uses a small step. The check has one free number, the step size. Does a smaller step always give a better check?

Write two predictions in your log before continuing. First: the power of ten of the step size that gives the smallest error for the tiny model of this lesson. Second: a direction — when the residual connections are removed from a stack of blocks, does the gradient at the bottom grow, shrink or stay the same as the stack gets deeper?

Prediction: ____ (write it in your log before continuing)

---

## 9.1 The tiny model and the notation

### The model

The file under study builds a **decoder-only Transformer**: token ids go in, and for each position the model outputs one score per vocabulary entry. This lesson uses one fixed small model, so that every tensor can be printed in full. Its sizes are the sizes of the section's shared configuration (`common.tiny_config()`), and its input is the decoder input of the shared batch (`common.tiny_batch()`).

Shape letters, used in every shape comment:

| Letter | We say | Meaning | Value here |
|---|---|---|---|
| B | "batch" | number of sequences processed together | 1 |
| T | "time" or "length" | number of positions in a sequence | 3 |
| D | "d model" | length of the vector that represents one position | 4 |
| H | "heads" | number of attention heads | 2 |
| Dk | "d k" | length of a query or key vector in one head, $D/H$ | 2 |
| V | "vocab" | number of token ids | 8 |

**[run here]**

```bash
OMP_NUM_THREADS=4 .venv/bin/python code/transformer_lbl/part9.py setup
```

<!-- t9:setup -->
```text
vocab V=8  d_model D=4  heads H=2  Dk=D/H=2  layers=1  d_ff=8  max_len=16
ids     = [[1, 6, 7]]   shape (1, 3)  (B=1, T=3)
targets = [[6, 7, 2]]   shape (1, 3)
loss = 1.900145   (ln V = ln 8 ≈ 2.079442)
parameter              shape    entries  max |gradient|
embed.W                (8, 4)        32  1.4031e+01
pe.W                   (16, 4)       64  1.4031e+01
blocks.0.ln1.gamma     (4,)           4  4.1672e-01
blocks.0.ln1.beta      (4,)           4  8.6087e-01
blocks.0.attn.wq.W     (4, 4)        16  1.5841e-01
blocks.0.attn.wq.b     (4,)           4  9.9794e-02
blocks.0.attn.wk.W     (4, 4)        16  1.7359e-01
blocks.0.attn.wk.b     (4,)           4  8.4026e-18
blocks.0.attn.wv.W     (4, 4)        16  1.0941e+00
blocks.0.attn.wv.b     (4,)           4  9.6382e-01
blocks.0.attn.wo.W     (4, 4)        16  6.0628e-01
blocks.0.attn.wo.b     (4,)           4  5.4706e-01
blocks.0.ln2.gamma     (4,)           4  2.0127e-01
blocks.0.ln2.beta      (4,)           4  1.4287e-01
blocks.0.ffn.w1.W      (4, 8)        32  5.4975e-01
blocks.0.ffn.w1.b      (8,)           8  1.2512e-01
blocks.0.ffn.w2.W      (8, 4)        32  3.5197e-01
blocks.0.ffn.w2.b      (4,)           4  4.8084e-01
ln_f.gamma             (4,)           4  3.8612e-01
ln_f.beta              (4,)           4  2.9740e-01
head.W                 (4, 8)        32  4.3026e-01
total parameters: 308
```

The loss is 1.900145. A model that knew nothing would give each of the 8 tokens probability $1/8$, and its loss would be $\ln 8 \approx 2.079442$. The seeded random model is close to that value, as expected.

The table lists 21 parameter arrays with 308 numbers in total. The backward pass must produce 308 gradient numbers, one per parameter. This lesson follows the gradient from the loss back to every one of them.

### The notation

- $L$ is the loss, one number. We say "the loss".
- For any array $X$, the symbol $dX$ means $\partial L/\partial X$: the array, of the same shape as $X$, whose entry $(i,j)$ says how fast $L$ changes when entry $(i,j)$ of $X$ changes. We say "d X" or "the gradient of the loss with respect to X". In code the name is `dX`, `dx`, `dy`, `dO` and so on.
- $\delta_{ij}$ is the **Kronecker delta**: 1 when $i=j$, 0 otherwise. We say "delta i j".
- $\sum_i$ means "add over every value of the index $i$".
- $A^\top$ is the transpose of $A$: rows and columns exchanged. We say "A transpose".
- $\odot$ is entry-by-entry multiplication. In NumPy it is `*`. The matrix product is `@`.
- **Upstream gradient** means the gradient that arrives at a module from the modules after it (nearer the loss). **Downstream** means toward the input.

> **Mental model.** The forward pass computes values from the input to the loss. The backward pass computes gradients from the loss to the input. Every module receives $dy$ for its output $y$ and must return $dx$ for its input $x$. Nothing else is needed.

## 9.2 What part 8 established

Three facts from [part 8](00_transformer_line_by_line_8_backward_pass_part_1.md) are used in every section below.

**The chain rule with several paths.** If $L$ depends on $y_1,\dots,y_n$ and each $y_i$ depends on $x_j$, then

$$\frac{\partial L}{\partial x_j}=\sum_{i}\frac{\partial L}{\partial y_i}\,\frac{\partial y_i}{\partial x_j}.$$

We say: "d L d x j equals the sum over i of d L d y i times d y i d x j". Each term is one path from $x_j$ to the loss. The paths **add**. This one sentence is the whole of backpropagation; the rest is bookkeeping.

**The Module contract.** Every component is a class with `forward(x)`, which returns $y$ and stores ("caches") what backward will need, and `backward(dy)`, which returns $dx$ and **adds** each parameter's gradient into `self.grads`. Adding, not assigning, is what makes a parameter that is used twice receive the sum of two gradients.

**The matrix-product rule.** For $Y = XW$: $dX = dY\,W^\top$ and $dW = X^\top dY$. Part 8 derives it with indices. A two-by-two reminder, including the "adds" behaviour:

**[run here]**

```bash
OMP_NUM_THREADS=4 .venv/bin/python code/transformer_lbl/part9.py contract
```

<!-- t9:contract -->
```text
W = [[ 0.0889 -0.0934]
     [ 0.4528  0.0742]]
x = [[1.0000 2.0000]]
y = x @ W + b = [[0.9946 0.0549]]
dy (given) = [[1.0000 0.0000]]
dx = dy @ W.T = [[0.0889 0.4528]]
grads['W'] = x.T @ dy = [[1.0000 0.0000]
                         [2.0000 0.0000]]
grads['W'] after a SECOND backward (it adds) = [[2.0000 0.0000]
                                                [4.0000 0.0000]]
```

## 9.3 The gradient through a sum: the residual connection

The residual connection has no class of its own in the file. It is the `x +` in two forward lines and the `dy +` in two backward lines of `Block` (section 9.12 quotes them). Its rule comes first, because the rest of the lesson uses it.

### The rule, for one number

Let $y = x + f(x)$. The input $x$ reaches $y$ by two paths. Path 1 is the copy: $y$ contains $x$ itself. Path 2 goes through $f$.

Apply the chain rule with two paths. Write $y = a + b$ with $a = x$ and $b = f(x)$:

$$\frac{dy}{dx}=\frac{\partial y}{\partial a}\frac{da}{dx}+\frac{\partial y}{\partial b}\frac{db}{dx}=1\cdot 1+1\cdot f'(x)=1+f'(x).$$

Each step has a reason. $\partial y/\partial a=1$ and $\partial y/\partial b=1$ because a sum changes by exactly as much as either of its terms. $da/dx=1$ because $a$ is a copy of $x$. $db/dx=f'(x)$ by the definition of $f'$.

Now multiply by the upstream gradient $dy=\partial L/\partial y$:

$$dx = dy\cdot 1 + dy\cdot f'(x).$$

In words: **a sum copies the upstream gradient to both branches, and where the two branches meet again at $x$, the two gradients add.** For arrays the same statement holds entry by entry: $dx = dy + f.\text{backward}(dy)$.

A check with $f(x)=x^2$ at $x=3$:

**[run here]**

```bash
OMP_NUM_THREADS=4 .venv/bin/python code/transformer_lbl/part9.py sum_rule
```

<!-- t9:sum_rule -->
```text
x = 3.0, f(x) = x^2 = 9.0, y = x + f(x) = 12.0
path 1 (the copy):   dy/dx = 1
path 2 (through f):  dy/dx = f'(x) = 2x = 6.0
sum of the paths:    1 + 6.0 = 7.0
finite difference:   7.000000000
PyTorch autograd:    7.000000000
if the two paths were NOT added (path 2 only): 6.0, wrong by exactly the copy's 1
cancellation with f(x) = -x: copy + branch = 0, autograd = 0.0
```

### Why this keeps gradients alive through depth

Stack $N$ blocks, each of the form $x_{\ell+1}=x_\ell+f_\ell(x_\ell)$. Apply the rule $N$ times:

$$dx_0 = dx_N + \big(\text{terms that pass through at least one } f_\ell\big).$$

The first term is the upstream gradient itself, **unchanged**, whatever the functions $f_\ell$ do. It is the product of the "1" from every block. If the blocks have no residual connection, $x_{\ell+1}=f_\ell(x_\ell)$, that term is absent, and the gradient at the bottom is a product of $N$ Jacobians. A product of many matrices can shrink toward zero or grow without bound.

The unchanged term does not guarantee a nonzero total. With $f(x)=-x$, the output is $x-x=0$ and the two slopes cancel: $1+(-1)=0$. The `sum_rule` transcript checks this case too. A residual connection supplies a direct path; the other paths can cancel its contribution.

This is the argument He, Zhang, Ren and Sun made for identity skip connections: with them, "the forward and backward signals can be directly propagated from one block to any other block" (He et al., 2016, *Identity Mappings in Deep Residual Networks*, abstract). The paper under study uses the connection around each sub-layer: "We employ a residual connection [11] around each of the two sub-layers, followed by layer normalization [1]" (Vaswani et al., 2017, §3.1).

**Measured.** The item below stacks the file's own `Block` class 1 to 32 times, sends a random upstream gradient into the top, and measures the size of the gradient that arrives at the bottom. The second column uses the same blocks with the `x +` and `dy +` removed (the class `NoResidualBlock` in `part9.py`). The size of an array is its **norm**: the square root of the sum of its squared entries.

**[run here]**

```bash
OMP_NUM_THREADS=4 .venv/bin/python code/transformer_lbl/part9.py depth
```

<!-- t9:depth -->
```text
ratio = ||gradient at the input of block 1|| / ||gradient at the output of the last block||
D=16, H=2, d_ff=32, B=2, T=6; five seeds per cell: smallest / median / largest
depth  with residual (Block)              residual removed                  
    1  1.42e+00 / 1.64e+00 / 1.91e+00     6.46e-01 / 1.10e+00 / 1.31e+00    
    2  2.10e+00 / 2.26e+00 / 2.44e+00     5.96e-01 / 9.74e-01 / 1.76e+00    
    4  2.08e+00 / 2.85e+00 / 4.04e+00     1.84e-01 / 8.22e-01 / 1.44e+00    
    8  3.42e+00 / 4.16e+00 / 4.42e+00     4.04e-02 / 1.19e-01 / 7.87e-01    
   16  2.77e+00 / 4.20e+00 / 5.77e+00     8.88e-03 / 4.31e-01 / 5.49e+00    
   32  5.90e+00 / 8.79e+00 / 1.71e+01     1.96e-05 / 3.84e-03 / 2.70e-02    
```

Read the table by rows. With the residual connection the ratio stays between 1.42 and 17.1 for every depth and every seed: the gradient at the bottom is never smaller than the gradient at the top, and at depth 32 it is at most 17 times larger. Each block adds its branch's gradient to the copy; in this measurement the sum is larger than the copy alone, so the ratio is above 1. With the connection removed the ratio at depth 32 lies between 0.0000196 and 0.027: the gradient lost between 1.5 and 4.7 orders of magnitude, and at depth 16 the five seeds disagree by a factor of 600. The measurement shows two things: the removed connection makes the gradient small on average and unpredictable from seed to seed.

What this does not show: that a 32-block stack without residuals cannot be trained at all, or what happens with other initialisations. It is a measurement at initialisation for one width and five seeds.

**Check yourself.** For $y = x + 3x$ and upstream gradient $dy = 2$, what is $dx$? *(Path 1 gives $2\cdot1=2$. Path 2 gives $2\cdot3=6$. They add: $dx=8$. Check: $y=4x$, so $dy/dx=4$ and $dx=2\cdot4=8$.)*

## 9.4 LayerNorm forward, line by line

<!-- lbl:code/09_transformer_numpy_backprop.py:172-176 -->
```python
# =============================================================================
# 15.5 (e) LayerNorm
# =============================================================================


```

Lines 172 to 174 are a comment banner. A line that starts with `#` is ignored by Python. The banner says which section of Chapter 15 the code belongs to. Lines 175 and 176 are blank: the Python style guide separates top-level definitions with two blank lines.

<!-- lbl:code/09_transformer_numpy_backprop.py:177-183 -->
```python
class LayerNorm(Module):
    def __init__(self, d, eps=1e-5):
        super().__init__()
        self.add_param("gamma", np.ones(d))
        self.add_param("beta", np.zeros(d))
        self.eps = eps

```

**Say it aloud.** "Class LayerNorm, a subclass of Module. Its constructor takes d and eps, with eps defaulting to ten to the minus five. Call the parent constructor. Add a parameter named gamma, a vector of d ones. Add a parameter named beta, a vector of d zeros. Store eps."

**What each name holds.** `d` is $D$, the length of the last axis (4 in the tiny model). `gamma` ($\gamma$, "the gain") has shape `(D,)` and starts at 1. `beta` ($\beta$, "the bias") has shape `(D,)` and starts at 0. `eps` ($\epsilon$) is a small positive number that keeps the division safe when a row has zero variance. `add_param` (part 8) stores the array in `self.params` and creates a zero array of the same shape in `self.grads`.

**Why 1 and 0.** With $\gamma=1$ and $\beta=0$ the layer outputs the normalised row unchanged. Training updates the two vectors using their loss gradients. Whether a finite update lowers the loss depends on the optimizer and step size.

**Why the line `super().__init__()` is there.** It runs `Module.__init__`, which creates the empty dictionaries `self.params` and `self.grads`. Without it, `add_param` fails with `AttributeError: 'LayerNorm' object has no attribute 'params'`.

<!-- lbl:code/09_transformer_numpy_backprop.py:184-186 -->
```python
    def forward(self, x):                                   # x (..., D)
        mu = x.mean(axis=-1, keepdims=True)                 # (..., 1)
        var = x.var(axis=-1, keepdims=True)                 # (..., 1)  biased (1/d)
```

**Say it aloud.** "Define forward of x. mu is the mean of x along the last axis, keeping the axis. var is the variance of x along the last axis, keeping the axis."

**The mathematics.** For one row $x=(x_1,\dots,x_D)$:

$$\mu=\frac1D\sum_{i=1}^{D}x_i,\qquad v=\frac1D\sum_{i=1}^{D}(x_i-\mu)^2 .$$

$\mu$ ("mu") is the mean of the row. $v$ is the variance: the mean of the squared distances from the mean. The divisor is $D$, not $D-1$. The comment says "biased (1/d)" for that reason. NumPy's `var` divides by $N-\text{ddof}$ and "By default ddof is zero" **[from docs]** ([numpy.var](https://numpy.org/doc/stable/reference/generated/numpy.var.html)). PyTorch's layer normalisation makes the same choice: "The variance is calculated via the biased estimator" **[from docs]** ([torch.nn.LayerNorm](https://docs.pytorch.org/docs/stable/generated/torch.nn.LayerNorm.html)).

**The mechanics: `axis=-1` and `keepdims=True`.** `axis=-1` means "the last axis": one mean per row, for an input of any number of leading axes. `keepdims=True` leaves the reduced axis in place with length one: "the axes which are reduced are left in the result as dimensions with size one. With this option, the result will broadcast correctly against the input array" **[from docs]** ([numpy.mean](https://numpy.org/doc/stable/reference/generated/numpy.mean.html)). **Broadcasting** is NumPy's rule for combining arrays of different shapes: shapes are compared from the right, and "Two dimensions are compatible when they are equal, or one of them is 1" **[from docs]** ([Broadcasting](https://numpy.org/doc/stable/user/basics.broadcasting.html)). A three-element example, including the error that the missing `keepdims` produces:

<!-- py9:keepdims -->
```python
import numpy as np

x = np.array([[1.0, 2.0, 6.0],
              [0.0, 4.0, 8.0]])            # (2, 3): two rows
mu_keep = x.mean(axis=-1, keepdims=True)   # (2, 1)
mu_flat = x.mean(axis=-1)                  # (2,)
print(mu_keep.shape, mu_flat.shape)
print(x - mu_keep)                         # (2, 3) - (2, 1): each row minus its own mean
try:
    print(x - mu_flat)                     # (2, 3) - (2,): 3 against 2 do not match
except ValueError as e:
    print("ValueError:", str(e).rstrip())

x = np.arange(9.0).reshape(3, 3)          # square input: the wrong axis still fits
print("square input, flat means:\n", x - x.mean(axis=-1))
print("square input, kept axis:\n", x - x.mean(axis=-1, keepdims=True))
```

Output **[run here]**:

<!-- py9out:keepdims -->
```text
(2, 1) (2,)
[[-2. -1.  3.]
 [-4.  0.  4.]]
ValueError: operands could not be broadcast together with shapes (2,3) (2,)
square input, flat means:
 [[-1. -3. -5.]
 [ 2.  0. -2.]
 [ 5.  3.  1.]]
square input, kept axis:
 [[-1.  0.  1.]
 [-1.  0.  1.]
 [-1.  0.  1.]]
```

For a square input no error is raised. The flat mean subtracts $\mu_j$ from entry $(i,j)$ instead of that row's mean $\mu_i$. An entry is wrong only when those means differ. The diagonal entries agree in the printed example. If every row has the same mean, every entry agrees despite the faulty shape handling.

<!-- lbl:code/09_transformer_numpy_backprop.py:187-190 -->
```python
        self.rstd = 1.0 / np.sqrt(var + self.eps)           # (..., 1)  1/sigma
        self.xhat = (x - mu) * self.rstd                    # (..., D)  normalized
        return self.params["gamma"] * self.xhat + self.params["beta"]

```

**Say it aloud.** "self dot r-s-t-d is one over the square root of var plus eps. self dot x-hat is x minus mu, times r-s-t-d. Return gamma times x-hat plus beta."

**The mathematics.**

$$\sigma=\sqrt{v+\epsilon},\qquad r=\frac1\sigma,\qquad \hat x_i=(x_i-\mu)\,r,\qquad y_i=\gamma_i\hat x_i+\beta_i .$$

$\sigma$ ("sigma") is the standard deviation of the row, made safe by $\epsilon$. `rstd` means "reciprocal standard deviation", $r=1/\sigma$. $\hat x$ ("x hat") is the normalised row: mean 0 and, when $\epsilon$ is negligible, variance 1. This is the formula of the layer normalisation paper, which computes "the mean and variance used for normalization from all of the summed inputs to the neurons in a layer on a single training case" (Ba, Kiros and Hinton, 2016, abstract).

**What is cached, and why.** The two names with `self.` in front, `self.rstd` (shape `(..., 1)`, one number per row) and `self.xhat` (shape of `x`), survive after `forward` returns. They are the only two arrays that `backward` needs; section 9.5 shows why. `mu` and `var` are local names and are discarded.

**One row by hand.** Take $x=(1,3,3,9)$, $\gamma=(2,1,1,0.5)$, $\beta=(0,0,1,0)$. These numbers were chosen so that $\mu=4$ and $v=9$, which makes $\sigma=3$ when $\epsilon=0$.

**[run here]**

```bash
OMP_NUM_THREADS=4 .venv/bin/python code/transformer_lbl/part9.py ln_forward
```

<!-- t9:ln_forward -->
```text
x     = [1.0, 3.0, 3.0, 9.0]   (one row, D = 4)
mu    = (1 + 3 + 3 + 9)/4 = 16/4 = 4.0000        shape (1, 1)
x - mu = [-3.0, -1.0, -1.0, 5.0]
var   = ((-3)^2 + (-1)^2 + (-1)^2 + 5^2)/4 = (9 + 1 + 1 + 25)/4 = 9.0000   shape (1, 1)
-- eps = 0
rstd  = 1/sqrt(9 + 0) ≈ 0.3333333333
xhat  = [-1.000000 -0.333333 -0.333333  1.666667]
y     = gamma*xhat + beta = [-2.000000 -0.333333  0.666667  0.833333]   with gamma=[2.0, 1.0, 1.0, 0.5], beta=[0.0, 0.0, 1.0, 0.0]
-- eps = 1e-05
rstd  = 1/sqrt(9 + 1e-05) ≈ 0.3333331481
xhat  = [-0.999999 -0.333333 -0.333333  1.666666]
y     = gamma*xhat + beta = [-1.999999 -0.333333  0.666667  0.833333]   with gamma=[2.0, 1.0, 1.0, 0.5], beta=[0.0, 0.0, 1.0, 0.0]
mean(xhat) = 0.0e+00   mean(xhat^2) = 0.99999889
np.var default divides by N:  np.var(x) = 9.0000;  ddof=1 divides by N-1: 12.0000
without keepdims the shape is (1,); with keepdims it is (1, 1)
```

With $\epsilon=0$: $\hat x=(-3,-1,-1,5)/3=(-1,-1/3,-1/3,5/3)\approx(-1,-0.3333,-0.3333,1.6667)$. Then $y=(-2,-1/3,2/3,5/6)\approx(-2,-0.3333,0.6667,0.8333)$. These displays keep four decimal places. With the file's $\epsilon=10^{-5}$, $r\approx0.3333331481$ instead of $1/3\approx0.3333333333$, shown to ten decimal places.

**Why `eps` is there.** A row whose entries are all equal has $v=0$. Without $\epsilon$ the code would compute $1/\sqrt0$, which is infinite. The tiny model shows a milder form of the same effect in section 9.5: a row with a small spread has a large $1/\sigma$, and its gradient is multiplied by that number.

**Check yourself.** Normalise $x=(2,4)$ with $\epsilon=0$. *($\mu=3$, $v=((−1)^2+1^2)/2=1$, $\sigma=1$, $\hat x=(-1,1)$. Every two-element row with different entries normalises to $(-1,1)$ or $(1,-1)$.)*

## 9.5 LayerNorm backward: the derivation in four stages

This is the hardest algebra in the model. The difficulty has one cause: **every output of a row depends on every input of that row**, because the mean and the standard deviation are computed from all of them. Change $x_1$ and $\hat x_2$ moves, although $x_2$ did not change.

> **How to think.** An expert who must write a backward pass asks four questions, in this order. (1) What are the inputs and parameters of the forward computation, and what is the output? (2) For one input entry, which output entries does it reach, and by which routes? (3) What is the slope of each single step on each route? (4) Which forward values do those slopes need, so that forward must cache them? For LayerNorm the answer to (2) is "every output of the same row, by three routes", and the answer to (4) is "$\hat x$ and $1/\sigma$".

The plan is to split the forward computation into small named steps and to go back through them one at a time. The named steps, for one row:

$$m=\frac1D\sum_k x_k,\qquad c_i=x_i-m,\qquad v=\frac1D\sum_k c_k^2,\qquad r=(v+\epsilon)^{-1/2},\qquad \hat x_i=c_i\,r,\qquad y_i=\gamma_i\hat x_i+\beta_i .$$

$c$ is the **centred** row (mean removed). We are given $dy$ and we want $d\gamma$, $d\beta$ and $dx$.

### Stage 1: through the gain and the bias

$y_i=\gamma_i\hat x_i+\beta_i$. Only $y_i$ depends on $\gamma_i$, $\beta_i$ and $\hat x_i$, so each chain-rule sum has one term:

$$\frac{\partial L}{\partial\gamma_i}=dy_i\cdot\hat x_i,\qquad \frac{\partial L}{\partial\beta_i}=dy_i\cdot 1,\qquad g_i:=\frac{\partial L}{\partial\hat x_i}=dy_i\cdot\gamma_i .$$

The same $\gamma_i$ and $\beta_i$ are used by every row (every position of every sequence), so by the several-paths rule their gradients are **summed over rows**. $g$ is the name of the gradient that continues downward.

### Stage 2: through the division by the standard deviation

$\hat x_i=c_i\,r$. Treat $c$ and $r$ as two separate inputs for a moment.

*The direct path.* $\hat x_i$ depends on $c_i$ with slope $r$. This contributes $g_i\,r$ to $dc_i$.

*The path through $r$.* The single number $r$ multiplies **every** $c_i$, so it collects a gradient from every output:

$$dr=\sum_i g_i\,\frac{\partial\hat x_i}{\partial r}=\sum_i g_i\,c_i .$$

Next, $r=(v+\epsilon)^{-1/2}$. The **power rule** says that the derivative of $w^n$ with respect to $w$ is $n\,w^{n-1}$. Here $w=v+\epsilon$ and $n=-\tfrac12$, so $n-1=-\tfrac32$ and $\dfrac{dr}{dv}=-\tfrac12(v+\epsilon)^{-3/2}$. Now $(v+\epsilon)^{-3/2}=\big((v+\epsilon)^{-1/2}\big)^3=r^3$. So $\dfrac{dr}{dv}=-\tfrac12 r^3$, and

$$dv=dr\cdot\big(-\tfrac12 r^3\big).$$

Next, $v=\frac1D\sum_k c_k^2$, so $\dfrac{\partial v}{\partial c_k}=\dfrac{2c_k}{D}$, and the path through $r$ contributes $dv\cdot\dfrac{2c_k}{D}$ to $dc_k$.

Add the two contributions to $dc_k$ and substitute $dv=-\tfrac12r^3\,dr$ and $dr=\sum_ig_ic_i$. The second contribution is $-\tfrac12r^3\big(\sum_ig_ic_i\big)\cdot\dfrac{2c_k}{D}$; the $\tfrac12$ and the 2 cancel:

$$dc_k=g_k r-\frac{r^3 c_k}{D}\sum_i g_i c_i .$$

Now use $c = \hat x/r$ twice (once for $c_k$, once inside the sum): $r^3\,c_k\sum_i g_ic_i=r^3\cdot\dfrac{\hat x_k}{r}\cdot\dfrac1r\sum_i g_i\hat x_i=r\,\hat x_k\sum_i g_i\hat x_i$. Write $\operatorname{mean}(u)=\frac1D\sum_i u_i$. Then

$$dc_k=r\Big(g_k-\hat x_k\operatorname{mean}(g\odot\hat x)\Big).$$

This is the **first indirect path**: $x_j$ changes the standard deviation, and the standard deviation rescales every output.

### Stage 3: through the mean subtraction

$c_i=x_i-m$ with $m=\frac1D\sum_k x_k$. Again two paths lead from $x_j$ to the $c$'s.

*The direct path.* $c_j$ depends on $x_j$ with slope 1. This contributes $dc_j$.

*The path through $m$.* The single number $m$ is subtracted from **every** $c_i$, so $dm=\sum_i dc_i\cdot(-1)=-\sum_i dc_i$. And $m$ depends on $x_j$ with slope $1/D$. This contributes $-\frac1D\sum_i dc_i=-\operatorname{mean}(dc)$.

$$dx_j=dc_j-\operatorname{mean}(dc).$$

This is the **second indirect path**: $x_j$ changes the mean, and the mean shifts every output.

Compute $\operatorname{mean}(dc)$ from the stage-2 result. Take the mean over $k$ of each term of $dc_k=r\big(g_k-\hat x_k\operatorname{mean}(g\odot\hat x)\big)$. The factor $\operatorname{mean}(g\odot\hat x)$ is one number for the whole row, so it comes out of the mean over $k$: $\operatorname{mean}(dc)=r\big(\operatorname{mean}(g)-\operatorname{mean}(\hat x)\operatorname{mean}(g\odot\hat x)\big)$. The centred row $c$ has mean zero, and $\hat x=c\,r$ is $c$ times one number, so $\operatorname{mean}(\hat x)=0$ and $\operatorname{mean}(dc)=r\operatorname{mean}(g)$. Substitute both results into $dx_j=dc_j-\operatorname{mean}(dc)$.

### Stage 4: the result

$$\boxed{\,dx_j=r\Big(g_j-\operatorname{mean}(g)-\hat x_j\operatorname{mean}(g\odot\hat x)\Big),\qquad g=dy\odot\gamma\,}$$

We say: "d x equals one over sigma times: g, minus the mean of g, minus x-hat times the mean of g times x-hat." The three terms inside the bracket are the three paths: $g_j$ is the direct path, $-\operatorname{mean}(g)$ is the path through the mean, and $-\hat x_j\operatorname{mean}(g\odot\hat x)$ is the path through the standard deviation. This agrees with the boxed formula of Chapter 15 §15.5 and with the Jacobian of Chapter 8 §8.10.

### The four stages with numbers

Use the row of section 9.4 with upstream gradient $dy=(3,0,0,6)$ and $\epsilon=0$:

**[run here]**

```bash
OMP_NUM_THREADS=4 .venv/bin/python code/transformer_lbl/part9.py ln_stages
```

<!-- t9:ln_stages -->
```text
x = [1.0, 3.0, 3.0, 9.0]  gamma = [2.0, 1.0, 1.0, 0.5]  dy = [3.0, 0.0, 0.0, 6.0]  eps = 0
forward: m = 4, c = x - m = [-3.0, -1.0, -1.0, 5.0], v = 9, r = 1/sigma = 0.333333
         xhat = c*r = [-1.000000 -0.333333 -0.333333  1.666667]
STAGE 1  through the gain and bias
  g = dy*gamma = [3*2, 0*1, 0*1, 6*0.5] = [6.0, 0.0, 0.0, 3.0]
  dgamma = dy*xhat = [-3.000000 -0.000000 -0.000000 10.000000]     dbeta = dy = [3.0, 0.0, 0.0, 6.0]
STAGE 2  through the division by the standard deviation
  direct: dc = g*r = [2.000000 0.000000 0.000000 1.000000]
  dr = sum(g*c) = (6)(-3) + (0)(-1) + (0)(-1) + (3)(5) ≈ -3
  dv = -(1/2) r^3 dr ≈ -0.5 * 0.037037 * -3 ≈ 0.055556
  via sigma: dc = dv * 2c/D = [-0.083333 -0.027778 -0.027778  0.138889]
  dc (sum of the two) = [ 1.916667 -0.027778 -0.027778  1.138889]
STAGE 3  through the mean subtraction
  dm = -sum(dc) = -3.000000
  via mean: dx = dm/D for every j = [-0.750000 -0.750000 -0.750000 -0.750000]
  dx = dc + dm/D = [ 1.166667 -0.777778 -0.777778  0.388889]
COMPACT FORM  dx = r * (g - mean(g) - xhat*mean(g*xhat))
  mean(g) = 2.250000   mean(g*xhat) = -0.250000
  dx = [ 1.166667 -0.777778 -0.777778  0.388889]
  dx[0] ≈ 0.333333 * (6 - 2.25 - (-1.000000)(-0.25)) ≈ 1.166667
LayerNorm.backward(dy) = [ 1.166667 -0.777778 -0.777778  0.388889]
its grads['gamma'] = [-3.000000  0.000000  0.000000 10.000000]
its grads['beta']  = [3.000000 0.000000 0.000000 6.000000]
sum(dx) = -2.2e-16   dx . xhat = 9.0e-17
staged vs code: 2.2e-16   compact vs code: 0.0e+00
```

Follow one entry by hand. $g=(6,0,0,3)$, so $\operatorname{mean}(g)=9/4=2.25$. $g\odot\hat x=(-6,0,0,5)$, so $\operatorname{mean}(g\odot\hat x)=-1/4=-0.25$. Then $dx_1=\tfrac13\big(6-2.25-(-1)(-0.25)\big)=7/6\approx1.166667$, to six decimal places. The staged computation, the compact formula and the file's `backward` all print 1.166667.

Two properties of the result are visible in the last lines. The entries of $dx$ sum to zero: shifting every $x_j$ by the same amount does not change the output, so the gradient has no component in that direction. And with $\epsilon=0$, $dx\cdot\hat x=0$: scaling the row does not change the output either.

### The Jacobian, formed once to see it

The **Jacobian** of a function from $D$ numbers to $D$ numbers is the $D\times D$ table of all partial derivatives. Differentiating $\hat x_i=(x_i-m)r$ directly, with $\partial m/\partial x_j=1/D$ and $\partial r/\partial x_j=-r^2\hat x_j/D$, gives the table below. The second slope is the chain of stage 2: $\dfrac{\partial r}{\partial x_j}=\dfrac{dr}{dv}\cdot\dfrac{\partial v}{\partial x_j}=-\tfrac12r^3\cdot\dfrac{2c_j}{D}=-\dfrac{r^3c_j}{D}=-\dfrac{r^2\hat x_j}{D}$, using $c_j=\hat x_j/r$. ($\partial v/\partial x_j$ equals $\partial v/\partial c_j=2c_j/D$ because the extra route through the mean contributes $-\frac{1}{D}\sum_k 2c_k/D$, and the $c_k$ sum to zero.) The product rule (the derivative of $ab$ is $a'b+ab'$) on $(x_i-m)\,r$ then gives $(\delta_{ij}-\tfrac1D)\,r+(x_i-m)\big(-\tfrac{r^2\hat x_j}{D}\big)$, and $(x_i-m)\,r=\hat x_i$:

$$J_{ij}=\frac{\partial\hat x_i}{\partial x_j}=r\Big(\delta_{ij}-\frac1D-\frac{\hat x_i\hat x_j}{D}\Big),\qquad dx_j=\sum_i g_i J_{ij}\ \ \text{that is}\ \ dx=J^\top g.$$

The code never forms this table. The item below forms it for the example, multiplies, and compares:

**[run here]**

```bash
OMP_NUM_THREADS=4 .venv/bin/python code/transformer_lbl/part9.py ln_jacobian
```

<!-- t9:ln_jacobian -->
```text
J[i, j] = d xhat_i / d x_j = r*(delta_ij - 1/D - xhat_i*xhat_j/D)   (4 x 4)
[[ 0.166667 -0.111111 -0.111111  0.055556]
 [-0.111111  0.240741 -0.092593 -0.037037]
 [-0.111111 -0.092593  0.240741 -0.037037]
 [ 0.055556 -0.037037 -0.037037  0.018519]]
each column sums to [-0.000000 -0.000000 -0.000000  0.000000]
J^T g (Jacobian formed, then multiplied) = [ 1.166667 -0.777778 -0.777778  0.388889]
LayerNorm.backward(dy)  (no Jacobian)  = [ 1.166667 -0.777778 -0.777778  0.388889]
J versus a finite-difference Jacobian: max abs diff 2.0e-10
```

Every entry of the table is non-zero. That is the coupling: one input moves all four outputs. The table is symmetric ($J_{ij}=J_{ji}$), so here $J^\top g$ and $Jg$ are the same vector. Write the transpose anyway: for the softmax of 9.6 and for a general layer the rule is $dx=J^\top g$.

### The code

<!-- lbl:code/09_transformer_numpy_backprop.py:191-194 -->
```python
    def backward(self, dy):                                 # dy (..., D)
        xhat, rstd = self.xhat, self.rstd
        self.grads["gamma"] += (dy * xhat).reshape(-1, xhat.shape[-1]).sum(axis=0)
        self.grads["beta"] += dy.reshape(-1, xhat.shape[-1]).sum(axis=0)
```

**Say it aloud.** "Define backward of d y. Take x-hat and r-s-t-d from the cache. Add to the gradient of gamma: d y times x-hat, reshaped to two axes with the last one of length D, summed over axis zero. Add to the gradient of beta: d y, reshaped the same way, summed over axis zero."

**Which term each line implements.** Line 193 is $d\gamma_i=\sum_\text{rows}dy_i\hat x_i$ of stage 1. Line 194 is $d\beta_i=\sum_\text{rows}dy_i$. `xhat.shape[-1]` is $D$. `reshape(-1, D)` turns any shape `(..., D)` into `(N, D)` where $N$ is the number of rows; the `-1` means "compute this length for me", and "One shape dimension can be -1" **[from docs]** ([numpy.reshape](https://numpy.org/doc/stable/reference/generated/numpy.reshape.html)). `.sum(axis=0)` then adds the $N$ rows and leaves shape `(D,)`, the shape of `gamma`. In the tiny model `dy` has shape `(1, 3, 4)`, the reshape gives `(3, 4)`, and the sum gives `(4,)`.

**Why `+=`.** The contract of 9.2: gradients add into `self.grads`. If the line used `=`, a second call would overwrite the first.

<!-- lbl:code/09_transformer_numpy_backprop.py:195-201 -->
```python
        g = dy * self.params["gamma"]                       # (..., D)  d loss / d xhat
        # Compact form (derived in 15.5):
        #   dx = (1/sigma) * ( g - mean(g) - xhat * mean(g * xhat) )
        return rstd * (g - g.mean(axis=-1, keepdims=True)
                       - xhat * (g * xhat).mean(axis=-1, keepdims=True))


```

**Say it aloud.** "g is d y times gamma. Return r-s-t-d times the quantity: g, minus the mean of g over the last axis, minus x-hat times the mean of g times x-hat over the last axis."

**Which term each piece implements.**

| Code | Formula | Path |
|---|---|---|
| `g = dy * self.params["gamma"]` | $g=dy\odot\gamma$ | stage 1, through the gain |
| `g` (first term in the bracket) | $g_j$ | direct |
| `- g.mean(axis=-1, keepdims=True)` | $-\operatorname{mean}(g)$ | stage 3, through the mean |
| `- xhat * (g * xhat).mean(axis=-1, keepdims=True)` | $-\hat x_j\operatorname{mean}(g\odot\hat x)$ | stage 2, through the standard deviation |
| `rstd * ( ... )` | $r(\dots)$ | the common factor $1/\sigma$ |

Lines 196 and 197 are a comment that states the compact form. Line 199 continues line 198: an expression inside parentheses may run over several lines. Lines 200 and 201 are blank.

### The two checks

**[run here]**

```bash
OMP_NUM_THREADS=4 .venv/bin/python code/transformer_lbl/part9.py ln_checks
```

<!-- t9:ln_checks -->
```text
example row of 9.5 (eps = 1e-5, the file's default)
  dx      ours [ 1.166666 -0.777777 -0.777777  0.388889]
          vs finite differences: max abs diff 8.4e-11   vs autograd: max abs diff 1.7e-16
  dgamma  ours [-2.999998  0.000000  0.000000  9.999994]
          vs finite differences: max abs diff 2.8e-11   vs autograd: max abs diff 3.6e-15
  dbeta   ours [3.000000 0.000000 0.000000 6.000000]
          vs finite differences: max abs diff 6.4e-11   vs autograd: max abs diff 0.0e+00
the tiny model's first LayerNorm (blocks.0.ln1), all three rows
  x0 (its input) = [[-0.0695  0.0902  0.1519  0.1302]
                    [ 0.0250 -0.0036  0.0040  0.0572]
                    [-0.1717  0.1734  0.0336  0.0572]]
  1/sigma per row = [11.5263 42.1250  8.0421]
  upstream d_ln1_out = [[-0.0383  0.2502  0.3505  0.1646]
                        [-0.1653  0.4511  0.5250  0.0501]
                        [-0.0028  0.0013 -0.0147 -0.0076]]
  branch1 = ln1.backward(d_ln1_out) = [[ -0.0425   0.5394   0.6372  -1.1341]
                                       [-14.5366   1.5513   7.3002   5.6850]
                                       [  0.0336   0.0519  -0.0708  -0.0147]]
  staged derivation vs LayerNorm.backward: max abs diff 1.8e-15
  row sums of branch1: [-0.000000000000  0.000000000000 -0.000000000000]
```

The upper half checks the example row three ways: the file's backward, a central finite difference (section 9.14 derives it) and PyTorch autograd through `torch.nn.functional.layer_norm`. The disagreement with finite differences is about $10^{-10}$ and with autograd about $10^{-15}$.

The lower half shows the first LayerNorm of the tiny model. Look at row 1 of its input: the four entries lie between $-0.0036$ and $0.0572$, so the row has a small spread and $1/\sigma=42.125$. The upstream gradient of that row has entries of about 0.5; the gradient that leaves has an entry of $-14.5366$. LayerNorm divides by $\sigma$ in the forward pass, so it multiplies by $1/\sigma$ in the backward pass. This is why the largest parameter gradients in the table of 9.1 belong to `embed.W` and `pe.W`: they sit below a LayerNorm whose input rows are small.

### Common mistakes, produced for real

**[run here]**

```bash
OMP_NUM_THREADS=4 .venv/bin/python code/transformer_lbl/part9.py ln_mistakes
```

<!-- t9:ln_mistakes -->
```text
backward formula                                   dx                                           rel err vs finite differences
correct: r*(g - mean(g) - xhat*mean(g*xhat))       [ 1.1667 -0.7778 -0.7778  0.3889]            0.00e+00
direct path only: r*g                              [2.0000 0.0000 0.0000 1.0000]                1.00e+00
mean path forgotten: r*(g - xhat*mean(g*xhat))     [ 1.9167 -0.0278 -0.0278  1.1389]            9.31e-01
sigma path forgotten: r*(g - mean(g))              [ 1.2500 -0.7500 -0.7500  0.2500]            2.17e-01
gamma forgotten (g = dy)                           [ 0.8333 -0.5556 -0.5556  0.2778]            1.67e-01
correct formula, stale cache (no fresh forward)    [ 1.1667 -0.7778 -0.7778  0.3889]            1.37e-06
```

"Direct path only" is the formula a reader writes when treating $\mu$ and $\sigma$ as constants. It is wrong in every entry. The last row is a different kind of mistake: the formula is right, but `backward` used a cache left by a forward pass on slightly different numbers. The relative error of $1.37\cdot10^{-6}$ is small enough to overlook and large enough to fail a careful check. The rule: call `forward` on the exact input immediately before `backward`.

**Check yourself.** Use $\epsilon=0$ in this exercise, rather than the class default. For $x=(2,4)$, we have $D=2$, $\hat x=(-1,1)$ and $r=1$. With $\gamma=(1,1)$ and $dy=(1,0)$, compute $dx$. *($g=(1,0)$, $\operatorname{mean}(g)=0.5$, $g\odot\hat x=(-1,0)$ with mean $-0.5$. $dx_1=1-0.5-(-1)(-0.5)=0$, $dx_2=0-0.5-(1)(-0.5)=0$. With $\epsilon=0$, a two-element row with unequal entries normalises to $\pm(1,-1)$, so sufficiently small changes that keep their order leave the output fixed. With positive $\epsilon$, the normalised row still depends on the distance between the entries; this exact-zero conclusion does not hold.)*

## 9.6 Softmax: the Jacobian and the vector-Jacobian product

<!-- lbl:code/09_transformer_numpy_backprop.py:202-206 -->
```python
# =============================================================================
# 15.6 (f) Softmax (row-wise over the last axis)
# =============================================================================


```

A comment banner and two blank lines, as before.

<!-- lbl:code/09_transformer_numpy_backprop.py:207-213 -->
```python
class Softmax(Module):
    def forward(self, s):                                   # s (..., n)
        s = s - s.max(axis=-1, keepdims=True)               # shift invariance (Ch. 2.9)
        e = np.exp(s)
        self.p = e / e.sum(axis=-1, keepdims=True)
        return self.p

```

**Say it aloud.** "Class Softmax. Forward of s: subtract from s its maximum along the last axis. e is the exponential of s. self dot p is e divided by its sum along the last axis. Return self dot p."

**The mathematics.** For one row of scores $z=(z_1,\dots,z_n)$ (the code calls it `s`):

$$p_i=\frac{e^{z_i}}{Z},\qquad Z=\sum_{k=1}^{n}e^{z_k}.$$

Every $p_i$ is positive and the $p_i$ sum to 1. The class has no `__init__` of its own and no parameters, so Python uses `Module.__init__`.

**Why line 209 is there.** Subtracting the same number $m$ from every score does not change the result: $e^{z_i-m}/\sum_k e^{z_k-m}=e^{-m}e^{z_i}/(e^{-m}\sum_k e^{z_k})=p_i$. With $m=\max z$ the largest exponent is $e^0=1$, so `np.exp` cannot overflow. Line 209 rebinds the local name `s`; the caller's array is not modified, because `s - ...` creates a new array.

**[run here]**

```bash
OMP_NUM_THREADS=4 .venv/bin/python code/transformer_lbl/part9.py softmax_forward
```

<!-- t9:softmax_forward -->
```text
z = [2.0, 1.0, 0.0]
line 209  z - max(z) = [0.0, -1.0, -2.0]
line 210  exp        = [1.000000 0.367879 0.135335]
line 211  sum = 1.503215;  p = exp/sum = [0.665241 0.244728 0.090031]
Softmax().forward(z)  = [0.665241 0.244728 0.090031]  sum = 1.000000
without line 209, z = [1000, 1001, 1002]:
  np.exp(z) = [inf inf inf]  -> p = [nan nan nan]
  RuntimeWarning: invalid value encountered in divide
  RuntimeWarning: overflow encountered in exp
  with line 209: [0.090031 0.244728 0.665241]
```

By hand for $z=(2,1,0)$: $e^{0}=1$, $e^{-1}\approx0.367879$, $e^{-2}\approx0.135335$; the full-precision sum is approximately $1.503215$. Dividing by that sum gives $p\approx(0.665241,0.244728,0.090031)$, to six decimal places. Compute with the unrounded exponentials to reproduce the last digit. Without line 209 the scores $(1000,1001,1002)$ overflow to infinity, and infinity divided by infinity is `nan` ("not a number"), with the two warnings shown.

<!-- lbl:code/09_transformer_numpy_backprop.py:214-219 -->
```python
    def backward(self, dp):                                 # dp (..., n)
        p = self.p
        # VJP of Chapter 8.3:  ds = p * (dp - sum(dp * p))   per row
        return p * (dp - (dp * p).sum(axis=-1, keepdims=True))


```

**Say it aloud.** "Backward of d p: take p from the cache. Return p times the quantity d p minus the sum of d p times p along the last axis, keeping the axis."

One line of code. The rest of this section derives it.

### The Jacobian from the quotient rule

The **quotient rule**: for $q=u/w$, $\ q'=\dfrac{u'w-uw'}{w^2}$.

Here $u=e^{z_i}$ and $w=Z$, and we differentiate with respect to $z_j$.

- $\dfrac{\partial u}{\partial z_j}=\delta_{ij}e^{z_i}$: the numerator contains $z_j$ only when $i=j$, and the derivative of $e^{z}$ is $e^{z}$.
- $\dfrac{\partial Z}{\partial z_j}=e^{z_j}$: of all the terms of the sum, only $e^{z_j}$ contains $z_j$.

Substitute:

$$\frac{\partial p_i}{\partial z_j}=\frac{\delta_{ij}e^{z_i}\,Z-e^{z_i}\,e^{z_j}}{Z^2}=\delta_{ij}\frac{e^{z_i}}{Z}-\frac{e^{z_i}}{Z}\cdot\frac{e^{z_j}}{Z}=\delta_{ij}p_i-p_ip_j=p_i(\delta_{ij}-p_j).$$

We say: "d p i d z j equals p i times, delta i j minus p j." Two cases:

- $i=j$: $\ \partial p_i/\partial z_i=p_i(1-p_i)$, positive. Raising a score raises its own probability.
- $i\ne j$: $\ \partial p_i/\partial z_j=-p_ip_j$, negative. Raising a score lowers every other probability.

As a table, $J_{ij}=p_i\delta_{ij}-p_ip_j$. The first part is the matrix with $p$ on its diagonal, $\operatorname{diag}(p)$. The second part is the matrix whose entry $(i,j)$ is $p_ip_j$, the **outer product** $pp^\top$:

$$J=\operatorname{diag}(p)-pp^\top .$$

### The vector-Jacobian product

Backward needs $dz_j=\sum_i dp_i\,\dfrac{\partial p_i}{\partial z_j}$ for a given upstream gradient $g=dp$. This is a **vector-Jacobian product** (VJP). With column vectors the rule is $dz=J^\top g$, as in 9.5. Transpose both sides to write the same rule with row vectors: $dz^\top=g^\top J$. We say "g transpose times J". NumPy's one-dimensional arrays do not distinguish row from column orientation; the indices fix the meaning. Substitute the Jacobian and split the sum:

$$dz_j=\sum_i g_i\,p_i(\delta_{ij}-p_j)=\underbrace{\sum_i g_ip_i\delta_{ij}}_{=\,g_jp_j}-p_j\sum_i g_ip_i=p_j\Big(g_j-\sum_i g_ip_i\Big).$$

The first sum keeps only the term $i=j$, because $\delta_{ij}$ is zero for every other $i$. The result is line 217: `p * (dp - (dp * p).sum(axis=-1, keepdims=True))`. The sum $\sum_ig_ip_i$ is one number per row. The $n\times n$ table $J$ never exists in memory. PyTorch's engine works the same way: "torch.autograd is an engine for computing vector-Jacobian product" **[from docs]** ([A Gentle Introduction to torch.autograd](https://docs.pytorch.org/tutorials/beginner/blitz/autograd_tutorial.html)).

### Both ways on three elements

**[run here]**

```bash
OMP_NUM_THREADS=4 .venv/bin/python code/transformer_lbl/part9.py softmax3
```

<!-- t9:softmax3 -->
```text
z = [2.0000 1.0000 0.0000]
p = softmax(z) = [0.665241 0.244728 0.090031]
J = diag(p) - p p^T      J[i, j] = dp_i/dz_j = p_i*(delta_ij - p_j)
[[ 0.222695 -0.162803 -0.059892]
 [-0.162803  0.184836 -0.022033]
 [-0.059892 -0.022033  0.081925]]
  J[0,0] = p0*(1 - p0) ≈ 0.665241*0.334759 ≈ 0.222695
  J[0,1] = -p0*p1      ≈ -0.665241*0.244728 ≈ -0.162803
  row sums: [0.000000 0.000000 0.000000]  column sums: [0.000000 0.000000 0.000000]
g = dL/dp (given) = [ 1.0000  0.0000 -1.0000]
METHOD 1  form the Jacobian (9 numbers), then dz = J^T g
  dz[0] = (1.000000)(0.222695) + (0.000000)(-0.162803) + (-1.000000)(-0.059892) ≈ 0.282587
  dz[1] = (1.000000)(-0.162803) + (0.000000)(0.184836) + (-1.000000)(-0.022033) ≈ -0.140770
  dz[2] = (1.000000)(-0.059892) + (0.000000)(-0.022033) + (-1.000000)(0.081925) ≈ -0.141817
METHOD 2  the code: dz = p*(g - sum(g*p))   (6 multiplies, 3 subtractions, 1 sum)
  sum(g*p) = (1.000000)(0.665241) + (0.000000)(0.244728) + (-1.000000)(0.090031) ≈ 0.575210
  dz[0] ≈ 0.665241*(1 - (0.575210)) ≈ 0.282587
  dz[1] ≈ 0.244728*(0 - (0.575210)) ≈ -0.140770
  dz[2] ≈ 0.090031*(-1 - (0.575210)) ≈ -0.141817
Softmax().backward(g) = [ 0.282587 -0.140770 -0.141817]
method 1 vs method 2: max abs diff 0.0e+00    sum(dz) = 2.8e-17
vs finite differences: max abs diff 8.7e-12   vs autograd: max abs diff 2.8e-17
J vs finite-difference Jacobian: max abs diff 6.3e-11
cost for a row of n = 512 keys: Jacobian 262,144 numbers; the code's formula 1,024 multiplies, 512 subtractions and one sum (511 additions)
```

Method 1 forms nine numbers and multiplies. Method 2 is the code. Both give $dz\approx(0.282587,-0.140770,-0.141817)$, to six decimal places, and their computed difference is exactly zero in this run. In exact arithmetic the entries of $dz$ sum to zero: $\sum_j p_j(g_j-g\cdot p)=g\cdot p-(g\cdot p)\sum_jp_j=0$. Floating-point sums can leave a small residual. Raising every score by the same amount changes nothing, so the exact gradient has no component in that direction. For a row of length $n$, `g*p` uses $n$ scalar multiplications and the outer `p*(...)` uses another $n$. The expression uses $2n$ multiplications, $n$ subtractions and one reduction containing $n-1$ additions. For 512 keys that is 1,024 multiplications, with no need to store the Jacobian's 262,144 entries. Work and storage grow linearly with the row length.

The same comparison in six lines that you can type and change:

<!-- py9:vjp -->
```python
import numpy as np

z = np.array([2.0, 1.0, 0.0])
g = np.array([1.0, 0.0, -1.0])             # upstream gradient dL/dp
p = np.exp(z - z.max()); p = p / p.sum()
J = np.diag(p) - np.outer(p, p)            # (3, 3): never built by the real code
print("J^T g           :", J.T @ g)
print("p*(g - sum(g*p)):", p * (g - (g * p).sum()))
```

Output **[run here]**:

<!-- py9out:vjp -->
```text
J^T g           : [ 0.28258745 -0.14077036 -0.14181709]
p*(g - sum(g*p)): [ 0.28258745 -0.14077036 -0.14181709]
```

### Common mistakes, produced for real

**[run here]**

```bash
OMP_NUM_THREADS=4 .venv/bin/python code/transformer_lbl/part9.py softmax_mistake
```

<!-- t9:softmax_mistake -->
```text
formula                                dz                                 rel err vs finite differences
p*(g - sum(g*p))   (the code)          [ 0.282587 -0.140770 -0.141817]    0.00e+00
p*g                (no sum term)       [ 0.665241  0.000000 -0.090031]    1.00e+00
p*(1-p)*g          (diagonal only)     [ 0.222695  0.000000 -0.081925]    1.00e+00
nearly saturated finite scores: z = [40.0, 0.0, 0.0]
  p = [1.0000000000e+00 4.2483542553e-18 4.2483542553e-18], dz = [0.0000000000e+00 -4.2483542553e-18 -8.4967085106e-18]
one allowed key: z = [40.0, -inf, -inf]
  p = [1.0000000000e+00 0.0000000000e+00 0.0000000000e+00], dz = [0.0000000000e+00 -0.0000000000e+00 -0.0000000000e+00]
```

`p*g` forgets the second term, and `p*(1-p)*g` keeps only the diagonal of the Jacobian. Both have relative error 1 against the finite difference. The finite scores $(40,0,0)$ show **near saturation**: one probability rounds to 1, but the other probabilities and two returned gradient entries are tiny and nonzero. Scientific notation makes them visible. This differs from the masked row with one allowed key: its probabilities are exactly $(1,0,0)$ and its Jacobian is exactly zero. Section 9.9 uses that exact case.

**Check yourself.** For $p=(0.5,0.5)$ and $g=(1,0)$, compute $dz$. *($g\cdot p=0.5$. $dz=(0.5(1-0.5),\ 0.5(0-0.5))=(0.25,-0.25)$. The entries sum to zero.)*

## 9.7 The causal mask and the attention forward pass

<!-- lbl:code/09_transformer_numpy_backprop.py:220-224 -->
```python
# =============================================================================
# 15.7 (g) Scaled dot-product attention with a causal mask
# =============================================================================


```

A comment banner and two blank lines.

<!-- lbl:code/09_transformer_numpy_backprop.py:225-229 -->
```python
def causal_mask(T):
    """(1, 1, T, T) boolean: True where query i may look at key j (j <= i)."""
    return np.tril(np.ones((T, T), dtype=bool))[None, None]


```

**Say it aloud.** "Define causal mask of T. Return the lower triangle of a T by T array of boolean ones, indexed with None, None."

**What it returns.** A boolean array of shape `(1, 1, T, T)`. Entry $(i,j)$ of the last two axes is `True` when query position $i$ may look at key position $j$, that is when $j\le i$. A position may look at itself and at earlier positions, never at later ones. That is what "causal" means here: the output at position $i$ depends only on inputs at positions up to $i$. The paper states the purpose: the decoder's self-attention is modified "to prevent positions from attending to subsequent positions" (Vaswani et al., 2017, §3.1).

**The mechanics.** `np.ones((T, T), dtype=bool)` is a $T\times T$ array of `True`. `np.tril` returns "a copy of an array with elements above the k-th diagonal zeroed" **[from docs]** ([numpy.tril](https://numpy.org/doc/stable/reference/generated/numpy.tril.html)); for booleans, zero is `False`. Indexing with `None` adds an axis of length one: "Each newaxis object in the selection tuple serves to expand the dimensions of the resulting selection by one unit-length dimension" and "newaxis is an alias for None" **[from docs]** ([Indexing on ndarrays](https://numpy.org/doc/stable/user/basics.indexing.html)). Two `None`s add two leading axes, which broadcast over the batch axis B and the head axis H.

**[run here]**

```bash
OMP_NUM_THREADS=4 .venv/bin/python code/transformer_lbl/part9.py mask_build
```

<!-- t9:mask_build -->
```text
np.ones((3, 3), dtype=bool):
[[ True  True  True]
 [ True  True  True]
 [ True  True  True]]
np.tril(...):   row i = query, column j = key; True where j <= i
[[ True False False]
 [ True  True False]
 [ True  True  True]]
causal_mask(3).shape = (1, 1, 3, 3)   (the two leading 1s broadcast over B and H)
tri[None, None].shape = (1, 1, 3, 3)   tri[None].shape = (1, 3, 3)
np.where(mask, S, -np.inf) on S = [[0,1,2],[3,4,5],[6,7,8]]:
[[  0. -inf -inf]
 [  3.   4. -inf]
 [  6.   7.   8.]]
np.exp(-np.inf) = 0.0
```

The last two parts of the transcript preview line 241: `np.where` keeps the score where the mask is `True` and writes $-\infty$ elsewhere, and $e^{-\infty}=0$.

<!-- lbl:code/09_transformer_numpy_backprop.py:230-236 -->
```python
class Attention(Module):
    """O = softmax(Q K^T / sqrt(d_k) [masked]) V.  No parameters."""

    def __init__(self):
        super().__init__()
        self.softmax = Softmax()

```

**Say it aloud.** "Class Attention, a Module. The docstring gives the formula. The constructor calls the parent constructor and creates one Softmax object."

**What each name holds.** The class has no parameters: the docstring says so, and `add_param` is never called. It owns one `Softmax` module, because backward will need the probabilities that this particular softmax call produced.

<!-- lbl:code/09_transformer_numpy_backprop.py:237-239 -->
```python
    def forward(self, Q, K, V, mask=None):                  # (B, H, T, Dk) x3
        dk = Q.shape[-1]
        S = Q @ K.swapaxes(-1, -2) / math.sqrt(dk)          # (B, H, T, T)
```

**Say it aloud.** "Forward of Q, K, V and an optional mask. d k is the last length of Q's shape. S is Q matrix-multiplied by K with its last two axes swapped, divided by the square root of d k."

**The mathematics.** This is Equation 1 of the paper, $\text{Attention}(Q,K,V)=\operatorname{softmax}\big(QK^\top/\sqrt{d_k}\big)V$ (Vaswani et al., 2017, §3.2.1). For one head, with $i$ the query position, $j$ the key position and $c$ the feature index:

$$S_{ij}=\frac{1}{\sqrt{d_k}}\sum_{c=1}^{d_k}Q_{ic}K_{jc}.$$

$S_{ij}$ is the **score**: the dot product of query $i$ with key $j$, scaled. The paper gives the reason for the scaling: for large $d_k$ "the dot products grow large in magnitude, pushing the softmax function into regions where it has extremely small gradients" (§3.2.1). Section 9.6 showed that region: a nearly saturated row has a tiny Jacobian. Finite scores need not give exactly zero gradients.

**The mechanics.** `Q.shape[-1]` is the length of the last axis, $D_k=2$. `K.swapaxes(-1, -2)` exchanges the last two axes ("Interchange two axes of an array" **[from docs]**, [numpy.swapaxes](https://numpy.org/doc/stable/reference/generated/numpy.swapaxes.html)): shape `(B, H, T, Dk)` becomes `(B, H, Dk, T)`. That is the transpose $K^\top$ of each head's matrix, with the batch and head axes left alone. `@` on arrays with more than two axes multiplies the matrices in the last two axes: the array "is treated as a stack of matrices residing in the last two indexes and broadcast accordingly" **[from docs]** ([numpy.matmul](https://numpy.org/doc/stable/reference/generated/numpy.matmul.html)). `math.sqrt` returns "the square root of x" **[from docs]** ([math.sqrt](https://docs.python.org/3/library/math.html#math.sqrt)).

<!-- lbl:code/09_transformer_numpy_backprop.py:240-242 -->
```python
        if mask is not None:
            S = np.where(mask, S, -np.inf)                  # forbidden looks -> -inf
        A = self.softmax.forward(S)                         # (B, H, T, T)  rows sum to 1
```

**Say it aloud.** "If a mask was given, S becomes: S where the mask is true, minus infinity elsewhere. A is the softmax of S."

**The mathematics.** $S_{ij}\leftarrow-\infty$ for forbidden pairs, then $A_{ij}=e^{S_{ij}}/\sum_k e^{S_{ik}}$, one softmax per row $i$. A forbidden pair gets $A_{ij}=e^{-\infty}/(\dots)=0$. The paper describes exactly this: "masking out (setting to −∞) all values in the input of the softmax which correspond to illegal connections" (§3.2.3). `np.where(condition, x, y)` gives "Where True, yield x, otherwise yield y" **[from docs]** ([numpy.where](https://numpy.org/doc/stable/reference/generated/numpy.where.html)). The mask has shape `(1, 1, T, T)` and `S` has shape `(B, H, T, T)`; broadcasting applies the same triangle to every sequence and every head.

<!-- lbl:code/09_transformer_numpy_backprop.py:243-245 -->
```python
        self.Q, self.K, self.V, self.A = Q, K, V, A
        return A @ V                                        # (B, H, T, Dv)

```

**Say it aloud.** "Cache Q, K, V and A on self. Return A matrix-multiplied by V."

**The mathematics.** $O_{ic}=\sum_j A_{ij}V_{jc}$: output row $i$ is a weighted average of the value rows, with the weights of row $i$ of $A$. Line 243 is a **tuple assignment**: four names on the left receive four values on the right. These four arrays are what backward needs.

### The forward pass with the tiny model's numbers

**[run here]**

```bash
OMP_NUM_THREADS=4 .venv/bin/python code/transformer_lbl/part9.py attn_forward
```

<!-- t9:attn_forward -->
```text
tiny model, block 0, head 0 (B index 0, H index 0).  T = 3 positions, Dk = 2
Q = [[-0.4166  0.1324]
     [-2.2778  0.1871]
     [-0.0939  1.0557]]
K = [[ 0.4855  0.0203]
     [-1.1110 -1.2391]
     [ 0.9326  0.2106]]
V = [[ 1.2279  1.6104]
     [-0.4639 -0.8444]
     [ 0.7678  1.7124]]
line 238  dk = Q.shape[-1] = 2     sqrt(dk) = 1.414214
line 239  S[2,1] = (Q[2] . K[1])/sqrt(2) ≈ ((-0.0939)(-1.1110) + (1.0557)(-1.2391) ≈ -1.2038)/1.4142 ≈ -0.8512
          S before the mask = [[-0.1411  0.2113 -0.2550]
                               [-0.7793  1.6254 -1.4742]
                               [-0.0171 -0.8512  0.0953]]
line 241  S after the mask  = [[-0.1411    -inf    -inf]
                               [-0.7793  1.6254    -inf]
                               [-0.0171 -0.8512  0.0953]]
line 242  A[2] = softmax(S[2]):  exp(S[2] - max) = [0.8937 0.3881 1.0000], sum = 2.2818
          A = [[1.0000 0.0000 0.0000]
               [0.0828 0.9172 0.0000]
               [0.3917 0.1701 0.4383]]
          row sums of A = [1.0000 1.0000 1.0000]
line 244  O[2,0] = A[2] . V[:,0] = (0.3917)(1.2279) + (0.1701)(-0.4639) + (0.4383)(0.7678) ≈ 0.7385
          O = A @ V = [[ 1.2279  1.6104]
                       [-0.3238 -0.6411]
                       [ 0.7385  1.2376]]
shapes: Q (1, 2, 3, 2)  K.swapaxes(-1,-2) (1, 2, 2, 3)  S (1, 2, 3, 3)  mask (1, 1, 3, 3)  A (1, 2, 3, 3)  V (1, 2, 3, 2)  O (1, 2, 3, 2)
```

Check three entries by hand from the printed matrices. The decimals below keep four places; use the full arrays to reproduce the transcript's last digit.

- $S_{21}$ (query 2, key 1): the dot product is approximately $(-0.0939)(-1.1110)+(1.0557)(-1.2391)\approx-1.2038$. Divide by $\sqrt2\approx1.4142$ to get $S_{21}\approx-0.8512$, as in the transcript.
- $A$ row 0: only one entry is allowed, so $A_{00}=1$ whatever the score is. Row 0 is $(1,0,0)$.
- $O_{20}$ is approximately $(0.3917)(1.2279)+(0.1701)(-0.4639)+(0.4383)(0.7678)\approx0.7385$. The transcript's $O$ has $0.7385$ at row 2, column 0.

**Check yourself.** Why is $A_{11}\approx0.9172$ so much larger than $A_{10}\approx0.0828$? *(Row 1 of the masked $S$ is approximately $(-0.7793,1.6254,-\infty)$. The difference of the two allowed scores is approximately $2.4047$, and $e^{2.4047}\approx11.08$; so $A_{11}/A_{10}\approx11.08$ and $A_{11}\approx11.08/12.08\approx0.9172$.)*

## 9.8 Attention backward: five formulas, indices first

The forward pass is three steps: $S=QK^\top/\sqrt{d_k}$ (then the mask), $A=\operatorname{softmax}_\text{row}(S)$, $O=AV$. Backward goes through them in reverse. We are given $dO$, of the shape of $O$. Each formula is derived for one entry first.

> **How to think.** For each array, ask one question: "in which output entries does this entry appear, and with which coefficient?" Write the answer as a sum over the index that is free. Only then look for the matrix product that has the same sum. A sum over the first index of a matrix is a product with its transpose. The shape gives a final check: $dV$ must have the shape of $V$, and only one arrangement of the factors does.

### Step 1: $dV=A^\top dO$

$O_{ic}=\sum_jA_{ij}V_{jc}$. Which outputs contain $V_{jc}$? Every $O_{ic}$ with the same feature index $c$, for every query $i$, with coefficient $A_{ij}$. By the several-paths rule:

$$dV_{jc}=\sum_i dO_{ic}\,\frac{\partial O_{ic}}{\partial V_{jc}}=\sum_i dO_{ic}\,A_{ij}=\sum_i (A^\top)_{ji}\,dO_{ic}=(A^\top dO)_{jc}.$$

In words: value $j$ receives the gradient of every output that used it, weighted by how much that output attended to it.

### Step 2: $dA=dO\,V^\top$

Which outputs contain $A_{ij}$? Only row $i$ of $O$: $O_{ic}$ for every $c$, with coefficient $V_{jc}$.

$$dA_{ij}=\sum_c dO_{ic}\,\frac{\partial O_{ic}}{\partial A_{ij}}=\sum_c dO_{ic}\,V_{jc}=\sum_c dO_{ic}\,(V^\top)_{cj}=(dO\,V^\top)_{ij}.$$

In words: the gradient of a weight is the dot product of the output's gradient with the value it would bring in. Steps 1 and 2 are the matrix-product rule of 9.2 with $X=A$ and $W=V$.

### Step 3: $dS$ through the row-wise softmax

Row $i$ of $A$ is the softmax of row $i$ of $S$, and of nothing else. So section 9.6 applies to each row separately, with $p=A_{i\cdot}$ and $g=dA_{i\cdot}$:

$$dS_{ij}=A_{ij}\Big(dA_{ij}-\sum_k dA_{ik}A_{ik}\Big).$$

### Step 4: $dQ=dS\,K/\sqrt{d_k}$

$S_{ij}=\frac{1}{\sqrt{d_k}}\sum_cQ_{ic}K_{jc}$. Which scores contain $Q_{ic}$? Row $i$ of $S$: $S_{ij}$ for every key $j$, with coefficient $K_{jc}/\sqrt{d_k}$.

$$dQ_{ic}=\sum_j dS_{ij}\,\frac{K_{jc}}{\sqrt{d_k}}=\frac{1}{\sqrt{d_k}}(dS\,K)_{ic}.$$

### Step 5: $dK=dS^\top Q/\sqrt{d_k}$

Which scores contain $K_{jc}$? **Column** $j$ of $S$: $S_{ij}$ for every query $i$, with coefficient $Q_{ic}/\sqrt{d_k}$.

$$dK_{jc}=\sum_i dS_{ij}\,\frac{Q_{ic}}{\sqrt{d_k}}=\frac{1}{\sqrt{d_k}}\sum_i (dS^\top)_{ji}\,Q_{ic}=\frac{1}{\sqrt{d_k}}(dS^\top Q)_{jc}.$$

The transpose appears because a key is indexed by the *second* index of $S$. These five formulas are the table of Chapter 8 §8.5 and Chapter 15 §15.7.

### The code

<!-- lbl:code/09_transformer_numpy_backprop.py:246-248 -->
```python
    def backward(self, dO):                                 # dO (B, H, T, Dv)
        Q, K, V, A = self.Q, self.K, self.V, self.A
        dk = Q.shape[-1]
```

**Say it aloud.** "Backward of d O. Take Q, K, V and A from the cache. d k is the last length of Q's shape."

`dO` has shape `(B, H, T, Dv)`; here $D_v=D_k=2$.

<!-- lbl:code/09_transformer_numpy_backprop.py:249-251 -->
```python
        dV = A.swapaxes(-1, -2) @ dO                        # (B, H, T, Dv)  dV = A^T dO
        dA = dO @ V.swapaxes(-1, -2)                        # (B, H, T, T)   dA = dO V^T
        dS = self.softmax.backward(dA)                      # (B, H, T, T)   A*(dA - rowsum(dA*A))
```

**Say it aloud.** "d V is A with its last two axes swapped, matrix-multiplied by d O. d A is d O matrix-multiplied by V with its last two axes swapped. d S is the softmax's backward of d A."

Line 249 is step 1, line 250 is step 2, line 251 is step 3. The `Softmax` object still holds `self.p`, which is $A$, from the forward call on line 242. `swapaxes(-1, -2)` is the transpose inside each head.

<!-- lbl:code/09_transformer_numpy_backprop.py:252-258 -->
```python
        # Masked entries: A = 0 there, so dS = 0 there automatically. Nothing
        # flows into Q_i.K_j for forbidden pairs (i, j).
        dQ = dS @ K / math.sqrt(dk)                         # (B, H, T, Dk)  dQ = dS K / sqrt(dk)
        dK = dS.swapaxes(-1, -2) @ Q / math.sqrt(dk)        # (B, H, T, Dk)  dK = dS^T Q / sqrt(dk)
        return dQ, dK, dV


```

**Say it aloud.** "d Q is d S matrix-multiplied by K, divided by the square root of d k. d K is d S with its last two axes swapped, matrix-multiplied by Q, divided by the square root of d k. Return the three gradients."

Line 254 is step 4 and line 255 is step 5. Lines 252 and 253 are a comment about the mask; section 9.9 tests its claim. The method returns a tuple of three arrays, because the module has three inputs.

### The five steps with the tiny model's numbers

**[run here]**

```bash
OMP_NUM_THREADS=4 .venv/bin/python code/transformer_lbl/part9.py attn_backward
```

<!-- t9:attn_backward -->
```text
upstream gradient for head 0 (it arrives from the loss through wo; 9.11 shows how)
dO = [[ 0.1228  0.0467]
      [ 0.3400  0.0765]
      [-0.0276  0.0267]]
STEP 1  dV = A^T dO          dV[j,c] = sum_i A[i,j]*dO[i,c]
  dV[0,0] = (1.0000)(0.1228) + (0.0828)(0.3400) + (0.3917)(-0.0276) ≈ 0.1401
  dV[2,0] = (0.0000)(0.1228) + (0.0000)(0.3400) + (0.4383)(-0.0276) ≈ -0.0121
  dV = [[ 0.1401  0.0635]
        [ 0.3071  0.0747]
        [-0.0121  0.0117]]
STEP 2  dA = dO V^T          dA[i,j] = sum_c dO[i,c]*V[j,c]
  dA[2,1] = (-0.0276)(-0.4639) + (0.0267)(-0.8444) ≈ -0.0098
  dA[0,2] = (0.1228)(0.7678) + (0.0467)(1.7124) ≈ 0.1742   <- a MASKED entry, and it is not zero
  dA = [[ 0.2260 -0.0964  0.1742]
        [ 0.5407 -0.2223  0.3920]
        [ 0.0092 -0.0098  0.0246]]
STEP 3  dS = A*(dA - rowsum(dA*A))      the softmax VJP, one row at a time
  row 2: sum(dA[2]*A[2]) = (0.0092)(0.3917) + (-0.0098)(0.1701) + (0.0246)(0.4383) ≈ 0.0127
  dS[2,0] ≈ 0.3917*(0.0092 - (0.0127)) ≈ -0.0014
  dS[2,1] ≈ 0.1701*(-0.0098 - (0.0127)) ≈ -0.0038
  dS[2,2] ≈ 0.4383*(0.0246 - (0.0127)) ≈ 0.0052
  dS = [[ 0.0000 -0.0000 -0.0000]
        [ 0.0580 -0.0580  0.0000]
        [-0.0014 -0.0038  0.0052]]
  row sums of dS = [0.000000 0.000000 0.000000]
STEP 4  dQ = dS K / sqrt(dk)  dQ[i,c] = (1/sqrt(dk)) sum_j dS[i,j]*K[j,c]
  dQ[2,0] ≈ ((-0.0014)(0.4855) + (-0.0038)(-1.1110) + (0.0052)(0.9326) ≈ 0.0084)/1.4142 ≈ 0.0060
  dQ = [[0.0000 0.0000]
        [0.0654 0.0516]
        [0.0060 0.0041]]
STEP 5  dK = dS^T Q / sqrt(dk)  dK[j,c] = (1/sqrt(dk)) sum_i dS[i,j]*Q[i,c]
  dK[0,0] ≈ ((0.0000)(-0.4166) + (0.0580)(-2.2778) + (-0.0014)(-0.0939) ≈ -0.1319)/1.4142 ≈ -0.0932
  dK = [[-0.0932  0.0066]
        [ 0.0936 -0.0105]
        [-0.0003  0.0039]]
matrix forms against the entry-by-entry sums (max abs diff):
  dV 0.0e+00   dA 2.8e-17   dQ 0.0e+00   dK 0.0e+00
```

Each "entry by entry" line can be checked with the matrices of the forward transcript. For example $dV_{20}$: value 2 is used only by query 2 (column 2 of $A$ is approximately $(0,0,0.4383)$), so $dV_{20}\approx0.4383\cdot(-0.0276)\approx-0.0121$. The last line compares each matrix product with the triple loop that implements the index formula literally; they agree to round-off.

Row 0 of $dS$ is zero. Query 0 may look only at key 0, so its row of $A$ is $(1,0,0)$: a saturated softmax, whose Jacobian is zero (9.6). Query 0 therefore receives no gradient through the scores, in any head, on any input.

### The two checks

**[run here]**

```bash
OMP_NUM_THREADS=4 .venv/bin/python code/transformer_lbl/part9.py attn_checks
```

<!-- t9:attn_checks -->
```text
tiny model, both heads, causal mask; objective for finite differences: sum(O * dO)
gradient  shape         vs finite differences    vs autograd (inside the model)
dQ        (1, 2, 3, 2)  4.8e-12                  5.6e-17
dK        (1, 2, 3, 2)  2.2e-12                  8.3e-17
dV        (1, 2, 3, 2)  3.1e-12                  3.3e-16
dA        (1, 2, 3, 3)  -                        8.9e-16
dS        (1, 2, 3, 3)  -                        1.1e-16
dO        (1, 2, 3, 2)  -                        6.7e-16
```

The finite-difference column perturbs each entry of $Q$, $K$ and $V$ and recomputes the scalar $\sum O\odot dO$. The autograd column compares with the gradients PyTorch stores on the same intermediate tensors inside the whole model. Both agree: about $10^{-12}$ and $10^{-16}$.

**Say the five formulas aloud.** "d V is A transpose times d O. d A is d O times V transpose. d S is A times the quantity d A minus the row sum of d A times A. d Q is d S times K, over root d k. d K is d S transpose times Q, over root d k."

**A common mistake.** Writing `dK = dS @ Q / sqrt(dk)` without the transpose. No shape error is raised, for any $T$ and any $D_k$: $dS$ is square, `(T, T)`, so $dS$ and $dS^\top$ have the same shape and both products have shape `(T, Dk)`. The result is a wrong gradient of the right shape. Only a gradient check finds it. Chapter 15 §15.10 measures it: relative error 1.00. Forgetting the $1/\sqrt{d_k}$ gives a gradient that is $\sqrt{d_k}$ times too large; with $d_k=2$ the relative error is $(\sqrt2-1)/(\sqrt2+1)\approx0.172$ (the row "analytic is sqrt(2) too large" in the transcript of 9.15).

**Check yourself.** If every row of $dO$ is the same vector $u$, what does $dA$ look like? *($dA_{ij}=u\cdot V_j$ does not depend on $i$: every row of $dA$ is the same. Then in step 3 each row of $dS$ is $A_{i\cdot}\odot(dA_{i\cdot}-\text{its weighted mean})$.)*

## 9.9 What the causal mask does in the backward pass

Lines 252 and 253 claim: "Masked entries: A = 0 there, so dS = 0 there automatically." Here is the argument, then the measurement.

**The argument from the formula.** Step 3 is $dS_{ij}=A_{ij}(\dots)$. For a masked pair, $A_{ij}=e^{-\infty}/(\dots)=0$ exactly. Zero times any finite number is zero. So $dS_{ij}=0$.

**The argument from the function.** After line 241 a masked score is the constant $-\infty$. It no longer depends on $Q_i$ or $K_j$. A quantity that does not depend on its input has derivative zero with respect to it. The backward of `np.where(mask, S, -inf)` is: pass the gradient where the mask is true, pass zero elsewhere. The code does not write that step, because the softmax has already produced the zeros.

**What is not zero.** $dA_{ij}=dO_i\cdot V_j$ at a masked pair is in general not zero: it says how the loss *would* change if query $i$ were allowed to take some of value $j$. The model cannot act on it. The factor $A_{ij}=0$ discards it.

**[run here]**

```bash
OMP_NUM_THREADS=4 .venv/bin/python code/transformer_lbl/part9.py mask_backward
```

<!-- t9:mask_backward -->
```text
head 0.  mask (True = allowed):
[[ True False False]
 [ True  True False]
 [ True  True  True]]
A  = [[1.000000 0.000000 0.000000]
      [0.082811 0.917189 0.000000]
      [0.391667 0.170083 0.438250]]
dA = [[ 0.225988 -0.096387  0.174235]
      [ 0.540680 -0.222295  0.392014]
      [ 0.009150 -0.009765  0.024577]]
dS = [[ 0.000000 -0.000000 -0.000000]
      [ 0.057950 -0.057950  0.000000]
      [-0.001388 -0.003820  0.005208]]
masked entries (i<j): dA = [-0.096387  0.174235  0.392014]  ->  dS = [-0. -0.  0.]
all heads: largest |dS| at a masked entry = 0.0e+00; largest |dA| there = 0.6618
which query rows send gradient to key j?  dK[j] = sum_i dS[i,j]*Q[i]/sqrt(dk)
  key 0: column dS[:,0] = [ 0.000000  0.057950 -0.001388]  (queries i < 0 contribute exactly 0)
  key 1: column dS[:,1] = [-0.000000 -0.057950 -0.003820]  (queries i < 1 contribute exactly 0)
  key 2: column dS[:,2] = [-0.000000  0.000000  0.005208]  (queries i < 2 contribute exactly 0)
add 1.0 to K[2] and V[2] of head 0; change of O, row by row (max abs): [0.000000 0.000000 0.748357]
ablation, mask removed in forward: dS of head 0 =
[[ 0.045937 -0.072997  0.027060]
 [ 0.053911 -0.074917  0.021007]
 [-0.001388 -0.003820  0.005208]]
a row with EVERY entry masked: [nan nan nan] | RuntimeWarning: invalid value encountered in subtract
```

Read the transcript in order.

1. At the three masked entries of head 0, $dA=(-0.096387,0.174235,0.392014)$ and $dS=(0,0,0)$ exactly (the signs printed on the zeros are IEEE "negative zero", which equals zero).
2. Column $j$ of $dS$ is what flows into key $j$ (step 5). Column 2 has only one non-zero entry, in row 2: **the key of the last position receives gradient only from the last query.** No gradient flows from an earlier position's output into a later position's key or value.
3. The experiment confirms it from the forward side: add 1.0 to $K_2$ and $V_2$, and output rows 0 and 1 do not change at all; only row 2 moves, by 0.748357.
4. With the mask removed in the forward pass, and the same upstream $dO$ fed to backward, the upper triangle of $dS$ fills with non-zero numbers and rows 0 and 1 change completely, because the softmax of those rows now includes more keys. Row 2 is identical: it was never masked.
5. A row with every entry masked gives `nan`: $-\infty-(-\infty)$ is undefined on line 209. The causal mask never produces such a row, because the diagonal is always allowed. A padding mask can; an implementation that combines masks must make sure every row keeps one allowed entry.

**Why this matters.** The causal mask is what makes training on all positions at once legitimate: the prediction at position $i$ must not use tokens after $i$. The forward experiment shows that it does not. The backward result is the same fact seen from the other side: the loss at position $i$ sends no gradient through the keys and values of later positions.

<!-- py9:where -->
```python
import numpy as np

S = np.array([0.5, 2.0, 1.0])              # three scores of one query row
mask = np.array([True, True, False])       # the third key is forbidden
Sm = np.where(mask, S, -np.inf)
A = np.exp(Sm - Sm.max()); A = A / A.sum()
dA = np.array([1.0, -1.0, 5.0])            # the forbidden key "would help" a lot
dS = A * (dA - (dA * A).sum())
print("A  =", A.round(6))
print("dS =", dS.round(6))
```

Output **[run here]**:

<!-- py9out:where -->
```text
A  = [0.182426 0.817574 0.      ]
dS = [ 0.298293 -0.298293  0.      ]
```

**Check yourself.** For a causal mask with $T=4$, how many of the 16 entries of one head's $dS$ are certain to be zero, whatever the weights are? *(Seven. The six entries above the diagonal are masked. Entry $(0,0)$ is also zero: row 0 of $A$ is $(1,0,0,0)$, a saturated softmax, and $dS_{00}=1\cdot(dA_{00}-dA_{00}\cdot1)=0$.)*

## 9.10 Split and merge heads: permutations

<!-- lbl:code/09_transformer_numpy_backprop.py:259-263 -->
```python
# =============================================================================
# 15.8 (h) Multi-head split / merge: index permutations
# =============================================================================


```

A comment banner and two blank lines.

<!-- lbl:code/09_transformer_numpy_backprop.py:264-268 -->
```python
def split_heads(x, H):                                      # (B, T, D) -> (B, H, T, Dk)
    B, T, D = x.shape
    return x.reshape(B, T, H, D // H).transpose(0, 2, 1, 3)


```

**Say it aloud.** "Define split heads of x and H. Unpack x's shape into B, T, D. Return x reshaped to B, T, H, D integer-divided by H, then transposed with axis order zero, two, one, three."

**What it does.** The input has one vector of length $D$ per position. The function cuts each vector into $H$ consecutive pieces of length $D_k=D/H$ and moves the head axis in front of the position axis. The result has shape `(B, H, T, Dk)`: for each head, a $T\times D_k$ matrix. `//` is integer division.

**The mechanics.** `reshape` changes the shape and keeps the data; it reads and writes the entries "with the last axis index changing fastest" **[from docs]** ([numpy.reshape](https://numpy.org/doc/stable/reference/generated/numpy.reshape.html)). So the last axis of length $D=4$ becomes two axes of lengths $H=2$ and $D_k=2$, in order: features 0, 1 go to head 0 and features 2, 3 go to head 1. `transpose(0, 2, 1, 3)` reorders the axes: new axis 1 is old axis 2 (heads), new axis 2 is old axis 1 (positions). With an axes tuple, "their order indicates how the axes are permuted", and "A view is returned whenever possible" **[from docs]** ([numpy.transpose](https://numpy.org/doc/stable/reference/generated/numpy.transpose.html)).

<!-- lbl:code/09_transformer_numpy_backprop.py:269-273 -->
```python
def merge_heads(x):                                         # (B, H, T, Dk) -> (B, T, D)
    B, H, T, Dk = x.shape
    return x.transpose(0, 2, 1, 3).reshape(B, T, H * Dk)


```

**Say it aloud.** "Define merge heads of x. Unpack x's shape into B, H, T, D k. Return x transposed with axis order zero, two, one, three, then reshaped to B, T, H times D k."

The same two operations in the opposite order: first move the head axis back behind the position axis, then join the last two axes into one of length $H\cdot D_k=D$.

### A tensor of labelled entries

To see where every number goes, fill a tensor so that each entry names its own position: $x[b,t,d]=10t+d$. The tens digit is the position $t$, the units digit is the feature $d$.

**[run here]**

```bash
OMP_NUM_THREADS=4 .venv/bin/python code/transformer_lbl/part9.py heads
```

<!-- t9:heads -->
```text
x[b, t, d] = 10*t + d   shape (B, T, D) = (1, 3, 4)
[[ 0  1  2  3]
 [10 11 12 13]
 [20 21 22 23]]
line 266, first half:  x.reshape(B, T, H, D//H)   shape (1, 3, 2, 2)  r[0, t, h] =
  t=0: head 0 [0 1]  head 1 [2 3]
  t=1: head 0 [10 11]  head 1 [12 13]
  t=2: head 0 [20 21]  head 1 [22 23]
line 266, second half: .transpose(0, 2, 1, 3)     shape (1, 2, 3, 2)  (B, H, T, Dk)
  head 0:
   [[ 0  1]
    [10 11]
    [20 21]]
  head 1:
   [[ 2  3]
    [12 13]
    [22 23]]
split_heads(x, 2) equals the two steps: True
merge_heads(split_heads(x, 2)) == x: True   shape (1, 3, 4)
where did entry x[0, 2, 3] = 23 go?  split[0, h=3//2=1, t=2, k=3%2=1] = 23
MISTAKE: x.reshape(B, H, T, D//H) with no transpose (same shape, wrong contents):
  'head' 0:
   [[ 0  1]
    [ 2  3]
    [10 11]]
  'head' 1:
   [[12 13]
    [20 21]
    [22 23]]
backward of split is merge:  sum(split(x)*R) = -3.580157144921   sum(x*merge(R)) = -3.580157144921
merge_heads(R) vs finite differences: 2.1e-11   vs autograd: 0.0e+00
backward of merge is split:  split_heads(R) vs finite differences: 1.3e-11
split_heads returns a view of x: np.shares_memory(split, x) = True; split.flags['C_CONTIGUOUS'] = False
```

Read it in order.

- After the reshape, each position's row $(t0,t1,t2,t3)$ is cut into $(t0,t1)$ for head 0 and $(t2,t3)$ for head 1.
- After the transpose, head 0 holds the entries whose units digit is 0 or 1, for all three positions; head 1 holds the entries whose units digit is 2 or 3. **No number changed. Every number moved.** Entry $x[0,t,d]$ is now at $[0,\ d\,//\,D_k,\ t,\ d\bmod D_k]$; the transcript follows entry 23.
- `merge_heads(split_heads(x))` returns `x` exactly.
- **The common mistake:** `x.reshape(B, H, T, D//H)` without the transpose. The shape is the same, `(1, 2, 3, 2)`, and no error is raised. But "head 0" now contains entries 0, 1, 2, 3, 10, 11: all four features of position 0 and half of position 1. Positions are mixed across heads. A shape check cannot catch this; a labelled tensor can.

### Why the backward of a permutation is the inverse permutation

A **permutation** moves each entry of the input to one position of the output: $y_{\pi(n)}=x_n$, where $\pi$ ("pi") is a one-to-one map of positions. Apply the chain rule. Output entry $y_{\pi(n)}$ depends on $x_n$ with slope 1 and on no other input. So

$$dx_n=dy_{\pi(n)}.$$

The gradient of an input entry is the gradient of the output entry it was moved to. In words: **carry each gradient entry back along the same route**. That is the inverse permutation applied to $dy$. `merge_heads` is the inverse of `split_heads`, so

- the backward of `split_heads` is `merge_heads`, and
- the backward of `merge_heads` is `split_heads`.

The last lines of the transcript check this three ways. The two sums $\sum \text{split}(x)\odot R$ and $\sum x\odot\text{merge}(R)$ are equal to twelve decimals: that is the statement "merge is the backward of split" written as one equation. Finite differences and autograd agree to $10^{-11}$ and exactly.

A smaller example with a single transpose:

<!-- py9:perm -->
```python
import numpy as np

x = np.array([[1.0, 2.0, 3.0],
              [4.0, 5.0, 6.0]])            # (2, 3)
y = x.swapaxes(0, 1)                       # forward: (3, 2), y[j, i] = x[i, j]
dy = np.array([[10.0, 40.0],
               [20.0, 50.0],
               [30.0, 60.0]])              # upstream gradient, shape of y
dx = dy.swapaxes(0, 1)                     # backward: the inverse permutation
print(dx)
print("dx[0, 2] =", dx[0, 2], "= dy[2, 0] =", dy[2, 0])
```

Output **[run here]**:

<!-- py9out:perm -->
```text
[[10. 20. 30.]
 [40. 50. 60.]]
dx[0, 2] = 30.0 = dy[2, 0] = 30.0
```

**Check yourself.** With $D=6$ and $H=3$, in which head and at which index inside the head does feature $d=4$ of position $t$ land? *($D_k=2$. Head $4\,//\,2=2$, index $4\bmod2=0$: entry $[b,2,t,0]$.)*

## 9.11 Multi-head self-attention: three paths add

<!-- lbl:code/09_transformer_numpy_backprop.py:274-278 -->
```python
class MultiHeadSelfAttention(Module):
    def __init__(self, d, H, rng):
        super().__init__()
        assert d % H == 0
        self.H = H
```

**Say it aloud.** "Class MultiHeadSelfAttention, a Module. The constructor takes d, H and a random generator. Call the parent constructor. Assert that d is divisible by H. Store H."

`assert` raises `AssertionError` when its condition is false. `d % H` is the remainder of $d$ divided by $H$; the head split needs it to be zero. The transcript below shows the error for $d=4$, $H=3$.

<!-- lbl:code/09_transformer_numpy_backprop.py:279-284 -->
```python
        self.wq = Linear(d, d, rng)
        self.wk = Linear(d, d, rng)
        self.wv = Linear(d, d, rng)
        self.wo = Linear(d, d, rng)
        self.attn = Attention()

```

**Say it aloud.** "w q, w k, w v and w o are four Linear layers from d to d. attn is an Attention object."

**What each name holds.** Four `Linear` modules (part 8), each with a weight `W` of shape `(D, D)` and a bias `b` of shape `(D,)`: the query, key and value projections and the output projection. In the paper's notation these are $W^Q$, $W^K$, $W^V$ and $W^O$ (Vaswani et al., 2017, §3.2.2), with one difference: the paper writes one small matrix per head, and this code uses one $D\times D$ matrix whose columns are then cut into heads by `split_heads`. The two are the same computation. The order of the four lines matters for reproducibility: each `Linear` draws its weights from `rng` when it is created.

<!-- lbl:code/09_transformer_numpy_backprop.py:285-291 -->
```python
    def forward(self, x, mask=None):                        # x (B, T, D)
        Q = split_heads(self.wq.forward(x), self.H)         # (B, H, T, Dk)
        K = split_heads(self.wk.forward(x), self.H)
        V = split_heads(self.wv.forward(x), self.H)
        O = self.attn.forward(Q, K, V, mask)                # (B, H, T, Dk)
        return self.wo.forward(merge_heads(O))              # (B, T, D)

```

**Say it aloud.** "Forward of x and an optional mask. Q is the split into H heads of w q's forward of x. K the same with w k. V the same with w v. O is the attention forward of Q, K, V and the mask. Return w o's forward of the merged O."

**The point that matters for backward.** The same `x` appears three times, on lines 286, 287 and 288. This is **self**-attention: queries, keys and values are all computed from one input.

**[run here]**

```bash
OMP_NUM_THREADS=4 .venv/bin/python code/transformer_lbl/part9.py mha_forward
```

<!-- t9:mha_forward -->
```text
x = ln1 output               (1, 3, 4)  (B, T, D)
x[0] = [[-1.6737  0.1674  0.8777  0.6285]
        [ 0.1815 -1.0201 -0.6996  1.5382]
        [-1.5668  1.2085  0.0843  0.2740]]
line 286  wq.forward(x)        (1, 3, 4) -> split_heads -> Q (1, 2, 3, 2)  (B, H, T, Dk)
line 287  K                    (1, 2, 3, 2)
line 288  V                    (1, 2, 3, 2)
line 289  O = attn.forward     (1, 2, 3, 2)
line 290  merge_heads(O)       (1, 3, 4) -> wo.forward -> (1, 3, 4)
wq.forward(x)[0]   (columns 0-1 become head 0, columns 2-3 head 1) = [[-0.4166  0.1324  0.6129  1.3898]
                                                                      [-2.2778  0.1871 -0.2358  0.2876]
                                                                      [-0.0939  1.0557  0.8417  0.4899]]
Q[0, 0]  (head 0) = [[-0.4166  0.1324]
                     [-2.2778  0.1871]
                     [-0.0939  1.0557]]
Q[0, 1]  (head 1) = [[ 0.6129  1.3898]
                     [-0.2358  0.2876]
                     [ 0.8417  0.4899]]
output of the sub-layer [0] = [[-0.3515  0.6344 -1.7093 -0.5888]
                               [-0.0203 -0.4128  0.4440 -0.2899]
                               [-0.5853  0.3663 -1.0738 -0.8158]]
parameters: wq.W (4, 4), wq.b (4,), wk.W (4, 4), wk.b (4,), wv.W (4, 4), wv.b (4,), wo.W (4, 4), wo.b (4,)
MultiHeadSelfAttention(d=4, H=3, rng) -> AssertionError (4 % 3 != 0)
```

Columns 0 and 1 of `wq.forward(x)` are the matrix `Q[0, 0]` of head 0, and columns 2 and 3 are `Q[0, 1]` of head 1: the split of 9.10 on real numbers.

<!-- lbl:code/09_transformer_numpy_backprop.py:292-294 -->
```python
    def backward(self, dy):                                 # dy (B, T, D)
        dO = split_heads(self.wo.backward(dy), self.H)      # backward of merge = split
        dQ, dK, dV = self.attn.backward(dO)
```

**Say it aloud.** "Backward of d y. d O is the split into H heads of w o's backward of d y. d Q, d K and d V are the attention backward of d O."

Read line 293 against forward line 290, right to left. Forward did: merge, then `wo`. Backward undoes them in the opposite order: `wo.backward` first, then the backward of merge, which is `split_heads` (9.10). Line 294 is the five steps of 9.8.

<!-- lbl:code/09_transformer_numpy_backprop.py:295-301 -->
```python
        # x fed three linear layers, so three gradients flow back into it and add.
        dx = self.wq.backward(merge_heads(dQ))              # backward of split = merge
        dx += self.wk.backward(merge_heads(dK))
        dx += self.wv.backward(merge_heads(dV))
        return dx


```

**Say it aloud.** "d x is w q's backward of the merged d Q. Add to d x w k's backward of the merged d K. Add to d x w v's backward of the merged d V. Return d x."

**The mathematics.** $x$ feeds three functions. By the several-paths rule (9.2), its gradient is the sum of three terms:

$$dx=\underbrace{dQ_\text{merged}\,W_q^\top}_{\text{query path}}+\underbrace{dK_\text{merged}\,W_k^\top}_{\text{key path}}+\underbrace{dV_\text{merged}\,W_v^\top}_{\text{value path}}.$$

Each term is `Linear.backward` (part 8: $dX=dY\,W^\top$), applied to the merged gradient, because the backward of `split_heads` is `merge_heads`. Each `Linear.backward` call also adds that layer's `dW` and `db` into its own `grads`. Line 296 uses `=` to create `dx`; lines 297 and 298 use `+=`.

**[run here]**

```bash
OMP_NUM_THREADS=4 .venv/bin/python code/transformer_lbl/part9.py mha_backward
```

<!-- t9:mha_backward -->
```text
dy = d_attn_out              (1, 3, 4)
dy[0] = [[-0.0008  0.0397 -0.1427  0.1038]
         [ 0.5059  0.4822 -0.3257 -0.6625]
         [-0.0469  0.0182  0.0170  0.0116]]
line 293  wo.backward(dy)      (1, 3, 4) -> split_heads -> dO (1, 2, 3, 2)
          wo.backward(dy)[0] = [[ 0.1228  0.0467 -0.0861 -0.0421]
                                [ 0.3400  0.0765  0.1559  1.0380]
                                [-0.0276  0.0267  0.0065 -0.0321]]
          dO[0, 0] = [[ 0.1228  0.0467]
                      [ 0.3400  0.0765]
                      [-0.0276  0.0267]]
line 294  dQ (1, 2, 3, 2)  dK (1, 2, 3, 2)  dV (1, 2, 3, 2)
lines 296-298: three gradients arrive at the same x
  through wq (queries) = [[ 0.0000  0.0000  0.0000  0.0000]
                          [-0.0990  0.0184 -0.0327 -0.0923]
                          [ 0.0040  0.0055  0.0004 -0.0049]]
  through wk (keys)    = [[-0.0311 -0.0526 -0.0727  0.0425]
                          [ 0.0309  0.0528  0.0705 -0.0422]
                          [ 0.0002 -0.0002  0.0022 -0.0003]]
  through wv (values)  = [[-0.0072  0.3028  0.4232  0.1222]
                          [-0.0972  0.3799  0.4873  0.1845]
                          [-0.0070 -0.0039 -0.0173 -0.0024]]
  dx = their sum       = [[-0.0383  0.2502  0.3505  0.1646]
                          [-0.1653  0.4511  0.5250  0.0501]
                          [-0.0028  0.0013 -0.0147 -0.0076]]
  norms: query path 0.1407   key path 0.1460   value path 0.8434   sum 0.8505
dx vs finite differences: max abs diff 6.1e-12   vs autograd: max abs diff 3.9e-16
what a forgotten path costs (rel err of dx vs finite differences):
  key path dropped                                     6.84e-01
  query path dropped                                   1.00e+00
  value path dropped                                   1.00e+00
  '=' instead of '+=' (only the value path survives)   1.00e+00
key bias gradient  blocks.0.attn.wk.b = [-0.  0. -0.  0.]
query bias gradient blocks.0.attn.wq.b = [0.0714 0.0557 0.0998 0.0250]
row sums of dS, one per head and query (why the key bias gets nothing): [[0.000000 0.000000 0.000000]  [0.000000 0.000000 0.000000]]
```

Read the three matrices. The query path has a zero first row: query 0 is saturated (9.8). The key path is non-zero in row 0: position 0's key is used by the later queries. The value path is the largest (norm 0.8434 against 0.1407 and 0.1460): in this model at initialisation most of the gradient reaches $x$ through the values. The sum of the three is `dx`, and it agrees with finite differences to $6\cdot10^{-12}$ and with autograd to $4\cdot10^{-16}$.

**What breaks if a path is dropped.** The four lines at the end measure it. Dropping the key path, one of the two small paths (norm 0.1460, against 0.1407 for the query path and 0.8434 for the value path), already gives a relative error of 0.68. The error is far larger than the path's share of the norm because `rel_error` reports the worst single entry (9.15), and in some entries the key path is the largest term. Writing `dx = ...` on lines 297 and 298 instead of `dx += ...` leaves only the value path: relative error 1.00. This is the most common bug in a hand-written self-attention backward, and no shape check finds it, because all three terms have the same shape.

**A parameter that can never learn.** The exact loss gradient of the key bias `wk.b` is zero. The transcript instead shows tiny floating-point residuals. The reason for the exact zero is one line of algebra. `Linear.backward` gives $db=\sum_j dK_j$ (the sum over positions). By step 5, $\sum_j dK_j=\frac{1}{\sqrt{d_k}}\sum_i\big(\sum_j dS_{ij}\big)Q_i$. In exact arithmetic every row of $dS$ sums to zero (9.6), so the key-bias derivative is zero. In forward terms: a bias on every key adds the same scaled number $q_i\cdot b/\sqrt{d_k}$ to every score of row $i$, and softmax ignores a common shift. Floating-point arithmetic can leave small residuals in both passes. The query bias is different: it adds a term proportional to $b\cdot k_j$, which depends on the column, and its gradient need not be zero. Section 9.15 returns to this distinction, because it needs care in a gradient check.

**Check yourself.** In *cross*-attention the queries come from the decoder input $x$ and the keys and values come from the encoder output $m$. How many paths add into $dx$, and how many into $dm$? *(One into $dx$, the query path. Two into $dm$, the key path and the value path.)*

## 9.12 The pre-LN block

<!-- lbl:code/09_transformer_numpy_backprop.py:321-325 -->
```python
# =============================================================================
# 15.8 (i) Residual + (k) one pre-LN block
# =============================================================================


```

A comment banner and two blank lines. The banner names two items of Chapter 15: (i) the residual connection and (k) the block. The residual connection has no code of its own; it is the `+` signs below.

<!-- lbl:code/09_transformer_numpy_backprop.py:326-335 -->
```python
class Block(Module):
    """Pre-LN decoder block:  h = x + Attn(LN1(x));  y = h + FFN(LN2(h))."""

    def __init__(self, d, H, d_ff, rng):
        super().__init__()
        self.ln1 = LayerNorm(d)
        self.attn = MultiHeadSelfAttention(d, H, rng)
        self.ln2 = LayerNorm(d)
        self.ffn = FeedForward(d, d_ff, rng)

```

**Say it aloud.** "Class Block, a Module. The constructor takes d, H, d f f and a random generator. It creates a LayerNorm, a multi-head self-attention, a second LayerNorm and a feed-forward network."

**What each name holds.** `ln1` and `ln2` are two separate `LayerNorm(d)` modules with their own $\gamma$ and $\beta$. `attn` is the module of 9.11. `ffn` is the feed-forward network of part 8: `Linear(d, d_ff)`, ReLU, `Linear(d_ff, d)`. The docstring states the forward computation.

**Pre-LN and post-LN.** The paper normalises *after* the addition: "the output of each sub-layer is LayerNorm(x + Sublayer(x))" (Vaswani et al., 2017, §3.1). That is post-LN, and it is what `code/transformer.py` implements with `pre_norm=False`. This NumPy file normalises the *input of the sub-layer* instead: $x+\text{Sublayer}(\text{LayerNorm}(x))$. That is pre-LN. With pre-LN nothing stands on the direct path of 9.3. Xiong et al. (2020) show that for Pre-LN Transformers "the gradients are well-behaved at initialization" (*On Layer Normalization in the Transformer Architecture*, abstract). [Chapter 7](07_transformer_architecture.md) §7.12 compares the two forms.

<!-- lbl:code/09_transformer_numpy_backprop.py:336-339 -->
```python
    def forward(self, x, mask):
        h = x + self.attn.forward(self.ln1.forward(x), mask)
        return h + self.ffn.forward(self.ln2.forward(h))

```

**Say it aloud.** "Forward of x and mask. h is x plus the attention's forward of l-n-one's forward of x, with the mask. Return h plus the feed-forward's forward of l-n-two's forward of h."

**The mathematics.**

$$h=x+\text{Attn}(\text{LN}_1(x)),\qquad y=h+\text{FFN}(\text{LN}_2(h)).$$

Two residual connections. In each line the input is used twice: once as itself and once inside the branch.

<!-- lbl:code/09_transformer_numpy_backprop.py:340-346 -->
```python
    def backward(self, dy):
        # y = h + FFN(LN2(h)):  dh = dy (highway) + gradient through the branch
        dh = dy + self.ln2.backward(self.ffn.backward(dy))
        # h = x + Attn(LN1(x)):  same shape of argument
        return dh + self.ln1.backward(self.attn.backward(dh))


```

**Say it aloud.** "Backward of d y. d h is d y plus l-n-two's backward of the feed-forward's backward of d y. Return d h plus l-n-one's backward of the attention's backward of d h."

**The mathematics.** Apply the sum rule of 9.3 to each forward line, last line first.

- $y=h+\text{FFN}(\text{LN}_2(h))$. The gradient $dy$ is copied to both terms. The first term is $h$ itself: it contributes $dy$. The second term is a chain, FFN after LN₂, so backward runs `ffn.backward` first and `ln2.backward` second (inside out is first-to-last in forward, so outside in for backward). The two meet at $h$ and add: line 342.
- $h=x+\text{Attn}(\text{LN}_1(x))$. The same shape of argument with $dh$ in place of $dy$: line 344.

Lines 341 and 343 are comments that say the same thing.

**[run here]**

```bash
OMP_NUM_THREADS=4 .venv/bin/python code/transformer_lbl/part9.py block
```

<!-- t9:block -->
```text
FORWARD (lines 337-338)
  x  (= x0) = [[-0.0695  0.0902  0.1519  0.1302]
               [ 0.0250 -0.0036  0.0040  0.0572]
               [-0.1717  0.1734  0.0336  0.0572]]
  Attn(LN1(x)) = [[-0.3515  0.6344 -1.7093 -0.5888]
                  [-0.0203 -0.4128  0.4440 -0.2899]
                  [-0.5853  0.3663 -1.0738 -0.8158]]
  h = x + Attn(LN1(x)) = [[-0.4209  0.7247 -1.5575 -0.4586]
                          [ 0.0047 -0.4164  0.4481 -0.2327]
                          [-0.7570  0.5397 -1.0402 -0.7586]]
    h[0,0,0] ≈ -0.0695 + (-0.3515) ≈ -0.4209
  FFN(LN2(h)) = [[-0.0098  0.0212 -1.4730  2.6715]
                 [-0.0509 -0.2838 -0.2667  0.8024]
                 [-0.1405 -0.6435 -1.7233  3.0860]]
  y = h + FFN(LN2(h)) = [[-0.4307  0.7459 -3.0305  2.2130]
                         [-0.0462 -0.7002  0.1814  0.5698]
                         [-0.8974 -0.1039 -2.7635  2.3273]]
BACKWARD (lines 342 and 344)
  dy = [[-0.0062  0.1392 -0.0358 -0.0971]
        [ 0.4919 -0.0930 -0.4761  0.0771]
        [-0.0650  0.0213  0.0310  0.0127]]
  branch2 = ln2.backward(ffn.backward(dy)) = [[ 0.0055 -0.0995 -0.1069  0.2009]
                                              [ 0.0140  0.5752  0.1504 -0.7396]
                                              [ 0.0181 -0.0031 -0.0140 -0.0011]]
  dh = dy + branch2 = [[-0.0008  0.0397 -0.1427  0.1038]
                       [ 0.5059  0.4822 -0.3257 -0.6625]
                       [-0.0469  0.0182  0.0170  0.0116]]
    dh[0,0,0] ≈ -0.0062 + (0.0055) ≈ -0.0008
  branch1 = ln1.backward(attn.backward(dh)) = [[ -0.0425   0.5394   0.6372  -1.1341]
                                               [-14.5366   1.5513   7.3002   5.6850]
                                               [  0.0336   0.0519  -0.0708  -0.0147]]
  dx = dh + branch1 = [[ -0.0433   0.5791   0.4945  -1.0303]
                       [-14.0306   2.0335   6.9745   5.0226]
                       [ -0.0133   0.0701  -0.0537  -0.0031]]
  norms:  dy 0.7205   branch2 0.9813   dh 1.0340   branch1 17.3587   dx 16.6287
  vs autograd: dy 2.2e-16   dh 7.8e-16   dx 1.4e-14
  dx vs finite differences (objective sum(y*dy)): rel err 1.08e-07
  what a forgotten highway costs (rel err of dx vs finite differences):
    line 342 without 'dy +'  (dh = branch2):      1.00e+00
    line 344 without 'dh +'  (return branch1):    1.00e+00
```

Follow one entry: $h_{000}=x_{000}+\text{Attn}(\text{LN}_1(x))_{000}\approx-0.4209$ in the forward pass, and $dh_{000}=dy_{000}+\text{branch2}_{000}\approx-0.0008$ in the backward pass. Each displayed term is rounded to four decimals, so adding the displayed terms can differ in the last digit from rounding the full-precision sum. The same `+` appears in both passes, for different reasons: in forward because the block adds its branch to the stream, in backward because two paths meet.

The norms line shows what each branch contributes. The first sum adds a branch of norm 0.9813 to an incoming gradient of norm 0.7205. The second adds a branch of norm 17.3587. That large branch is the LayerNorm row with $1/\sigma=42$ of section 9.5. The autograd line confirms $dy$, $dh$ and $dx$ to $10^{-14}$ or better.

**What breaks if a highway is forgotten.** Dropping either `dy +` or `dh +` fails the entry-wise check, with maximum relative error 1.00 against finite differences. That statistic reports the worst entry. It does not measure the angle between the whole vectors or their relative norm error.

**Check yourself.** Write the backward of a *post*-LN sub-layer $y=\text{LN}(x+f(x))$. *($ds=\text{LN.backward}(dy)$ for the sum $s=x+f(x)$; then $dx=ds+f.\text{backward}(ds)$. The LayerNorm Jacobian now multiplies the direct path too.)*

## 9.13 The whole model: backward is forward in reverse

<!-- lbl:code/09_transformer_numpy_backprop.py:381-385 -->
```python
# =============================================================================
# 15.9 (l) The whole model
# =============================================================================


```

A comment banner and two blank lines.

<!-- lbl:code/09_transformer_numpy_backprop.py:386-390 -->
```python
class DecoderOnlyTransformer(Module):
    def __init__(self, vocab, d, H, n_layers, d_ff, max_len, rng,
                 pe="learned", tie=False):
        super().__init__()
        self.d, self.vocab, self.tie = d, vocab, tie
```

**Say it aloud.** "Class DecoderOnlyTransformer, a Module. The constructor takes vocab, d, H, n layers, d f f, max len, a random generator, p e defaulting to the string learned, and tie defaulting to false. Call the parent constructor. Store d, vocab and tie."

Line 387 does not close its parenthesis, so the argument list continues on line 388. Line 390 is a tuple assignment of three attributes.

<!-- lbl:code/09_transformer_numpy_backprop.py:391-395 -->
```python
        self.embed = Embedding(vocab, d, rng)
        if pe == "learned":
            self.pe = LearnedPositionalEncoding(max_len, d, rng)
        else:
            self.pe = SinusoidalPositionalEncoding(max_len, d)
```

**Say it aloud.** "embed is an Embedding of vocab by d. If p e equals learned, self dot p e is a learned positional encoding; otherwise a sinusoidal one."

`Embedding` and the two positional encodings are taught in part 8. The learned one has a parameter table of shape `(max_len, D)`; the sinusoidal one has no parameters.

<!-- lbl:code/09_transformer_numpy_backprop.py:396-400 -->
```python
        self.blocks = [Block(d, H, d_ff, rng) for _ in range(n_layers)]
        self.ln_f = LayerNorm(d)
        if not tie:
            self.head = Linear(d, vocab, rng, bias=False)

```

**Say it aloud.** "blocks is a list of n layers Blocks. l-n-f is a LayerNorm of d. If the weights are not tied, head is a Linear from d to vocab without bias."

Line 396 is a **list comprehension**: it runs `Block(d, H, d_ff, rng)` once per layer and collects the results in a Python list. The loop variable is `_`, the conventional name for a value that is not used. Each call draws new random weights, so the blocks differ. `named_parameters` (part 8) looks inside lists, which is how the parameters of `blocks[0]` got the names `blocks.0....` in the table of 9.1. `ln_f` is the final LayerNorm: a pre-LN stack leaves its output un-normalised, so one more normalisation comes before the output projection. With `tie=True` no `head` is created; the embedding matrix is used again at the output (lines 408 to 410).

<!-- lbl:code/09_transformer_numpy_backprop.py:401-404 -->
```python
    def forward(self, ids):                                 # ids (B, T)
        T = ids.shape[1]
        mask = causal_mask(T)                               # (1, 1, T, T)
        x = self.pe.forward(self.embed.forward(ids))        # (B, T, D)
```

**Say it aloud.** "Forward of ids. T is the second length of ids' shape. mask is the causal mask of T. x is the positional encoding's forward of the embedding's forward of ids."

<!-- lbl:code/09_transformer_numpy_backprop.py:405-407 -->
```python
        for blk in self.blocks:
            x = blk.forward(x, mask)
        h = self.ln_f.forward(x)                            # (B, T, D)
```

**Say it aloud.** "For each block in blocks: x becomes the block's forward of x and the mask. h is l-n-f's forward of x."

<!-- lbl:code/09_transformer_numpy_backprop.py:408-412 -->
```python
        if self.tie:
            self.h = h
            return h @ self.embed.params["W"].T             # (B, T, V)  logits
        return self.head.forward(h)                         # (B, T, V)

```

**Say it aloud.** "If tied: store h on self and return h matrix-multiplied by the transpose of the embedding matrix. Otherwise return head's forward of h."

**The mathematics.** Untied: $\text{logits}=h\,W_\text{head}$ with $W_\text{head}$ of shape `(D, V)`. Tied: $\text{logits}=h\,E^\top$ where $E$ is the embedding matrix of shape `(V, D)`. A **logit** is an unnormalised score; the loss module turns each row of $V$ logits into probabilities. In the tied branch the code writes the product itself instead of calling a `Linear`, so it must cache `h` itself for backward (line 409).

**[run here]**

```bash
OMP_NUM_THREADS=4 .venv/bin/python code/transformer_lbl/part9.py model_forward
```

<!-- t9:model_forward -->
```text
line 402  T = ids.shape[1] = 3
line 403  mask = causal_mask(T)                    (1, 1, 3, 3)
line 404  embed.forward(ids)                       (1, 3, 4)   then pe.forward -> x (1, 3, 4)
            embed.W[1] (row of id 1) = [-0.0536  0.0362  0.1304  0.0947]
            pe.W[0]    (position 0)  = [-0.0159  0.0541  0.0215  0.0355]
            x[0, 0] = their sum      = [-0.0695  0.0902  0.1519  0.1302]
line 406  x = blk.forward(x, mask)  (1 block)      (1, 3, 4)
line 407  h = ln_f.forward(x)                      (1, 3, 4)
            h[0] = [[-0.1589  0.4537 -1.5122  1.2174]
                    [-0.1028 -1.5215  0.3909  1.2334]
                    [-0.2945  0.1398 -1.3158  1.4705]]
line 411  logits = head.forward(h)                 (1, 3, 8)   (B, T, V)
            logits[0] = [[-0.8652 -0.2292 -0.8878  0.0901 -1.0459 -0.8505  0.1296 -1.5530]
                         [-0.8372 -2.1008  1.1957  0.7873  2.3714  0.2555  2.8208  1.9695]
                         [-0.9340 -0.7596 -0.6492  0.2330 -0.4285 -0.7281  0.7289 -0.9152]]
loss = 1.900145
len(model.blocks) = 1; type(model.blocks) = list; hasattr(model, 'head') = True
tie=True: hasattr(model, 'head') = False; parameters 276 (untied: 308); logits (1, 3, 8) = h @ embed.W.T, embed.W.T shape (4, 8)
pe='sinusoidal': type(model.pe) = SinusoidalPositionalEncoding; parameters 244
```

The forward pass, as a list of modules in order:

```text
ids -> embed -> pe -> blocks[0] -> ln_f -> head -> logits      (-> loss, outside the model)
```

<!-- lbl:code/09_transformer_numpy_backprop.py:413-420 -->
```python
    def backward(self, dlogits):                            # (B, T, V)
        if self.tie:
            E = self.embed.params["W"]                      # (V, D)
            dh = dlogits @ E                                # (B, T, D)
            # second gradient contribution to E (the first comes from the lookup)
            self.embed.grads["W"] += dlogits.reshape(-1, self.vocab).T @ self.h.reshape(-1, self.d)
        else:
            dh = self.head.backward(dlogits)
```

**Say it aloud.** "Backward of d logits. If tied: E is the embedding matrix; d h is d logits matrix-multiplied by E; add to the embedding's gradient the transpose of the flattened d logits matrix-multiplied by the flattened h. Otherwise d h is head's backward of d logits."

**The untied branch (line 420)** is `Linear.backward`: $dh=d\text{logits}\,W_\text{head}^\top$, and the layer stores $dW_\text{head}$.

**The tied branch (lines 415 to 418).** $\text{logits}=h\,E^\top$ is the matrix-product rule of 9.2 with $X=h$ and $W=E^\top$.

- $dX=dY\,W^\top$ gives $dh=d\text{logits}\,(E^\top)^\top=d\text{logits}\,E$: line 416.
- $dW=X^\top dY$ gives $d(E^\top)=h^\top d\text{logits}$, of shape `(D, V)`. The gradient of $E$ itself is the transpose: $dE=d\text{logits}^\top h$, of shape `(V, D)`: line 418, after both arrays are flattened to two axes with `reshape(-1, ...)`.
- $E$ is used **twice**: here at the output, and at the bottom in the lookup. The two contributions add. Line 418 writes the output contribution first; `embed.backward` adds the lookup contribution on line 425. From a cleared buffer, `=` on line 418 would give the same result for this first call. The `+=` preserves gradients from earlier backward calls too, as the Module contract requires.

<!-- lbl:code/09_transformer_numpy_backprop.py:421-428 -->
```python
        dx = self.ln_f.backward(dh)
        for blk in reversed(self.blocks):
            dx = blk.backward(dx)
        dx = self.pe.backward(dx)
        self.embed.backward(dx)
        return None


```

**Say it aloud.** "d x is l-n-f's backward of d h. For each block in the reversed list of blocks: d x becomes the block's backward of d x. d x becomes the positional encoding's backward of d x. Call the embedding's backward of d x. Return None."

> **How to think.** To read any backward method, open the forward method beside it and match the lines from the end. Each forward line `y = m.forward(x)` must have one backward line `dx = m.backward(dy)`. Each place where forward used a value twice must add the two gradient contributions in backward. Each parameter gradient must also preserve contributions from earlier backward calls until `zero_grad` clears it. If a forward line has no partner, the backward pass is incomplete.

Set the two passes side by side:

| Forward (lines 404–411) | Backward (lines 420–425) |
|---|---|
| `embed.forward(ids)` | `self.embed.backward(dx)` — last |
| `pe.forward(...)` | `dx = self.pe.backward(dx)` |
| `for blk in self.blocks: x = blk.forward(x, mask)` | `for blk in reversed(self.blocks): dx = blk.backward(dx)` |
| `h = self.ln_f.forward(x)` | `dx = self.ln_f.backward(dh)` |
| `self.head.forward(h)` | `dh = self.head.backward(dlogits)` — first |

The backward column is the forward column read from the bottom up. That is the chain rule for a composition: the last function applied is the first one differentiated. `reversed(seq)` returns "a reverse iterator" **[from docs]** ([Built-in Functions](https://docs.python.org/3/builtins/functions.html#reversed)); it does not copy or change the list.

<!-- py9:reversed -->
```python
blocks = ["block0", "block1", "block2"]
print("forward order :", [b for b in blocks])
print("backward order:", [b for b in reversed(blocks)])
print("the list is unchanged:", blocks)
```

Output **[run here]**:

<!-- py9out:reversed -->
```text
forward order : ['block0', 'block1', 'block2']
backward order: ['block2', 'block1', 'block0']
the list is unchanged: ['block0', 'block1', 'block2']
```

The method returns `None` (line 426): the input of the model is integer token ids, and an integer has no gradient. Lines 427 and 428 are blank.

**[run here]**

```bash
OMP_NUM_THREADS=4 .venv/bin/python code/transformer_lbl/part9.py model_backward
```

<!-- t9:model_backward -->
```text
line    statement                      shape           norm   max abs diff vs autograd
(loss)  dlogits = ce.backward()        (1, 3, 8)     0.5413   5.6e-17
420     dh = head.backward(dlogits)    (1, 3, 4)     0.5923   1.1e-16
421     dx = ln_f.backward(dh)         (1, 3, 4)     0.7205   2.2e-16
423     dx = blk.backward(dx)          (1, 3, 4)    16.6287   1.4e-14
424     dx = pe.backward(dx)           (1, 3, 4)    16.6287   1.4e-14
425     embed.backward(dx)             -> grads['embed.W'] (8, 4); returns None
dlogits[0] = [[ 0.0289  0.0546  0.0283  0.0752  0.0241  0.0294 -0.2551  0.0145]
              [ 0.0034  0.0010  0.0262  0.0174  0.0850  0.0102  0.1332 -0.2765]
              [ 0.0209  0.0249 -0.3055  0.0673  0.0347  0.0257  0.1105  0.0213]]
dx at the bottom [0] = [[ -0.0433   0.5791   0.4945  -1.0303]
                        [-14.0306   2.0335   6.9745   5.0226]
                        [ -0.0133   0.0701  -0.0537  -0.0031]]
rows of embed.W that received gradient: [1, 6, 7]  (the ids were [[1, 6, 7]] )
grads['embed.W'][1]  (= dx[0, 0], id 1 sat at position 0) = [-0.0433  0.5791  0.4945 -1.0303]
grads['pe.W'] rows that received gradient: [0, 1, 2]
step-by-step trace vs model.backward(): max abs diff over all parameters 0.0e+00
model.backward(...) returns None
```

Read the table from the top. The gradient enters as `dlogits` with norm 0.5413, passes the head (0.5923), the final LayerNorm (0.7205) and the block (16.6287), and arrives at the embedding. Each stage agrees with the gradient PyTorch stores on the same tensor. The embedding rows that received gradient are rows 1, 6 and 7: exactly the ids of the input. Row 1 equals `dx[0, 0]`, because id 1 sat at position 0. The step-by-step trace of this lesson and the file's own `model.backward` give identical gradients for all parameters (difference 0).

**The tied model.**

**[run here]**

```bash
OMP_NUM_THREADS=4 .venv/bin/python code/transformer_lbl/part9.py model_tied
```

<!-- t9:model_tied -->
```text
line 415  E = embed.W                (8, 4)  (V, D)
line 416  dh = dlogits @ E           (1, 3, 8) @ (8, 4) -> (1, 3, 4)
line 418  dlogits.reshape(-1, V).T   (8, 3)  @  h.reshape(-1, D) (3, 4) -> (8, 4)
gradient of the tied matrix E = contribution of the output projection + contribution of the lookup
  rows touched by the output projection: [0, 1, 2, 3, 4, 5, 6, 7]
  rows touched by the lookup:            [1, 6, 7]
  row 6: from the output = [ 0.0324 -0.1814  0.4104 -0.2613]
  row 6: from the lookup = [ 1.5176 -0.7320 -0.1767 -0.6089]
  row 6: total           = [ 1.5500 -0.9134  0.2337 -0.8703]
  total vs autograd: 4.4e-16; output part alone vs autograd: 1.5176
  total vs finite differences: rel err 1.32e-07
```

The output projection touches every row of $E$ (every token gets a logit). The lookup touches only rows 1, 6 and 7. For row 6 the two contributions are printed separately and their sum is the total. The total agrees with autograd to $4\cdot10^{-16}$; the output part alone is wrong by 1.5176. That is the effect of omitting the lookup backward call on line 425. Replacing `+=` with `=` on line 418 instead loses gradients from earlier backward calls, not the lookup contribution that arrives later in this call.

**Check yourself.** A model has `n_layers=3`. In which order does `backward` visit the blocks, and why? *(`blocks[2]`, `blocks[1]`, `blocks[0]`. `blocks[2].backward` needs the gradient of its own output, which is the model's `dx` after `ln_f.backward`; its result is the gradient of `blocks[1]`'s output; and so on.)*

## 9.14 Gradient checking: the central difference and its error

Every "vs finite differences" line above came from one idea. The derivative is defined as a limit of difference quotients. A computer cannot take a limit, but it can use a small step. If the hand-written gradient agrees with the difference quotient at a random input, that is strong evidence that the formula and its code are right for inputs of that kind. It is not a proof: section 9.17 lists what the check cannot see. This section derives how good the approximation is, and why "small" has a best value.

### Two difference quotients

Let $f$ be a function of one number $x$, and let $\varepsilon$ ("epsilon", the step) be a small positive number.

$$\text{one-sided:}\quad\frac{f(x+\varepsilon)-f(x)}{\varepsilon}\qquad\qquad\text{central:}\quad\frac{f(x+\varepsilon)-f(x-\varepsilon)}{2\varepsilon}$$

### The error order, from the Taylor series

Here **smooth** means that the needed derivatives exist and vary continuously over the perturbation interval. A nonzero ReLU input at the centre is not enough: an endpoint can lie across zero. For $f(x)=\max(0,x)$ at $x=\varepsilon/2$, the local derivative is 1, but the central quotient is $(3\varepsilon/2-0)/(2\varepsilon)=3/4$. This exact-arithmetic check prints both slopes:

<!-- py9:relu_interval -->
```python
from fractions import Fraction

eps = Fraction(1, 1024)
x = eps / 2
relu = lambda v: max(Fraction(0), v)
print("central slope:", (relu(x + eps) - relu(x - eps)) / (2 * eps))
print("local slope:", 1 if x > 0 else 0)
```

Output **[run here]**:

<!-- py9out:relu_interval -->
```text
central slope: 3/4
local slope: 1
```

For a parameter check in this model, record each ReLU's input and sign at the centre and at both perturbed forward passes. A changed sign shows that the interval crosses a boundary: reduce the step and check again. Matching endpoint signs are a useful diagnostic, not a proof that a nonlinear path never crosses zero inside the interval. The Taylor argument below assumes the whole interval stays in a smooth region. Restore a fresh forward pass at the unperturbed parameters before using any cached values for backward.

The **Taylor series** writes the value of a smooth function near $x$ in terms of its derivatives at $x$:

$$f(x+\varepsilon)=f(x)+\varepsilon f'(x)+\frac{\varepsilon^2}{2}f''(x)+\frac{\varepsilon^3}{6}f'''(x)+\dots$$

Replace $\varepsilon$ by $-\varepsilon$. Odd powers change sign, even powers do not:

$$f(x-\varepsilon)=f(x)-\varepsilon f'(x)+\frac{\varepsilon^2}{2}f''(x)-\frac{\varepsilon^3}{6}f'''(x)+\dots$$

*One-sided.* Subtract $f(x)$ from the first series and divide by $\varepsilon$:

$$\frac{f(x+\varepsilon)-f(x)}{\varepsilon}=f'(x)+\frac{\varepsilon}{2}f''(x)+\dots$$

The error is $\frac{\varepsilon}{2}f''(x)$ plus smaller terms. It is proportional to $\varepsilon$. We say the one-sided quotient is "first order", written $O(\varepsilon)$.

*Central.* Subtract the second series from the first. The terms $f(x)$ cancel. The terms with $f''$ cancel, because they have the same sign in both series. The terms with $f'$ and $f'''$ double:

$$f(x+\varepsilon)-f(x-\varepsilon)=2\varepsilon f'(x)+\frac{\varepsilon^3}{3}f'''(x)+\dots$$

Divide by $2\varepsilon$:

$$\frac{f(x+\varepsilon)-f(x-\varepsilon)}{2\varepsilon}=f'(x)+\frac{\varepsilon^2}{6}f'''(x)+\dots$$

The leading error term is $\frac{\varepsilon^2}{6}f'''(x)$. When this term dominates, the error is proportional to $\varepsilon^2$: "second order", $O(\varepsilon^2)$. Ten times smaller $\varepsilon$ then gives about a hundred times smaller error, for the price of the same two function evaluations. This error is called the **truncation error**, because it comes from cutting the series off.

### The other error: round-off

A float64 number carries about 16 significant decimal digits. The spacing of floats near 1 is the **machine epsilon** $u=2^{-52}\approx2.22\cdot10^{-16}$: "the difference between 1.0 and the next smallest representable float larger than 1.0" **[from docs]** ([numpy.finfo](https://numpy.org/doc/stable/reference/generated/numpy.finfo.html)). So each computed value of $f$ is wrong by about $u\,|f|$. The two values $f(x+\varepsilon)$ and $f(x-\varepsilon)$ are almost equal, their difference is tiny, and the error $u|f|$ stays the same size. Dividing by $2\varepsilon$ gives a **round-off error** of about

$$\frac{u\,|f|}{\varepsilon}.$$

It **grows** as $\varepsilon$ shrinks.

### The best step

Add the two errors: $E(\varepsilon)\approx\dfrac{\varepsilon^2}{6}|f'''|+\dfrac{u|f|}{\varepsilon}$. The first term falls and the second rises as $\varepsilon$ gets smaller, so the sum has a minimum. Set the derivative with respect to $\varepsilon$ to zero:

$$\frac{\varepsilon}{3}|f'''|-\frac{u|f|}{\varepsilon^2}=0\quad\Longrightarrow\quad\varepsilon^3=\frac{3u|f|}{|f'''|}\quad\Longrightarrow\quad\varepsilon_\text{best}=\Big(\frac{3u|f|}{|f'''|}\Big)^{1/3}.$$

When $|f|$ and $|f'''|$ are of similar size this is about $u^{1/3}\approx6\cdot10^{-6}$. That is why $10^{-5}$ is the usual choice, and the file's default. If the third derivative is large, the best step is smaller.

### Checking the derivation on a function with known derivatives

For $f(x)=e^x$ every derivative at $x=1$ equals $e$, so the leading truncation-error estimates are $\varepsilon e/2$ and $\varepsilon^2e/6$. They omit higher-order terms and round-off.

**[run here]**

```bash
OMP_NUM_THREADS=4 .venv/bin/python code/transformer_lbl/part9.py taylor
```

<!-- t9:taylor -->
```text
f(x) = exp(x) at x = 1: every derivative equals e = 2.718281828459045
    eps   one-sided error  predicted eps*e/2    central error  predicted eps^2*e/6
  1e-01         1.406e-01          1.359e-01        4.533e-03            4.530e-03
  1e-02         1.364e-02          1.359e-02        4.530e-05            4.530e-05
  1e-03         1.360e-03          1.359e-03        4.530e-07            4.530e-07
  1e-04         1.359e-04          1.359e-04        4.531e-09            4.530e-09
ten times smaller eps: the one-sided error falls 10x, the central error 100x
machine epsilon of float64 = 2.220e-16;  round-off in the central difference ~ u*|f|/eps
    eps   central error   u*|f|/eps
  1e-06       1.635e-10   6.036e-10
  1e-08       6.603e-09   6.036e-08
  1e-10       6.727e-07   6.036e-06
  1e-12       2.103e-04   6.036e-04
predicted best eps for this f = (3u)^(1/3) = 8.73e-06
```

The measured central errors equal the predicted ones to three digits, and the one-sided errors approach their prediction as $\varepsilon$ shrinks (the neglected terms are relatively larger for a first-order formula). The one-sided error falls by 10 per row and the central error by 100 per row: first order and second order. In the lower table truncation is negligible and the error *rises* as $\varepsilon$ shrinks; it stays below the estimate $u|f|/\varepsilon$ and follows its slope (ten times larger for ten times smaller $\varepsilon$, on average).

The whole idea in a few lines you can change:

<!-- py9:central -->
```python
import math

f, x = math.sin, 1.0                       # exact derivative: cos(1)
exact = math.cos(1.0)
for eps in (1e-2, 1e-5, 1e-8, 1e-11):
    one_sided = (f(x + eps) - f(x)) / eps
    central = (f(x + eps) - f(x - eps)) / (2 * eps)
    print(f"eps={eps:.0e}  one-sided error {abs(one_sided - exact):.1e}  central error {abs(central - exact):.1e}")
```

Output **[run here]**:

<!-- py9out:central -->
```text
eps=1e-02  one-sided error 4.2e-03  central error 9.0e-06
eps=1e-05  one-sided error 4.2e-06  central error 1.1e-11
eps=1e-08  one-sided error 3.0e-09  central error 2.6e-09
eps=1e-11  one-sided error 1.2e-06  central error 1.2e-06
```

### The U-shaped curve, measured on the tiny model

Now the real case: the loss of the tiny model as a function of each of its 308 parameters. The reference is the hand-written gradient, which section 9.17 shows to equal autograd's to $10^{-14}$.

**[run here]**

```bash
OMP_NUM_THREADS=4 .venv/bin/python code/transformer_lbl/part9.py eps_curve
```

<!-- t9:eps_curve -->
```text
tiny model, seed 0, all 308 parameters; error = max |numeric - analytic| over every parameter
    eps     central   one-sided   central, rel_error()
  1e-01    1.17e+01    1.34e+01               1.00e+00
  1e-02    2.06e+00    5.20e+00               2.11e-01
  1e-03    2.39e-02    4.28e-01               2.66e-03
  1e-04    2.40e-04    4.11e-02               2.67e-05
  1e-05    2.40e-06    4.10e-03               1.24e-07
  1e-06    2.37e-08    4.09e-04               1.00e+00
  1e-07    3.20e-09    4.09e-05               1.00e+00
  1e-08    3.68e-08    4.08e-06               5.31e-05
  1e-09    3.60e-07    5.82e-07               1.00e+00
  1e-10    3.28e-06    5.50e-06               1.00e+00
  1e-11    3.13e-05    5.35e-05               1.00e+00
  1e-12    3.10e-04    4.07e-04               1.00e+00
  1e-13    3.21e-03    4.59e-03               1.00e+00
smallest central error 3.20e-09 at eps = 1e-07; smallest one-sided error 5.82e-07 at eps = 1e-09
```

Gradient-check error against step size for the tiny model: a U-shaped curve for the central difference with its minimum at 1e-7, and a higher curve for the one-sided difference (local/historical artifact omitted)

The refreshed figure uses the same measurements as the table; the new evidence (local/historical artifact omitted) supersedes the earlier figure and sweep for this loss formula. Read the central column from the top.

- **Too large** ($10^{-1}$ to $10^{-6}$): truncation. From $10^{-3}$ to $10^{-6}$ each row is a hundred times smaller than the one above ($2.39\cdot10^{-2}$, $2.40\cdot10^{-4}$, $2.40\cdot10^{-6}$, $2.37\cdot10^{-8}$): the $\varepsilon^2$ law of the derivation. At $10^{-1}$ the "small step" is as large as the weights themselves and the number is meaningless.
- **Too small** ($10^{-8}$ and below): round-off. Each row is about ten times *larger* than the one above: the $1/\varepsilon$ law.
- **The minimum** is $3.20\cdot10^{-9}$ at $\varepsilon=10^{-7}$. It is smaller than the $6\cdot10^{-6}$ of the rule of thumb because this model has large third derivatives: the LayerNorm row with $1/\sigma=42$ (9.5). The table gives the size. In the truncation rows the leading error estimate is $\frac{\varepsilon^2}{6}|f'''|$; at $\varepsilon=10^{-5}$ it is $2.40\cdot10^{-6}$, so $|f'''|\approx6\cdot2.40\cdot10^{-6}/10^{-10}\approx1.4\cdot10^{5}$ for the worst parameter. Put that into the formula for the best step with $|f|=1.9$ (the loss): $\varepsilon_\text{best}=(3\cdot2.22\cdot10^{-16}\cdot1.9/1.4\cdot10^{5})^{1/3}\approx2\cdot10^{-7}$. The measured minimum, at $10^{-7}$ on a grid of powers of ten, agrees.
- **One-sided** is worse at every step, and its best error, $5.82\cdot10^{-7}$, is about 180 times larger than the central best.

The last column applies the file's own `rel_error` (9.15). It reads $1.24\cdot10^{-7}$ at the default $\varepsilon=10^{-5}$ and then jumps to 1.00 at $10^{-6}$ and $10^{-7}$, although the absolute error there is smaller. The cause is one parameter, the key bias `blocks.0.attn.wk.b`. Its true gradient is zero (9.11). At $\varepsilon=10^{-6}$ its numeric gradient is round-off of size $1.1\cdot10^{-10}$, just above the function's noise floor of $10^{-10}$, and "zero against $1.1\cdot10^{-10}$" has relative error 1. The size has a simple origin. The two losses $L(\theta+\varepsilon)$ and $L(\theta-\varepsilon)$ should be equal for this parameter, and they differ by one float spacing of the loss, $2.2\cdot10^{-16}$; divided by $2\varepsilon$ that is $1.1\cdot10^{-16}/\varepsilon$: $1.1\cdot10^{-11}$ at $\varepsilon=10^{-5}$ (below the floor) and $1.1\cdot10^{-10}$ at $\varepsilon=10^{-6}$ (above it). At $\varepsilon=10^{-8}$ the column reads $5.31\cdot10^{-5}$ and not 1.00 because there the two losses happen to be equal to the last bit, so the numeric gradient of the key bias is exactly zero; that row is luck, not a better step. The noise floor was chosen for $\varepsilon=10^{-5}$. **A step size and a tolerance belong together**; changing one without the other produces a false alarm.

## 9.15 The code of the gradient check

<!-- lbl:code/09_transformer_numpy_backprop.py:452-456 -->
```python
# =============================================================================
# 15.10 Gradient checking
# =============================================================================


```

A comment banner and two blank lines.

<!-- lbl:code/09_transformer_numpy_backprop.py:457-463 -->
```python
def numerical_gradient(loss_fn, x, eps=1e-5):
    """Central differences on every entry of x (perturbed in place)."""
    g = np.zeros_like(x)
    it = np.nditer(x, flags=["multi_index"])
    for _ in it:
        idx = it.multi_index
        old = x[idx]
```

**Say it aloud.** "Define numerical gradient of loss f n, x and eps, default ten to the minus five. g is an array of zeros shaped like x. it is an n-d iterator over x with the multi-index flag. For each step of the iterator: idx is the iterator's multi-index; old is the entry of x at idx."

**What each name holds.** `loss_fn` is a function of **no arguments** that returns the loss as one float. It reads `x` from the surrounding scope. `x` is the array whose gradient is wanted; it is changed in place and restored. `g` will hold the result: `np.zeros_like` returns "an array of zeros with the same shape and type as a given array" **[from docs]** ([numpy.zeros_like](https://numpy.org/doc/stable/reference/generated/numpy.zeros_like.html)). `np.nditer` is an "Efficient multi-dimensional iterator object to iterate over arrays", and its flag "multi_index causes a multi-index, or a tuple of indices with one per iteration dimension, to be tracked" **[from docs]** ([numpy.nditer](https://numpy.org/doc/stable/reference/generated/numpy.nditer.html)). The loop variable is `_`: only the index is used. `old` is a copy of one number.

**Why an iterator.** The function must work for an array of any number of axes: a bias of shape `(4,)`, a weight of shape `(4, 8)`, an activation of shape `(1, 2, 3, 2)`. One loop over multi-indices replaces nested loops of unknown depth.

<!-- lbl:code/09_transformer_numpy_backprop.py:464-470 -->
```python
        x[idx] = old + eps
        fp = loss_fn()
        x[idx] = old - eps
        fm = loss_fn()
        x[idx] = old
        g[idx] = (fp - fm) / (2 * eps)
    return g
```

**Say it aloud.** "Set the entry to old plus eps. f p is the loss. Set the entry to old minus eps. f m is the loss. Put old back. The gradient entry is f p minus f m, divided by two eps. After the loop, return g."

**The mathematics.** For each entry $\theta$ of the array, with all other entries fixed:

$$g_\theta=\frac{L(\theta+\varepsilon)-L(\theta-\varepsilon)}{2\varepsilon}.$$

This is the central difference of 9.14, applied once per entry. Line 468 restores the entry; without it every later entry would be measured on a damaged array.

**[run here]**

```bash
OMP_NUM_THREADS=4 .venv/bin/python code/transformer_lbl/part9.py numgrad
```

<!-- t9:numgrad -->
```text
x = [[1.0, 2.0], [3.0, 4.0]]   loss_fn() = sum(x**2) = 30.0   exact gradient 2x = [[2.0, 4.0], [6.0, 8.0]]
np.nditer(x, flags=['multi_index']) visits: (0, 0), (0, 1), (1, 0), (1, 1)
entry (1, 0): old = 3.0, f(old+eps) = 30.0000600001, f(old-eps) = 29.9999400001
  (fp - fm)/(2*eps) ≈ (0.000120000000)/2e-05 ≈ 6.0000000001   exact: 6.0
numerical_gradient(f, x) = [[2.00000000 4.00000000] [6.00000000 8.00000000]]
x after the call (restored): [[1.0, 2.0], [3.0, 4.0]]
MISTAKE 1, an integer array: numerical_gradient -> [[49999, 150000], [249999, 350000]]  dtype int64  (old + 1e-5 is stored as the same integer)
MISTAKE 2, a float32 array:  numerical_gradient -> [[1.9073 4.0054] [6.1035 8.0109]]  max abs err 1.04e-01
MISTAKE 3, loss_fn reads a different array than the one perturbed -> [[0.0, 0.0], [0.0, 0.0]]
cost: two loss evaluations per entry; the tiny model has 308 parameters -> 616 forward passes
```

By hand for entry $(1,0)$ of $x$, where $x=3$ and the loss is the sum of squares: $f(3+\varepsilon)-f(3-\varepsilon)=(3+\varepsilon)^2-(3-\varepsilon)^2=12\varepsilon$, and $12\varepsilon/(2\varepsilon)=6$. The exact gradient is $2x=6$. For a quadratic the third derivative is zero, so the central difference has no truncation error at all.

The three mistakes are real outputs.

1. **An integer array.** `old + 1e-5` is stored back into an integer array and becomes the same integer on the way up, and `old - 1e-5` is truncated to the integer below. The "gradient" is garbage of size 50,000 to 350,000 (the true values are 2 to 8), and `g` itself is an integer array because `zeros_like` copies the type. Check `x.dtype` first.
2. **A float32 array.** float32 has about 7 significant digits. The printed gradient has errors of 0.1. This is why the file's docstring says "Everything is float64 so that numerical gradient checks are meaningful". PyTorch's own checker says the same: its default values "are designed for input of double precision" **[from docs]** ([torch.autograd.gradcheck](https://docs.pytorch.org/docs/stable/generated/torch.autograd.gradcheck.gradcheck.html)).
3. **The wrong array.** If `loss_fn` reads a different array than the one being perturbed (for example a copy), nothing it computes changes, and the gradient is all zeros.

**The cost.** Two loss evaluations per entry: 616 forward passes for the 308 parameters of the tiny model. Backpropagation gives all 308 in one backward pass. A gradient check is a test, never a training method.

<!-- lbl:code/09_transformer_numpy_backprop.py:471-472 -->
```python


```

Two blank lines.

<!-- lbl:code/09_transformer_numpy_backprop.py:473-479 -->
```python
def rel_error(analytic, numeric, noise=1e-10):
    """Largest entry-wise relative error  |a - n| / (|a| + |n|).

    Central differences in float64 with eps=1e-5 carry roundoff noise of about
    machine-eps * |L| / eps ~ 1e-11. An entry whose absolute error is below
    `noise` is therefore counted as exact; otherwise a gradient that is truly
    zero (e.g. the key bias of attention) would look "100% wrong"."""
```

**Say it aloud.** "Define rel error of analytic, numeric and noise, default ten to the minus ten." The rest is the docstring: it states the formula $|a-n|/(|a|+|n|)$ and explains the noise floor.

**The mathematics.** For one entry with analytic value $a$ and numeric value $n$:

$$\text{relative error}=\frac{|a-n|}{|a|+|n|}.$$

It is 0 when the two are equal and 1 when they have opposite signs or when exactly one of them is zero. It does not change when both are multiplied by the same factor: a gradient of size $10^{-3}$ is held to the same number of correct digits as a gradient of size 1. That is the reason to use it instead of the absolute error $|a-n|$.

<!-- lbl:code/09_transformer_numpy_backprop.py:480-484 -->
```python
    diff = np.abs(analytic - numeric)
    den = np.maximum(np.abs(analytic) + np.abs(numeric), noise)
    return float(np.where(diff < noise, 0.0, diff / den).max())


```

**Say it aloud.** "diff is the absolute value of analytic minus numeric. den is the larger of: the absolute value of analytic plus the absolute value of numeric, and noise. Return, as a float, the maximum of: zero where diff is below noise, diff over den elsewhere."

**Line by line.** Line 480 is $|a-n|$ for every entry. Line 481 is the denominator, kept away from zero by `np.maximum(..., noise)`: when both values are zero the division would be $0/0$. Line 482 does two things. `np.where(diff < noise, 0.0, diff / den)` counts an entry as exact when its absolute error is below the noise floor. `.max()` returns the worst entry: one wrong entry among thousands must fail the check. Lines 483 and 484 are blank.

**[run here]**

```bash
OMP_NUM_THREADS=4 .venv/bin/python code/transformer_lbl/part9.py relerr
```

<!-- t9:relerr -->
```text
case                               analytic        numeric     |a-n|  rel_error  no noise floor
agree to 7 digits                         1      1.0000001   1.0e-07   5.00e-08        5.00e-08
same, both 1000x smaller              0.001   0.0010000001   1.0e-10   5.00e-08        5.00e-08
analytic is doubled                       2              1   1.0e+00   3.33e-01        3.33e-01
analytic is sqrt(2) too large      1.414214              1   4.1e-01   1.72e-01        1.72e-01
sign flipped                             -1              1   2.0e+00   1.00e+00        1.00e+00
true zero vs round-off                    0          2e-11   2.0e-11   0.00e+00        1.00e+00
true zero vs a real 1e-6                  0          1e-06   1.0e-06   1.00e+00        1.00e+00
the function returns the LARGEST entry-wise value: 0.0476 for a = [1, 2, 3], n = [1, 2, 3.3]  (0.3/6.3)
range: 0 (identical) to 1 (opposite signs, or one of the two is zero)
```

Read the rows.

- Rows 1 and 2: the relative error is the same, $5\cdot10^{-8}$, although the absolute error differs by a factor of 1000.
- Row 3: a gradient that is exactly twice too large gives $1/3$. Row 4: a factor $\sqrt2$ too large gives 0.172. A clean constant in a gradient check points to a missing or extra scalar factor.
- Row 5: a sign error gives 1.
- Rows 6 and 7 are the noise floor at work. A true zero against round-off of $2\cdot10^{-11}$ is counted as exact; without the floor it would read 1.00, "100 % wrong". A true zero against a real $10^{-6}$ still reads 1.00: the floor does not hide a real error.

<!-- lbl:code/09_transformer_numpy_backprop.py:485-492 -->
```python
def check(label, loss_fn, analytic, array, eps=1e-5, verbose=True):
    numeric = numerical_gradient(loss_fn, array, eps)
    err = rel_error(analytic, numeric)
    if verbose:
        print(f"  {label:<34s} max rel err {err:.2e}   max abs err {np.abs(analytic - numeric).max():.1e}")
    return err


```

**Say it aloud.** "Define check of label, loss f n, analytic, array, eps and verbose. numeric is the numerical gradient. err is the relative error. If verbose, print the label padded to 34 characters, the error and the largest absolute error. Return err."

`check` joins the two functions above. `analytic` is the gradient your `backward` produced; `array` is the array it belongs to. In the f-string on line 489, `{label:<34s}` left-aligns the label in a field of 34 characters, `{err:.2e}` prints the number in scientific notation with two decimals, and `{...:.1e}` with one. Lines 491 and 492 are blank.

<!-- lbl:code/09_transformer_numpy_backprop.py:493-498 -->
```python
def _objective(y, R):
    """Turn any output y into a scalar: L = sum(y * R) for a fixed random R.
    Then dL/dy = R, which we feed to backward()."""
    return float((y * R).sum())


```

**Say it aloud.** "Define underscore objective of y and R. Return, as a float, the sum of y times R."

**Why it exists.** `backward` needs an upstream gradient, and a gradient is defined for a scalar. A module such as LayerNorm outputs an array, not a loss. The function turns any output $y$ into one number, $L=\sum_i y_iR_i$, with a fixed array $R$ of random numbers. Then $\partial L/\partial y_i=R_i$: the upstream gradient is $R$ itself. So the recipe for checking a module is: draw $R$; call `forward`, then `backward(R)`; compare the result with the numerical gradient of $\sum y\odot R$. The leading underscore in the name is the Python convention for "internal helper".

**Why $R$ is random and not all ones.** With $R=1$ the objective is the plain sum of the outputs. For a softmax that sum is always 1, so every gradient would be zero and a wrong backward that returns zeros would pass. A random $R$ gives every output entry its own weight.

**[run here]**

```bash
OMP_NUM_THREADS=4 .venv/bin/python code/transformer_lbl/part9.py check_fn
```

<!-- t9:check_fn -->
```text
_objective(y, R) = sum(y*R):  y = [[1, 2], [3, 4]], R = [[1, 0], [0, -1]] -> -3.0
  linear dW (3x2)                    max rel err 0.00e+00   max abs err 8.8e-12
returned: 0.00e+00
  linear dx                          max rel err 0.00e+00   max abs err 1.8e-11
  linear dx, DOUBLED on purpose      max rel err 3.33e-01   max abs err 8.7e-01
verbose=False prints nothing and returns 0.00e+00
```

The third `check` line is a **negative control**: the same gradient doubled on purpose. The check reports 0.333, the value of row 3 above. A check that cannot fail proves nothing; this one fails when it should.

## 9.16 The check suite, run for real

`gradient_check_all` applies the recipe to every component of the file, then to the whole model. Each block of lines has the same four moves: build the module; draw an input and an $R$; run `forward`, `zero_grad`, `backward(R)`; call `check` for each array.

> **How to think.** Reading a test suite, ask of each block: which hard case does it construct on purpose (a repeated id, a non-trivial gain, a mask, an ignored target)? Which arrays does it check, and is at least one of them far from the output? Could this check fail if the code were wrong? Section 9.16 ends by answering the last question with deliberately broken formulas.

<!-- lbl:code/09_transformer_numpy_backprop.py:499-504 -->
```python
def gradient_check_all(verbose=True, seed=0):
    """Numerically check every component. Returns {label: max rel err}."""
    rng = np.random.default_rng(seed)
    errs = {}
    B, T, D, H, V, Dff = 2, 4, 8, 2, 7, 12

```

**Say it aloud.** "Define gradient check all with verbose and seed. Make a random generator from the seed. errs is an empty dictionary. B, T, D, H, V, D f f are two, four, eight, two, seven, twelve."

The sizes are small on purpose: the numerical gradient costs two forward passes per entry. Most of them differ from each other ($T=4$, $D=8$, $V=7$, $D_\text{ff}=12$), so that most transposed or mis-shaped arrays fail loudly instead of fitting by accident. One coincidence remains: $D_k=D/H=8/2=4$ equals $T=4$. With these sizes a forward that wrote `Q @ K` without the transpose of $K$ would raise no shape error. The suite still catches a wrong transpose, because it compares numbers and not shapes.

<!-- lbl:code/09_transformer_numpy_backprop.py:505-512 -->
```python
    # (a) embedding
    emb = Embedding(V, D, rng)
    ids = rng.integers(0, V, (B, T)); ids[0, 1] = ids[0, 2]   # a repeated id
    R = rng.normal(size=(B, T, D))
    emb.forward(ids); emb.zero_grad(); emb.backward(R)
    errs["embedding dW"] = check("embedding dW", lambda: _objective(emb.forward(ids), R),
                                 emb.grads["W"], emb.params["W"], verbose=verbose)

```

The embedding (part 8). Line 507 holds two statements separated by `;`. The second one, `ids[0, 1] = ids[0, 2]`, forces a **repeated id** in the batch, because a naive embedding backward, written with `+=` on a fancy index, has a bug that appears only when an id repeats. The file avoids the bug with `np.add.at`, and this check exercises that repeated-id case (part 8: `np.add.at` against `+=`; "results are accumulated for elements that are indexed more than once" **[from docs]**, [numpy.ufunc.at](https://numpy.org/doc/stable/reference/generated/numpy.ufunc.at.html)). A good check suite constructs the hard case on purpose. Line 509 is the recipe: `forward`, `zero_grad`, `backward(R)`. Lines 510 and 511 call `check` with a `lambda`: an anonymous function ("Lambda expressions ... are used to create anonymous functions" **[from docs]**, [Python reference: lambda](https://docs.python.org/3/reference/expressions.html#lambda)) of no arguments that recomputes the objective from the current, perturbed weights.

**[run here]**

```bash
OMP_NUM_THREADS=4 .venv/bin/python code/transformer_lbl/part9.py suite_setup
```

<!-- t9:suite_setup -->
```text
ids drawn:            [[6, 3, 6, 5], [4, 1, 5, 0]]
after ids[0,1]=ids[0,2]: [[6, 6, 6, 5], [4, 1, 5, 0]]  (id 6 now appears 3 times)
rows of emb.grads['W'] that are non-zero: [0, 1, 4, 5, 6]  ids present: [0, 1, 4, 5, 6]
gradient_check_all(verbose=False) returns a dict with 25 entries; first three:
  'embedding dW': 0.00e+00
  'learned PE dW': 0.00e+00
  'learned PE dx': 0.00e+00
whole model, tie=False: 1240 parameters -> 2480 loss evaluations
whole model, tie=True: 1184 parameters -> 2368 loss evaluations
late binding: [f() for f in [lambda: i for i in range(3)]] = [2, 2, 2]
```

The last line of this transcript is a warning about `lambda`. A lambda looks its variables up "when the lambda is called — not when it is defined" **[from docs]** ([Programming FAQ](https://docs.python.org/3/faq/programming.html#why-do-lambdas-defined-in-a-loop-with-different-values-all-return-the-same-result)). Three lambdas made in a loop all return the last value, 2. The suite is safe because each `check` call runs its lambda at once, before the names `x` and `R` are bound to the next component's arrays.

<!-- lbl:code/09_transformer_numpy_backprop.py:513-519 -->
```python
    # (b) learned positional encoding
    pe = LearnedPositionalEncoding(6, D, rng)
    x = rng.normal(size=(B, T, D)); R = rng.normal(size=(B, T, D))
    pe.forward(x); pe.zero_grad(); dx = pe.backward(R)
    errs["learned PE dW"] = check("learned PE dW", lambda: _objective(pe.forward(x), R),
                                  pe.grads["W"], pe.params["W"], verbose=verbose)
    errs["learned PE dx"] = check("learned PE dx", lambda: _objective(pe.forward(x), R), dx, x, verbose=verbose)
```

The learned positional encoding: its table `W` and its input `x` are both checked (lines 517 to 519). `pe.backward(R)` returns `dx`, and the same objective is differentiated with respect to two different arrays.

<!-- lbl:code/09_transformer_numpy_backprop.py:520-523 -->
```python
    spe = SinusoidalPositionalEncoding(6, D)
    spe.forward(x); dx = spe.backward(R)
    errs["sinusoidal PE dx"] = check("sinusoidal PE dx", lambda: _objective(spe.forward(x), R), dx, x, verbose=verbose)

```

The sinusoidal positional encoding has no parameters, so only `dx` is checked.

<!-- lbl:code/09_transformer_numpy_backprop.py:524-532 -->
```python
    # (c) linear
    lin = Linear(D, 5, rng)
    x = rng.normal(size=(B, T, D)); R = rng.normal(size=(B, T, 5))
    lin.forward(x); lin.zero_grad(); dx = lin.backward(R)
    f = lambda: _objective(lin.forward(x), R)
    errs["linear dW"] = check("linear dW", f, lin.grads["W"], lin.params["W"], verbose=verbose)
    errs["linear db"] = check("linear db", f, lin.grads["b"], lin.params["b"], verbose=verbose)
    errs["linear dx"] = check("linear dx", f, dx, x, verbose=verbose)

```

The linear layer: weight, bias and input. Line 528 gives the lambda a name, `f`, because three checks share it.

<!-- lbl:code/09_transformer_numpy_backprop.py:533-538 -->
```python
    # (d) relu
    relu = ReLU()
    x = rng.normal(size=(B, T, D)); R = rng.normal(size=(B, T, D))
    relu.forward(x); dx = relu.backward(R)
    errs["relu dx"] = check("relu dx", lambda: _objective(relu.forward(x), R), dx, x, verbose=verbose)

```

ReLU: no parameters, one check.

<!-- lbl:code/09_transformer_numpy_backprop.py:539-548 -->
```python
    # (e) layernorm
    ln = LayerNorm(D)
    ln.params["gamma"][:] = rng.normal(1, 0.3, D); ln.params["beta"][:] = rng.normal(0, 0.3, D)
    x = rng.normal(size=(B, T, D)) * 2 + 1; R = rng.normal(size=(B, T, D))
    ln.forward(x); ln.zero_grad(); dx = ln.backward(R)
    f = lambda: _objective(ln.forward(x), R)
    errs["layernorm dgamma"] = check("layernorm dgamma", f, ln.grads["gamma"], ln.params["gamma"], verbose=verbose)
    errs["layernorm dbeta"] = check("layernorm dbeta", f, ln.grads["beta"], ln.params["beta"], verbose=verbose)
    errs["layernorm dx"] = check("layernorm dx", f, dx, x, verbose=verbose)

```

**LayerNorm.** Line 541 replaces $\gamma$ and $\beta$ by random values near 1 and near 0. With the initial $\gamma=1$, $\beta=0$ a backward that forgot to multiply by $\gamma$ would pass; the random values close that hole. `[:] =` writes into the existing array instead of rebinding the name, so `ln.params` and `ln.grads` keep their shapes and identities. Line 542 draws an input with mean 1 and spread 2, so that the mean path and the standard-deviation path of 9.5 both carry weight. Lines 545 to 547 check $d\gamma$, $d\beta$ and $dx$.

<!-- lbl:code/09_transformer_numpy_backprop.py:549-554 -->
```python
    # (f) softmax
    sm = Softmax()
    s = rng.normal(size=(B, T, 5)) * 2; R = rng.normal(size=(B, T, 5))
    sm.forward(s); ds = sm.backward(R)
    errs["softmax ds"] = check("softmax ds", lambda: _objective(sm.forward(s), R), ds, s, verbose=verbose)

```

**Softmax**, with random $R$ for the reason given in 9.15.

<!-- lbl:code/09_transformer_numpy_backprop.py:555-565 -->
```python
    # (g) attention with causal mask
    att = Attention()
    Dk = D // H
    Q, K, Vv = (rng.normal(size=(B, H, T, Dk)) for _ in range(3))
    R = rng.normal(size=(B, H, T, Dk)); mask = causal_mask(T)
    att.forward(Q, K, Vv, mask); dQ, dK, dV = att.backward(R)
    f = lambda: _objective(att.forward(Q, K, Vv, mask), R)
    errs["attention dQ (causal)"] = check("attention dQ (causal)", f, dQ, Q, verbose=verbose)
    errs["attention dK (causal)"] = check("attention dK (causal)", f, dK, K, verbose=verbose)
    errs["attention dV (causal)"] = check("attention dV (causal)", f, dV, Vv, verbose=verbose)

```

**Attention with the causal mask.** Line 558 is a generator expression unpacked into three names: three independent random arrays of shape `(B, H, T, Dk)`. The value array is named `Vv` because `V` already means the vocabulary size. Lines 562 to 564 check the three returned gradients, with the mask in force in both the analytic and the numeric computation.

<!-- lbl:code/09_transformer_numpy_backprop.py:566-574 -->
```python
    # (h) multi-head self-attention
    mha = MultiHeadSelfAttention(D, H, rng)
    x = rng.normal(size=(B, T, D)); R = rng.normal(size=(B, T, D))
    mha.forward(x, mask); mha.zero_grad(); dx = mha.backward(R)
    f = lambda: _objective(mha.forward(x, mask), R)
    errs["MHA dx"] = check("MHA dx", f, dx, x, verbose=verbose)
    errs["MHA dWq"] = check("MHA dWq", f, mha.wq.grads["W"], mha.wq.params["W"], verbose=verbose)
    errs["MHA dWo"] = check("MHA dWo", f, mha.wo.grads["W"], mha.wo.params["W"], verbose=verbose)

```

**Multi-head self-attention.** `dx` is the sum of three paths (9.11); `dWq` is deep inside the module, behind the softmax; `dWo` is at its output. If any of the three `+=` lines were wrong, `MHA dx` would fail.

<!-- lbl:code/09_transformer_numpy_backprop.py:575-582 -->
```python
    # FFN
    ffn = FeedForward(D, Dff, rng)
    x = rng.normal(size=(B, T, D)); R = rng.normal(size=(B, T, D))
    ffn.forward(x); ffn.zero_grad(); dx = ffn.backward(R)
    f = lambda: _objective(ffn.forward(x), R)
    errs["FFN dx"] = check("FFN dx", f, dx, x, verbose=verbose)
    errs["FFN dW1"] = check("FFN dW1", f, ffn.w1.grads["W"], ffn.w1.params["W"], verbose=verbose)

```

The feed-forward network (part 8).

<!-- lbl:code/09_transformer_numpy_backprop.py:583-590 -->
```python
    # (i)+(k) block (residuals inside)
    blk = Block(D, H, Dff, rng)
    x = rng.normal(size=(B, T, D)); R = rng.normal(size=(B, T, D))
    blk.forward(x, mask); blk.zero_grad(); dx = blk.backward(R)
    f = lambda: _objective(blk.forward(x, mask), R)
    errs["block dx"] = check("block dx", f, dx, x, verbose=verbose)
    errs["block dgamma (ln1)"] = check("block dgamma (ln1)", f, blk.ln1.grads["gamma"], blk.ln1.params["gamma"], verbose=verbose)

```

**The block**, with both residual connections inside. `block dx` tests the two highways of 9.12; `block dgamma (ln1)` tests a parameter whose gradient must pass through the whole attention sub-layer.

<!-- lbl:code/09_transformer_numpy_backprop.py:591-596 -->
```python
    # (j) cross-entropy with ignore index
    ce = SoftmaxCrossEntropy(ignore_index=-1)
    logits = rng.normal(size=(B, T, V)); tg = rng.integers(0, V, (B, T)); tg[0, 0] = -1; tg[1, 3] = -1
    ce.forward(logits, tg); dl = ce.backward()
    errs["cross-entropy dlogits"] = check("cross-entropy dlogits", lambda: ce.forward(logits, tg), dl, logits, verbose=verbose)

```

Cross-entropy with an ignore index (part 8). Here the module's output is already a scalar, so no $R$ is needed: the lambda calls `ce.forward` directly. Two targets are set to $-1$ so that ignored positions are tested.

<!-- lbl:code/09_transformer_numpy_backprop.py:597-603 -->
```python
    # whole model, untied and tied
    for tie in (False, True):
        model = DecoderOnlyTransformer(V, D, H, 2, Dff, 6, rng, pe="learned", tie=tie)
        ids = rng.integers(0, V, (B, T)); tg = rng.integers(0, V, (B, T)); tg[0, 0] = -1
        def f():
            return ce.forward(model.forward(ids), tg)
        f(); model.zero_grad(); model.backward(ce.backward())
```

**The whole model, untied and tied.** A model of two layers is built with the suite's sizes. Lines 601 and 602 define the scalar function with `def` instead of `lambda`: the loss of the model's output. Line 603 runs it once, clears the gradients, and runs the complete backward pass of 9.13 from `ce.backward()`.

<!-- lbl:code/09_transformer_numpy_backprop.py:604-614 -->
```python
        worst = 0.0
        for name, p, g in model.named_parameters():
            e = check(f"model({'tied' if tie else 'untied'}) {name}", f, g, p, verbose=False)
            worst = max(worst, e)
        label = f"whole model ({'tied' if tie else 'untied'}), all params"
        errs[label] = worst
        if verbose:
            print(f"  {label:<34s} max rel err {worst:.2e}   ({model.n_params()} parameters checked one by one)")
    return errs


```

**Say it aloud.** "worst starts at zero. For every named parameter of the model: e is the check of that parameter's gradient, silent; worst is the larger of worst and e. Store worst under the label. If verbose, print it with the number of parameters. After both models, return errs."

Every one of the model's parameters is perturbed, one at a time, and the largest relative error over all of them is the number reported: 1,240 parameters for the untied model and 1,184 for the tied one. Line 612 returns the dictionary of all results, so a test can assert on each. Lines 613 and 614 are blank.

### The output

**[run here]**

```bash
OMP_NUM_THREADS=4 .venv/bin/python code/transformer_lbl/part9.py suite
```

<!-- t9:suite -->
```text
  embedding dW                       max rel err 0.00e+00   max abs err 9.7e-12
  learned PE dW                      max rel err 0.00e+00   max abs err 9.8e-11
  learned PE dx                      max rel err 0.00e+00   max abs err 8.1e-11
  sinusoidal PE dx                   max rel err 7.34e-11   max abs err 1.6e-10
  linear dW                          max rel err 0.00e+00   max abs err 9.6e-11
  linear db                          max rel err 0.00e+00   max abs err 7.8e-11
  linear dx                          max rel err 0.00e+00   max abs err 6.6e-11
  relu dx                            max rel err 0.00e+00   max abs err 3.5e-11
  layernorm dgamma                   max rel err 0.00e+00   max abs err 6.1e-11
  layernorm dbeta                    max rel err 0.00e+00   max abs err 9.1e-11
  layernorm dx                       max rel err 1.86e-09   max abs err 1.7e-10
  softmax ds                         max rel err 0.00e+00   max abs err 1.7e-11
  attention dQ (causal)              max rel err 0.00e+00   max abs err 6.5e-11
  attention dK (causal)              max rel err 0.00e+00   max abs err 7.8e-11
  attention dV (causal)              max rel err 0.00e+00   max abs err 4.6e-11
  MHA dx                             max rel err 4.77e-10   max abs err 1.7e-10
  MHA dWq                            max rel err 1.64e-09   max abs err 1.8e-10
  MHA dWo                            max rel err 2.57e-11   max abs err 1.0e-10
  FFN dx                             max rel err 1.01e-09   max abs err 1.7e-10
  FFN dW1                            max rel err 8.46e-10   max abs err 1.9e-10
  block dx                           max rel err 1.43e-09   max abs err 2.6e-10
  block dgamma (ln1)                 max rel err 1.02e-10   max abs err 2.9e-10
  cross-entropy dlogits              max rel err 0.00e+00   max abs err 3.2e-11
  whole model (untied), all params   max rel err 1.94e-07   (1240 parameters checked one by one)
  whole model (tied), all params     max rel err 1.71e-08   (1184 parameters checked one by one)
25 checks; largest max rel err 1.94e-07 (whole model (untied), all params)
```

How to read it. A relative error of `0.00e+00` means every entry agreed within the noise floor of $10^{-10}$; the absolute column shows the real disagreement, $10^{-11}$ to $10^{-10}$, consistent with the round-off estimate $u|L|/\varepsilon$ of 9.14. The largest value is $1.94\cdot10^{-7}$ for the untied whole model. Section 9.17 adds autograd checks on separately initialised models with the same dimensions. It does not check these exact suite weights, inputs and targets, so it does not diagnose the cause of this particular finite-difference error. The 25 check lines are identical to the ones printed in Chapter 15 §15.10.

### The suite must be able to fail

**[run here]**

```bash
OMP_NUM_THREADS=4 .venv/bin/python code/transformer_lbl/part9.py suite_bugs
```

<!-- t9:suite_bugs -->
```text
the same check, fed deliberately wrong backward results (each must FAIL):
  layernorm dx (correct)             max rel err 1.69e-10   max abs err 1.2e-10
  layernorm dx, sigma path dropped   max rel err 1.00e+00   max abs err 7.7e-01
  layernorm dx, mean path dropped    max rel err 1.00e+00   max abs err 3.0e-01
  softmax ds (correct)               max rel err 0.00e+00   max abs err 2.5e-11
  softmax ds = p*dp                  max rel err 1.00e+00   max abs err 7.0e-01
  block dx (correct)                 max rel err 5.78e-10   max abs err 2.7e-10
  block dx, input highway dropped    max rel err 1.00e+00   max abs err 2.3e+00
```

Each wrong formula from this lesson moves the reported error from about $10^{-10}$ to 1.00. The suite distinguishes right from wrong by ten orders of magnitude.

## 9.17 The numbers that matter

A finite-difference check and the backward pass share the forward pass: a mistake in `forward` would pass the check. The independent reference is a second implementation. `torch_mirror` in `part9.py` rebuilds the tiny model's computation in PyTorch from the same weight arrays and lets autograd differentiate it. `Tensor.backward` "Computes the gradient of current tensor wrt graph leaves" **[from docs]** ([torch.Tensor.backward](https://docs.pytorch.org/docs/stable/generated/torch.Tensor.backward.html)).

**[run here]**

```bash
OMP_NUM_THREADS=4 .venv/bin/python code/transformer_lbl/part9.py final
```

<!-- t9:final -->
```text
tiny model: loss ours 1.900144719670981   autograd 1.900144719670981   |diff| 0.0e+00
parameter              max |grad|  |ours-autograd|  rel err vs autograd  rel err vs finite diff
embed.W                 1.403e+01          1.4e-14             0.00e+00                1.24e-07
pe.W                    1.403e+01          1.4e-14             0.00e+00                1.24e-07
blocks.0.ln1.gamma      4.167e-01          5.0e-16             0.00e+00                0.00e+00
blocks.0.ln1.beta       8.609e-01          4.4e-16             0.00e+00                1.44e-10
blocks.0.attn.wq.W      1.584e-01          9.0e-17             0.00e+00                0.00e+00
blocks.0.attn.wq.b      9.979e-02          4.5e-17             0.00e+00                0.00e+00
blocks.0.attn.wk.W      1.736e-01          1.4e-16             0.00e+00                0.00e+00
blocks.0.attn.wk.b      8.403e-18          2.8e-17             0.00e+00                0.00e+00
blocks.0.attn.wv.W      1.094e+00          6.7e-16             0.00e+00                4.32e-10
blocks.0.attn.wv.b      9.638e-01          4.4e-16             0.00e+00                1.25e-10
blocks.0.attn.wo.W      6.063e-01          6.7e-16             0.00e+00                0.00e+00
blocks.0.attn.wo.b      5.471e-01          6.7e-16             0.00e+00                1.95e-10
blocks.0.ln2.gamma      2.013e-01          1.4e-16             0.00e+00                0.00e+00
blocks.0.ln2.beta       1.429e-01          2.8e-16             0.00e+00                0.00e+00
blocks.0.ffn.w1.W       5.497e-01          4.4e-16             0.00e+00                0.00e+00
blocks.0.ffn.w1.b       1.251e-01          1.9e-16             0.00e+00                0.00e+00
blocks.0.ffn.w2.W       3.520e-01          1.1e-16             0.00e+00                0.00e+00
blocks.0.ffn.w2.b       4.808e-01          3.3e-16             0.00e+00                0.00e+00
ln_f.gamma              3.861e-01          2.5e-16             0.00e+00                0.00e+00
ln_f.beta               2.974e-01          8.3e-17             0.00e+00                0.00e+00
head.W                  4.303e-01          2.3e-16             0.00e+00                0.00e+00
largest absolute difference versus autograd, all 308 parameters: 1.4e-14
largest relative error versus autograd (rel_error, noise floor 1e-10):   0.00e+00
largest relative error versus autograd, entries with |gradient| > 1e-6:   6.49e-12
largest relative error versus autograd with no floor at all:             1.00e+00  (key-bias round-off residuals)
largest relative error versus finite differences (eps = 1e-5):           1.24e-07
this lesson's mirror vs the file's own torch_reference(): 0.0e+00
separately initialised suite-sized model (2 layers, D=8, untied, 1240 parameters): largest |ours-autograd| 2.0e-15; largest relative error (|gradient| > 1e-6) 7.67e-13
separately initialised suite-sized model (2 layers, D=8, tied, 1184 parameters): largest |ours-autograd| 3.9e-16; largest relative error (|gradient| > 1e-6) 3.78e-13
```

The answer to the question this lesson started with:

- The two losses are equal to the last printed digit.
- Over all 308 parameters of the tiny model, the largest absolute difference between the hand-written gradients and autograd's is $1.4\cdot10^{-14}$. It occurs in `embed.W` and `pe.W`, where the gradients themselves are as large as 14, so it is one part in $10^{15}$.
- **The largest relative error versus autograd is $6.49\cdot10^{-12}$** over every entry whose gradient is larger than $10^{-6}$ in size, and 0 by the file's `rel_error`. For separately initialised two-layer models with the suite's dimensions it is $7.67\cdot10^{-13}$ (untied, 1,240 parameters) and $3.78\cdot10^{-13}$ (tied, 1,184 parameters). These models reset the random generator; they do not use the weights, inputs and targets from 9.16.
- With no floor at all the "relative error" is 1.00. The exact key-bias derivative is zero, but both implementations leave tiny floating-point residuals. Some have opposite signs, so $|a-b|=|a|+|b|$ and the raw ratio is 1 even though the largest absolute difference is only about $2.8\cdot10^{-17}$. Two exact zeros would have an undefined raw ratio $0/0$; this script assigns zero error to that case.
- Against finite differences at $\varepsilon=10^{-5}$ the largest relative error is $1.24\cdot10^{-7}$: more than four orders of magnitude worse than the $6.49\cdot10^{-12}$ against autograd. The finite difference is the less accurate of the two references. It limits how well a check can pass; it does not show an error in the backward pass.

What this establishes: for these weights and this input, every line of the backward pass quoted in this lesson computes the same numbers as an independently written autograd computation, to float64 round-off. What it does not establish: the same for inputs that hit a boundary the test did not produce (a ReLU input at exactly zero, a fully masked row), or for float32.

---

### 🔬 Do: an experiment, end to end

**Research move: a replication across seeds with a negative control.** Section 9.14 measured the U-shaped error curve for one seed. One seed is one set of weights. The claim to test is about the method, so it must hold for other weights.

**Hypothesis.** For the tiny model, the central-difference error against the hand-written gradient is smallest for a step between $10^{-7}$ and $10^{-5}$, for every seed; and at the best step the error is below $10^{-7}$. **Prediction:** write the best step you expect for *your* seeds, as a power of ten, and whether it will be the same for all of them.

**Design.** Variable: the step $\varepsilon$, thirteen values from $10^{-1}$ to $10^{-13}$. Fixed: the model sizes, the batch, float64. Baseline: the one-sided difference at the same steps. Seeds: five of your choice that are **not** 0 to 4 (the author used those). **Metric:** the largest absolute difference between numeric and analytic gradient over all 308 parameters. **Variance source:** the seed changes every weight; report the range of the best step and of the best error over your five seeds.

**[run here]** (about 15 seconds on 4 CPU threads):

```bash
mkdir -p work/day0/transformer_lbl/part9
OMP_NUM_THREADS=4 .venv/bin/python code/transformer_lbl/part9.py eps-sweep --seeds 5 6 7 8 9 --out work/day0/transformer_lbl/part9/eps_sweep.json
```

Results table template (one row per seed; keep every row, including a surprising one):

| seed | best eps | central error at best eps | error at 1e-1 | error at 1e-13 |
|---|---|---|---|---|
| ____ | ____ | ____ | ____ | ____ |

Reference output, **[run here]** with seeds 0 to 4 and the shifted loss (new measurement (local/historical artifact omitted), superseding the earlier sweep):

```text
seed 0: best eps 1e-07  central error there 3.20e-09  error at 1e-1 1.17e+01  error at 1e-13 3.21e-03
seed 1: best eps 1e-06  central error there 7.06e-10  error at 1e-1 4.25e+00  error at 1e-13 5.08e-03
seed 2: best eps 1e-06  central error there 8.19e-10  error at 1e-1 3.53e-01  error at 1e-13 7.69e-03
seed 3: best eps 1e-06  central error there 6.89e-10  error at 1e-1 6.41e-01  error at 1e-13 5.40e-03
seed 4: best eps 1e-06  central error there 4.16e-10  error at 1e-1 1.16e-01  error at 1e-13 2.93e-03
best eps over seeds: smallest 1e-07, largest 1e-06
```

**Negative control.** Run `part9.py suite_bugs` and `part9.py check_fn`. The doubled gradient must report 0.333 and each wrong formula 1.00. If a wrong gradient passed, no passing row would count as evidence.

**Analysis questions.** Why is the error at $10^{-13}$ nearly the same for every seed, while the error at $10^{-1}$ differs by a factor of 100? Which of the two error sources depends on the weights? Why is the best step for this model smaller than $u^{1/3}$?

**What would change your mind.** A seed whose best step lies outside $10^{-7}$ to $10^{-5}$, or whose best error is above $10^{-7}$, refutes the hypothesis as stated. An error that keeps falling all the way to $10^{-13}$ would refute the round-off analysis of 9.14. **What this does not show:** the best step for a larger model, for float32, or for a loss with a different scale.

### 🛠 Build: the artefact

Keep two files under `work/day0/transformer_lbl/part9/`: your own `eps_sweep.json` from the command above, and `ln_backward.md`, your own handwritten-then-typed derivation of the LayerNorm backward formula in the four stages of 9.5, with the three paths named. Compare your table with the author's reference above; do not copy it, and do not copy the derivation from this page: close the lesson and derive it.

**Done when** this prints `ok`. It fails on a fresh clone, and it rejects a copy of the author's reference file:

```bash
d=work/day0/transformer_lbl/part9; test -f $d/eps_sweep.json \
  && ! cmp -s $d/eps_sweep.json runs/transformer_lbl_20261208/part9/eps_sweep_reference.json \
  && .venv/bin/python -c "import json;r=json.load(open('$d/eps_sweep.json'));assert len(r['seeds'])>=5 and not set(r['seeds'])&{0,1,2,3,4}" \
  && grep -qi 'mean' $d/ln_backward.md && grep -qi 'standard deviation\|sigma' $d/ln_backward.md \
  && grep -Eqi '^Prediction score[^:]*: *(hit|near|miss)' $d/log.md && echo ok
```

### 🗣 Speak: explain it out loud

Record a 2-minute explanation of your sweep with this skeleton. **Claim:** the hand-written backward pass of the tiny Transformer agrees with the references on the tested inputs, and a step near ____ gives the sharpest finite-difference check. **Why:** in a smooth region, leading truncation error falls as $\varepsilon^2$ and the round-off estimate rises as $1/\varepsilon$. **Evidence:** your best step and best error over five seeds, next to the autograd agreement of 9.17. **Caveat:** finite differences share the forward pass with the code under test; the autograd mirror is a second implementation that could share a mistake.

**Whiteboard task.** From memory, derive the LayerNorm backward formula in four stages and label the three terms with their paths. Then derive $\partial p_i/\partial z_j=p_i(\delta_{ij}-p_j)$ from the quotient rule and reduce the vector-Jacobian product to one line. Then draw the block with its two residual connections and mark where gradients add.

**Write your own 150-word abstract** (130 to 170 words) of the measured result in `work/day0/transformer_lbl/part9/abstract.md`. The author's model, from the reference run:

We verified a hand-written NumPy backward pass for a decoder-only Transformer (one pre-LN block, width 4, two heads, 308 parameters) against two references in float64. Against PyTorch autograd the largest absolute gradient difference was 1.4e-14 and the largest relative error 6.5e-12 over entries above 1e-6 in size. Against central finite differences the error depended on the step: over five seeds it was smallest at steps of 1e-7 to 1e-6, with errors of 3.4e-10 to 3.0e-9, rose as the square of the step above that, and rose in inverse proportion to the step below it. Deliberately wrong backward formulas (a dropped LayerNorm path, a dropped residual path, a doubled gradient) produced relative errors of 0.33 to 1.00. The results support the correctness of the implementation on the tested inputs. They do not cover float32, larger models, or inputs at non-differentiable points.

**The senior-researcher follow-up question:** "Your finite-difference check passes at $10^{-7}$ relative error and your autograd comparison at $10^{-12}$. Why do you need both, and which one would catch a wrong forward pass?" *Neither catches a forward pass that is wrong in the same way in both the NumPy code and the mirror. Finite differences test that backward is the derivative of this forward, whatever forward computes. The autograd comparison tests forward and backward together against a second implementation, so it catches a forward error that the mirror does not share. A third, independent check of the forward pass is a known output: for example the values of `code/transformer.py` on the same weights.*

Two more questions for discussion. "Why not use the one-sided difference and halve the cost?" *Its error is first order: on this model its best error is about 180 times larger, and the window of usable steps is narrower.* "What breaks the noise floor?" *A change of step, of loss scale or of precision: the floor $10^{-10}$ matches round-off at $\varepsilon=10^{-5}$ in float64 and nothing else.*

### 📓 Act: the researcher's log

Copy [the research-log template](../code/research/research_log_template.md) to `work/day0/transformer_lbl/part9/log.md` and fill it: **date; question** (does a smaller step always give a better gradient check?); **prediction** (the two you wrote in 🧠, unchanged); **setup** (seeds, command); **result** (your table and the two ranges); **surprise; next**.

**Score the prediction.** Keep the template's `Prediction score` line and begin the answer with one word. **hit**: your power of ten was within one order of your measured best step, and you predicted that the gradient shrinks without residual connections. **near**: one of the two was right. **miss**: you predicted that a smaller step is always better, or that removing the residual connections makes no difference. Add one sentence on what you believed that led to the prediction.

Open questions that this lesson does not settle:

- [How should a gradient-check tolerance change in float32 or bf16?](40_numerics_and_mixed_precision.md)
- [Why do pre-LN gradients stay well-behaved at initialisation while post-LN needs warm-up?](../paper/explainers/xiong_on_layer_normalization_2002.04745.md) (measured in [Chapter 18](18_optimization_deep_dive.md) §18.5)
- [Attention's backward needs the whole matrix A; can it be recomputed instead of stored?](25_efficient_attention_and_ssms.md)

**Submit for critique.** Render the fixed prompt with your files and paste it into Claude or Codex together with [the rubric](../code/research/rubric.md):

```bash
.venv/bin/python code/research/render_template.py code/research/critique_prompt.md LOG_ENTRY=work/day0/transformer_lbl/part9/log.md ABSTRACT=work/day0/transformer_lbl/part9/abstract.md RESULTS=work/day0/transformer_lbl/part9/eps_sweep.json RAW=work/day0/transformer_lbl/part9/ln_backward.md > work/day0/transformer_lbl/part9/critique_prompt.txt
```

Save the critique and your three-line response (agree / disagree with evidence / next step) in the log.

## ✅ Check yourself

1. State the sum rule for gradients in one sentence, and say where the `+` appears in the backward code of the block. *(A sum copies the upstream gradient to both terms, and gradients that arrive at the same array by different paths add. Lines 342 and 344: `dy + ...` and `dh + ...`.)*
2. Name the three terms of the LayerNorm backward formula and the path each one comes from. *($g$: direct. $-\operatorname{mean}(g)$: through the mean. $-\hat x\operatorname{mean}(g\odot\hat x)$: through the standard deviation. All multiplied by $1/\sigma$.)*
3. Why does the tiny model's `embed.W` have gradients as large as 14 when the logit gradients are below 0.31? *(The first LayerNorm multiplies by $1/\sigma$ in backward, and one input row has $1/\sigma=42$.)*
4. Derive $\partial p_2/\partial z_1$ for a softmax. *(Quotient rule with $i=2$, $j=1$: the numerator $e^{z_2}$ does not contain $z_1$, so only the second term remains: $-e^{z_2}e^{z_1}/Z^2=-p_2p_1$.)*
5. Why does the code never form the softmax Jacobian? *(The backward pass needs only $J^\top g$, which reduces to $p\odot(g-g\cdot p)$. It uses $2n$ scalar multiplications, $n$ subtractions and one reduction with $n-1$ additions, without storing $n^2$ Jacobian entries.)*
6. In $dK=dS^\top Q/\sqrt{d_k}$, why is $dS$ transposed? *(Key $j$ appears in column $j$ of $S$; summing over the queries $i$ that used it is a sum over the first index of $dS$, which is a product with $dS^\top$.)*
7. $dA$ is non-zero at a masked entry and $dS$ is zero there. Explain both. *($dA_{ij}=dO_i\cdot V_j$ does not know about the mask. $dS_{ij}=A_{ij}(\dots)$ and $A_{ij}=0$ at a masked entry; equivalently the masked score is the constant $-\infty$ and does not depend on $Q$ or $K$.)*
8. What is the backward of `merge_heads`, and why? *(`split_heads`. Both are permutations; the gradient of an input entry is the gradient of the output entry it was moved to, which is the inverse permutation.)*
9. How many gradient paths add into the input of multi-head self-attention, and what is the symptom of losing one? *(Three: through the query, key and value projections. The shapes still match, and only a gradient check shows the error: 0.68 to 1.00 in 9.11.)*
10. The central difference has leading truncation-error term $\frac{\varepsilon^2}{6}f'''$ in a smooth region. Where did the $f''$ term go? *(It has the same sign in $f(x+\varepsilon)$ and $f(x-\varepsilon)$ and cancels in the subtraction.)*
11. A gradient check reports relative error 0.333. What is the likely bug? *(A factor of 2: $|2-1|/(2+1)=1/3$. For example a gradient accumulated twice because `zero_grad` was not called.)*
12. Why does `rel_error` have a noise floor, and when does it mislead? *(A true zero gradient against round-off would read 1.00 without it. It misleads when the step or the loss scale changes so that round-off exceeds the floor: at $\varepsilon=10^{-6}$ the key bias reads 1.00.)*

Next: [The Transformer, line by line 10: the whole model by hand →](00_transformer_line_by_line_10_whole_model_by_hand.md)

## Sources

All pages were opened on 2026-12-08. The verbatim supporting phrases are recorded in `runs/transformer_lbl_20261208/part9/sources_checked.md`. The PyTorch `docs/stable/` addresses forward to the 2.15 manual; the NumPy pages are the 2.5 manual.

### Primary sources

1. Vaswani, Shazeer, Parmar, Uszkoreit, Jones, Gomez, Kaiser, Polosukhin, "Attention Is All You Need", 2017, <https://arxiv.org/abs/1706.03762>; text on disk at `paper/attention_is_all_you_need.txt`. §3.1 (residual connection, LayerNorm, the decoder mask), §3.2.1 (Equation 1, the scaling), §3.2.2 (the projection matrices), §3.2.3 (masking with −∞). Used in 9.3, 9.7, 9.11, 9.12.
2. Ba, Kiros, Hinton, "Layer Normalization", 2016, <https://arxiv.org/abs/1607.06450>. Used in 9.4, 9.5.
3. He, Zhang, Ren, Sun, "Deep Residual Learning for Image Recognition", 2015, <https://arxiv.org/abs/1512.03385>. Used in 9.3.
4. He, Zhang, Ren, Sun, "Identity Mappings in Deep Residual Networks", 2016, <https://arxiv.org/abs/1603.05027>. Used in 9.3.
5. Xiong, Yang, He, Zheng, Zheng, Xing, Zhang, Lan, Wang, Liu, "On Layer Normalization in the Transformer Architecture", ICML 2020, <https://arxiv.org/abs/2002.04745>. Used in 9.12.
6. NumPy manual: [numpy.mean](https://numpy.org/doc/stable/reference/generated/numpy.mean.html), [numpy.var](https://numpy.org/doc/stable/reference/generated/numpy.var.html), [Broadcasting](https://numpy.org/doc/stable/user/basics.broadcasting.html), [numpy.reshape](https://numpy.org/doc/stable/reference/generated/numpy.reshape.html) (9.4, 9.5, 9.10); [numpy.exp](https://numpy.org/doc/stable/reference/generated/numpy.exp.html), [numpy.max](https://numpy.org/doc/stable/reference/generated/numpy.max.html) (9.6); [numpy.tril](https://numpy.org/doc/stable/reference/generated/numpy.tril.html), [Indexing on ndarrays](https://numpy.org/doc/stable/user/basics.indexing.html), [numpy.where](https://numpy.org/doc/stable/reference/generated/numpy.where.html), [numpy.swapaxes](https://numpy.org/doc/stable/reference/generated/numpy.swapaxes.html), [numpy.matmul](https://numpy.org/doc/stable/reference/generated/numpy.matmul.html) (9.7, 9.8); [numpy.transpose](https://numpy.org/doc/stable/reference/generated/numpy.transpose.html) (9.10); [numpy.finfo](https://numpy.org/doc/stable/reference/generated/numpy.finfo.html) (9.14); [numpy.nditer](https://numpy.org/doc/stable/reference/generated/numpy.nditer.html), [numpy.zeros_like](https://numpy.org/doc/stable/reference/generated/numpy.zeros_like.html), [numpy.ufunc.at](https://numpy.org/doc/stable/reference/generated/numpy.ufunc.at.html) (9.15, 9.16).
7. PyTorch documentation: [torch.nn.LayerNorm](https://docs.pytorch.org/docs/stable/generated/torch.nn.LayerNorm.html) and [torch.nn.functional.layer_norm](https://docs.pytorch.org/docs/stable/generated/torch.nn.functional.layer_norm.html) (9.4, 9.5); [A Gentle Introduction to torch.autograd](https://docs.pytorch.org/tutorials/beginner/blitz/autograd_tutorial.html) (9.6); [torch.autograd.gradcheck](https://docs.pytorch.org/docs/stable/generated/torch.autograd.gradcheck.gradcheck.html) (9.15); [torch.Tensor.backward](https://docs.pytorch.org/docs/stable/generated/torch.Tensor.backward.html) and [torch.nn.functional.cross_entropy](https://docs.pytorch.org/docs/stable/generated/torch.nn.functional.cross_entropy.html) (9.17, the mirror).
8. Python documentation: [math.sqrt](https://docs.python.org/3/library/math.html#math.sqrt) (9.7); [Built-in Functions: reversed](https://docs.python.org/3/builtins/functions.html#reversed) (9.13); [lambda expressions](https://docs.python.org/3/reference/expressions.html#lambda) and the [Programming FAQ](https://docs.python.org/3/faq/programming.html#why-do-lambdas-defined-in-a-loop-with-different-values-all-return-the-same-result) (9.16); [Floating-Point Arithmetic: Issues and Limitations](https://docs.python.org/3/tutorial/floatingpoint.html) (9.14).

### Secondary sources to expand with

- [Chapter 15](15_backprop_by_hand.md) and [Chapter 8](08_math_deep_dive.md) of this program: the same results at chapter pace, with the training run and the memory analysis. [Chapter 3](03_neural_networks_from_zero.md) §3.8 has the matrix backprop rules; [Chapter 6](06_attention_intuition.md) the attention forward pass by hand.
- Baydin, Pearlmutter, Radul, Siskind, "Automatic differentiation in machine learning: a survey", JMLR 2018, <https://arxiv.org/abs/1502.05767>: forward and reverse mode, and how both differ from numerical and symbolic differentiation.
- Stanford CS231n notes, ["Gradient Checks"](https://cs231n.github.io/neural-networks-3/): a practitioner's checklist (centred formula, relative error, double precision, step size).
- Goodfellow, Bengio, Courville, *Deep Learning*, chapter 6, section 6.5 "Back-Propagation and Other Differentiation Algorithms", <https://www.deeplearningbook.org/contents/mlp.html>: the general algorithm on computational graphs.
- Wikipedia, ["Numerical differentiation"](https://en.wikipedia.org/wiki/Numerical_differentiation): the truncation and round-off trade-off stated for general functions.
- [The Annotated Transformer](https://nlp.seas.harvard.edu/annotated-transformer/): a line-by-line PyTorch implementation of the paper's forward pass, to read beside this section.

### Unverified claims

- The rule of thumb "best central-difference step $\approx u^{1/3}$" is derived in 9.14 and checked numerically there. No cited page states it; the Wikipedia article gives an optimal step only for the one-sided difference.
- "PyTorch's engine works the same way" (9.6) rests on the tutorial's sentence that autograd is "an engine for computing vector-Jacobian product"; the contrast with forming full Jacobians is this lesson's inference.
