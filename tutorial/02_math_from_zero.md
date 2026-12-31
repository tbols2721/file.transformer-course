# Chapter 2: Math from zero

> **Level:** 101. If you can add, multiply, and remember what a graph of a line looks like, you're ready.
> **Goal:** Learn exactly the math the Transformer uses, no more and no less, with worked numbers for everything.
> **Prerequisites / deeper math:** prereq lessons 001–030 ([math sequence](../prereq/COURSE_MAP.md)); use the assessment gates (local/historical artifact omitted) to choose a starting point.
> **Code:** `code/01_attention_numpy.py` · notebook: [notebooks/nb02_math_from_zero.ipynb](../notebooks/nb02_math_from_zero.ipynb)
> **Why this matters:** The core equation of the paper is
> $$\text{Attention}(Q,K,V)=\text{softmax}\!\left(\frac{QK^\top}{\sqrt{d_k}}\right)V$$
> By the end of this chapter you'll be able to read every symbol in it and compute it by hand.

Each section has a small Python snippet you can run to check the numbers.

> **To run the snippets** you need Python with NumPy. If you've never set that up, do **Chapter 4.2 (Setting up Python and PyTorch)** first. It takes about 5 minutes. Then, inside your activated environment, type `python` to get a prompt (or, without activating, run `.venv/bin/python` from the repository root) and type the snippets in. (Typing beats pasting: it makes you read every symbol.) At the `>>>` prompt, press Enter on an empty line after an indented block (`def`, `for`) before the next statement. You don't need to understand the Python syntax yet; Chapter 4 explains it. If you'd rather not run anything now, just read: every output is shown.


### 🧠 Think: the question behind this chapter

Softmax (§2.9) turns a list of scores into probabilities. You have not met it yet; guess anyway. The authors of the Transformer paper cared about this exact question: they shrink their scores before softmax, and §2.9 shows why (the [paper explainer](../paper/explainers/attention_is_all_you_need_1706.03762.md), §3.2.1, has their version).

If every score is doubled, does the largest probability go up, down or stay the same?

Prediction: ____ (write it in your log before continuing)


---

## 2.1 Reading math notation (a phrasebook)

Papers use a compact shorthand. Here's everything you'll meet:

| Symbol | Read it as | Example |
|---|---|---|
| $x$ | "x", a single number (a **scalar**) | $x = 3$ |
| $\mathbf{x}$ or $x$ | a **vector** (list of numbers). Papers often don't bold it; context tells you. | $\mathbf{x} = [3, 1, 2]$ |
| $x_i$ | "x sub i", the $i$-th entry of $\mathbf{x}$ | $x_1 = 3$ |
| $X$ (capital) | usually a **matrix** (grid of numbers) | |
| $X_{ij}$ | entry in row $i$, column $j$ | |
| $X^\top$ | "X transpose": rows and columns swapped | |
| $\sum_{i=1}^{n} x_i$ | "sum of $x_i$ for $i$ from 1 to $n$" | $\sum_{i=1}^{3} i = 1+2+3 = 6$ |
| $\mathbb{R}$ | the real numbers (any decimal number) | |
| $\mathbb{R}^{d}$ | vectors of $d$ real numbers | $[3,1,2] \in \mathbb{R}^3$ |
| $\mathbb{R}^{m\times n}$ | matrices with $m$ rows and $n$ columns | $W^Q \in \mathbb{R}^{512\times 64}$ |
| $\in$ | "is an element of" / "lives in" | |
| $f(x)$ | a **function** $f$ applied to $x$: a machine that takes $x$ in and gives a number out | $f(x)=x^2$, $f(3)=9$ |
| $\max(a,b)$ | the bigger of $a$ and $b$ | $\max(0,-2)=0$ |
| $e^x$ or $\exp(x)$ | the exponential function (§2.7) | |
| $\log x$ or $\ln x$ | natural logarithm (§2.7) | |
| $\frac{dy}{dx}$, $\frac{\partial L}{\partial w}$ | derivative / partial derivative (§2.10) | |
| $\nabla L$ | "gradient of L", all partial derivatives together | |
| $O(n^2)$ | "on the order of $n^2$": how cost grows with $n$ | |
| $\approx$ | approximately equal | |

> **Tip.** When an equation looks scary, find the **shape** of each piece (scalar? vector of length 64? 10×10 matrix?) and read it like a recipe from the inside out. We'll do this a lot.

---

## 2.2 Vectors: lists of numbers that mean something

A **vector** is an ordered list of numbers. The number of entries is its **dimension**.

$$\mathbf{a} = [2, 1, 3] \qquad (\text{a 3-dimensional vector, } \mathbf{a}\in\mathbb{R}^3)$$

### Why do we care?
Neural networks can only do arithmetic, so **everything must become numbers**. A word becomes a vector, an *embedding*. In the paper, each token is a vector of **512** numbers ($d_\text{model}=512$).

Here's a made-up 4-dimensional example where we *chose* what each dimension means: `[royalty, male, female, food]`:

```
king  = [0.9, 0.8, 0.1, 0.0]
queen = [0.9, 0.1, 0.8, 0.0]
man   = [0.1, 0.9, 0.0, 0.0]
woman = [0.1, 0.0, 0.9, 0.0]
apple = [0.0, 0.0, 0.0, 0.9]
```

In a real model, nobody chooses the meaning of each dimension. The network **learns** the numbers during training, and the dimensions usually aren't human-readable. But the idea is the same: similar words end up with similar vectors.

### Geometric picture
A 2-D vector $[3, 2]$ is an arrow from the origin to the point (3, 2). A 512-D vector is an arrow in 512-dimensional space. You can't picture that, and nobody can, but all the math works identically. **Think in 2-D or 3-D, and trust that it generalizes.**

### Operations

**Addition** (entry by entry):
$$[2,1,3] + [1,0,2] = [3,1,5]$$

**Scaling** (multiply every entry):
$$2\cdot[2,1,3] = [4,2,6]$$

These are enough for the famous word-vector trick:
$$\text{king} - \text{man} + \text{woman} = [0.9,\,-0.1,\,1.0,\,0.0] \approx \text{queen}=[0.9,\,0.1,\,0.8,\,0.0]$$

> **Transformer connection.** The paper *adds* a "position vector" to each word vector (positional encoding, §3.5 of the paper), and *adds* each layer's output back to its input (residual connections). Both are plain vector addition.

```python
import numpy as np
king  = np.array([0.9, 0.8, 0.1, 0.0])
man   = np.array([0.1, 0.9, 0.0, 0.0])
woman = np.array([0.1, 0.0, 0.9, 0.0])
print(king - man + woman)        # [ 0.9 -0.1  1.   0. ]
```

---

## 2.3 The dot product: the most important operation in this tutorial

The **dot product** of two vectors of the same length: multiply matching entries, then add everything up.

$$\mathbf{a}\cdot\mathbf{b} = \sum_{i=1}^{d} a_i b_i = a_1b_1 + a_2b_2 + \dots + a_d b_d$$

**Worked example:**
$$[2,1,3]\cdot[1,0,2] = 2\cdot1 + 1\cdot0 + 3\cdot2 = 2 + 0 + 6 = 8$$

The result is a **single number** (a scalar).

### What does it *mean*? Similarity.
- If two vectors point in **similar directions**, the dot product is **large and positive**.
- If they're **perpendicular** (unrelated), it's **zero**.
- If they point in **opposite directions**, it's **negative**.

$$\text{king}\cdot\text{queen} = 0.81 + 0.08 + 0.08 + 0 = 0.97 \qquad \text{king}\cdot\text{apple} = 0$$

King and queen share "royalty"; king and apple share nothing.

### Length and cosine similarity
The **length** (or *norm*) of a vector is $\|\mathbf{a}\| = \sqrt{\mathbf{a}\cdot\mathbf{a}}$ (Pythagoras in many dimensions). For $[2,1,3]$: $\sqrt{4+1+9}=\sqrt{14}\approx3.74$.

The dot product mixes **direction** and **length**:
$$\mathbf{a}\cdot\mathbf{b} = \|\mathbf{a}\|\,\|\mathbf{b}\|\cos\theta$$
where $\theta$ is the angle between them. Dividing out the lengths gives **cosine similarity**, a pure "direction match" score between −1 and 1. For king/queen it's $0.97/(1.208\cdot1.208)\approx 0.66$.

> **Transformer connection.** Attention decides "how relevant is word *j* to word *i*?" with a dot product: $\text{score}_{ij} = \mathbf{q}_i\cdot\mathbf{k}_j$. That's all a "compatibility function" is in the paper. It doesn't normalize lengths (it's not cosine similarity); instead it divides by $\sqrt{d_k}$. Section 2.9 shows why.

```python
a = np.array([2, 1, 3]); b = np.array([1, 0, 2])
print(a @ b)                  # 8   (@ means dot product / matrix multiply)
print(np.sqrt(a @ a))         # 3.7416...
```

---

## 2.4 Matrices: grids of numbers

A **matrix** is a rectangular grid. Its **shape** is (rows × columns).

$$A = \begin{bmatrix}1 & 2\\ 3 & 4\\ 5 & 6\end{bmatrix} \quad\text{shape } 3\times 2$$

$A_{21}$ (row 2, column 1) $= 3$.

**Two ways to see a matrix** (both are used constantly):
1. **A stack of vectors.** A sentence of 3 words, each a 2-D embedding, is a $3\times2$ matrix: **one row per word**. In the paper, a sentence of $n$ tokens is an $n\times 512$ matrix.
2. **A machine that transforms vectors** (next section).

### Transpose
$A^\top$ flips rows and columns. Shape $3\times2$ becomes $2\times3$:
$$A^\top = \begin{bmatrix}1&3&5\\2&4&6\end{bmatrix}$$

---

## 2.5 Matrix × vector: many dot products at once

Multiplying a matrix $W$ (shape $m\times n$) by a vector $\mathbf{x}$ (length $n$) gives a vector of length $m$. **Each entry of the output is the dot product of one row of $W$ with $\mathbf{x}$.**

$$W=\begin{bmatrix}1&0&2\\0&1&-1\end{bmatrix},\quad \mathbf{x}=\begin{bmatrix}3\\1\\2\end{bmatrix}$$
$$W\mathbf{x} = \begin{bmatrix}1\cdot3+0\cdot1+2\cdot2\\ 0\cdot3+1\cdot1+(-1)\cdot2\end{bmatrix}=\begin{bmatrix}7\\-1\end{bmatrix}$$

A 3-D vector went in, a 2-D vector came out. **A matrix is a function that maps vectors from one space to another.** This is a **linear transformation**. A projection is a special square linear map satisfying $P^2=P$, not every learned matrix. (Chapter 17 develops rank, null space and projections properly.)

> **Transformer connection.** To "linearly project the queries, keys and values" (paper §3.2.2) means: multiply each word vector by a learned matrix. $W^Q \in\mathbb{R}^{512\times64}$ turns a 512-number word vector into a 64-number "query" vector. The *learning* part is that the numbers inside $W^Q$ are parameters adjusted during training.

> **Row-vector convention.** The paper writes $xW$ (vector on the *left*), treating $x$ as a row. Then $W$ has shape (input dim × output dim), i.e. $512\times64$. It's the same idea, just transposed. Code (NumPy/PyTorch) also uses rows: `x @ W`.

---

## 2.6 Matrix × matrix: a table of dot products

To multiply $A$ (shape $n\times k$) by $B$ (shape $k\times m$):

> **Shape rule:** $(n\times \mathbf{k}) \cdot (\mathbf{k}\times m) = (n\times m)$. The inner numbers must match and they "cancel."

Entry $(i,j)$ of the result = (row $i$ of $A$) · (column $j$ of $B$).

$$\underbrace{\begin{bmatrix}1&2\\3&4\\5&6\end{bmatrix}}_{3\times2}\underbrace{\begin{bmatrix}1&0&2\\0&1&1\end{bmatrix}}_{2\times3}=\underbrace{\begin{bmatrix}1&2&4\\3&4&10\\5&6&16\end{bmatrix}}_{3\times3}$$

Check one entry: row 3 of $A$ is $[5,6]$, column 3 of $B$ is $[2,1]$, so $5\cdot2+6\cdot1=16$. ✓

### The key trick: $QK^\top$
Suppose a sentence has $n$ words. Stack their query vectors as rows of $Q$ ($n\times d_k$), and their key vectors as rows of $K$ ($n\times d_k$). Then

$$S = QK^\top \quad\text{has shape}\quad (n\times d_k)(d_k\times n) = n\times n$$

and $S_{ij} = \mathbf{q}_i\cdot\mathbf{k}_j$, which is **every query dotted with every key, all at once**. One matrix multiplication computes all $n^2$ relevance scores. GPUs are extremely good at matrix multiplication, which is a big part of why Transformers train fast.

**Cost:** multiplying $(n\times k)$ by $(k\times m)$ takes $n\cdot k\cdot m$ multiply-adds. For $QK^\top$ that's $n^2 d_k$, so it grows with the **square** of sentence length. That's the famous "quadratic cost of attention."

```python
A = np.array([[1, 2], [3, 4], [5, 6]])
B = np.array([[1, 0, 2], [0, 1, 1]])
print(A @ B)          # [[ 1  2  4] [ 3  4 10] [ 5  6 16]]
print(A.T.shape)      # (2, 3)
```

### Tensors: more than two dimensions
A **tensor** is the general name for a grid with any number of dimensions:
- 0-D: scalar `5`
- 1-D: vector `[5, 2]`
- 2-D: matrix (one sentence: words × features)
- 3-D: a *batch* of sentences: (batch × words × features)
- 4-D: multi-head attention scores: (batch × heads × words × words)

Matrix multiplication on 3-D/4-D tensors just means "do an ordinary matrix multiply for each item in the leading dimensions." That's called **batched** matmul.

---

## 2.7 Exponentials and logarithms

### The number e and the function $e^x$
$e \approx 2.71828$ is a special constant. The function $e^x$ (also written $\exp(x)$):

| $x$ | −2 | −1 | 0 | 1 | 2 | 5 |
|---|---|---|---|---|---|---|
| $e^x$ | 0.135 | 0.368 | **1** | 2.718 | 7.389 | 148.4 |

Properties we need:
- $e^x$ is **always positive**, even for negative $x$.
- It **grows explosively**: bigger inputs get *much* bigger outputs. Small differences in scores become big differences after $e^x$.
- $e^{a+b} = e^a\cdot e^b$, and hence $e^{x-c} = e^x / e^c$.

### The logarithm $\ln x$ (or $\log x$)
The logarithm undoes the exponential: $\ln(e^x) = x$. "What power of $e$ gives me this number?"

| $x$ | 0.01 | 0.1 | 0.5 | 0.7 | 1 | 10 |
|---|---|---|---|---|---|---|
| $\ln x$ | −4.61 | −2.30 | −0.69 | −0.36 | **0** | 2.30 |

Properties:
- Only defined for positive $x$. $\ln 1 = 0$. For $0<x<1$, $\ln x$ is negative.
- $\ln(a\cdot b) = \ln a + \ln b$. Products become sums. Probabilities of long sentences are products of many small numbers, which would underflow to 0 on a computer; logs turn them into manageable sums.
- As $x\to0$, $\ln x \to -\infty$. So $-\ln(p)$ is a great "penalty" for assigning probability $p$ to the right answer: $p=1$ gives penalty 0, $p=0.01$ gives penalty 4.6.

---

## 2.8 A little probability and statistics

**Probability distribution:** a list of non-negative numbers that **sum to 1**, e.g. "next word is *cat*: 0.7, *dog*: 0.2, *car*: 0.1."

**Mean** (average): $\mu = \frac{1}{n}\sum_i x_i$.

**Variance:** the average squared distance from the mean, measuring spread: $\sigma^2 = \frac{1}{n}\sum_i (x_i-\mu)^2$.
**Standard deviation** $\sigma$ = square root of variance (same units as the data).

Example: $[2,4,4,4,5,5,7,9]$ has mean 5, variance 4, std 2.

Two random variables are **independent** when learning one does not change the probabilities of the other; for example, two separately tossed fair coins.

**Two facts we'll use for the $\sqrt{d_k}$ argument:**
1. If you add up **independent** random numbers, their variances **add**: $\text{Var}(X+Y)=\text{Var}(X)+\text{Var}(Y)$.
2. Multiplying a random number by a constant $c$ multiplies its variance by $c^2$: $\text{Var}(cX)=c^2\,\text{Var}(X)$.

**Normalization** (used by LayerNorm): subtract the mean and divide by the standard deviation, so the numbers have mean 0 and variance 1. $[2,4,4,4,5,5,7,9] \to [-1.5,-0.5,-0.5,-0.5,0,0,1,2]$.

---

## 2.9 Softmax: turning scores into probabilities

Attention computes a relevance score for every word, but scores can be any number: negative, huge, whatever. We want **weights that are positive and sum to 1**, so we can take a weighted average. **Softmax** does this:

$$\text{softmax}(\mathbf{s})_i = \frac{e^{s_i}}{\sum_j e^{s_j}}$$

In words: exponentiate everything (now all positive), then divide by the total (now sums to 1).

**Worked example**, scores $\mathbf{s}=[2.0,\,1.0,\,0.1]$:

| | $s_i$ | $e^{s_i}$ | $\div$ total (11.21) |
|---|---|---|---|
| word A | 2.0 | 7.389 | **0.659** |
| word B | 1.0 | 2.718 | **0.242** |
| word C | 0.1 | 1.105 | **0.099** |
| | | sum = 11.21 | sum = 1.000 ✓ |

Note the name: it's a *soft* version of "max." The biggest score gets the most weight, but not all of it.

### Temperature / scale matters a lot
Multiply the scores by a constant before softmax and the result gets sharper or flatter:

| scores used | weights |
|---|---|
| $\mathbf{s}\times 2$ (i.e. ÷ temperature 0.5) | [0.864, 0.117, 0.019]: sharper, close to "pick the max" |
| $\mathbf{s}$ | [0.659, 0.242, 0.099] |
| $\mathbf{s}\div 2$ | [0.502, 0.304, 0.194]: flatter, closer to uniform |

This table is the answer to the 🧠 question for one list of scores: doubling took the largest probability from 0.659 to 0.864. Score your prediction now, before the explanation below can make it feel obvious. One table from one list is a worked example, not yet an experiment; the 🔬 block at the end of the chapter turns it into one by adding a control that must change nothing.

**This is exactly why the paper divides by $\sqrt{d_k}$.** Dot products of 64-dimensional vectors are bigger (they're sums of 64 terms) than dot products of 2-dimensional ones. Big scores make softmax nearly one-hot ("hard max"), and then the model can't learn (§2.10 explains why: the slope becomes ~0). Dividing by $\sqrt{d_k}$ keeps the scores at a sensible scale. Using facts 1 and 2 from §2.8: if each term $q_ik_i$ has variance 1, the sum of $d_k$ of them has variance $d_k$; dividing by $\sqrt{d_k}$ divides the variance by $d_k$, giving variance 1. See `tutorial/figures/softmax_saturation.png`.

![softmax saturation](figures/softmax_saturation.png)

### Shift invariance and numerical stability
Adding the same constant to every score doesn't change softmax: $\frac{e^{s_i+c}}{\sum_j e^{s_j+c}} = \frac{e^c e^{s_i}}{e^c\sum_j e^{s_j}}$. The $e^c$ cancels. That is a claim you can check, and the 🔬 experiment does: if adding 1000 to every score moved any probability by more than rounding error, either the algebra or the code would be wrong. Code uses this to avoid overflow: compute `exp(s - max(s))`, so the largest exponent is $e^0=1$.

### Masking with −∞
$e^{-\infty} = 0$. So if we set a score to $-\infty$ before softmax, that word gets **exactly zero** weight. This is how the decoder is prevented from "peeking" at future words (paper §3.2.3).

```python
def softmax(s):
    e = np.exp(s - s.max())
    return e / e.sum()

print(softmax(np.array([2.0, 1.0, 0.1])))            # [0.659 0.242 0.099]
print(softmax(np.array([2.0, 1.0, -np.inf])))         # [0.731 0.269 0.   ]
```

---

## 2.10 Derivatives: how a change in input changes the output

For a worked path from signed changes to a two-input gradient, use [Math 3A: From a change to a gradient](00_math_foundations_3a_change_to_gradient.md). Return here after its explanation checks.

Training a neural network means asking, for each of millions of knobs: **"if I nudge this knob up a tiny bit, does the error go up or down, and by how much?"** That question is answered by a **derivative**.

### The idea
The derivative $\frac{dy}{dx}$ is the **slope**: the rate at which $y$ changes when $x$ changes a tiny bit.

For $y = x^2$ at $x=3$: nudge $x$ to $3.001$; $y$ goes from $9$ to $9.006001$. Change in $y$ / change in $x$ = $0.006001/0.001 \approx 6$. So the slope at $x=3$ is 6.

### Rules you need (no need to derive them)
| Function | Derivative |
|---|---|
| $c$ (constant) | $0$ |
| $x$ | $1$ |
| $cx$ | $c$ |
| $x^n$ | $n x^{n-1}$ (so $x^2 \to 2x$, which at $x=3$ gives 6 ✓) |
| $e^x$ | $e^x$ (its own slope!) |
| $\ln x$ | $1/x$ |
| $f(x)+g(x)$ | $f'(x)+g'(x)$ |
| $\max(0,x)$ (ReLU) | $0$ if $x<0$, $1$ if $x>0$ |

### Partial derivatives and the gradient
If a function has many inputs, $L(w_1, w_2)$, the **partial derivative** $\frac{\partial L}{\partial w_1}$ is the slope with respect to $w_1$ **while holding the others fixed**. The **gradient** $\nabla L$ is the vector of all partial derivatives:
$$\nabla L = \left[\frac{\partial L}{\partial w_1}, \frac{\partial L}{\partial w_2}, \dots\right]$$
For a differentiable $L$ with a nonzero gradient, it points in the direction of **steepest local increase** when comparing equal-length directions in the declared Euclidean parameter coordinates. This local statement does not guarantee improvement for a large step. A Transformer's gradient has 63,082,496 entries for our base implementation (Chapter 8 §8.12), one per parameter.

### The chain rule: the engine of deep learning
Neural networks are functions inside functions inside functions. The chain rule says: **to get the slope through a chain, multiply the slopes of each link.**

If $y = f(u)$ and $u = g(x)$, then
$$\frac{dy}{dx} = \frac{dy}{du}\cdot\frac{du}{dx}$$

**Worked example:** $y=(3x+1)^2$ at $x=2$.
- Inner: $u = 3x+1 = 7$, and $\frac{du}{dx}=3$.
- Outer: $y=u^2 = 49$, and $\frac{dy}{du}=2u = 14$.
- Chain: $\frac{dy}{dx} = 14\times 3 = 42$.

Check numerically: at $x=2.001$, $y=(7.003)^2=49.042009$. Change ≈ $0.042/0.001 = 42$. ✓

**Backpropagation** (Chapter 3) is just the chain rule applied systematically backward through every layer. PyTorch does it for you automatically (*autograd*, Chapter 4), but you should know that's all it is.

> **Why softmax saturation kills learning:** the slope of softmax output $p_i$ with respect to its own score is $p_i(1-p_i)$. If $p_i\approx1$ (or $\approx0$), that's $\approx0$. By the chain rule, a near-zero link multiplies everything behind it by near-zero, so the layers before it get almost no learning signal. That's the "extremely small gradients" in the paper's §3.2.1.

---

## 2.11 Gradient descent: learning = walking downhill

We have a **loss** $L$ (how wrong the model is) that depends on parameters $w$. To reduce it:

$$w_\text{new} = w_\text{old} - \eta \cdot \frac{\partial L}{\partial w}$$

where $\eta$ ("eta") is the **learning rate**, a small step size. The minus sign means "go *against* the slope," i.e. downhill.

**Worked example.** Minimize $L(w) = (w-3)^2$ (the answer is obviously $w=3$), starting at $w=0$, with $\eta=0.1$. The derivative is $\frac{dL}{dw} = 2(w-3)$.

| step | $w$ | $L$ | slope $2(w-3)$ | update $-0.1\times$slope |
|---|---|---|---|---|
| 0 | 0.000 | 9.000 | −6.000 | +0.600 |
| 1 | 0.600 | 5.760 | −4.800 | +0.480 |
| 2 | 1.080 | 3.686 | −3.840 | +0.384 |
| 3 | 1.464 | 2.359 | −3.072 | +0.307 |
| 4 | 1.771 | 1.510 | −2.458 | +0.246 |
| 5 | 2.017 | 0.966 | ... | ... |

$w$ creeps toward 3 and the loss shrinks. Training a Transformer is this exact loop, with 63,082,496 parameters in our base implementation and a fancier update rule (Adam, Chapter 10).

**Learning rate too big** → you overshoot and bounce around or blow up. **Too small** → painfully slow. The paper uses a schedule that starts small, ramps up ("warmup"), then slowly decays (Chapter 10).

```python
w, lr = 0.0, 0.1
for step in range(50):
    grad = 2 * (w - 3)
    w -= lr * grad

print(w)     # 2.99996...
```

[Chapter 0 §0.2](00_foundations_ai_ml_deep_learning.md#02-what-learning-from-data-means) already did this by hand: fitting a line by wiggling the knobs downhill.

---

## 2.12 Cross-entropy: the loss for "predict the right word"

The model outputs a probability for each word in the vocabulary. If the correct next word is "cat" and the model gave it probability $p$, the loss is

$$L = -\ln p$$

| $p$(correct word) | loss $-\ln p$ |
|---|---|
| 1.0 | 0 (perfect) |
| 0.7 | 0.36 |
| 0.1 | 2.30 |
| 0.01 | 4.61 (very wrong, big penalty) |

Averaged over all the words in the training data, this is the **cross-entropy loss**. A useful reference point: a model guessing uniformly over $V$ words has loss $\ln V$. For $V=37{,}000$ that's $\approx 10.5$. Training drives it down.

**Perplexity** $= e^{\text{loss}}$ is often reported instead (the paper's Table 3 "PPL"). You can read it as "the model is as confused as if choosing uniformly among this many words." The base model reached perplexity 4.92. Chapter 16.7 explains why perplexities are only comparable per unit (token vs character vs word).

---

## 2.13 Putting it together: reading the attention equation

$$\text{Attention}(Q,K,V)=\text{softmax}\!\left(\frac{QK^\top}{\sqrt{d_k}}\right)V$$

Read inside-out, tracking shapes, for a sentence of $n$ words:

1. $Q$: $n\times d_k$ (one query per word). $K$: $n\times d_k$ (one key per word). $V$: $n\times d_v$ (one value per word).
2. $QK^\top$: $n\times n$, every query · every key (§2.6). **"How relevant is word $j$ to word $i$?"**
3. $\div\sqrt{d_k}$: same shape; rescale so softmax doesn't saturate (§2.9).
4. $\text{softmax}(\cdot)$: applied to **each row** separately, so each row becomes a probability distribution: "word $i$ spends its attention: 66% on word A, 24% on B, 10% on C."
5. $(\ldots)V$: $(n\times n)(n\times d_v) = n\times d_v$. Row $i$ = a **weighted average of all the value vectors**, using word $i$'s attention weights.

Output: a new vector for every word, built from the words it found relevant. You now know every piece of math in the core of the Transformer. Chapter 6 runs this exact computation on a toy sentence with real numbers.

---

### 🔬 Do: an experiment, end to end

Hypothesis: doubling every score widens the gaps between them and makes the biggest probability bigger; adding the same number to every score changes nothing.

**Research move: an intervention with a control that must not move.** A researcher never trusts a measured change until a second arm that *should* change nothing has been run through the same code and shown to change nothing. Here that arm is "add 1000". The one thing we change (the *variable*) is what we do to the scores: leave them alone, add 1000 to each, or multiply each by two. Everything else stays the same: the scores `[2, 1, 0.1]` (stored as ordinary 64-bit decimals), and the same `softmax` function. "Leave them alone" is the *baseline* we compare against. "Add 1000" is the *control*: §2.9 says it should change nothing, so if it does change something, the code is suspect. Nothing here is random, so there is no seed to set. The script reuses `softmax` from `code/01_attention_numpy.py`; open that file and find the line that subtracts the maximum (§2.9, "Shift invariance") before running.

Before running, keep the 🧠 prediction unchanged and write your decision criterion. From the repository root, run on the CPU:

```bash
OMP_NUM_THREADS=4 .venv/bin/python code/research/experiments/ch02_softmax_controls.py --out work/chapters/ch02
```

Reference output **[run here]** (x86 CPU, four threads; full reference mode):

```text
[run here] CPU; chapter 02; mode=reference
arm | max_probability | sum | max_abs_delta
baseline | 0.659001 | 1 | 0
shift+1000 | 0.659001 | 1 | 2.01228e-15
scale*2 | 0.863777 | 1 | 0.204776
```

Copy this results-table template into your log; add one row per printed arm or seed, including failures:

| arm / seed | metric and units | prediction | measured | interpretation / limitation |
|---|---|---|---|---|
| baseline | | | | |
| intervention / control | | | | |

Each row of the output is one *arm* (one version of the scores). `max_abs_delta` is the biggest difference between that arm's probabilities and the baseline's. Compare the shift row with the scale row: why does adding 1000 (which multiplies every $e^{s_i}$ by the same factor $e^{1000}$) cancel in the division of §2.9, while doubling (which widens the gaps between scores) does not? The shift row's 2e-15 is not zero only because a computer stores decimals with about 16 significant digits, so tiny rounding errors appear; it is not evidence against the algebra. If doubling had left the largest probability unchanged, the prediction would be wrong; if the shift row had shown a large difference, suspect the code first.

The metric is the largest probability (no units; between 0 and 1) and `max_abs_delta`. The only source of variation is rounding, about 1e-15 for 64-bit decimals, so the decision rule is a threshold set before running: a change below `1e-12` counts as "no change". **What would change your mind:** the shift arm exceeding `1e-12`, or the doubled arm's largest probability not exceeding the baseline's.

**What this does not show.** One list of three scores, no learning. It does not show how sharpness affects training (that needs §2.10's slopes and a real loss), and it does not show that rounding stays this small for very large scores; that is the next test the reference abstract proposes.

### 🛠 Build: the artefact

Keep a score-transformation table and a hand calculation of the probability ratio for the two largest scores under `work/chapters/ch02/`. The driver saves `results.json`, `results.md`, `raw.txt` and `metadata.json` (command, environment and source hashes). Add your `log.md`, `abstract.md` and recorded explanation. The author's reference run is in `runs/research/reference/ch02/`; compare with it, do not copy it. Index the item in `work/chapters/README.md` for Chapter 50.

**Done when** this prints `ok`: your own run passes the chapter's checks (adding 1000 changes nothing beyond `1e-12`, and doubling raises the largest probability), you have written `abstract.md`, and your `log.md` holds your scored prediction (the last `grep` rejects the unedited template line). The command cannot read your hand calculation of the ratio and your explanation of both comparisons in `results.md`; check that yourself.

```bash
.venv/bin/python -c "import json; r={x[0]: x for x in json.load(open('work/chapters/ch02/results.json'))['rows']}; assert r['shift+1000'][3] < 1e-12 and r['scale*2'][1] > r['baseline'][1]" \
  && test -s work/chapters/ch02/abstract.md \
  && grep -E "^Prediction score: *(hit|near|miss)" work/chapters/ch02/log.md | grep -vq "hit / near" && echo ok
```

### 🗣 Speak: explain it out loud

**1. The 2-minute "what softmax does to scores" script.** Fill it in, record it (a phone memo is fine), listen once, and cross out any sentence your own numbers do not support.

- *Claim (20 s):* "Adding the same number to every score ____ the softmax probabilities; doubling every score ____ the largest one."
- *Why (40 s):* "Softmax divides each $e^{s_i}$ by the total. Adding $c$ to every score multiplies every $e^{s_i}$ by $e^c$, which ____ in the division. Doubling ____ the gaps between the scores, so ____."
- *Evidence (40 s):* "With the scores [2, 1, 0.1], the largest probability was ____ unchanged, ____ after adding 1000 (biggest difference from unchanged: ____) and ____ after doubling. Every version summed to ____."
- *Caveat (20 s):* "This is one list of three scores, with no training, so it does not show ____." Close with one sentence on what you would test next.

**2. Whiteboard, from memory:** for two softmax probabilities, show that `p_i / p_j = exp(s_i - s_j)`; then use it to explain why adding the same number to every score changes nothing while doubling every score changes a lot, without computing the total. Repeat tomorrow and a week later; keep the prompt and your corrected answer, which `code/research/anki_export.py` turns into flashcards (Chapter 38).

**3. Abstract (150 words, paper voice).** Write your own about your 🔬 result first, using your numbers. Then compare with this reference version:

> We test whether changes that keep scores in order also keep their softmax probabilities. Using the chapter's NumPy softmax and the scores [2, 1, 0.1], stored as 64-bit decimals, we compare the unchanged scores, the scores with 1000 added to each, and the scores multiplied by two. The largest unchanged probability was 0.659001. Adding 1000 kept that value, with a biggest difference of 2.01228e-15, whereas doubling raised the largest probability to 0.863777. Every version summed to one. A number added to every score cancels in the ratio between any two probabilities; doubling widens the gaps between scores and so changes that ratio. We checked one list of three scores, not attention in a trained model or learning speed. The tiny difference supports the code on this input; §2.9's algebra covers every input. A next test would make the scores larger until rounding, not the algebra, limits the agreement.

**4. The senior researcher's follow-up question.** After your 2 minutes, expect: *"You showed it for one list of three scores. How do you know it holds for every list, and where would the computer stop agreeing with the algebra?"* Answer aloud before reading on. *(A good answer separates the two kinds of evidence: the ratio argument `p_i / p_j = exp(s_i - s_j)` is a proof for every list, while your run only shows the code agrees with it on one input; and it names where agreement breaks: very large scores, where `exp` overflows unless the code subtracts the maximum first (§2.9), so the next run should push the scores up until the shift arm's difference grows.)*

**5. More research-discussion questions** (answer aloud, then read the model answer).

- *"Why not just check which score wins?"* *(All three versions have the same winner, word A, so looking only at the winner hides the change in the other probabilities, and every one of them is used as a weight in the average that comes next.)*
- *"Does a sharper softmax always mean a smaller slope during training?"* *(No. The slope of softmax on its own (§2.10) and the slope of the whole loss are different things; say which loss, and what feeds into the softmax, before making that claim.)*

### 📓 Act: the researcher's log

Create `work/chapters/ch02/log.md` with this entry (the fields of [`research_log_template.md`](../code/research/research_log_template.md), the same in every chapter):

```text
# Research log entry: Chapter 2, math from zero
Date (include timezone):
Question:    If every softmax score is doubled, does the largest probability go up, down or stay the same?
Prediction:  (🧠, written before reading on) up / down / same: __   (if you guessed a number, the new largest probability: __)
Setup:       code/research/experiments/ch02_softmax_controls.py --out work/chapters/ch02; CPU, OMP_NUM_THREADS=4; nothing random, so no seed
Result:      largest probability unchanged __, +1000 __, doubled __ (reference run: 0.659001, 0.659001, 0.863777); results.md, raw.txt
Interpretation (what you saw, kept separate from why you think it happened):
Surprise:    the number I got most wrong, and why I think I got it wrong
Prediction score: hit / near / miss
Decision:    continue / revise / stop, and why
Next:        one experiment that would tell two explanations apart, and how many minutes it would take
Critique received:
My response (agree / disagree, with evidence / next step):
```

**Score the prediction** before you plan the next experiment, and do not change what counts as success after seeing the output: "hit" if you said *up* (and any number you wrote is within 0.05 of 0.863777), "near" if you said up but your number was further off, "miss" for down or the same. Over months, the pattern of your misses is the log's most useful content. Add the whiteboard task to your flashcards and look back at this prediction in your monthly review ([`MENTOR.md`](../MENTOR.md)).

**Open questions this chapter leaves** (pick one for "Next"):

- §2.9 divides scores by $\sqrt{d_k}$, assuming each term of the dot product has variance 1. When does that assumption fail, and what happens then? ([Chapter 8.2](08_math_deep_dive.md))
- Doubling the scores is the same as temperature 0.5 (§2.9's table). How does temperature change how spread out the probabilities are? ([Chapter 16](16_probability_and_information_theory.md))

**Submit for critique.** Fill [`critique_prompt.md`](../code/research/critique_prompt.md) with your log entry, abstract, results table and raw output, and paste it into Claude Code or Codex together with [`rubric.md`](../code/research/rubric.md). The rubric scores five things: how exactly your claim is stated, whether the experiment could have shown you were wrong, whether the numbers support what you say, how clearly you wrote it, and how good your next step is. One command fills the prompt:

```bash
.venv/bin/python code/research/render_template.py code/research/critique_prompt.md \
  LOG_ENTRY=work/chapters/ch02/log.md ABSTRACT=work/chapters/ch02/abstract.md \
  RESULTS=work/chapters/ch02/results.md RAW=work/chapters/ch02/raw.txt > work/chapters/ch02/critique_prompt.txt
```

`critique_prompt.txt` is exactly what you paste; any slot you left unfilled stays visible as `{{SLOT}}` and is named on the terminal. Read the critique, wait at least an hour, then fill in the log's last two lines: the critique (with the model and date) under "Critique received", and three lines under "My response": **agree** / **disagree, with evidence** / **next step**.

## ✅ Check yourself

1. What's $[1,2,3]\cdot[4,0,-1]$? *(Answer: 4+0−3 = 1)*
2. What's the shape of $(5\times 64)(64\times 5)$? Of $(5\times5)(5\times64)$? *(5×5; 5×64)*
3. Softmax of $[0,0,0]$? *([1/3,1/3,1/3])*
4. Why must attention weights be positive and sum to 1? *(So the output is a weighted average of value vectors.)*
5. Using the chain rule, what's the derivative of $e^{2x}$? *($2e^{2x}$)*
6. If a dot product is a sum of 64 independent terms each with variance 1, what's its variance? Its standard deviation? What do you divide by to get back to 1? *(64; 8; $\sqrt{64}=8$)*
7. In one gradient descent step with $\eta=0.5$ on $L=(w-3)^2$ from $w=0$, where do you land? *(slope −6, $w=0+3=3$. One step! A good learning rate matters.)*

**Sources.**

All URLs were opened on 2026-12-08. Statements about "the paper" were checked against `paper/attention_is_all_you_need.txt` (arXiv 1706.03762v7). The lesson's printed outputs come from Python 3.13 and NumPy 2.5.4 on the laptop and are this repository's own records. The worked arithmetic (dot products, softmax values, the variance example) was not re-derived here. The claim-by-claim table is in `runs/review_20261208/cite-a/sources_checked_02_math.md` (local/historical artifact omitted).

**Primary sources.**

1. Vaswani et al., "Attention Is All You Need", NIPS 2017, <https://arxiv.org/abs/1706.03762> (v7). §3.2.1 and its footnote 4: dividing by $\sqrt{d_k}$, "extremely small gradients", and the variance argument (independent components with mean 0 and variance 1 give a dot product with variance $d_k$) used in §2.8 to §2.10. §3.2.2: "linearly project the queries, keys and values", $d_k = d_v = d_\text{model}/h = 64$ (§2.5). §3.2.3: masking with $-\infty$ (§2.9). §3.3, equation 2: the row-vector form $xW$ (§2.5). §3.5: positional encodings are added (§2.2). §5.3, equation 3: the warmup schedule (§2.11). Table 3: base model perplexity 4.92 (§2.12). Accessed 2026-12-08.
2. *The Python Tutorial: Floating-Point Arithmetic: Issues and Limitations*, Python Software Foundation, <https://docs.python.org/3/tutorial/floatingpoint.html>. Python floats are IEEE 754 binary64 with 53 bits of precision, so errors are "on the order of no more than 1 part in 2**53 per operation"; this is why the 🔬 shift arm differs by about 2e-15 and not by zero. Accessed 2026-12-08.
3. *NumPy v2.5 Manual: Broadcasting*, NumPy Developers, <https://numpy.org/doc/stable/user/basics.broadcasting.html>. The rule behind the array arithmetic in the code blocks. Accessed 2026-12-08.

**Secondary sources to expand with.**

- Deisenroth, Faisal and Ong, *Mathematics for Machine Learning*, Cambridge University Press, 2020, <https://mml-book.github.io/>: chapter 2 (linear algebra), chapter 3 (analytic geometry: dot products, lengths, angles), chapter 5 (vector calculus: gradients and the chain rule), chapter 6 (probability: mean and variance), chapter 7 (continuous optimization: gradient descent).
- Goodfellow, Bengio and Courville, *Deep Learning*, MIT Press, 2016, <https://www.deeplearningbook.org/>: chapter 6 for softmax and cross-entropy, chapter 8 for optimization.
- Chapter 8 of this book derives each result used here.

**Unverified claims.**

- The standard definitions and rules (dot product and cosine, matrix multiplication shapes, variance of a sum of independent variables, the chain rule, the softmax slope $p_i(1-p_i)$, perplexity as $e^{\text{loss}}$) were not matched to a page and section of a textbook today. Only the landing pages of the two books above were opened; use their chapters to add page-level citations.

Next: [Chapter 3: Neural networks from zero →](03_neural_networks_from_zero.md)
