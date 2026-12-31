# The Transformer, line by line 2: attention and masks

> **Level:** 101 to 301 in one file. Assumes you can run a Python command in the repository (Chapter 4) and have met vectors and the dot product (Chapter 2.3). Everything else is taught here.
> **Goal:** Read every line of `scaled_dot_product_attention` and of the three mask builders aloud, say what each name holds before and after the line, compute one entry of every intermediate tensor by hand, and test when the causal mask hides the future.
> **Code:** [part2.py](../code/transformer_lbl/part2.py) and [tests](../code/transformer_lbl/test_part2.py); the lines taught are [transformer.py](../code/transformer.py) 46–71 and 246–264 · notebook: [notebooks/nb00t_2_attention_and_masks.ipynb](../notebooks/nb00t_2_attention_and_masks.ipynb).
> **Time:** Four to six sittings of about an hour. Do the hand computations on paper before you read the transcripts.

This is Part 2 of the section that explains `code/transformer.py` one line at a time. [Part 0](00_transformer_line_by_line_0_map_and_how_to_read.md) holds the map of the section. [Part 1](00_transformer_line_by_line_1_config_embeddings_positions.md) turns token numbers into vectors. This part explains the one function that every attention layer calls, and the three functions that build its masks. [Part 3](00_transformer_line_by_line_3_multi_head_attention.md) explains the class that prepares the inputs of this function and uses its outputs.

The same ground is covered faster in [Chapter 6](06_attention_intuition.md) (the idea, with a three-word example), [Chapter 8](08_math_deep_dive.md) §8.2 and §8.3 (the variance proof and the softmax Jacobian), [Chapter 9](09_build_it_yourself.md) Steps 1 and 8 (you type the function and the masks yourself) and [Chapter 15](15_backprop_by_hand.md) §15.7 (the backward pass). Read those if this pace is too slow. This lesson repeats nothing from them without doing the arithmetic again on this section's own model.

**How the lesson is built.** Each source line appears in a *listing*: a code block copied from the file, with its line numbers stated above it. A test compares every listing with the file, so a listing cannot drift. Under each listing you find the same items in the same order: **Say it aloud**, **What each name holds**, **The mathematics**, **The mechanics** (what the Python and PyTorch calls do), **Why the line is there**, **A common mistake**, and **Check yourself**. Between lines, a **How to think** passage gives the questions an experienced reader asks at that point.

**Labels.** `[run here]` marks a command that was run on the CPU workstation; the block under it is the real output. `[from docs]` marks a statement taken from an official documentation page that was opened on 2026-12-08; the number in brackets points into [Sources](#sources).

**The numbers.** Every lesson in this section uses the same small model, built by `common.tiny_model()` in [common.py](../code/transformer_lbl/common.py), and the same example batch, built by `common.tiny_batch()`. The model is a Transformer with random initial weights (seed 0). Nothing is trained. The numbers therefore mean nothing as language; they are there so that you can follow every multiplication.

### 🧠 Think: the question behind this chapter

The question is from Vaswani et al. (2017), "Attention Is All You Need" ([paper explainer](../paper/explainers/attention_is_all_you_need_1706.03762.md)), §3.2.1 and §3.2.3. A decoder must predict word number $i$ from the words before it. During training the whole correct sentence is given to the decoder at once, so that all positions are computed in one pass. Can one function, with one extra argument, let every position read from the others and still guarantee that position $i$ never receives anything from a later position? The paper's answer is a mask applied to the scores before the softmax. Before this paper, recurrent networks got the same guarantee from their structure: they read one word at a time, so the future was not yet computed.

Write two predictions in your log before you read on. You will score them in the Act block at the end.

1. The decoder input of this lesson has three positions: 0, 1 and 2. You replace the token at position 2 with a different token and run the model again with the causal mask. The decoder gives four numbers for each position. Of the eight numbers at positions 0 and 1, how many change?
2. You remove the causal mask and repeat the replacement. Do the numbers at position 0 change by more than one millionth?

Prediction: ____ (write it in your log before continuing)

---

## L2.1 The idea in plain words: a soft lookup

A Python dictionary is an exact lookup. You hand it a key. If one stored key is equal to yours, you get that key's value. If none is equal, you get an error.

<!-- py:part2 -->
```python
phone_book = {"ana": 5, "ben": 7, "cy": 9}
print(phone_book["ben"])
```

<!-- pyout:part2 -->
```text
7
```

Attention is a soft lookup that usually blends several values. A mask can leave only one key to read. When the blocked keys get zero weight and dropout is inactive, the output is that one key's value. Invalid numerical inputs can still produce NaNs ("not a number"; L2.5 explains them). Attention has three kinds of vector. A *vector* is an ordered list of numbers.

- A **query** is the request. Plain words: "what I am looking for".
- A **key** is the label on one stored item. Plain words: "what I can be found by".
- A **value** is the content of one stored item. Plain words: "what I hand over if I am chosen".

With finite values, a valid softmax row and dropout inactive, the lookup does three things. First it compares the query with every key and gives each key a number, the *score*: a high score means "this key fits the request". Second it turns the scores of one query into *weights*: nonnegative numbers that add to one, up to rounding. Third it returns the weighted average of the values. A key that fits well gives its value a large weight. A key that fits badly gives its value a weight near zero. The answer may blend several values or select just one. L2.7 explains how active dropout changes these weights.

The paper says the same thing in one sentence (§3.2): "An attention function can be described as mapping a query and a set of key-value pairs to an output, where the query, keys, values, and output are all vectors. The output is computed as a weighted sum of the values, where the weight assigned to each value is computed by a compatibility function of the query with the corresponding key."

Now the precise version. In this file every position of a sentence owns one query vector, one key vector and one value vector. All three are made from the position's current vector by three different learned matrices; [Part 3](00_transformer_line_by_line_3_multi_head_attention.md) explains those matrices. This lesson starts after that step: the queries, keys and values already exist as tensors named `q`, `k` and `v`. A *tensor* is PyTorch's array of numbers with a shape; a tensor with shape `(4, 2)` has 4 rows and 2 columns.

The whole function is one equation, the paper's Equation (1):

$$\text{Attention}(Q, K, V) = \text{softmax}\!\left(\frac{QK^\top}{\sqrt{d_k}}\right)V$$

We say: "attention of Q, K and V equals the softmax of Q times K transpose, divided by the square root of d k, all times V." Each symbol:

| Symbol | Spoken | Meaning | In the tiny model |
|---|---|---|---|
| $Q$ | "big Q" | the matrix of queries, one query per row | 4 rows, 2 columns |
| $K$ | "big K" | the matrix of keys, one key per row | 4 rows, 2 columns |
| $V$ | "big V" | the matrix of values, one value per row | 4 rows, 2 columns |
| $K^\top$ | "K transpose" | $K$ with rows and columns exchanged | 2 rows, 4 columns |
| $d_k$ | "d sub k" or "d k" | the number of coordinates in one query or one key | 2 |
| $\sqrt{d_k}$ | "the square root of d k" | the number whose square is $d_k$ | approximately 1.414214 |
| softmax | "soft max" | the function that turns one row of scores into weights | applied to each row |

### The inputs we will follow

**[run here]**

```bash
OMP_NUM_THREADS=4 .venv/bin/python code/transformer_lbl/part2.py inputs
```

<!-- run:part2:inputs -->
```text
src tokens: [[3, 5, 4, 0]]  (0 is <pad>)
q shape (1, 2, 4, 2)  k shape (1, 2, 4, 2)  v shape (1, 2, 4, 2)
mask shape (1, 1, 1, 4)  mask dtype torch.bool
letters: B = 1 (batch), H = 2 (heads), Tq = 4 (queries), Tk = 4 (keys), Dk = 2

q[0, 0]  (head 0: one query vector per row)   shape (4, 2)
    [-0.8091, -0.9681]
    [+0.8042, +0.5712]
    [-0.7431, +0.1365]
    [+1.0216, +1.0175]
k[0, 0]  (head 0: one key vector per row)   shape (4, 2)
    [-0.7039, +0.0389]
    [+0.4440, +0.0938]
    [-0.7917, +1.1704]
    [+2.7323, +2.0722]
v[0, 0]  (head 0: one value vector per row)   shape (4, 2)
    [-0.4737, +0.9813]
    [+0.3326, +0.5179]
    [+0.4630, -0.9243]
    [+1.4062, -1.5741]

q[0, 1]  (head 1: one query vector per row)   shape (4, 2)
    [+0.4253, +0.1722]
    [-0.2383, -1.6084]
    [+1.6337, -0.6145]
    [+0.5146, -2.4140]
k[0, 1]  (head 1: one key vector per row)   shape (4, 2)
    [-1.5983, +1.1445]
    [-0.2720, -0.0383]
    [+0.4060, +1.3709]
    [+2.3702, -0.0631]
v[0, 1]  (head 1: one value vector per row)   shape (4, 2)
    [-0.9768, -1.4865]
    [-1.7767, -1.4534]
    [-0.6477, -0.4968]
    [-0.6663, +1.1889]

mask[0, 0] : [[True, True, True, False]]
```

The shape letters, each defined once:

- **B**, the *batch size*: how many sentences are processed together. Here 1.
- **H**, the number of *heads*: how many independent copies of attention run side by side, each with its own queries, keys and values. Here 2. Part 3 explains heads; in this lesson a head is only one more axis that the function carries along.
- **Tq**, the number of queries per sentence, and **Tk**, the number of keys per sentence. Here both are 4, because the source sentence `[3, 5, 4, 0]` has 4 positions and each position asks one query and offers one key.
- **Dk**, the same number as $d_k$: the length of one query vector or one key vector. Here 2.
- **S**, the *source length* (4 here), and **T**, the *target length* (3 here), appear in the mask section.

So `q[0, 0]` is "sentence 0, head 0": a table of 4 query vectors with 2 numbers each. We follow head 0 by hand. The last token of the sentence is 0, the padding token `<pad>`. *Padding* fills short sentences to a common length; it carries no information. Remember that key 3 belongs to padding.

**Check yourself.** How many numbers does `q` hold in total? *(1 × 2 × 4 × 2 = 16.)* Which vector is "the key of position 2 in head 1"? *(`k[0, 1, 2]`, which is `[+0.4060, +1.3709]`.)*

---

## L2.2 The banner comment and the `def` line

<!-- lbl:code/transformer.py:46-48 -->
```python
# ---------------------------------------------------------------------------
# Sec 3.2.1 -- Scaled Dot-Product Attention, Eq. (1)
# ---------------------------------------------------------------------------
```

**Say it aloud.** "Comment: section three point two point one, scaled dot-product attention, equation one."

**The mechanics.** A line that starts with `#` is a comment. Python ignores it. The two rows of dashes are decoration that makes the file easy to scan.

**Why the lines are there.** The middle line tells you where to look in the paper. §3.2.1 is the section named "Scaled Dot-Product Attention" and Eq. (1) is the equation printed in L2.1. Open `paper/attention_is_all_you_need.txt`, search for `3.2.1`, and keep it beside you.

<!-- lbl:code/transformer.py:49-49 -->
```python
def scaled_dot_product_attention(q, k, v, mask=None, dropout=None):
```

**Say it aloud.** "Define the function scaled dot product attention. It takes q, k and v. It also takes mask, which defaults to None, and dropout, which defaults to None."

**What each name holds.** `q`, `k` and `v` are the tensors printed above: shapes `(1, 2, 4, 2)` each. `mask` is either `None` or a tensor of `True` and `False` values. `dropout` is either `None` or a layer object that can be called like a function. `None` is Python's value for "nothing was given".

**The mechanics.** `def` creates a function and binds it to a name. The names in parentheses are *parameters*. `mask=None` gives the parameter a *default value*: a caller may leave the argument out. The first three parameters have no default, so every call must supply them.

**Why the line is there.** The defaults make the simplest call possible: `scaled_dot_product_attention(q, k, v)` computes Equation (1) and nothing else. The mask and the dropout are optional additions around it.

**A common mistake.** Passing the arguments in the wrong order. The function cannot detect it, because `q`, `k` and `v` often have the same shape. `scaled_dot_product_attention(k, q, v)` runs without an error and returns different numbers: the scores become $KQ^\top$, which is the transpose of $QK^\top$.

<!-- lbl:code/transformer.py:50-55 -->
```python
    """softmax(Q K^T / sqrt(d_k)) V

    q: (B, H, Tq, Dk)   k: (B, H, Tk, Dk)   v: (B, H, Tk, Dk)
    mask: broadcastable to (B, H, Tq, Tk); True = keep, False = block.
    returns: output (B, H, Tq, Dk), attention weights (B, H, Tq, Tk)
    """
```

**Say it aloud.** "Docstring. Softmax of Q K transpose over root d k, times V. q has shape B, H, T q, D k. k has shape B, H, T k, D k. v has shape B, H, T k, D k. mask is broadcastable to B, H, T q, T k; True means keep, False means block. Returns the output, shape B, H, T q, D k, and the attention weights, shape B, H, T q, T k."

**The mechanics.** A string in triple quotes placed first in a function body is a *docstring*. Python stores it as `scaled_dot_product_attention.__doc__` and `help()` prints it. It does not run.

**What it tells you.** Three contracts.

1. *Shapes.* The number of keys `Tk` must equal the number of values, because key $j$ and value $j$ belong to the same item. The number of queries `Tq` may differ. In the decoder's attention over the encoder output of our batch, `Tq` is 3 and `Tk` is 4.
2. *The mask convention.* `True` means "this query may use this key". `False` means "blocked". Other libraries use the opposite convention; L2.9 shows one. Always read which one a function uses.
3. *Two return values.* The function gives back the output and the weights.

"Broadcastable" is defined in L2.11. For now: the mask may have size 1 on an axis where the scores have a larger size, and it is then reused along that axis.

**How to think.** Before reading the body, an experienced reader asks, in this order: What are the shapes going in? What are the shapes coming out? Which axis is the one that the softmax runs over? The docstring answers the first two. The answer to the third must be "the key axis", the last one, because the weights of one query over all keys must add to one. Keep that expectation and check it at line 64.

---

## L2.3 Line 56: how long is one key?

<!-- lbl:code/transformer.py:56-56 -->
```python
    d_k = q.size(-1)
```

**Say it aloud.** "d k equals q dot size of minus one": the size of q's last axis.

**What each name holds.** Before: `q` with shape `(1, 2, 4, 2)`. After: `d_k` is the Python integer 2.

**The mechanics.** `q.size(n)` returns the length of axis number `n` as an `int`. [from docs: 12] Axes are numbered from 0 on the left. A negative number counts from the right: `-1` is the last axis, `-2` the one before it. For a tensor of shape `(1, 2, 4, 2)`: `size(0)` is 1, `size(1)` is 2, `size(2)` is 4, `size(3)` is 2, and `size(-1)` is the same as `size(3)`.

**The mathematics.** This is the $d_k$ of Equation (1): the number of coordinates of one query or one key.

**Why the line is there.** The function reads $d_k$ from the tensor itself. It then works for any head size without another argument.

**A common mistake.** Writing `q.size(1)`. In the tiny model that also returns 2, because H = 2 and Dk = 2 by coincidence, so the error is invisible here. In the paper's base model H = 8 and Dk = 64 (§3.2.2: "we employ h = 8 parallel attention layers... we use $d_k = d_v = d_\text{model}/h = 64$"), and the scores would be divided by $\sqrt 8$ instead of $\sqrt{64}$. Counting from the right with `-1` is safe because the vector axis is always last.

**Check yourself.** A tensor has shape `(8, 6, 10, 32)`. What is `size(-1)`? What is `size(-2)`? *(32 and 10.)*

---

## L2.4 Line 57: every query against every key

<!-- lbl:code/transformer.py:57-57 -->
```python
    scores = q @ k.transpose(-2, -1) / math.sqrt(d_k)       # (B, H, Tq, Tk)
```

**Say it aloud.** "scores equals q, matrix-multiplied by k with its last two axes transposed, divided by the square root of d k. The result has shape B, H, T q, T k."

This one line holds four ideas. We take them one at a time: the dot product, the transpose, the matrix product, and the division.

### L2.4.1 One query with one key: the dot product

The *dot product* of two vectors of the same length is one number. Multiply the first coordinates, multiply the second coordinates, and so on; then add the products. We write $q \cdot k$ and say "q dot k". For vectors with $d_k$ coordinates:

$$q \cdot k = \sum_{c=1}^{d_k} q_c k_c = q_1k_1 + q_2k_2 + \dots + q_{d_k}k_{d_k}$$

The sign $\sum$ is read "the sum, for c from one to d k, of". A product $q_c k_c$ is positive when the two coordinates have the same sign and negative when the signs differ. So the dot product is large and positive when the two vectors point the same way coordinate by coordinate, near zero when they are unrelated, and negative when they oppose each other. That is why it serves as the score for "this key fits this query".

By hand, query 0 against key 1 of head 0:

**[run here]**

```bash
OMP_NUM_THREADS=4 .venv/bin/python code/transformer_lbl/part2.py dot
```

<!-- run:part2:dot -->
```text
query 0 of head 0: q = [-0.8091, -0.9681]
key 1 of head 0:   k = [+0.4440, +0.0938]
arithmetic below uses unrounded inputs; displayed operands and results use four decimals
coordinate 0: -0.8091 * +0.4440 ≈ -0.3592
coordinate 1: -0.9681 * +0.0938 ≈ -0.0909
dot product:  -0.3592 + -0.0909 ≈ -0.4501
torch.dot(q, k)                    ≈ -0.4501
scaled: -0.4501 / sqrt(2) ≈ -0.4501 / 1.4142 ≈ -0.3183
```

The printed coordinates are rounded to four decimals; the program multiplies the unrounded values. The same in plain Python, typed from the rounded values:

<!-- py:part2 -->
```python
q = [-0.8091, -0.9681]      # query 0 of head 0
k = [0.4440, 0.0938]        # key 1 of head 0
total = 0.0
for c in range(len(q)):     # c = 0, then c = 1
    product = q[c] * k[c]
    total = total + product
    print("coordinate", c, "product", round(product, 4), "running total", round(total, 4))
print("dot product", round(total, 4))
```

<!-- pyout:part2 -->
```text
coordinate 0 product -0.3592 running total -0.3592
coordinate 1 product -0.0908 running total -0.45
dot product -0.45
```

The rounded inputs give −0.45; the unrounded ones give −0.4501. The difference is in the fifth decimal of the inputs.

**Check yourself.** Compute query 1 against key 1 of head 0 by hand: `[+0.8042, +0.5712]` and `[+0.4440, +0.0938]`. *(0.8042 × 0.4440 = 0.3570648; 0.5712 × 0.0938 = 0.05357856; the sum is 0.41064336, which rounds to +0.4106. That agrees to four decimals with entry `s[1][1]` in the scores transcript below.)*

### L2.4.2 `k.transpose(-2, -1)`: turn the key table on its side

**Say it aloud.** "k dot transpose of minus two, minus one": k with its last two axes exchanged.

To *transpose* a matrix is to exchange its rows and columns: entry (row $j$, column $c$) moves to (row $c$, column $j$). A 4-by-2 table becomes a 2-by-4 table. The mathematical sign is $K^\top$.

`x.transpose(a, b)` returns a tensor in which axis `a` and axis `b` have exchanged places. [from docs: 3] The result shares memory with `x`: it is a *view*, a second way of reading the same stored numbers, not a copy. [from docs: 3]

**[run here]**

```bash
OMP_NUM_THREADS=4 .venv/bin/python code/transformer_lbl/part2.py transpose
```

<!-- run:part2:transpose -->
```text
x = [[1, 2], [3, 4], [5, 6]]  shape (3, 2)
x.transpose(-2, -1) = [[1, 3, 5], [2, 4, 6]]  shape (2, 3)
x.transpose(0, 1) is the same here: True
after y[0, 0] = 99, x[0, 0] is 99  (a view: same memory)

k shape                   (1, 2, 4, 2)   (B, H, Tk, Dk)
k.transpose(-2, -1) shape (1, 2, 2, 4)   (B, H, Dk, Tk)
k.transpose(0, 1) shape   (2, 1, 4, 2)   (H, B, Tk, Dk): wrong pair of axes
k[0, 0]   shape (4, 2)
    [-0.7039, +0.0389]
    [+0.4440, +0.0938]
    [-0.7917, +1.1704]
    [+2.7323, +2.0722]
k.transpose(-2, -1)[0, 0]   shape (2, 4)
    [-0.7039, +0.4440, -0.7917, +2.7323]
    [+0.0389, +0.0938, +1.1704, +2.0722]
```

Read the first four lines: a 3-by-2 table became 2-by-3, and writing through the view changed the original.

**Why the last two axes.** `k` has four axes: (B, H, Tk, Dk). The table of keys for one sentence and one head lives in the last two, (Tk, Dk). We want to transpose that table and leave the batch axis and the head axis alone. `transpose(-2, -1)` does exactly that: (B, H, Tk, Dk) becomes (B, H, Dk, Tk). `transpose(0, 1)` would exchange the batch axis with the head axis, which has nothing to do with $K^\top$. For a plain 2-D matrix the two calls agree, which is why code that was tested only on 2-D input can hide this mistake.

**Why transpose at all.** The next step multiplies two matrices. The rule for a matrix product is that the number of *columns* of the left matrix must equal the number of *rows* of the right one. `q` has Dk = 2 columns. `k` has Tk = 4 rows, which does not fit; `k` transposed has Dk = 2 rows, which does.

### L2.4.3 `q @ ...`: a table of dot products

The operator `@` is Python's matrix-multiplication operator. [from docs: 14] For tensors it calls `torch.matmul`. For two 2-D matrices $A$ (n rows, m columns) and $B$ (m rows, p columns) the product $AB$ has n rows and p columns, and

$$(AB)_{ij} = \sum_{c=1}^{m} A_{ic}B_{cj}$$

In words: entry (i, j) of the product is the dot product of row $i$ of $A$ with column $j$ of $B$. Put $A = Q$ and $B = K^\top$. Column $j$ of $K^\top$ is row $j$ of $K$, which is key $j$. So

$$(QK^\top)_{ij} = \sum_{c=1}^{d_k} Q_{ic}K_{jc} = q_i \cdot k_j$$

Entry (i, j) is the dot product of query $i$ with key $j$. The matrix $QK^\top$ is the full table of "how well does key $j$ fit query $i$": one row per query, one column per key.

When the tensors have more than two axes, `matmul` treats the last two axes as the matrices and repeats the product for every setting of the leading axes. [from docs: 4] Here the leading axes are B and H. The line computes one 4-by-4 score table for each of the 1 × 2 = 2 (sentence, head) pairs, in one call.

Shapes: (B, H, Tq, **Dk**) @ (B, H, **Dk**, Tk) gives (B, H, Tq, Tk). The two inner Dk's are the ones that are multiplied and summed away.

Every product for head 0, then the tensor that the code produced:

**[run here]**

```bash
OMP_NUM_THREADS=4 .venv/bin/python code/transformer_lbl/part2.py scores
```

<!-- run:part2:scores -->
```text
head 0, every entry of Q K^T:  s[i][j] = q[i][0]*k[j][0] + q[i][1]*k[j][1]
  s[0][0] ≈ -0.8091*-0.7039 + -0.9681*+0.0389 ≈ +0.5695 + -0.0376 ≈ +0.5319
  s[0][1] ≈ -0.8091*+0.4440 + -0.9681*+0.0938 ≈ -0.3592 + -0.0909 ≈ -0.4501
  s[0][2] ≈ -0.8091*-0.7917 + -0.9681*+1.1704 ≈ +0.6406 + -1.1330 ≈ -0.4924
  s[0][3] ≈ -0.8091*+2.7323 + -0.9681*+2.0722 ≈ -2.2108 + -2.0060 ≈ -4.2169
  s[1][0] ≈ +0.8042*-0.7039 + +0.5712*+0.0389 ≈ -0.5660 + +0.0222 ≈ -0.5439
  s[1][1] ≈ +0.8042*+0.4440 + +0.5712*+0.0938 ≈ +0.3570 + +0.0536 ≈ +0.4106
  s[1][2] ≈ +0.8042*-0.7917 + +0.5712*+1.1704 ≈ -0.6367 + +0.6685 ≈ +0.0318
  s[1][3] ≈ +0.8042*+2.7323 + +0.5712*+2.0722 ≈ +2.1973 + +1.1836 ≈ +3.3809
  s[2][0] ≈ -0.7431*-0.7039 + +0.1365*+0.0389 ≈ +0.5231 + +0.0053 ≈ +0.5284
  s[2][1] ≈ -0.7431*+0.4440 + +0.1365*+0.0938 ≈ -0.3299 + +0.0128 ≈ -0.3171
  s[2][2] ≈ -0.7431*-0.7917 + +0.1365*+1.1704 ≈ +0.5884 + +0.1597 ≈ +0.7481
  s[2][3] ≈ -0.7431*+2.7323 + +0.1365*+2.0722 ≈ -2.0304 + +0.2828 ≈ -1.7476
  s[3][0] ≈ +1.0216*-0.7039 + +1.0175*+0.0389 ≈ -0.7191 + +0.0395 ≈ -0.6796
  s[3][1] ≈ +1.0216*+0.4440 + +1.0175*+0.0938 ≈ +0.4536 + +0.0955 ≈ +0.5491
  s[3][2] ≈ +1.0216*-0.7917 + +1.0175*+1.1704 ≈ -0.8089 + +1.1908 ≈ +0.3819
  s[3][3] ≈ +1.0216*+2.7323 + +1.0175*+2.0722 ≈ +2.7914 + +2.1083 ≈ +4.8997

q @ k.transpose(-2, -1), head 0 (raw scores)   shape (4, 4)
    [+0.5319, -0.4501, -0.4924, -4.2169]
    [-0.5439, +0.4106, +0.0318, +3.3809]
    [+0.5284, -0.3171, +0.7481, -1.7476]
    [-0.6796, +0.5491, +0.3819, +4.8997]
largest |hand - tensor| = 2.4e-07

d_k = q.size(-1) = 2;  math.sqrt(d_k) = 1.414214
scores = raw / math.sqrt(d_k), head 0   shape (4, 4)
    [+0.3761, -0.3183, -0.3482, -2.9818]
    [-0.3846, +0.2904, +0.0225, +2.3907]
    [+0.3736, -0.2242, +0.5290, -1.2358]
    [-0.4805, +0.3882, +0.2701, +3.4646]
scores for both heads: shape (1, 2, 4, 4)  (B, H, Tq, Tk)
```

The hand table and the tensor agree to 2.4e-07. The hand loop converts each stored coordinate to a Python float, computes the products and sums in binary64 (64-bit floating point), then converts the results to float32 for comparison. The tensor calculation uses float32 arithmetic, so intermediate rounding can differ. Each dot product here has only two products; reversing their addition does not explain this gap. The table displays operands and results to four decimals; its `≈` signs mean "approximately equals".

Read the raw score table. Row 1, column 3 is +3.3809: key 3 fits query 1 well. Row 0, column 3 is −4.2169: key 3 fits query 0 badly. Key 3 is the padding key. A model with random weights has no idea that padding should be ignored. The mask will handle that.

### L2.4.4 `/ math.sqrt(d_k)`: the scaling

`math.sqrt(x)` returns the square root of `x`. [from docs: 13] `math.sqrt(2)` is approximately 1.414214, rounded to six decimals. Dividing a tensor by a Python number divides every entry.

**Order of operations.** In `q @ k.transpose(-2, -1) / math.sqrt(d_k)` the method call `k.transpose(-2, -1)` happens first. `@` and `/` have the same priority and are applied from left to right [from docs: 14], so the line means `(q @ kT) / root`. This experiment compares that expression with the same grouping written explicitly. It does not move the division inside the matrix product. In exact arithmetic, $(AB)/r = A(B/r)$ for a nonzero scalar $r$, but those two computations can round differently in floating-point arithmetic.

<!-- py:part2 -->
```python
import math
import torch

a = torch.tensor([[1.0, 2.0], [3.0, 4.0]])
b = torch.tensor([[5.0, 6.0], [7.0, 8.0]])
left = a @ b.transpose(-2, -1) / math.sqrt(4)
grouped = (a @ b.transpose(-2, -1)) / math.sqrt(4)
print(left.tolist())
print(torch.equal(left, grouped))
print("entry [0][0] by hand:", (1.0 * 5.0 + 2.0 * 6.0) / 2.0)
```

<!-- pyout:part2 -->
```text
[[8.5, 11.5], [19.5, 26.5]]
True
entry [0][0] by hand: 8.5
```

In the scores transcript above, each scaled entry is the raw entry divided by $\sqrt{2}$: using the displayed rounded operands, +0.5319 / 1.414214 ≈ +0.3761 to four decimals.

The paper states the reason for the scaling in §3.2.1: "We suspect that for large values of $d_k$, the dot products grow large in magnitude, pushing the softmax function into regions where it has extremely small gradients. To counteract this effect, we scale the dot products by $1/\sqrt{d_k}$." Its footnote 4 gives the argument: "assume that the components of q and k are independent random variables with mean 0 and variance 1. Then their dot product, $q \cdot k = \sum_{i=1}^{d_k} q_i k_i$, has mean 0 and variance $d_k$." Note the word "suspect": the paper offers a reason, not a proof that the scaling is needed. We now derive the footnote, measure it, and measure the effect on the softmax.

### L2.4.5 Derivation: the variance of a dot product is $d_k$

**Vocabulary.** A *random variable* is a quantity whose value comes from chance, for example one coordinate of a randomly initialised vector. Its *mean* or *expectation*, written $E[X]$ and read "the expectation of X", is the average value over very many draws. Its *variance*, written $\text{Var}(X)$, is the average squared distance from the mean: $\text{Var}(X) = E[(X - E[X])^2]$. The *standard deviation* is the square root of the variance; it has the same unit as $X$ and tells you the typical size of a deviation. Two random variables are *independent* when knowing one tells you nothing about the other.

**Three facts we use.** Each is a standard result of probability; [Math Foundations 4](00_math_foundations_4_probability_statistics_information.md) proves them.

- (F1) Expectation of a sum: $E[X + Y] = E[X] + E[Y]$, always.
- (F2) Expectation of a product: if $X$ and $Y$ are independent, $E[XY] = E[X]\,E[Y]$.
- (F3) Constants: $E[aX] = a\,E[X]$ for a fixed number $a$.

**A formula for the variance.** Write $\mu = E[X]$. Expand the square and use F1 and F3:

$$\text{Var}(X) = E[(X-\mu)^2] = E[X^2 - 2\mu X + \mu^2] = E[X^2] - 2\mu E[X] + \mu^2 = E[X^2] - 2\mu^2 + \mu^2 = E[X^2] - \mu^2$$

So $\text{Var}(X) = E[X^2] - (E[X])^2$. When the mean is zero, the variance is simply $E[X^2]$.

**The assumption.** The $2d_k$ numbers $q_1, \dots, q_{d_k}, k_1, \dots, k_{d_k}$ are independent, each with mean 0 and variance 1.

**Step 1: the second moment of one coordinate.** From the formula, $E[q_i^2] = \text{Var}(q_i) + (E[q_i])^2 = 1 + 0 = 1$. The same holds for $k_i$.

**Step 2: the mean of one product.** $q_i$ and $k_i$ are independent, so by F2, $E[q_ik_i] = E[q_i]\,E[k_i] = 0 \cdot 0 = 0$.

**Step 3: the mean of the dot product.** By F1, $E[q\cdot k] = E\big[\sum_i q_ik_i\big] = \sum_i E[q_ik_i] = 0$.

**Step 4: the variance of the dot product.** The mean is zero, so the variance is the expectation of the square. The square of a sum is the sum over all pairs:

$$\text{Var}(q\cdot k) = E\Big[\Big(\sum_{i} q_ik_i\Big)^2\Big] = E\Big[\sum_{i}\sum_{j} q_ik_i\,q_jk_j\Big] = \sum_{i}\sum_{j} E[q_ik_iq_jk_j]$$

The last equality is F1. Now look at one term $E[q_ik_iq_jk_j]$. There are two cases.

- *$i \ne j$.* The four numbers $q_i, k_i, q_j, k_j$ are four different independent variables. By F2 the expectation splits into $E[q_i]E[k_i]E[q_j]E[k_j] = 0$. These terms vanish.
- *$i = j$.* The term is $E[q_i^2k_i^2]$. $q_i^2$ and $k_i^2$ are independent because $q_i$ and $k_i$ are. By F2 and Step 1, $E[q_i^2k_i^2] = E[q_i^2]\,E[k_i^2] = 1 \cdot 1 = 1$.

There are $d_k$ terms with $i = j$, each equal to 1, and all other terms are 0. Therefore

$$\text{Var}(q \cdot k) = d_k$$

**Step 5: after scaling.** For a fixed number $a$, $\text{Var}(aX) = E[a^2X^2] - (E[aX])^2 = a^2\,\text{Var}(X)$. With $a = 1/\sqrt{d_k}$:

$$\text{Var}\!\left(\frac{q\cdot k}{\sqrt{d_k}}\right) = \frac{1}{d_k}\cdot d_k = 1$$

**Why the square root and not $d_k$ itself.** The typical size of the dot product is its standard deviation, $\sqrt{d_k}$. Dividing by $\sqrt{d_k}$ returns the typical size to 1 for every $d_k$. Dividing by $d_k$ would shrink the scores to typical size $1/\sqrt{d_k}$, and the weights would become almost equal for large $d_k$.

**What this shows and what it does not.** This is a mathematical argument under a stated assumption. Real queries and keys inside a model are not independent standard variables; the argument explains the trend, as the paper's "to illustrate" says.

**Measure it.** A simulation in plain Python, with the standard `random` module:

The population variance above uses the true mean. Here we estimate that mean from the same sample. Write $n$ for `len(dots)` and $\bar{x}$ for the sample mean, read "x bar". The deviations $x_i-\bar{x}$ sum to zero, so the last deviation is fixed by the others. Estimating the mean this way makes the average squared deviation too small on average. For independent draws from the same distribution, dividing the squared-deviation sum by $n-1$ instead of $n$ corrects that bias. This is the *sample variance*, and it needs $n>1$. It estimates the population variance; it is not a new definition of it.

<!-- py:part2 -->
```python
import random

random.seed(0)
for d_k in (1, 4, 16, 64):
    dots = []
    for _ in range(20000):
        q = [random.gauss(0.0, 1.0) for _ in range(d_k)]
        k = [random.gauss(0.0, 1.0) for _ in range(d_k)]
        dots.append(sum(qc * kc for qc, kc in zip(q, k)))
    mean = sum(dots) / len(dots)
    var = sum((x - mean) ** 2 for x in dots) / (len(dots) - 1)
    print(f"d_k = {d_k:3d}   variance of q.k = {var:7.2f}   after dividing by sqrt(d_k): {var / d_k:.3f}")
```

<!-- pyout:part2 -->
```text
d_k =   1   variance of q.k =    1.00   after dividing by sqrt(d_k): 0.998
d_k =   4   variance of q.k =    3.93   after dividing by sqrt(d_k): 0.983
d_k =  16   variance of q.k =   16.03   after dividing by sqrt(d_k): 1.002
d_k =  64   variance of q.k =   65.21   after dividing by sqrt(d_k): 1.019
```

`random.gauss(0.0, 1.0)` draws one number from the Gaussian (bell-shaped) distribution with mean 0 and standard deviation 1; its built-in help text says "mu is the mean, and sigma is the standard deviation". The same measurement with PyTorch, up to $d_k = 1024$:

**[run here]**

```bash
OMP_NUM_THREADS=4 .venv/bin/python code/transformer_lbl/part2.py variance
```

<!-- run:part2:variance -->
```text
20000 pairs of vectors per row; every coordinate drawn from N(0, 1); seed 0
  d_k  mean of q.k  var of q.k  var/d_k  var of q.k/sqrt(d_k)
    1       +0.016        1.01    1.005                 1.005
    4       -0.028        3.93    0.982                 0.982
   16       +0.021       16.16    1.010                 1.010
   64       -0.001       64.52    1.008                 1.008
  256       -0.125      255.35    0.997                 0.997
 1024       -0.016     1027.82    1.004                 1.004
```

The measured variance is close to $d_k$ in every row, and close to 1 after the scaling. It is not exactly $d_k$ because 20000 draws are a sample. A different seed moves the last digits.

### L2.4.6 What large scores do to the softmax and to its gradient

The softmax is taught in full in L2.6. One property is needed now: it turns one row of scores into weights that add to one, and it depends on the *differences* between scores. When one score is much larger than the others, its weight is almost 1 and the others are almost 0. The softmax is then *saturated*.

Saturation matters for learning. Training changes each score a little and observes how the weights respond; that response is the *gradient* (Chapter 2.10 defines derivatives). For a softmax with weights $p_1, \dots, p_n$ computed from scores $s_1, \dots, s_n$, where $p_i = e^{s_i}/Z$ and $Z = \sum_j e^{s_j}$, the derivative of weight $i$ with respect to score $j$ follows from the quotient rule $(u/v)' = (u'v - uv')/v^2$:

- *$j = i$:* $u = e^{s_i}$, $u' = e^{s_i}$, $v = Z$, $v' = e^{s_i}$. So $\dfrac{\partial p_i}{\partial s_i} = \dfrac{e^{s_i}Z - e^{s_i}e^{s_i}}{Z^2} = \dfrac{e^{s_i}}{Z}\Big(1 - \dfrac{e^{s_i}}{Z}\Big) = p_i(1-p_i)$.
- *$j \ne i$:* $u = e^{s_i}$ does not depend on $s_j$, so $u' = 0$, and $v' = e^{s_j}$. So $\dfrac{\partial p_i}{\partial s_j} = \dfrac{0 - e^{s_i}e^{s_j}}{Z^2} = -p_ip_j$.

If $p_i$ is almost 1, then $1 - p_i$ is almost 0 and every other $p_j$ is almost 0. All of these derivatives are then almost 0. The weights stop responding to the scores, and training receives almost no signal through this softmax. The table of all these derivatives is called the *Jacobian* of the softmax; [Part 8](00_transformer_line_by_line_8_backward_pass_part_1.md) uses it in the backward pass.

The next table measures its size with the *Frobenius norm*: square every entry of the Jacobian, add those squares, then take the square root. In symbols, $\|J\|_F = \sqrt{\sum_i\sum_j J_{ij}^2}$, read "the Frobenius norm of J". The script computes this norm for each trial, then averages the norms. It does not average the Jacobians before taking a norm.

**[run here]**

```bash
OMP_NUM_THREADS=4 .venv/bin/python code/transformer_lbl/part2.py saturation
```

<!-- run:part2:saturation -->
```text
one query against 8 keys, 2000 trials per row, coordinates from N(0, 1), seed 0
max w   = mean of the largest attention weight in the row (1/8 = 0.125 if uniform)
|J|     = mean Frobenius norm of the softmax Jacobian d(weights)/d(scores)
  d_k | unscaled max w  unscaled |J| | scaled max w  scaled |J|
    4 |         0.5332      0.339592 |       0.3493    0.359454
   16 |         0.7478      0.256845 |       0.3562    0.364186
   64 |         0.8784      0.147248 |       0.3642    0.365506
  256 |         0.9383      0.081642 |       0.3612    0.366306
 1024 |         0.9686      0.043934 |       0.3592    0.365624

scores [30, 10, -5]:  weights = ['1.000e+00', '2.061e-09', '6.305e-16']
  d(weight 0)/d(scores) from autograd = ['2.061e-09', '-2.061e-09', '-6.305e-16']
  p0*(1-p0), -p0*p1, -p0*p2 by formula = ['2.061e-09', '-2.061e-09', '-6.305e-16']
scores [3, 1, -0.5]:  weights = ['8.580e-01', '1.161e-01', '2.591e-02']
  d(weight 0)/d(scores) from autograd = ['1.219e-01', '-9.962e-02', '-2.223e-02']
```

Read the table. With unscaled scores, the largest weight among 8 keys rises from 0.53 at $d_k = 4$ to 0.97 at $d_k = 1024$, and the size of the Jacobian falls from 0.34 to 0.044. With scaled scores both stay flat, between 0.35 and 0.37, for every $d_k$. The last five lines check the two derivative formulas against PyTorch's automatic differentiation: for scores `[30, 10, -5]` the largest derivative is about two billionths; for `[3, 1, -0.5]`, the same scores divided by 10, it is 0.12.

This measurement uses random vectors, as the footnote does. It does not show that a trained model needs the scaling. Section 3.2.1 cites an earlier result in which additive attention outperformed unscaled dot-product attention at larger key dimensions (the paper's reference number 3). That comparison motivates the scaling hypothesis; it does not isolate scaling in a comparison of scaled and unscaled dot-product attention.

**Why the line is there, in one sentence.** It computes all Tq × Tk scores in one matrix product and keeps their typical size independent of the head size.

**A common mistake**, with the real messages:

**[run here]**

```bash
OMP_NUM_THREADS=4 .venv/bin/python code/transformer_lbl/part2.py mistakes
```

<!-- run:part2:mistakes -->
```text
1. forgetting the transpose:  q @ k
   RuntimeError: Expected size for first two dimensions of batch2 tensor to be: [2, 2] but got: [2, 4].
2. a 0/1 integer mask instead of a boolean mask:
   ~tensor([1, 1, 1, 0]) = [-2, -2, -2, -1]  (bitwise NOT of integers, not True/False)
   RuntimeError: masked_fill_ only supports boolean masks, but got mask with dtype long int
3. the mask convention inverted (True = block, as nn.MultiheadAttention uses):
   weights of head 0, query 0: [0.0, 0.0, 0.0, 1.0]  (all weight on the <pad> key, no error)
4. dividing by d_k instead of sqrt(d_k): score[0][0] becomes +0.2660 instead of +0.3761
5. torch.triu instead of torch.tril for the causal mask:
   row 0: position 0 may look at positions 0, 1, 2
   row 1: position 1 may look at positions 1, 2
   row 2: position 2 may look at positions 2
6. `and` instead of `&` between two mask tensors:
   RuntimeError: Boolean value of Tensor with more than one value is ambiguous
```

Items 1 and 4 belong to this line. Forgetting the transpose gives a shape error, because 2 columns cannot meet 4 rows. Dividing by `d_k` instead of its square root gives no error at all, only different numbers: +0.2660 where the file computes +0.3761. The other items belong to later lines and are discussed there.

**Check yourself.** (a) What is the shape of `scores` when `q` has shape `(8, 6, 10, 32)` and `k` has shape `(8, 6, 25, 32)`? *((8, 6, 10, 25): one row per query, one column per key.)* (b) By what number are the raw scores divided there? *($\sqrt{32} \approx 5.657$.)*

### L2.4.7 Counting the work

How many multiplications does `q @ k.transpose(-2, -1)` make? One score needs $d_k$ multiplications. There are Tq × Tk scores per head, H heads per sentence and B sentences:

$$\text{multiplications} = B \cdot H \cdot T_q \cdot T_k \cdot d_k$$

In self-attention the queries and the keys come from the same sentence of length $n$, so $T_q = T_k = n$ and the count is $B \cdot H \cdot d_k \cdot n^2$. Since $H \cdot d_k = d_\text{model}$, one sentence costs $n^2 \cdot d_\text{model}$ multiplications. The paper's Table 1 gives the same growth for a self-attention layer: "Complexity per Layer: $O(n^2 \cdot d)$". We say "order n squared times d": doubling the sentence length multiplies the work by four.

**[run here]**

```bash
OMP_NUM_THREADS=4 .venv/bin/python code/transformer_lbl/part2.py complexity
```

<!-- run:part2:complexity -->
```text
tiny model, one head: counted multiplications in Q K^T = 32  formula Tq*Tk*Dk = 4*4*2 = 32
both heads: H*Tq*Tk*Dk = 2*4*4*2 = 64

self-attention (Tq = Tk = n), paper base model: H = 8, Dk = 64, so H*Dk = 512 = d_model
     n  score entries n*n  multiplications n*n*512  ratio to previous
     4                 16                    8,192                   
     8                 64                   32,768                 4x
    16                256                  131,072                 4x
    32              1,024                  524,288                 4x
    64              4,096                2,097,152                 4x
   128             16,384                8,388,608                 4x
   256             65,536               33,554,432                 4x
   512            262,144              134,217,728                 4x
  1024          1,048,576              536,870,912                 4x
  2048          4,194,304            2,147,483,648                 4x
counted with the loop, n = 8, Dk = 2: 128  (n*n*2 = 128)
counted with the loop, n = 16, Dk = 2: 512  (n*n*2 = 512)
counted with the loop, n = 32, Dk = 2: 2048  (n*n*2 = 2048)
```

The count from the loop equals the formula. Each doubling of $n$ multiplies the count by 4. The score table itself has $n^2$ entries per head, so memory grows the same way. This counts multiplications only; measured time also depends on the hardware ([Chapter 8](08_math_deep_dive.md) §8.13 and [Chapter 25](25_efficient_attention_and_ssms.md) continue from here).

---

## L2.5 Lines 58 to 63: the mask

<!-- lbl:code/transformer.py:58-58 -->
```python
    if mask is not None:
```

**Say it aloud.** "If mask is not None."

**The mechanics.** `is not` compares identity: the test is true unless `mask` is the single object `None`. The indented lines below run only when a mask was given. Write `is not None` here, never `if mask:`. A tensor with more than one element has no single truth value, and Python raises the error shown as item 6 of the mistakes transcript: "Boolean value of Tensor with more than one value is ambiguous".

**Why the line is there.** Without a mask and with dropout inactive, the function computes Equation (1).

<!-- lbl:code/transformer.py:59-62 -->
```python
        # "masking out (setting to -inf) all values in the input of the
        # softmax which correspond to illegal connections" (Sec 3.2.3).
        # We use the dtype's most negative number instead of -inf so that a
        # fully-masked row gives a uniform distribution rather than NaN.
```

**Say it aloud.** "Comment: quote, masking out, setting to minus infinity, all values in the input of the softmax which correspond to illegal connections, end quote, section three point two point three. We use the d-type's most negative number instead of minus infinity, so that a fully masked row gives a uniform distribution rather than NaN."

**What it tells you.** The first two lines quote the paper, §3.2.3. The last two record a deliberate difference between this file and the paper's wording. The paper says $-\infty$ ("minus infinity"). The file uses the most negative number that the tensor's number type can store. Three terms need definitions:

- *dtype* ("data type"): the kind of number a tensor stores. `torch.float32` is a 32-bit floating-point number.
- *NaN* ("not a number"): the special floating-point value that results from an undefined operation such as $\infty - \infty$ or $0/0$. It propagates through arithmetic such as addition and multiplication, even multiplication by zero.
- *Uniform distribution*: all weights equal. With 4 keys, each weight is 0.25.

The experiment under the next line produces both outcomes.

<!-- lbl:code/transformer.py:63-63 -->
```python
        scores = scores.masked_fill(~mask, torch.finfo(scores.dtype).min)
```

**Say it aloud.** "scores equals scores dot masked fill of: not mask, and the minimum of torch dot f-info of scores dot d-type." In plain words: wherever the mask says False, replace the score by the most negative 32-bit number.

**What each name holds.** Before: `scores`, shape `(1, 2, 4, 4)`, dtype `float32`; `mask`, shape `(1, 1, 1, 4)`, dtype `bool`, values `[True, True, True, False]`. After: `scores` is a new tensor of the same shape in which column 3 of every row of both heads holds −3.4028e+38.

**[run here]**

```bash
OMP_NUM_THREADS=4 .venv/bin/python code/transformer_lbl/part2.py mask
```

<!-- run:part2:mask -->
```text
mask            shape (1, 1, 1, 4) [[[[True, True, True, False]]]]
~mask           shape (1, 1, 1, 4) [[[[False, False, False, True]]]]
torch.finfo(scores.dtype).min = -3.4028234663852886e+38  dtype torch.float32

scores before, head 0   shape (4, 4)
    [+0.3761, -0.3183, -0.3482, -2.9818]
    [-0.3846, +0.2904, +0.0225, +2.3907]
    [+0.3736, -0.2242, +0.5290, -1.2358]
    [-0.4805, +0.3882, +0.2701, +3.4646]
scores after masked_fill, head 0   shape (4, 4)
    [+0.3761, -0.3183, -0.3482, -3.4028e+38]
    [-0.3846, +0.2904, +0.0225, -3.4028e+38]
    [+0.3736, -0.2242, +0.5290, -3.4028e+38]
    [-0.4805, +0.3882, +0.2701, -3.4028e+38]
column 3 (the <pad> key) is replaced in every row of both heads: True
the original `scores` tensor is unchanged (masked_fill returns a new tensor): True

three-element example: t = [1.0, 2.0, 3.0]  m = [True, False, True]
  t.masked_fill(m, -9.0)  = [-9.0, 2.0, -9.0]   (filled where m is True)
  t.masked_fill(~m, -9.0) = [1.0, -9.0, 3.0]   (filled where m is False)
  m == 0 gives [False, True, False]  and ~m gives [False, True, False] : the same for a bool mask
```

**The mechanics, piece by piece.**

- `~mask`. The operator `~` on a boolean tensor is logical NOT, entry by entry: `True` becomes `False` and `False` becomes `True`. [from docs: 15] The mask says "keep"; `~mask` says "block". For a boolean mask, `mask == 0` selects the same entries, because `False` counts as 0 in a comparison; the transcript's last line shows both. You will often meet the spelling `masked_fill(mask == 0, float("-inf"))` in other code. Say it: "masked fill, where mask equals zero, with minus infinity". It selects the blocked entries exactly as `~mask` does. `mask == 0` also works when the mask holds the integers 0 and 1. `~` does not: on integers `~` is the bitwise inversion, which turns 1 into −2 and 0 into −1 [from docs: 14], and `masked_fill` then refuses the mask. Item 2 of the mistakes transcript shows the message: "masked_fill_ only supports boolean masks, but got mask with dtype long int".
- `torch.finfo(scores.dtype).min`. `torch.finfo` describes a floating-point type. Its `min` is "the smallest representable number (typically -max)". [from docs: 11] For `float32` that is −3.4028234663852886e+38: a 3 followed by 38 more digits, with a minus sign.
- `scores.masked_fill(m, value)`. It returns a copy of `scores` in which every entry where `m` is `True` is replaced by `value`. [from docs: 2] `m` must be boolean and its shape must be *broadcastable* to the shape of `scores`. [from docs: 2] Here `m` has shape `(1, 1, 1, 4)` and is reused for both heads and all four query rows; L2.11 explains the rule. The method does not change the old tensor; the name `scores` is rebound to the new one.

**The mathematics.** The mask aims to set the *weight* of a blocked key to zero by changing its *score*. Why the score and not the weight? If you set a weight to zero after the softmax, the remaining weights of the row no longer add to one. Changing the score before the softmax lets the softmax renormalise the remaining keys by itself. Stable softmax first subtracts the row maximum $m$ (L2.6.4). A finite fill value $f$ gives exactly zero weight when $\exp(f-m)$ underflows to zero, meaning it is too small for the computation to store. This requires a large enough gap below the largest allowed score. A negative fill value alone does not guarantee exclusion.

**Why this fill value and no other.** Four candidates, tried on a row with one blocked key and on a row with all keys blocked:

**[run here]**

```bash
OMP_NUM_THREADS=4 .venv/bin/python code/transformer_lbl/part2.py fill_values
```

<!-- run:part2:fill_values -->
```text
scores = [[2.0, 1.0, 0.5], [2.0, 1.0, 0.5]]
keep   = [[True, True, False], [False, False, False]]   (row 1 blocks every key)
fill = 0.0                   row 0 -> [0.6652, 0.2447, 0.09]   row 1 -> [0.3333, 0.3333, 0.3333]
fill = -1e9                  row 0 -> [0.7311, 0.2689, 0.0]   row 1 -> [0.3333, 0.3333, 0.3333]
fill = finfo.min (the file)  row 0 -> [0.7311, 0.2689, 0.0]   row 1 -> [0.3333, 0.3333, 0.3333]
fill = -inf (the paper)      row 0 -> [0.7311, 0.2689, 0.0]   row 1 -> [nan, nan, nan]

plain Python, the fully blocked row with -inf:
  max of the row            = -inf
  -inf - (-inf)             = nan
  math.exp(-inf)            = 0.0  for each entry, so the sum is 0.0
  0.0 / 0.0 in Python       -> ZeroDivisionError: float division by zero
  torch.tensor(0.) / 0.     = nan

half precision (float16), where the largest number is 65504.0
  masked_fill(..., -1e9) on float16 -> RuntimeError: value cannot be converted to type c10::Half without overflow
  masked_fill(..., torch.finfo(float16).min) -> [2.0, 1.0, -65504.0]

the file's function with every key blocked: weights of head 0, query 0 = [0.25, 0.25, 0.25, 0.25]  any NaN: False

finite float16 counterexample: q = [-65504.0] keys = [1.0, 1.0]
  raw scores = [-65504.0, -65504.0] keep = [True, False]
  values = [2.0, 8.0] weights = [0.5, 0.5] output = 5.0

left-padded decoder inputs: [[0, 1, 6]] and [[0, 1, 5]]
  row 0 mask = [False, False, False]
  row 0 weights = [0.3333, 0.3333, 0.3333]
  largest decoder change at position 0: 0.164116
  shifted targets = [[1, 6, 2]] ; loss keeps target != 0: [[True, True, True]]
```

Read the four `fill =` lines.

- **0.0 is wrong.** A score of 0 is an ordinary score. $e^0 = 1$, so the blocked key keeps a weight of 0.09. Zero blocks nothing. A mask must drive the score far *below* every real score, not to the middle of their range.
- **−1e9** ("minus one times ten to the ninth", minus one billion) works for this row in 32-bit arithmetic: the blocked weight is 0.0. It is not a guarantee for arbitrary scores. It fails in half precision, a 16-bit type whose largest number is 65504: there the call raises "value cannot be converted to type c10::Half without overflow". A constant that depends on the number type is a trap in code that later runs in mixed precision ([Chapter 40](40_numerics_and_mixed_precision.md)).
- **−∞, the paper's value,** gives exactly 0 for a blocked key when at least one key remains allowed and all allowed scores are finite. It fails on a row in which *every* key is blocked: the result is `[nan, nan, nan]`. The plain-Python lines show why. The softmax first subtracts the largest score of the row; that largest score is $-\infty$, and $-\infty - (-\infty)$ is NaN. Seen without the subtraction, each $e^{-\infty}$ is 0, the sum is 0, and $0/0$ is undefined. Python raises `ZeroDivisionError` for `0.0 / 0.0`; PyTorch follows the floating-point standard and returns NaN.
- **`finfo.min`, the file's value,** gives 0.0 for a blocked key in this ordinary score range. It gives a uniform row when every key is blocked: the filled scores are all equal, so the softmax is uniform. The transcript confirms it on the file's own function: weights `[0.25, 0.25, 0.25, 0.25]`. The float16 counterexample shows the limit. Both raw scores equal the fill value, −65504, even though one key is allowed. Subtracting the row maximum gives two zeros. The weights are `[0.5, 0.5]`, so values 2 and 8 give output 5. A finite fill is not an unconditional exclusion guarantee.

**When is a whole row blocked?** With a padding mask alone, this happens when the whole sentence is padding. With a padding mask combined with a causal mask, it also happens at a left-padded position that has no earlier real key. For decoder input `[[0, 1, 6]]`, `make_tgt_mask` gives rows `[F, F, F]`, `[F, T, F]`, `[F, T, T]`. Row 0 has nothing left. Its uniform fallback reads every value, including future values. The transcript changes the last input token and measures a change of 0.164116 at output position 0.

That fallback is harmless only if the query is excluded from the loss and from every later read. The loss tests the **target** token, not the decoder **input** token ([Part 6](00_transformer_line_by_line_6_loss_schedule_training_step.md)). For shifted targets `[[1, 6, 2]]`, all positions count, including position 0 whose input was padding. The code does not discard that output automatically. With the usual non-padding start token and padding on the right, every decoder query has an allowed earlier key. If you use another layout, explicitly exclude unused query rows from the loss and later attention reads, or define a different empty-row policy. Avoiding NaN alone does not establish causality.

**Why the line is there: remove it.** Call the function without the mask and the padding key takes part. The `returns` transcript in L2.8 shows it: query 1 of head 0 then gives a weight of 0.7822 to the padding key, and query 3 gives 0.9038. The output of every real word would depend on how much padding its batch happened to need.

**A common mistake.** Inverting the convention. Item 3 of the mistakes transcript passes `~mask`, that is, "True = block", the convention of `nn.MultiheadAttention` in PyTorch. [from docs: 19] There is no error. Query 0 puts weight 1.0 on the padding key and 0.0 on every real word.

**Check yourself.** A row of scaled scores is `[1.0, 2.0, 3.0]` and the mask row is `[True, False, True]`. Which entry is replaced, and what is its weight after the softmax? *(The middle one; its weight is exactly 0.0 in this score range. The other two share the weight: $e^1/(e^1+e^3) \approx 0.1192$ and $0.8808$, rounded to four decimals.)*

**How to think.** At a mask line, ask which value means "keep", whether the mask precedes softmax, and what happens to a row with nothing left. This file answers: `True`; yes; uniform. Then check the numerical condition: is the fill far enough below the largest allowed score for the blocked exponential to underflow?

---

## L2.6 Line 64: from scores to weights

<!-- lbl:code/transformer.py:64-64 -->
```python
    attn = scores.softmax(dim=-1)
```

**Say it aloud.** "attn equals scores dot softmax, over dimension minus one": the softmax of the scores along the last axis.

**What each name holds.** Before: `scores`, shape `(1, 2, 4, 4)`, any real numbers, with −3.4028e+38 in the blocked places. After: `attn`, the *attention weights*, same shape, every entry between 0 and 1, and every row along the last axis adding to 1.

### L2.6.1 Deriving the softmax from two requirements

We need a function that takes one row of scores $s_1, \dots, s_n$ (any real numbers, positive or negative) and returns weights $w_1, \dots, w_n$ with three properties:

1. every weight is positive;
2. the weights add to one;
3. a larger score gives a larger weight.

*Step 1: make every score positive, keeping the order.* The exponential function $e^x$ (also written $\exp(x)$; $e \approx 2.71828$) is positive for every real $x$ and increases when $x$ increases. So $e^{s_j}$ satisfies properties 1 and 3.

*Step 2: make them add to one.* Divide each by the total. Any list of positive numbers divided by its sum adds to one, because $\sum_j (a_j / \sum_i a_i) = (\sum_j a_j)/(\sum_i a_i) = 1$. Dividing by a positive number keeps the order and the sign.

The result is the softmax:

$$w_j = \text{softmax}(s)_j = \frac{e^{s_j}}{\sum_{i=1}^{n} e^{s_i}}$$

We say: "w j equals e to the s j, divided by the sum over i of e to the s i." The exponential is not the only function that satisfies Step 1. It is the standard choice, and it has one more property that the next sub-section needs: adding the same number $c$ to every score changes nothing, because $e^{s_j + c} = e^{s_j}e^{c}$ and the factor $e^c$ appears in the numerator and in every term of the denominator, so it cancels. Only differences between scores matter. PyTorch's documentation gives the same formula and says the function rescales the elements so that they "lie in the range [0, 1] and sum to 1". [from docs: 10]

### L2.6.2 One row by hand

**[run here]**

```bash
OMP_NUM_THREADS=4 .venv/bin/python code/transformer_lbl/part2.py softmax
```

<!-- run:part2:softmax -->
```text
head 0, query 0, scaled scores: [+0.3761, -0.3183, -0.3482, -2.9818]  key 3 is <pad> and is blocked
after the mask: [+0.3761, -0.3183, -0.3482, -3.4028e+38]
  exp(+0.3761) ≈ 1.4566
  exp(-0.3183) ≈ 0.7274
  exp(-0.3482) ≈ 0.7060
  exp(-3.4028e+38) = 0.0
  sum ≈ 1.4566 + 0.7274 + 0.7060 + 0 ≈ 2.8900
  weight[0] ≈ 1.4566 / 2.8900 ≈ 0.5040
  weight[1] ≈ 0.7274 / 2.8900 ≈ 0.2517
  weight[2] ≈ 0.7060 / 2.8900 ≈ 0.2443
  weight[3] ≈ 0.0000 / 2.8900 ≈ 0.0000
  the four weights add to 1.0000
tensor row attn[0, 0, 0] = [0.504, 0.2517, 0.2443, 0.0]

attn[0, 0] (head 0: one row per query, one column per key)   shape (4, 4)
    [+0.5040, +0.2517, +0.2443, +0.0000]
    [+0.2239, +0.4397, +0.3364, +0.0000]
    [+0.3679, +0.2023, +0.4297, +0.0000]
    [+0.1817, +0.4333, +0.3850, +0.0000]
row sums   : [1.0, 1.0, 1.0, 1.0]
column sums: [1.2776, 1.327, 1.3954, 0.0]
with dim=-2 by mistake, row sums: [0.9128, 0.9359, 1.1378, 1.0135]  column sums: [1.0, 1.0, 1.0, 1.0]
```

Follow the first block with a calculator. Three exponentials, one sum, three divisions. The blocked key contributes $e^{-3.4\times10^{38}} = 0.0$ and gets weight 0. The three real keys share the whole weight: 0.5040 + 0.2517 + 0.2443 = 1.0000.

**Positive in mathematics, exactly zero in the machine.** L2.6.1 said every weight is positive, and for finite real scores that is true: $e^x$ is never 0. Floating-point arithmetic cannot store arbitrarily small positive numbers. In this example the fill value minus the largest allowed score is so negative that its exponential underflows to exactly 0.0. That exact zero is what L2.14 needs. It is a property of the shifted score and the arithmetic, not of the mask alone; the float16 counterexample in L2.5 does not satisfy it.

Now read the full table `attn[0, 0]`. Row $i$ is the answer to "how does query $i$ divide its attention among the 4 keys". Each *row* adds to 1. The *columns* do not: a key may be popular with several queries.

### L2.6.3 `dim=-1`: which axis

`dim` names the axis along which the entries are normalised together. [from docs: 10] The scores have shape (B, H, Tq, Tk). The last axis, `-1`, is the key axis. `softmax(dim=-1)` treats each row (one query, all keys) as one list. That is the expectation we formed at the docstring.

**A common mistake.** `dim=-2` normalises each column: all queries compete for one key. The last line of the transcript shows it: the columns then add to 1 and the rows add to 0.9128, 0.9359, 1.1378 and 1.0135. No error appears. The output of a query is then no longer an average.

### L2.6.4 Numerical stability: subtract the maximum

The formula, typed exactly as written, fails for large scores. $e^{1000}$ is larger than the largest 64-bit number (about $1.8 \times 10^{308}$).

<!-- py:part2 -->
```python
import math

def softmax_naive(xs):
    exps = [math.exp(x) for x in xs]
    total = sum(exps)
    return [e / total for e in exps]

def softmax_stable(xs):
    top = max(xs)                              # the largest score
    exps = [math.exp(x - top) for x in xs]     # every exponent is now <= 0
    total = sum(exps)
    return [e / total for e in exps]

print([round(w, 4) for w in softmax_naive([2.0, 1.0, 0.0])])
print([round(w, 4) for w in softmax_stable([2.0, 1.0, 0.0])])
print([round(w, 4) for w in softmax_stable([1000.0, 999.0, 998.0])])
try:
    softmax_naive([1000.0, 999.0, 998.0])
except OverflowError as error:
    print("OverflowError:", error)
```

<!-- pyout:part2 -->
```text
[0.6652, 0.2447, 0.09]
[0.6652, 0.2447, 0.09]
[0.6652, 0.2447, 0.09]
OverflowError: math range error
```

`math.exp` raises `OverflowError` when the result is too large to store. [from docs: 13] The stable version uses the cancellation from L2.6.1: subtracting the largest score from every score changes no weight. After the subtraction the largest exponent is 0, so the largest term is $e^0 = 1$ and nothing overflows. Terms that are far below the maximum underflow to 0.0, which is the right answer to within rounding. `[1000, 999, 998]` and `[2, 1, 0]` have the same differences, so they give the same weights.

**[run here]**

```bash
OMP_NUM_THREADS=4 .venv/bin/python code/transformer_lbl/part2.py overflow
```

<!-- run:part2:overflow -->
```text
scores: [1000.0, 999.0, 998.0]
softmax_naive  -> OverflowError: math range error
softmax_stable -> [0.6652, 0.2447, 0.09]
softmax_stable([2, 1, 0]) -> [0.6652, 0.2447, 0.09]  (same weights: only differences between scores matter)
torch, formula as written: exp(t) = [inf, inf, inf] -> exp(t)/exp(t).sum() = [nan, nan, nan]
torch, t.softmax(-1)              = [0.6652, 0.2447, 0.09]
```

In PyTorch the formula as written does not raise an error. `exp` returns `inf`, and `inf / inf` is NaN. `t.softmax(-1)` returns the correct weights. This is also the reason behind line 62: the subtraction of the maximum is what turns a row of $-\infty$ into NaN, and what makes a row of four equal finite numbers uniform.

**Why the line is there.** Without the softmax, the "weights" would be raw scores: some negative, with no fixed total. Normalisation is what makes the final value mixture an average when dropout is inactive.

The symbol $\ln$ means the *natural logarithm*, the inverse of the exponential. For $x>0$, $\ln x$ is the exponent that gives $x$: $e^{\ln x}=x$. Say $\ln 3$ as "the natural logarithm of three".

**Check yourself.** Compute the softmax of `[0, 0]` and of `[5, 5]` by hand. *(Both are `[0.5, 0.5]`: equal finite scores give equal weights.)* What is the softmax of `[0, ln 3]`? *($e^0 = 1$, $e^{\ln 3} = 3$, sum 4: `[0.25, 0.75]`.)*

---

## L2.7 Lines 65 to 68: dropout on the weights

<!-- lbl:code/transformer.py:65-65 -->
```python
    if dropout is not None:
```

**Say it aloud.** "If dropout is not None."

**The mechanics.** The same pattern as line 58. `dropout` is expected to be an `nn.Dropout` layer, an object that can be called on a tensor. The class that calls this function always passes one (`self.dropout`; Part 3), so in the model this branch always runs.

<!-- lbl:code/transformer.py:66-67 -->
```python
        # Sec 6.3 mentions attention dropout without specifying its tensor.
        # This implementation applies dropout to the attention weights.
```

**Say it aloud.** "Section six point three mentions attention dropout without specifying its tensor. This implementation applies dropout to the attention weights."

**What it tells you.** Section 5.4 describes dropout on sublayer outputs before residual addition and normalization, and on the sums of embeddings and positional encodings. Section 6.3 also explicitly mentions dropout, "both attention and residual", for the parsing experiments. It does not specify the exact tensor on which attention dropout acts. Line 68 applies it to the attention weights here. **[from docs]** In tensor2tensor, `dot_product_attention` in [`tensor2tensor/layers/common_attention.py`](https://github.com/tensorflow/tensor2tensor/blob/master/tensor2tensor/layers/common_attention.py#L1533-L1547) computes softmax weights, applies `dropout_with_broadcast_dims` to those weights, then multiplies by the values. That source was opened on 2026-12-08; it establishes placement in that function, not prevalence across other implementations.

<!-- lbl:code/transformer.py:68-68 -->
```python
        attn = dropout(attn)
```

**Say it aloud.** "attn equals dropout of attn."

**What each name holds.** Before and after: `attn`, shape `(1, 2, 4, 4)`. In the tiny model the layer is `nn.Dropout(0.0)` and the model is in evaluation mode, so the values are unchanged.

**The mechanics.** *Dropout* (Srivastava, Hinton, Krizhevsky, Sutskever and Salakhutdinov, 2014; source 17) is a training technique: during training, each number is set to zero with probability $p$, independently, and the survivors are multiplied by $1/(1-p)$. [from docs: 9] The multiplication keeps the expected value unchanged: a number $x$ becomes 0 with probability $p$ and $x/(1-p)$ with probability $1-p$, so its expectation is $p \cdot 0 + (1-p)\cdot x/(1-p) = x$. In evaluation mode (`model.eval()`), the layer returns its input unchanged. [from docs: 9] The purpose is to prevent the network from relying on any single connection.

**[run here]**

```bash
OMP_NUM_THREADS=4 .venv/bin/python code/transformer_lbl/part2.py dropout
```

<!-- run:part2:dropout -->
```text
the tiny model uses nn.Dropout(0.0):  dropout(attn) equals attn exactly: True
attn[0, 0] before dropout   shape (4, 4)
    [+0.5040, +0.2517, +0.2443, +0.0000]
    [+0.2239, +0.4397, +0.3364, +0.0000]
    [+0.3679, +0.2023, +0.4297, +0.0000]
    [+0.1817, +0.4333, +0.3850, +0.0000]
after nn.Dropout(0.5) in training mode (seed 0)   shape (4, 4)
    [+0.0000, +0.0000, +0.4886, +0.0000]
    [+0.0000, +0.0000, +0.6728, +0.0000]
    [+0.0000, +0.4047, +0.8595, +0.0000]
    [+0.3635, +0.0000, +0.7700, +0.0000]
row sums after dropout: [0.4886, 0.6728, 1.2642, 1.1334]
survivors are multiplied by 1/(1-p) = 2.0
the same layer in eval mode returns its input unchanged: True
one allowed value 2.0; training dropout p=0.5, seed 1:
  weights after dropout: [2.0, 0.0] output: 4.0
```

Read the second table. With $p = 0.5$, about half of the weights became 0 and the survivors doubled: 0.2443 became 0.4886. The rows no longer add to 1: they add to 0.4886, 0.6728, 1.2642 and 1.1334. That is intended. Dropping an attention weight removes one "query reads key" connection for this training step. On average over many steps each row still adds to 1.

**Why the line is there: remove it.** With `dropout=None`, or in evaluation mode, the weights pass through unchanged, as the zero-dropout and evaluation-mode transcript lines show. The line matters only during training with $p > 0$. The paper's base model uses $P_{drop} = 0.1$ (§5.4, Table 3).

**A common mistake.** Leaving a model in training mode while evaluating it. The outputs then change from run to run, and attention rows do not add to 1. If your printed weights do not add to 1, check `model.training` first.

**Check yourself.** With $p = 0.1$, by what factor is a surviving weight multiplied? *($1/(1-0.1) \approx 1.111$, rounded to three decimals.)*

---

## L2.8 Line 69: mix the values, return two things

<!-- lbl:code/transformer.py:69-71 -->
```python
    return attn @ v, attn


```

(Lines 70 and 71 are the two blank lines that separate this function from the next block of the file.)

**Say it aloud.** "Return attn matrix-multiplied by v, and attn."

**What each name holds.** `attn` has shape `(1, 2, 4, 4)`: (B, H, Tq, Tk). `v` has shape `(1, 2, 4, 2)`: (B, H, Tk, Dk). The product has shape `(1, 2, 4, 2)`: (B, H, Tq, Dk). The inner sizes that meet and vanish are the two Tk's.

**The mathematics.** By the matrix-product rule of L2.4.3, with $A$ for the weights:

$$(AV)_{ic} = \sum_{j=1}^{T_k} A_{ij}V_{jc}$$

Fix a query $i$. Coordinate $c$ of its output is: weight on key 0 times coordinate $c$ of value 0, plus weight on key 1 times coordinate $c$ of value 1, and so on. Written for the whole vector:

$$\text{output}_i = \sum_{j=1}^{T_k} A_{ij}\,v_j = A_{i1}v_1 + A_{i2}v_2 + \dots$$

The output of query $i$ is a *mixture* of the value vectors: each value is scaled by its weight and the scaled vectors are added. With finite values, a valid softmax row and dropout inactive, the nonnegative weights add to one, so this is a weighted average. Up to rounding, each output coordinate lies between the smallest and largest of that coordinate among values with nonzero weight. With dropout active, it is a weighted sum whose weights need not add to one, so the bounds need not hold. The L2.7 transcript shows one allowed value of 2: its weight survives dropout with $p=0.5$ and becomes 2, giving output 4, outside the single-value interval $[2,2]$.

**[run here]**

```bash
OMP_NUM_THREADS=4 .venv/bin/python code/transformer_lbl/part2.py mix
```

<!-- run:part2:mix -->
```text
head 0, query 0: weights = [0.504, 0.2517, 0.2443, 0.0]
  value 0: v[0] = [-0.4737, +0.9813]
  value 1: v[1] = [+0.3326, +0.5179]
  value 2: v[2] = [+0.4630, -0.9243]
  value 3: v[3] = [+1.4062, -1.5741]
  output coordinate 0 ≈ 0.5040*-0.4737 + 0.2517*+0.3326 + 0.2443*+0.4630 + 0.0000*+1.4062
                      ≈ -0.2388 + +0.0837 + +0.1131 + +0.0000 ≈ -0.0419
  output coordinate 1 ≈ 0.5040*+0.9813 + 0.2517*+0.5179 + 0.2443*-0.9243 + 0.0000*-1.5741
                      ≈ +0.4946 + +0.1304 + -0.2258 + -0.0000 ≈ +0.3992
by hand:            [-0.0419, +0.3992]
tensor out[0, 0, 0]: [-0.0419, +0.3992]

out[0, 0] = attn[0, 0] @ v[0, 0]   shape (4, 2)
    [-0.0419, +0.3992]
    [+0.1959, +0.1366]
    [+0.0920, +0.0686]
    [+0.2363, +0.0469]
each output coordinate lies between the smallest and largest unblocked value coordinate: True
```

Follow coordinate 0: four products, three additions. The blocked value 3, `[+1.4062, −1.5741]`, is multiplied by 0.0000 and contributes nothing. The hand result `[-0.0419, +0.3992]` equals the tensor row. The last line confirms the "lies between" statement for all four queries.

The whole computation for one query, in plain Python, typed from the rounded numbers:

Read `max(s for s, m in zip(scores, keep) if m)` as "the largest score among the allowed score-mask pairs". `zip(scores, keep)` pairs each score with the boolean at the same position. `s, m` names the two parts of each pair. The final `if m` skips pairs whose boolean is false. The generator expression supplies the remaining scores to `max` one at a time. The next line uses the same pairs to compute an exponential for an allowed key and zero for a blocked key. This snippet requires at least one allowed key; otherwise `max` has no candidate and raises `ValueError`. The longer `attention_loops` function handles an empty row explicitly.

<!-- py:part2 -->
```python
import math

query = [-0.8091, -0.9681]
keys = [[-0.7039, 0.0389], [0.4440, 0.0938], [-0.7917, 1.1704], [2.7323, 2.0722]]
values = [[-0.4737, 0.9813], [0.3326, 0.5179], [0.4630, -0.9243], [1.4062, -1.5741]]
keep = [True, True, True, False]            # key 3 is padding

scores = []
for key in keys:
    dot = query[0] * key[0] + query[1] * key[1]
    scores.append(dot / math.sqrt(2))
top = max(s for s, m in zip(scores, keep) if m)
exps = [math.exp(s - top) if m else 0.0 for s, m in zip(scores, keep)]
weights = [e / sum(exps) for e in exps]
output = [sum(w * val[c] for w, val in zip(weights, values)) for c in range(2)]
print("scores ", [round(s, 4) for s in scores])
print("weights", [round(w, 4) for w in weights])
print("output ", [round(o, 4) for o in output])
```

<!-- pyout:part2 -->
```text
scores  [0.3761, -0.3182, -0.3482, -2.9817]
weights [0.504, 0.2517, 0.2443, 0.0]
output  [-0.0419, 0.3992]
```

**The mechanics of `return a, b`.** A comma between two expressions builds a *tuple*, an ordered pair. The function returns one tuple with two tensors. The caller unpacks it: `out, attn = scaled_dot_product_attention(q, k, v, mask)`.

**[run here]**

```bash
OMP_NUM_THREADS=4 .venv/bin/python code/transformer_lbl/part2.py returns
```

<!-- run:part2:returns -->
```text
type of the result: tuple  length: 2
out  shape (1, 2, 4, 2)  (B, H, Tq, Dk)
attn shape (1, 2, 4, 4)  (B, H, Tq, Tk)
default arguments: mask=None, dropout=None ->
  attn[0, 0] with no mask (the <pad> key now gets weight)   shape (4, 4)
    [+0.4953, +0.2474, +0.2401, +0.0172]
    [+0.0488, +0.0958, +0.0733, +0.7822]
    [+0.3427, +0.1885, +0.4003, +0.0685]
    [+0.0175, +0.0417, +0.0370, +0.9038]
the caller keeps the weights: model.encoder.layers[0].self_attn.attn shape (1, 2, 4, 4)
```

**Why two return values.** The output is what the model uses. The weights are returned so that the caller can store them for inspection: `MultiHeadAttention` keeps them in `self.attn` (Part 3), and the last transcript line reads them back from the model. The middle table is the ablation promised in L2.5: without the mask, the padding key receives weight.

**A common mistake.** Writing `out = scaled_dot_product_attention(q, k, v)` and then using `out` as a tensor. `out` is the tuple. `out.shape` raises `AttributeError: 'tuple' object has no attribute 'shape'`.

**Check yourself.** A query has weights `[0.5, 0.5]` on values `[2, 0]` and `[0, 4]`. What is its output? *(`[0.5·2 + 0.5·0, 0.5·0 + 0.5·4] = [1, 2]`.)*

---

## L2.9 The whole function, and three ways to compute it

<!-- lbl:code/transformer.py:49-69 -->
```python
def scaled_dot_product_attention(q, k, v, mask=None, dropout=None):
    """softmax(Q K^T / sqrt(d_k)) V

    q: (B, H, Tq, Dk)   k: (B, H, Tk, Dk)   v: (B, H, Tk, Dk)
    mask: broadcastable to (B, H, Tq, Tk); True = keep, False = block.
    returns: output (B, H, Tq, Dk), attention weights (B, H, Tq, Tk)
    """
    d_k = q.size(-1)
    scores = q @ k.transpose(-2, -1) / math.sqrt(d_k)       # (B, H, Tq, Tk)
    if mask is not None:
        # "masking out (setting to -inf) all values in the input of the
        # softmax which correspond to illegal connections" (Sec 3.2.3).
        # We use the dtype's most negative number instead of -inf so that a
        # fully-masked row gives a uniform distribution rather than NaN.
        scores = scores.masked_fill(~mask, torch.finfo(scores.dtype).min)
    attn = scores.softmax(dim=-1)
    if dropout is not None:
        # Sec 6.3 mentions attention dropout without specifying its tensor.
        # This implementation applies dropout to the attention weights.
        attn = dropout(attn)
    return attn @ v, attn
```

Read it aloud once from top to bottom without stopping. The data flow in shapes: `q` (B, H, Tq, Dk) and `k` (B, H, Tk, Dk) give `scores` (B, H, Tq, Tk); the mask changes values, not shape; the softmax changes values, not shape; `attn @ v` gives (B, H, Tq, Dk).

A result is more believable when independent computations agree. Here are three.

1. **The file's function**, as above.
2. **A triple loop in plain Python**, `attention_loops` in [part2.py](../code/transformer_lbl/part2.py). It uses no tensor at all: a loop over queries, inside it a loop over keys, inside it a loop over coordinates, then `math.exp`. It is the long form of the plain-Python block in L2.8.
3. **PyTorch's built-in** `torch.nn.functional.scaled_dot_product_attention`. [from docs: 1]

**[run here]**

```bash
OMP_NUM_THREADS=4 .venv/bin/python code/transformer_lbl/part2.py threeways
```

<!-- run:part2:threeways -->
```text
head 0, query 0 output:
  the file's function         [-0.0419, +0.3992]
  pure-Python loops           [-0.0419, +0.3992]
  F.scaled_dot_product_attention [-0.0419, +0.3992]
largest |loops - file| over both heads: output 1.2e-07, weights 6.0e-08
largest |F.scaled_dot_product_attention - file|: output 1.2e-07
F.scaled_dot_product_attention returns Tensor (the output only, no weights)

every key blocked:
  the file's function            -> [+0.4320, -0.2498]  (the plain average of the values)
  F.scaled_dot_product_attention -> [0.0, 0.0]  (torch 2.15.0)
  the reference code on its docs page -> [nan, nan]
a float mask (0 = keep, -inf = block) is ADDED to the scores; same output as the bool mask: True
```

The three agree to about one ten-millionth on these inputs, which is 32-bit rounding. The loop sets blocked exponentials directly to zero; it does not emulate the finite-fill counterexample in L2.5. This agreement therefore does not establish equivalence for every input.

**Differences between the file's function and the built-in**, each checked on its documentation page (source 1) or measured above:

| Point | The file's function | `F.scaled_dot_product_attention` |
|---|---|---|
| Boolean mask | `True` = keep | The same: "a value of True indicates that the element *should* take part in attention" [from docs: 1] |
| Float mask | not supported | supported: it "is added to the attention score" [from docs: 1]; 0 keeps, $-\infty$ blocks |
| Return value | output and weights | output only [from docs: 1] |
| Dropout | a layer object; follows `train()`/`eval()` | a number `dropout_p`; the page says the function "always applies dropout according to the specified dropout_p argument", so the caller must pass 0.0 in evaluation [from docs: 1] |
| Every key blocked, dropout inactive | uniform weights; output = plain average of the finite values (measured) | `[0.0, 0.0]` on torch 2.15.0 (measured). The reference code printed on the documentation page fills with `float("-inf")` and gives `[nan, nan]` when run as written (measured) |
| Other arguments | none | `is_causal`, `scale`, `enable_gqa` [from docs: 1] |

Two warnings follow from the table. First, the documentation page itself notes that its boolean convention is the inverse of `nn.MultiheadAttention`'s `key_padding_mask`, where `True` marks a position to ignore. [from docs: 1, 19] Second, the three behaviours for a fully blocked row are three different answers to an undefined question. Do not let code depend on any of them without a test.

---

## L2.10 Lines 246 to 253: the padding mask

The function above receives its mask ready-made. Three short functions further down the file build it. Their callers are `Transformer.forward` and the decoding functions ([Part 5](00_transformer_line_by_line_5_decoder_and_full_model.md), [Part 7](00_transformer_line_by_line_7_greedy_and_beam_decoding.md)).

<!-- lbl:code/transformer.py:246-248 -->
```python
# ---------------------------------------------------------------------------
# Masks
# ---------------------------------------------------------------------------
```

**Say it aloud.** "Comment: masks." A banner, as in L2.2. It names no paper section, because the paper describes the masks in words only (§3.1: "This masking, combined with fact that the output embeddings are offset by one position, ensures that the predictions for position i can depend only on the known outputs at positions less than i"; §3.2.3, quoted in L2.5). The paper does not describe a padding mask at all. Padding is a consequence of processing sentences of different lengths in one batch.

<!-- lbl:code/transformer.py:249-250 -->
```python
def make_pad_mask(tokens, pad_idx=0):
    """(B, S) -> (B, 1, 1, S): True where the key is a real token."""
```

**Say it aloud.** "Define make pad mask, taking tokens, and pad index, default zero. Docstring: shape B, S goes to shape B, one, one, S; True where the key is a real token."

**What each name holds.** `tokens` is a tensor of whole numbers with shape (B, S): B sentences, S token numbers each. In our batch it is `[[3, 5, 4, 0]]`, shape `(1, 4)`. `pad_idx` is the token number reserved for padding: 0.

**What the docstring tells you.** The arrow states the shape contract. The words "where the key is a real token" state which role the mask describes: it marks *keys*, the items that may be read. A padding position still asks a query; nothing stops it. The mask alone does not discard that answer. Later masks must block reads from an unused position, and its target must be excluded from the loss; L2.5 explains why input padding does not establish both conditions.

<!-- lbl:code/transformer.py:251-253 -->
```python
    return (tokens != pad_idx).unsqueeze(1).unsqueeze(2)


```

**Say it aloud.** "Return: tokens not equal to pad index, then unsqueeze at one, then unsqueeze at two."

**What each name holds**, step by step:

**[run here]**

```bash
OMP_NUM_THREADS=4 .venv/bin/python code/transformer_lbl/part2.py padmask
```

<!-- run:part2:padmask -->
```text
tokens              = [[3, 5, 4, 0]]  shape (1, 4)  (B, S)
tokens != 0         = [[True, True, True, False]]  shape (1, 4)  dtype torch.bool
.unsqueeze(1)       = [[[True, True, True, False]]]  shape (1, 1, 4)
.unsqueeze(2)       = [[[[True, True, True, False]]]]  shape (1, 1, 1, 4)  (B, 1, 1, S)
make_pad_mask(src) equal to that: True
a batch of two sentences [[3, 5, 4, 0], [6, 0, 0, 0]] -> [[[[True, True, True, False]]], [[[True, False, False, False]]]]  shape (2, 1, 1, 4)
pad_idx=7 instead:   [[[[True, False, False]]]]
```

**The mechanics.**

- `tokens != pad_idx` compares every entry with 0 and gives a boolean tensor of the same shape: `True` where the token is not padding.
- `.unsqueeze(n)` returns a tensor with one more axis, of length 1, inserted at position `n`. [from docs: 8] It adds no data; it adds a pair of brackets. `unsqueeze(1)` turns shape `(1, 4)` into `(1, 1, 4)`: the new axis is at index 1. `unsqueeze(2)` turns `(1, 1, 4)` into `(1, 1, 1, 4)`.
- The methods are *chained*: each is applied to the result of the one before it, from left to right.

**Why these two positions.** The scores have shape (B, H, Tq, Tk). The mask must line up with them axis by axis: (B, 1, 1, S). Axis 0 is the sentence. Axis 3 is the key. Axes 1 and 2 have length 1, which means "the same for every head" and "the same for every query". The next section gives the rule that makes length 1 mean "the same for every".

**Why the function is there: remove the mask.** Shown in L2.8: without it, padding keys take weight, up to 0.9038 in our example.

**A common mistake.** Passing the (B, S) boolean tensor without the two `unsqueeze` calls. The next section produces the two outcomes: an error for most shapes, and a silent wrong answer when B happens to equal S.

**Check yourself.** What does `make_pad_mask(torch.tensor([[6, 0, 0, 0]]))` return? *(`[[[[True, False, False, False]]]]`, shape `(1, 1, 1, 4)`; the transcript shows it as the second sentence of the two-sentence batch.)*

---

## L2.11 Broadcasting: how a (B, 1, 1, S) mask meets (B, H, Tq, Tk) scores

*Broadcasting* is the rule by which an operation on two tensors of different shapes is defined. PyTorch follows NumPy's rule. In the words of the two documentation pages:

- NumPy: "It starts with the trailing (i.e. rightmost) dimension and works its way left. Two dimensions are compatible when 1. they are equal, or 2. one of them is 1." [from docs: 6]
- PyTorch: "the dimension sizes must either be equal, one of them is 1, or one of them does not exist"; a missing dimension is treated as size 1, and "the resulting dimension size is the max of the sizes of x and y along that dimension." [from docs: 5]

As a procedure:

1. Write the two shapes one under the other, aligned at the **right**.
2. Fill empty places on the left with 1.
3. Compare each column. Equal sizes: fine. One of them is 1: that tensor is repeated along the axis to match the other. Otherwise: error.

**[run here]**

```bash
OMP_NUM_THREADS=4 .venv/bin/python code/transformer_lbl/part2.py broadcast
```

<!-- run:part2:broadcast -->
```text
a shape (3, 1) + b shape (2,) -> (3, 2)
  line the shapes up from the right:   a: 3 1
                                       b:   2
  a + b = [[11, 21], [12, 22], [13, 23]]
zeros(3, 2) + zeros(3) -> RuntimeError: The size of tensor a (2) must match the size of tensor b (3) at non-singleton dimension 1

scores shape: (1, 2, 4, 4)   (B, H, Tq, Tk)
mask shape:   (1, 1, 1, 4)   (B, 1, 1, S)
broadcast shape: (1, 2, 4, 4)
mask.expand(1, 2, 4, 4)[0, 0]: the one row is repeated for every query   shape (4, 4)
    [T, T, T, F]
    [T, T, T, F]
    [T, T, T, F]
    [T, T, T, F]
the same for head 1: True

a (3, 4) mask against (3, 2, 4, 4) scores -> RuntimeError: The size of tensor a (3) must match the size of tensor b (4) at non-singleton dimension 2
a (4, 4) mask against (4, 2, 4, 4) scores -> no error, shape (4, 2, 4, 4)
  sentence 0 has 3 real tokens, yet query row 1 of sentence 0 is [0.0, -1.0, -1.0, -1.0]
  (the batch axis was matched against the query axis: silently wrong)
```

Read the first block. Shape `(3, 1)` plus shape `(2,)`: aligned at the right, the columns are (3, missing) and (1, 2). The missing place becomes 1. Both columns contain a 1, so the result has shape `(3, 2)`: each of the 3 rows of `a` is added to each of the 2 entries of `b`. `zeros(3, 2) + zeros(3)` fails: the right-hand columns are 2 and 3, unequal and neither is 1.

Now the mask:

```text
scores   (B, H, Tq, Tk)  =  (1, 2, 4, 4)
mask     (B, 1, 1,  S)   =  (1, 1, 1, 4)
          =  ↑  ↑   =
```

Column by column from the right: 4 and 4 are equal (S must equal Tk: the mask has one entry per key). 4 and 1: the mask's single row is repeated for all 4 queries. 2 and 1: repeated for both heads. 1 and 1: equal. `mask.expand(1, 2, 4, 4)` makes the repetition visible: every query row is `[T, T, T, F]`. No memory is copied for this; the rule only says which mask entry belongs to which score.

**The mistake, produced.** The last block passes a 2-D mask of shape (B, S).

- With B = 3 and S = 4: aligned at the right, (3, 4) meets the last two axes (Tq, Tk) = (4, 4). The column 3 against 4 fails: "The size of tensor a (3) must match the size of tensor b (4) at non-singleton dimension 2".
- With B = 4 and S = 4: (4, 4) fits (Tq, Tk) = (4, 4) and there is **no error**. But the first axis of the mask, which meant "sentence", has been matched to the *query* axis. Sentence 0 has 3 real tokens, yet its query row 1 is masked as `[0.0, -1.0, -1.0, -1.0]`, the pattern of sentence 1. A bug that depends on B being equal to S can pass every test with small data.

The two `unsqueeze` calls exist to make that impossible: every axis of the mask is placed explicitly.

**Check yourself.** Do shapes `(2, 1, 3, 3)` and `(1, 1, 3, 3)` broadcast, and to what? *(Yes: columns 3=3, 3=3, 1=1, 2 against 1; the result is `(2, 1, 3, 3)`.)* Do `(2, 1, 1, 3)` and `(1, 1, 3, 3)`? *(Yes: 3=3, 1 against 3, 1=1, 2 against 1; the result is `(2, 1, 3, 3)`. L2.13 uses exactly this.)*

---

## L2.12 Lines 254 to 259: the causal mask

<!-- lbl:code/transformer.py:254-255 -->
```python
def make_causal_mask(size, device=None):
    """(1, 1, T, T) lower-triangular: position i may attend to j <= i."""
```

**Say it aloud.** "Define make causal mask, taking size, and device, default None. Docstring: shape one, one, T, T, lower triangular; position i may attend to j less than or equal to i."

**What each name holds.** `size` is a whole number: T, the number of target positions; 3 in our batch. `device` names where the tensor will live, the CPU or a GPU; `None` means PyTorch's default device, which is the CPU unless a program changes it.

**Vocabulary.** *Causal* means "respecting the order of cause and effect": a position may depend on the past and the present, not on the future. "To attend to $j$" means "to give weight to key $j$". *Lower-triangular* describes a square table whose entries above the main diagonal are all zero (here: all `False`); the *main diagonal* runs from the top-left corner to the bottom-right corner.

<!-- lbl:code/transformer.py:256-259 -->
```python
    return torch.tril(torch.ones(size, size, dtype=torch.bool, device=device)
                      ).unsqueeze(0).unsqueeze(0)


```

**Say it aloud.** "Return torch dot tril, of torch dot ones of size by size with d-type bool on the device; then unsqueeze at zero, then unsqueeze at zero again." The expression continues over two lines because it is inside parentheses; Python joins such lines.

**What each name holds**, step by step:

**[run here]**

```bash
OMP_NUM_THREADS=4 .venv/bin/python code/transformer_lbl/part2.py causal
```

<!-- run:part2:causal -->
```text
torch.ones(3, 3, dtype=torch.bool)   shape (3, 3)
    [T, T, T]
    [T, T, T]
    [T, T, T]
torch.tril(...)   shape (3, 3)
    [T, F, F]
    [T, T, F]
    [T, T, T]
make_causal_mask(3) shape (1, 1, 3, 3)  dtype torch.bool  device cpu
  row 0: position 0 may look at positions 0
  row 1: position 1 may look at positions 0, 1
  row 2: position 2 may look at positions 0, 1, 2
entry [i][j] is True exactly when j <= i: True
torch.tril on numbers: [[1, 0, 0], [4, 5, 0], [7, 8, 9]]
make_causal_mask(1) = [[[[True]]]]
```

**The mechanics.**

- `torch.ones(3, 3, dtype=torch.bool, device=device)` returns a 3-by-3 tensor filled with the value 1 [from docs: 16]; with `dtype=torch.bool` the 1 is stored as `True`.
- `torch.tril(x)` ("tril" for "triangle, lower") returns the lower triangular part of the matrix and sets the other elements to 0; with the default `diagonal=0`, "all elements on and below the main diagonal are retained". [from docs: 7] The transcript line "torch.tril on numbers" shows it on `[[1, 2, 3], [4, 5, 6], [7, 8, 9]]`: the 2, 3 and 6 above the diagonal become 0. On booleans, 0 is `False`.
- `.unsqueeze(0).unsqueeze(0)` inserts two axes of length 1 at the front: `(3, 3)` becomes `(1, 3, 3)` and then `(1, 1, 3, 3)`. These are the batch axis and the head axis: the same triangle for every sentence and every head.

**Read the triangle aloud, row by row.** Row $i$ belongs to query $i$; column $j$ belongs to key $j$.

- Row 0 is `[T, F, F]`: "position 0 may look at position 0."
- Row 1 is `[T, T, F]`: "position 1 may look at positions 0 and 1."
- Row 2 is `[T, T, T]`: "position 2 may look at positions 0, 1 and 2."

**The mathematics.** Entry $(i, j)$ is `True` exactly when $j \le i$. The transcript checks all nine entries. The same triangle from two loops, without `tril`:

<!-- py:part2 -->
```python
import sys
sys.path.insert(0, "code")
import torch
from transformer import make_causal_mask

T = 3
rows = []
for i in range(T):              # i: the position that asks
    row = []
    for j in range(T):          # j: the position that is read
        row.append(j <= i)
    rows.append(row)
for row in rows:
    print(row)
print(torch.equal(torch.tensor(rows), make_causal_mask(T)[0, 0]))
```

<!-- pyout:part2 -->
```text
[True, False, False]
[True, True, False]
[True, True, True]
True
```

**Why the diagonal is included.** Position $i$ may read itself. The decoder input is *shifted right* by one: input position $i$ holds the token *before* the one that position $i$ must predict (in our batch the input is `[1, 6, 7]` and the target is `[6, 7, 2]`). Reading its own input therefore reveals nothing about its own target. Part 5 and Part 6 return to this.

**Why `device`.** A mask and the scores it masks must be on the same device. The parameter lets the caller create the mask where the tokens already are.

**A common mistake.** `torch.triu` ("triangle, upper") instead of `torch.tril`. Item 5 of the mistakes transcript in L2.4 reads the result aloud: position 0 may look at 0, 1 and 2, and position 2 only at itself. That is the exact opposite: every position sees the future and not the past. It gives no error. Each position can then read the next input token, which is its own target.

**Check yourself.** Write `make_causal_mask(4)[0, 0]` on paper. How many entries are `True`? *(Rows `[T,F,F,F]`, `[T,T,F,F]`, `[T,T,T,F]`, `[T,T,T,T]`: 1 + 2 + 3 + 4 = 10. In general $T(T+1)/2$.)*

---

## L2.13 Lines 260 to 264: the decoder's mask

<!-- lbl:code/transformer.py:260-261 -->
```python
def make_tgt_mask(tgt, pad_idx=0):
    """Combine padding mask and causal mask for the decoder input."""
```

**Say it aloud.** "Define make target mask, taking t-g-t, and pad index, default zero. Docstring: combine padding mask and causal mask for the decoder input."

**What each name holds.** `tgt` is the decoder input: token numbers with shape (B, T). In our batch `[[1, 6, 7]]`, shape `(1, 3)`. "tgt" abbreviates "target".

<!-- lbl:code/transformer.py:262-264 -->
```python
    return make_pad_mask(tgt, pad_idx) & make_causal_mask(tgt.size(1), tgt.device)


```

**Say it aloud.** "Return make pad mask of t-g-t and pad index, AND-ed with make causal mask of t-g-t's size along axis one, on t-g-t's device."

**What each name holds**, step by step:

**[run here]**

```bash
OMP_NUM_THREADS=4 .venv/bin/python code/transformer_lbl/part2.py tgtmask
```

<!-- run:part2:tgtmask -->
```text
tgt_in = [[1, 6, 7]]  (no padding)
make_pad_mask(tgt)    shape (1, 1, 1, 3) [[[[True, True, True]]]]
make_causal_mask(3)   shape (1, 1, 3, 3)
make_tgt_mask(tgt)    shape (1, 1, 3, 3)  (B, 1, T, T)
make_tgt_mask(tgt)[0, 0]   shape (3, 3)
    [T, F, F]
    [T, T, F]
    [T, T, T]

a batch whose second sentence ends in <pad>: [[1, 6, 7], [1, 6, 0]]
pad mask shape (2, 1, 1, 3) & causal mask shape (1, 1, 3, 3) -> shape (2, 1, 3, 3)
sentence 0   shape (3, 3)
    [T, F, F]
    [T, T, F]
    [T, T, T]
sentence 1 (column 2 is <pad>: blocked in every row)   shape (3, 3)
    [T, F, F]
    [T, T, F]
    [T, T, F]
three-element `&`: [True, False, False]
the decoder's self-attention received this mask: shape (1, 1, 3, 3)
decoder self-attention weights, head 0   shape (3, 3)
    [+1.0000, +0.0000, +0.0000]
    [+0.4186, +0.5814, +0.0000]
    [+0.0979, +0.1375, +0.7646]
```

**The mechanics.**

- `tgt.size(1)` is T, the length of axis 1: 3.
- `tgt.device` is the device that holds `tgt`. Passing it on places the triangle on the same device.
- `&` between two boolean tensors is logical AND, entry by entry: the result is `True` only where both are `True`. [from docs: 15] The transcript's three-element example: `[T, T, F] & [T, F, F]` is `[T, F, F]`.

**The shapes.** The padding mask has shape (B, 1, 1, T). The causal mask has shape (1, 1, T, T). By the rule of L2.11:

```text
pad      (B, 1, 1, T)
causal   (1, 1, T, T)
result   (B, 1, T, T)
```

Each sentence gets its own T-by-T table. The head axis stays 1 and is broadcast later, inside `masked_fill`.

**The meaning.** Entry $(i, j)$ of the result is `True` when *both* conditions hold: key $j$ is a real token (padding mask), and $j \le i$ (causal mask). For the second sentence of the two-sentence example, `[1, 6, 0]`, the last column is `False` in every row: nobody may read the padding. The triangle is otherwise unchanged.

The last table of the transcript shows the effect inside the model. The decoder's self-attention weights of head 0 are exactly 0 above the diagonal. Row 0 is `[1.0000, 0.0000, 0.0000]`: position 0 can only read itself, so its single allowed weight must be 1.

**Why the line is there: use only one of the two masks.** Without the causal part, the future leaks; the next section measures it. Without the padding part, padded target positions are read as if they were words.

**A common mistake.** Writing `and` instead of `&`. Python's `and` asks each side for one truth value, and a tensor with several elements has none. Item 6 of the mistakes transcript: "Boolean value of Tensor with more than one value is ambiguous".

**Check yourself.** For `tgt = [[1, 0, 0]]`, write the 3-by-3 table. *(Padding mask `[T, F, F]` for every row, AND the triangle: rows `[T,F,F]`, `[T,F,F]`, `[T,F,F]`.)*

**How to think.** For any mask, state its three facts before you use it: its shape, which axis is the query and which the key, and which value means "keep". For `make_tgt_mask`: (B, 1, T, T); rows are queries and columns are keys; `True` keeps.

---

## L2.14 Proof by experiment: the mask hides the future

A conditional claim: with `make_tgt_mask`, an earlier decoder output does not depend on later input tokens when every self-attention row needed for that output has an allowed key, and every blocked shifted exponential underflows to zero. The inputs, computed scores and values must be finite. Compare the same model and source with dropout inactive. These conditions hold for the inputs tested below; L2.5 shows counterexamples when they fail.

The argument: a blocked future score is replaced by the fixed fill value, and its shifted exponential is exactly zero. It therefore affects neither the remaining weights nor the weighted sum. Multiplying a finite future value by zero adds nothing. The other decoder operations act separately on target positions; cross-attention reads the same encoder memory in both runs (Parts 4 and 5). Apply this reasoning at each layer. The experiment then checks whether earlier outputs are bit-identical on the tested implementation and inputs; a finite set of runs does not prove the claim for all inputs or kernels.

**[run here]**

```bash
OMP_NUM_THREADS=4 .venv/bin/python code/transformer_lbl/part2.py future
```

<!-- run:part2:future -->
```text
tgt_in A = [1, 6, 7]; tgt_in B = [1, 6, 5]: only position 2 (the last one) differs
with make_tgt_mask    largest |A - B| at positions 0, 1, 2: ['0.000000', '0.000000', '0.430955']
                      positions 0 and 1 bit-identical: True
causal mask removed   largest |A - B| at positions 0, 1, 2: ['0.185166', '0.191821', '0.430955']
                      positions 0 and 1 bit-identical: False

all interventions on positions 1 and 2, 6 replacement tokens each, model seeds 0-4:
  masked    60 interventions; change at earlier positions: min 0.000000, max 0.000000; exactly zero in 60
  unmasked  60 interventions; change at earlier positions: min 0.007687, max 0.999852; exactly zero in 0
```

Read the first four lines. Input A is `[1, 6, 7]` and input B is `[1, 6, 5]`. With the mask, the largest difference at positions 0 and 1 is 0.000000, and the comparison "bit-identical" is `True`: not small, but equal in every bit. Position 2, where the input itself changed, differs by 0.430955. With the causal mask removed, positions 0 and 1 change by 0.185166 and 0.191821.

### 🔬 Do: an experiment, end to end

One comparison on one model is an anecdote. Run the full design yourself.

**Hypothesis.** For the fixed batch, replacements and seeds in this design, with dropout inactive and the numerical conditions above satisfied, the file's target mask makes earlier outputs bit-identical after changing the input at position $p$. Without the causal part, at least one earlier output changes for each intervention that has an earlier position.

**Prediction.** Use the two predictions that you wrote in the Think block.

**Design.** *Variable:* the mask (the file's target mask, or the padding mask alone). *Control:* everything else is identical: the same model, source and encoder output. *Baseline:* the output for the unchanged input `[1, 6, 7]`. *Interventions:* each of the positions 0, 1 and 2, each of the 6 other token numbers from 1 to 7. *Seeds:* five models with seeds 0 to 4. *Metric:* the largest absolute difference between baseline and changed output over all earlier positions and all four output coordinates (`earlier_max`). Position 0 has no earlier position, so the summary counts positions 1 and 2: 2 × 6 × 5 = 60 interventions per mask. *Variance source:* the range of the metric over the 60 interventions and the 5 seeds. Nothing else is random: for a fixed seed the run is deterministic.

**Command.** It writes into your own folder:

```bash
mkdir -p work/day0/transformer_lbl/part2
OMP_NUM_THREADS=4 .venv/bin/python code/transformer_lbl/part2.py experiment --out work/day0/transformer_lbl/part2
```

**Result table.** Fill it from your `results.md`:

| mask | interventions | min change earlier | max change earlier | exactly zero |
|---|---:|---:|---:|---:|
| masked | | | | |
| unmasked | | | | |

The reference run on the CPU workstation (the last three lines of the transcript above, and `runs/transformer_lbl_20261208/part2/results.md`) gave: masked, 60 interventions, min 0.000000, max 0.000000, exactly zero in 60; unmasked, 60 interventions, min 0.007687, max 0.999852, exactly zero in 0.

**Analysis questions.** (1) Why is the masked result exactly zero and not merely below $10^{-7}$? (2) The unmasked change ranges from 0.0077 to 1.0. What decides its size for one intervention? (3) Would the masked result still be exactly zero with dropout switched on in training mode? Why or why not?

**What would change your mind.** One masked intervention in this design with a nonzero difference at an earlier position would refute the hypothesis. So would an unmasked intervention at position 1 or 2 in which no earlier output changed. A difference of $10^{-9}$ counts as a refutation: the claim for these runs is "exactly zero". A fully blocked row tests a different input condition, as L2.5 demonstrates.

**What the experiment does not show.** It tests one layer, four dimensions, three positions and untrained weights. It does not show that a trained model *uses* the past well, and it does not intervene on encoder inputs. Because it compares complete `model.decode` outputs, it can detect a leak through any operation on the tested decoder path if that leak changes an earlier output for a tested intervention. It cannot identify the responsible operation or exclude leaks that these interventions do not expose.

### 🛠 Build: the artefact

Keep three files under `work/day0/transformer_lbl/part2/`. Write them yourself; the reference run under `runs/transformer_lbl_20261208/part2/` is there to compare with, do not copy it.

1. `results.json` and `results.md`, written by the experiment command above.
2. `my_attention.py`: your own function `my_attention(q, k, v, mask)` for one head, written with loops and `math.exp` only, no tensors. `q`, `k` and `v` are lists of vectors; `mask` is a Tq-by-Tk list of booleans with `True` = keep. It returns `(output, weights)` as nested lists. Write it from a blank file, with L2.8's plain-Python block closed.
3. `log.md`, from the Act block below.

**Done when** this prints `ok`:

```bash
OMP_NUM_THREADS=4 .venv/bin/python code/transformer_lbl/part2.py check work/day0/transformer_lbl/part2
```

The check fails until all three files exist. It runs your function on head 1 of the tiny model (the lesson worked head 0) and compares output and weights with the file's function. It rejects a `results.json` that is a byte copy of the reference, and a log whose prediction score is still the blank template. It cannot judge whether you can explain your function; the Speak block does that.

### 🗣 Speak: explain it out loud

**1. A 2-minute explanation.** Record yourself. Fill the skeleton with your own numbers:

- *Claim:* "With dropout inactive and finite values, a valid softmax row gives a weighted average. For the tested inputs, the score mask makes every blocked weight exactly zero."
- *Why:* scores are dot products of the query with each key; softmax normalises one row; the fill value is far enough below its largest allowed score that the shifted exponential underflows to zero.
- *Evidence:* your result table: ____ of 60 masked interventions changed an earlier position; the unmasked changes ranged from ____ to ____.
- *Caveat:* one layer, random weights, three positions; a fully blocked row gives uniform weights and can leak future values. Even a nonempty row can fail to exclude a key if the allowed scores reach the finite fill value.

**2. Whiteboard task.** From memory, write Equation (1). Under it write the shape of every intermediate tensor for B = 1, H = 2, Tq = Tk = 4, Dk = 2. Then draw the 3-by-3 causal mask and read each row aloud. Then derive, with every step, that the variance of $q \cdot k$ is $d_k$.

**3. A written abstract.** At most 150 words, in the voice of a paper, about the measured result. A model:

> We test whether the decoder mask of a reference Transformer implementation prevents information flow from later to earlier positions. In a one-layer model with four-dimensional states and untrained weights, we replace one decoder input token and compare decoder outputs at all earlier positions with the unmodified run. Across 60 interventions (two positions, six replacement tokens, five initialisation seeds) the outputs at earlier positions are bit-identical with the mask. With the causal part of the mask removed, every one of the 60 interventions changes an earlier output, by between 0.0077 and 1.0 in the largest coordinate. The result confirms the masking mechanism on this implementation; it does not address trained models or longer sequences.

**4. Research-discussion questions.** A senior researcher asks:

- "Why mask the scores and not simply zero the weights after the softmax?" *Zeroed weights leave rows that add to less than one, by an amount that differs from row to row; the output scale would then depend on how much was masked. Masking the scores lets the softmax renormalise. L2.5.*
- "Your masked difference is exactly zero. Would you still expect that on a GPU, or with a fused attention kernel?" *The argument needs only that the blocked weight is exactly 0.0 and that 0.0 times a finite value is 0.0, so yes for the masked terms. But a different kernel may add the terms of the sum in an order that depends on the sequence content, and bit-identity must be measured, not assumed. A test, not an argument, settles it: rerun the experiment there.*
- "What breaks if a value contains infinity or NaN?" *0.0 × inf is NaN, so a blocked position could still poison earlier outputs. The mask hides finite information; it does not contain numerical faults.*
- "How would you test the claim that the scaling by $\sqrt{d_k}$ matters for training, and not only for random vectors?" *Train the same model with and without the scaling at several head sizes and seeds, compare loss curves and the entropy of the attention rows at initialisation; this lesson measured only random vectors.*

### 📓 Act: the researcher's log

Create `work/day0/transformer_lbl/part2/log.md` with this entry (the fields of [`research_log_template.md`](../code/research/research_log_template.md)):

```text
# Research log entry: Transformer line by line 2, attention and masks
Date (include timezone):
Question:    With the decoder mask, does changing a later input token change any earlier output number?
Prediction:  (🧠, written before reading on) 1: __ of 8 numbers change   2: position 0 changes by more than 1e-6 without the mask: yes / no
Setup:       code/transformer_lbl/part2.py experiment --out work/day0/transformer_lbl/part2; CPU, OMP_NUM_THREADS=4; seeds 0-4
Result:      masked: __ of 60 exactly zero, max __; unmasked: min __, max __ (reference run: 60 of 60, 0; 0.007687, 0.999852)
Interpretation (what you saw, kept separate from why you think it happened):
Surprise:    the number I got most wrong, and why I think I got it wrong
Prediction score: hit / near / miss
Decision:    continue / revise / stop, and why
Next:        one experiment that would tell two explanations apart, and how many minutes it would take
Critique received:
My response (agree / disagree, with evidence / next step):
```

**Score the prediction** before you plan anything else. Prediction 1: "hit" if you wrote 0, "near" if you wrote "almost none" or a count of 1, "miss" otherwise. Prediction 2: hit if you wrote yes. Replace the template words `hit / near / miss` with your one score for prediction 1.

**Open questions this lesson leaves** (pick one for "Next"):

- Do attention weights explain what a model used? ([Jain and Wallace explainer](../paper/explainers/jain_wallace_attention_not_explanation_1902.10186.md))
- How does the gradient flow backward through the softmax and the mask? ([Part 8](00_transformer_line_by_line_8_backward_pass_part_1.md), [Chapter 15](15_backprop_by_hand.md))
- The score table grows with the square of the length. What do long-context models do about it? ([Chapter 25](25_efficient_attention_and_ssms.md))
- Section 6.3 mentions attention dropout without specifying its tensor. Which line of the authors' implementation establishes its placement, and what changes when dropout acts on weights rather than sublayer outputs? ([dropout explainer](../paper/explainers/srivastava_dropout_web.md))

**Submit for critique.** Fill [`critique_prompt.md`](../code/research/critique_prompt.md) with your log entry, abstract and results table, and paste it into Claude Code or Codex together with [`rubric.md`](../code/research/rubric.md):

```bash
.venv/bin/python code/research/render_template.py code/research/critique_prompt.md \
  LOG_ENTRY=work/day0/transformer_lbl/part2/log.md ABSTRACT=work/day0/transformer_lbl/part2/abstract.md \
  RESULTS=work/day0/transformer_lbl/part2/results.md RAW=work/day0/transformer_lbl/part2/results.json > work/day0/transformer_lbl/part2/critique_prompt.txt
```

Save your abstract as `work/day0/transformer_lbl/part2/abstract.md` first. Read the critique, wait an hour, then fill the log's last two lines.

## ✅ Check yourself

1. Say line 57 aloud and give the shape of each of its three intermediate results for the tiny model. *("scores equals q, matrix-multiplied by k with its last two axes transposed, divided by the square root of d k." `k.transpose(-2, -1)`: (1, 2, 2, 4). `q @ ...`: (1, 2, 4, 4). After the division: (1, 2, 4, 4).)*
2. Query `[1, 2]`, keys `[3, 0]` and `[0, 1]`, $d_k = 2$. Give the two scaled scores. *(Dot products 3 and 2; divided by 1.4142: 2.1213 and 1.4142.)*
3. Continue: values `[10, 0]` and `[0, 10]`. Give the weights and the output. *(The score difference is $1/\sqrt{2} \approx 0.7071$; $e^{1/\sqrt{2}} \approx 2.0281$. Weights round to $0.6698$ and $0.3302$; output rounds to `[6.698, 3.302]`. These use the unrounded scores, with weights shown to four decimals and outputs to three.)*
4. State the assumption and the result of the paper's footnote 4, and why the divisor is $\sqrt{d_k}$ and not $d_k$. *(Independent components with mean 0 and variance 1; the dot product has mean 0 and variance $d_k$; its standard deviation is $\sqrt{d_k}$, and dividing by the standard deviation returns the typical size to 1.)*
5. Why does this file fill with `torch.finfo(scores.dtype).min` and not with `float("-inf")`? What is the price? *(A fully blocked row gives a uniform row instead of NaN. Such a row reads blocked keys; if it is unused, explicitly exclude it from the loss and every later read. A finite fill also fails to exclude a blocked key when allowed scores are not far enough above it. Input padding alone does not mean the target is ignored.)*
6. What is the shape of `make_tgt_mask(tgt)` for `tgt` of shape (5, 7), and which broadcasting steps produce it? *((5, 1, 7, 7): (5, 1, 1, 7) AND (1, 1, 7, 7); columns from the right 7=7, 1→7, 1=1, 5 against 1.)*
7. A colleague's attention rows add to 0.93 and 1.08. Name two possible causes from this lesson. *(Dropout active in training mode; softmax over the wrong axis.)*
8. Changed-input transfer: the encoder's self-attention receives `make_pad_mask(src)`. If you replace source token 1 (a real token), which encoder output positions may change? *(All of them, including position 0: the padding mask blocks only padding keys; there is no causal mask in the encoder.)*

You are ready for Part 3 when you can write the function of L2.9 from memory, explain each line to someone else without notes, and predict the shape after every line for shapes you choose yourself.

## Sources

Every page was opened on 2026-12-08. The PyTorch "stable" addresses forward to the pages of version 2.15, the version installed here; the forwarded addresses are given. The claim, the supporting phrase and the status of each are in `runs/transformer_lbl_20261208/part2/sources_checked.md`.

### Primary sources

1. `torch.nn.functional.scaled_dot_product_attention`, PyTorch documentation. https://docs.pytorch.org/docs/2.15/generated/torch.nn.functional.scaled_dot_product_attention.html (L2.9)
2. `torch.Tensor.masked_fill_` and `torch.Tensor.masked_fill`, PyTorch documentation. https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.masked_fill_.html (L2.5)
3. `torch.transpose`, PyTorch documentation. https://docs.pytorch.org/docs/2.15/generated/torch.transpose.html (L2.4.2)
4. `torch.matmul`, PyTorch documentation. https://docs.pytorch.org/docs/2.15/generated/torch.matmul.html (L2.4.3)
5. "Broadcasting semantics", PyTorch documentation. https://docs.pytorch.org/docs/2.15/notes/broadcasting.html (L2.11)
6. "Broadcasting", NumPy user guide. https://numpy.org/doc/stable/user/basics.broadcasting.html (L2.11)
7. `torch.tril`, PyTorch documentation. https://docs.pytorch.org/docs/2.15/generated/torch.tril.html (L2.12)
8. `torch.unsqueeze`, PyTorch documentation. https://docs.pytorch.org/docs/2.15/generated/torch.unsqueeze.html (L2.10, L2.12)
9. `torch.nn.Dropout`, PyTorch documentation. https://docs.pytorch.org/docs/2.15/generated/torch.nn.Dropout.html (L2.7)
10. `torch.nn.functional.softmax`, PyTorch documentation. https://docs.pytorch.org/docs/2.15/generated/torch.nn.functional.softmax.html (L2.6)
11. "Type Info" (`torch.finfo`), PyTorch documentation. https://docs.pytorch.org/docs/2.15/type_info.html (L2.5)
12. `torch.Tensor.size`, PyTorch documentation. https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.size.html (L2.3). The page states that `size(dim)` returns an int; it does not mention negative `dim`. That `size(-1)` is the last axis is measured in this lesson (`d_k = q.size(-1) = 2`).
13. `math`, Python standard library documentation. https://docs.python.org/3/library/math.html (L2.4.4, L2.6.4)
14. "Expressions", Python language reference (the `@`, `~` and `&` operators, operator precedence). https://docs.python.org/3/reference/expressions.html (L2.4.3, L2.4.4, L2.5)
15. `torch.bitwise_not` and `torch.bitwise_and`, PyTorch documentation. https://docs.pytorch.org/docs/2.15/generated/torch.bitwise_not.html and https://docs.pytorch.org/docs/2.15/generated/torch.bitwise_and.html (L2.5, L2.13)
16. `torch.ones`, PyTorch documentation. https://docs.pytorch.org/docs/2.15/generated/torch.ones.html (L2.12)
17. Srivastava, Hinton, Krizhevsky, Sutskever and Salakhutdinov, "Dropout: A Simple Way to Prevent Neural Networks from Overfitting", Journal of Machine Learning Research 15(56):1929–1958, 2014. https://jmlr.org/papers/v15/srivastava14a.html (L2.7)
18. Vaswani, Shazeer, Parmar, Uszkoreit, Jones, Gomez, Kaiser and Polosukhin, "Attention Is All You Need", arXiv:1706.03762v7, 2017 (revised 2 August 2023). https://arxiv.org/abs/1706.03762 ; text on disk: `paper/attention_is_all_you_need.txt`. §3.2, §3.2.1 with Equation (1) and footnote 4, §3.2.2, §3.2.3, §3.1, §5.4, §6.3, Table 1 (L2.1, L2.4, L2.5, L2.7, L2.10)
19. `torch.nn.MultiheadAttention`, PyTorch documentation. https://docs.pytorch.org/docs/2.15/generated/torch.nn.MultiheadAttention.html (L2.5, L2.9)

### Secondary sources to expand with

- *The Annotated Transformer* (Harvard NLP), https://nlp.seas.harvard.edu/annotated-transformer/ : the same model as annotated code; compare its `attention` and `subsequent_mask` functions with the lines of this lesson.
- Jurafsky and Martin, *Speech and Language Processing* (3rd edition draft), the chapter on Transformers: a textbook treatment of attention with a different notation.
- Zhang, Lipton, Li and Smola, *Dive into Deep Learning*, the chapter on attention mechanisms: masked softmax and scaled dot-product attention with runnable code in several frameworks.
- Stanford CS224N lecture notes on self-attention and Transformers: the motivation from recurrent models and the role of masking.
- [Chapter 8](08_math_deep_dive.md) and [Chapter 15](15_backprop_by_hand.md) of this program: the same mathematics at full speed, and the backward pass.

### Unverified claims

- The Annotated Transformer page could not be read by the fetch tool on 2026-12-08, so its masking line is not quoted here. That it spells the mask as `masked_fill(mask == 0, -1e9)` is from memory. **(unverified)**
- Why `F.scaled_dot_product_attention` returned zeros for a fully blocked row on torch 2.15.0, while the reference code on its documentation page gives NaN, was measured but not traced to the library source. **(unverified cause; the two outputs are measured)**
- The three operator quotations from the Python language reference (source 14) were confirmed from a machine extract of a long page, not read in full; the operator behaviour itself is measured in this lesson's transcripts.
- The contents of the four secondary sources were not re-read on 2026-12-08; their one-line descriptions are from memory. **(unverified)**

Next: [The Transformer, line by line 3: multi-head attention →](00_transformer_line_by_line_3_multi_head_attention.md)
