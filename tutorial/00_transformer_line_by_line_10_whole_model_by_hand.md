# The Transformer, line by line 10: the whole model by hand

> **Level:** 201. Part 10 of 11, the capstone. It stands alone, and it is easier after Parts 0 to 9.
> **Goal:** Compute every number of one complete forward pass of the Transformer with arithmetic you can do on a calculator, from the first embedding entry to the loss. Then follow one weight backwards to its gradient and through one optimiser step.
> **Code:** `code/transformer_lbl/part10.py` (the pure-Python model, the ledger and every transcript below), `code/transformer_lbl/test_part10.py` (the checks), `code/transformer.py` (the model that is traced; not changed), `code/09_transformer_numpy_backprop.py` lines 615 to 883 (the NumPy demonstrations). · notebook: [notebooks/nb00t_10_whole_model_by_hand.ipynb](../notebooks/nb00t_10_whole_model_by_hand.ipynb)
> **Time:** Three sittings of about 90 minutes: the encoder (10.1 to 10.9), the decoder and the loss (10.10 to 10.14), then the backward direction, the scale-up and the speaking practice.

The ten earlier lessons of this section each teach a group of lines of `code/transformer.py`. This lesson runs all of those lines once, in order, on one small example, and hides nothing. You will see 67 named tables of numbers. Each one is produced by a known line of the model, and each one is recomputed here with Python lists and the `math` module only.

Faster treatments of the same ground: [Chapter 6](06_attention_intuition.md) (attention by hand for three tokens), [Chapter 7](07_transformer_architecture.md) (the architecture and a shape trace), [Chapter 8](08_math_deep_dive.md) (the derivations), [Chapter 9](09_build_it_yourself.md) (build it yourself), [Chapter 10](10_training_and_inference.md) (loss, Adam, schedule) and [Chapter 15](15_backprop_by_hand.md) (the backward pass in NumPy).

The section's other lessons, with the lines of `code/transformer.py` each one owns:

| Part | Lesson | Lines it teaches |
|---|---|---|
| 0 | [Map and how to read](00_transformer_line_by_line_0_map_and_how_to_read.md) | 1–22 |
| 1 | [Configuration, embeddings, positions](00_transformer_line_by_line_1_config_embeddings_positions.md) | 23–45, 211–245, 412–427 |
| 2 | [Attention and masks](00_transformer_line_by_line_2_attention_and_masks.md) | 46–71, 246–264 |
| 3 | [Multi-head attention](00_transformer_line_by_line_3_multi_head_attention.md) | 72–109 |
| 4 | [Feed-forward, residual, norm, encoder](00_transformer_line_by_line_4_feed_forward_residual_norm_encoder.md) | 110–175 |
| 5 | [Decoder and full model](00_transformer_line_by_line_5_decoder_and_full_model.md) | 176–210, 265–314 |
| 6 | [Loss, schedule, training step](00_transformer_line_by_line_6_loss_schedule_training_step.md) | 315–351 |
| 7 | [Greedy and beam decoding](00_transformer_line_by_line_7_greedy_and_beam_decoding.md) | 352–411 |
| 8 | [Backward pass, part 1](00_transformer_line_by_line_8_backward_pass_part_1.md) | NumPy file |
| 9 | [Backward pass, part 2](00_transformer_line_by_line_9_backward_pass_part_2.md) | NumPy file |

This lesson does not quote lines of `code/transformer.py`. It names them by number and links to the lesson that teaches them. It quotes the arithmetic functions from `part10.py`; the runnable module also supplies the ledger, constants, input checks and tracing helpers. It quotes lines 615 to 883 of the NumPy file, which it owns.

---

### 🧠 Think: the question behind this chapter

Can a person reproduce a neural network's output with a calculator? The Transformer was introduced by Vaswani and seven co-authors (2017) in "Attention Is All You Need" ([explainer](../paper/explainers/attention_is_all_you_need_1706.03762.md)). The paper describes the model in equations and one figure. The program's reference implementation, `code/transformer.py`, turns that description into 427 lines of PyTorch. PyTorch computes with 32-bit numbers, in parallel, in compiled code that you cannot read. A fair question follows: is there anything in the model's output that the visible lines do not explain?

This lesson answers the question by experiment. It rewrites the forward pass with plain Python numbers, which are 64-bit, and compares every intermediate value with the real model.

Before you continue, write down two predictions.

1. The largest disagreement between the by-hand value and the real model's value, over every intermediate number, as a power of ten.
2. Which single intermediate table you expect to hold that largest disagreement: an early one (the embeddings) or a late one (the loss)?

Prediction: ____ (write it in your log before continuing).

---

## 10.1 The example, the notation and the plan

**The model.** Every lesson in this section uses the same small model, `common.tiny_model()`. Its configuration has these values. Each letter is the shape letter used in `code/transformer.py`.

| Letter | Name in the code | Meaning | Tiny model |
|---|---|---|---|
| V | `src_vocab`, `tgt_vocab` | vocabulary size: how many different token ids exist | 8 |
| D | `d_model` | width: how many numbers describe one token at every stage | 4 |
| H | `n_heads` | number of attention heads | 2 |
| Dk | `d_k` = D / H | numbers per head | 2 |
| Dff | `d_ff` | width of the hidden layer of the feed-forward network | 8 |
| N | `n_layers` | number of encoder layers and of decoder layers | 1 |
| B | batch size | sentences processed together | 1 |
| S | source length | tokens in the source sentence | 4 |
| T | target length | tokens in the decoder input | 3 |

Dropout is 0.0, so every dropout call returns its input unchanged. The embedding table is shared by the source embedding, the target embedding and the output layer (`share_embeddings=True`).

**The batch.** `common.tiny_batch()` gives one sentence. A *token id* is a whole number that stands for one word piece. Id 0 is padding (a filler that must be ignored), 1 is the beginning-of-sentence mark and 2 is the end-of-sentence mark.

- `src = [3, 5, 4, 0]`: the source sentence. Three real tokens, then one padding token.
- `tgt_in = [1, 6, 7]`: what the decoder reads. It starts with the beginning mark.
- `tgt_out = [6, 7, 2]`: what the decoder must predict. It is `tgt_in` moved one place to the left, ending with the end mark.

**The weights.** A *weight* is a number the model learns. The tiny model has 464 of them, set by a random number generator with seed 0. Here are their names and shapes. A name such as `encoder.layers.0.self_attn.w_q.weight` reads as a path: the encoder, its layer 0, that layer's self-attention block, that block's query projection, the projection's weight matrix.

<!-- cli:part10 weights -->
```
name                                         shape
src_embed.lut.weight                         (8, 4)
tgt_embed.lut.weight                         (8, 4)
pos_enc.pe                                   (1, 16, 4)
encoder.layers.0.self_attn.w_q.weight        (4, 4)
encoder.layers.0.self_attn.w_q.bias          (4,)
encoder.layers.0.self_attn.w_k.weight        (4, 4)
encoder.layers.0.self_attn.w_k.bias          (4,)
encoder.layers.0.self_attn.w_v.weight        (4, 4)
encoder.layers.0.self_attn.w_v.bias          (4,)
encoder.layers.0.self_attn.w_o.weight        (4, 4)
encoder.layers.0.self_attn.w_o.bias          (4,)
encoder.layers.0.ffn.w_1.weight              (8, 4)
encoder.layers.0.ffn.w_1.bias                (8,)
encoder.layers.0.ffn.w_2.weight              (4, 8)
encoder.layers.0.ffn.w_2.bias                (4,)
encoder.layers.0.sub1.norm.weight            (4,)
encoder.layers.0.sub1.norm.bias              (4,)
encoder.layers.0.sub2.norm.weight            (4,)
encoder.layers.0.sub2.norm.bias              (4,)
decoder.layers.0.self_attn.w_q.weight        (4, 4)
decoder.layers.0.self_attn.w_q.bias          (4,)
decoder.layers.0.self_attn.w_k.weight        (4, 4)
decoder.layers.0.self_attn.w_k.bias          (4,)
decoder.layers.0.self_attn.w_v.weight        (4, 4)
decoder.layers.0.self_attn.w_v.bias          (4,)
decoder.layers.0.self_attn.w_o.weight        (4, 4)
decoder.layers.0.self_attn.w_o.bias          (4,)
decoder.layers.0.cross_attn.w_q.weight       (4, 4)
decoder.layers.0.cross_attn.w_q.bias         (4,)
decoder.layers.0.cross_attn.w_k.weight       (4, 4)
decoder.layers.0.cross_attn.w_k.bias         (4,)
decoder.layers.0.cross_attn.w_v.weight       (4, 4)
decoder.layers.0.cross_attn.w_v.bias         (4,)
decoder.layers.0.cross_attn.w_o.weight       (4, 4)
decoder.layers.0.cross_attn.w_o.bias         (4,)
decoder.layers.0.ffn.w_1.weight              (8, 4)
decoder.layers.0.ffn.w_1.bias                (8,)
decoder.layers.0.ffn.w_2.weight              (4, 8)
decoder.layers.0.ffn.w_2.bias                (4,)
decoder.layers.0.sub1.norm.weight            (4,)
decoder.layers.0.sub1.norm.bias              (4,)
decoder.layers.0.sub2.norm.weight            (4,)
decoder.layers.0.sub2.norm.bias              (4,)
decoder.layers.0.sub3.norm.weight            (4,)
decoder.layers.0.sub3.norm.bias              (4,)
generator.weight                             (8, 4)
```

`pos_enc.pe` is not learned; it is the table of position signals. The two embedding tables and `generator.weight` have the same shape because they are the same table.

**The ledger.** A *ledger* is an ordered list of records. Each record in this lesson has four fields: a name, the lines of `code/transformer.py` that produce the value, the shape, and the values. This is the whole ledger for the example. Read the column `lines` as "go to these lines of `code/transformer.py`".

<!-- cli:part10 ledger -->
```
  #  name                     lines    shape
  1  src_mask                 309      (4,)
  2  tgt_mask                 310      (3, 3)
  3  src.emb_rows             222      (4, 4)
  4  src.emb_scaled           222      (4, 4)
  5  src.pe                   232-240  (4, 4)
  6  src.x0                   243      (4, 4)
  7  enc.self.q_proj          101      (4, 4)
  8  enc.self.k_proj          102      (4, 4)
  9  enc.self.v_proj          103      (4, 4)
 10  enc.self.q               97-98    (2, 4, 2)
 11  enc.self.k               97-98    (2, 4, 2)
 12  enc.self.v               97-98    (2, 4, 2)
 13  enc.self.scores          56-57    (2, 4, 4)
 14  enc.self.scores_masked   58-63    (2, 4, 4)
 15  enc.self.attn            64       (2, 4, 4)
 16  enc.self.heads_out       69       (2, 4, 2)
 17  enc.self.merged          105-106  (4, 4)
 18  enc.self.out             107      (4, 4)
 19  enc.sub1.res             143      (4, 4)
 20  enc.sub1.norm            143      (4, 4)
 21  enc.ffn.hidden_pre       123      (4, 8)
 22  enc.ffn.hidden           123      (4, 8)
 23  enc.ffn.out              123      (4, 4)
 24  enc.sub2.res             143      (4, 4)
 25  enc.sub2.norm            143      (4, 4)
 26  tgt.emb_rows             222      (3, 4)
 27  tgt.emb_scaled           222      (3, 4)
 28  tgt.pe                   232-240  (3, 4)
 29  tgt.x0                   243      (3, 4)
 30  dec.self.q_proj          101      (3, 4)
 31  dec.self.k_proj          102      (3, 4)
 32  dec.self.v_proj          103      (3, 4)
 33  dec.self.q               97-98    (2, 3, 2)
 34  dec.self.k               97-98    (2, 3, 2)
 35  dec.self.v               97-98    (2, 3, 2)
 36  dec.self.scores          56-57    (2, 3, 3)
 37  dec.self.scores_masked   58-63    (2, 3, 3)
 38  dec.self.attn            64       (2, 3, 3)
 39  dec.self.heads_out       69       (2, 3, 2)
 40  dec.self.merged          105-106  (3, 4)
 41  dec.self.out             107      (3, 4)
 42  dec.sub1.res             143      (3, 4)
 43  dec.sub1.norm            143      (3, 4)
 44  dec.cross.q_proj         101      (3, 4)
 45  dec.cross.k_proj         102      (4, 4)
 46  dec.cross.v_proj         103      (4, 4)
 47  dec.cross.q              97-98    (2, 3, 2)
 48  dec.cross.k              97-98    (2, 4, 2)
 49  dec.cross.v              97-98    (2, 4, 2)
 50  dec.cross.scores         56-57    (2, 3, 4)
 51  dec.cross.scores_masked  58-63    (2, 3, 4)
 52  dec.cross.attn           64       (2, 3, 4)
 53  dec.cross.heads_out      69       (2, 3, 2)
 54  dec.cross.merged         105-106  (3, 4)
 55  dec.cross.out            107      (3, 4)
 56  dec.sub2.res             143      (3, 4)
 57  dec.sub2.norm            143      (3, 4)
 58  dec.ffn.hidden_pre       123      (3, 8)
 59  dec.ffn.hidden           123      (3, 8)
 60  dec.ffn.out              123      (3, 4)
 61  dec.sub3.res             143      (3, 4)
 62  dec.sub3.norm            143      (3, 4)
 63  logits                   312      (3, 8)
 64  loss.logp                342      (3, 8)
 65  loss.true_dist           345-346  (3, 8)
 66  loss.per_position        347      (3,)
 67  loss                     348-349  ()
67 entries; loss = 2.160649
```

A shape such as `(2, 4, 4)` reads "two by four by four": 2 heads, 4 query positions, 4 key positions. The batch dimension B is left out everywhere because B = 1.

**How to think.** An expert who reads a forward pass asks the same four questions at every step, in this order.

1. What goes in, and what is its shape?
2. What single arithmetic operation happens?
3. What comes out, and what is its shape?
4. Which later step reads this output?

The rest of the lesson answers those four questions 67 times.

**The plan.** Sections 10.2 to 10.9 trace the encoder. Sections 10.10 to 10.12 trace the decoder. Section 10.13 computes the output scores and 10.14 the loss. Section 10.15 proves that every number matches the real model. Sections 10.16 and 10.17 go backwards for one weight. Section 10.18 scales the arithmetic up to the paper's model. Section 10.19 runs the NumPy demonstrations.

## 10.2 The tools: seven small functions

The by-hand model uses seven helper functions. Read each one before it is used. Their arithmetic needs only Python lists and `math`.

If you type the displayed functions into a file, run this setup from the repository root first. Keep the definitions below in that same file, in lesson order. Call them after all definitions have run. `[run here]`

<!-- setup:part10 -->
```python
import math
import sys
sys.path.insert(0, "code/transformer_lbl")
from part10 import Ledger, _ids, validate_inputs, F32_MIN, CHOSEN, loss_with_nudge
DOT_MULS = 0
print("support loaded")
```

<!-- pyout -->
```
support loaded
```

`Ledger.add` records a named value and returns it. `_ids` extracts one sentence; `validate_inputs` checks its token bounds and lengths. `F32_MIN` is the mask fill value. `CHOSEN` names the parameter, row and column used in section 10.16. `loss_with_nudge` reruns the module's shared batch with that weight perturbed. `DOT_MULS` starts at zero so the first dot product can increment the count. These imports supply the support code omitted from the listings.

**The dot product.** The *dot product* of two lists of equal length multiplies them entry by entry and adds the products. We write $a \cdot b = \sum_i a_i b_i$ and say "a dot b equals the sum over i of a-i times b-i".

<!-- own:part10 dot -->
```python
def dot(a, b):
    """a[0]*b[0] + a[1]*b[1] + ..., added from left to right."""
    global DOT_MULS
    DOT_MULS += len(a)
    total = 0.0
    for x, y in zip(a, b):
        total += x * y
    return total
```

The line `global DOT_MULS` lets the function count its multiplications. Section 10.18 uses the count.

**The linear layer.** A *linear layer* turns a list of numbers into another list. Output entry $j$ is the dot product of row $j$ of the weight matrix with the input, plus bias entry $j$: $y_j = W_j \cdot x + b_j$. Say "y-j equals row j of W dot x, plus b-j". This is what `nn.Linear` computes; its documentation writes the same thing as $y = xA^\top + b$ `[from docs]` ([torch.nn.Linear](https://docs.pytorch.org/docs/stable/generated/torch.nn.Linear.html)).

<!-- own:part10 linear -->
```python
def linear(rows, W, b=None):
    """nn.Linear on every row: out[t][j] = dot(W[j], rows[t]) + b[j]."""
    out = []
    for x in rows:
        out.append([dot(W[j], x) + (b[j] if b is not None else 0.0) for j in range(len(W))])
    return out
```

<!-- own:part10 add_rows -->
```python
def add_rows(a, b):
    """Entry-by-entry sum of two tables of the same shape."""
    return [[x + y for x, y in zip(ra, rb)] for ra, rb in zip(a, b)]
```

**Softmax.** *Softmax* turns a list of scores into positive weights that add to 1: $\text{softmax}(s)_j = e^{s_j} / \sum_k e^{s_k}$. Say "e to the s-j, divided by the sum of e to every score". Subtracting the largest score first does not change the answer, because it divides the top and the bottom by the same number $e^m$. It keeps every exponent at or below zero, so `math.exp` never overflows.

<!-- own:part10 softmax -->
```python
def softmax(row):
    """exp of each entry (after subtracting the largest), divided by their sum."""
    m = max(row)
    e = [math.exp(x - m) for x in row]
    s = sum(e)
    return [x / s for x in e]
```

<!-- own:part10 log_softmax -->
```python
def log_softmax(row):
    """Each entry minus log(sum of exp of all entries)."""
    m = max(row)
    lse = m + math.log(sum(math.exp(x - m) for x in row))
    return [x - lse for x in row]
```

**Layer normalisation.** *Layer normalisation* (Ba, Kiros and Hinton, 2016; [explainer](../paper/explainers/ba_layer_normalization_1607.06450.md)) subtracts a row's mean and divides by the square root of its variance plus epsilon. It then multiplies by a learned `gamma` and adds a learned `beta`: $y_i = \gamma_i \,(x_i - \mu)/\sqrt{\sigma^2 + \epsilon} + \beta_i$. Here $\mu$ ("mu") is the mean of the row, $\sigma^2$ ("sigma squared") is its variance, the mean of the squared distances from $\mu$, and $\epsilon$ ("epsilon") is the small constant 0.00001 that prevents division by zero. Before the learned scale and shift, the mean is zero and the variance is $\sigma^2/(\sigma^2+\epsilon)$. This is close to one only when the original variance is much larger than epsilon. A constant row becomes all zeros. PyTorch divides the sum of squares by $n$, not by $n-1$ `[from docs]` ([torch.nn.LayerNorm](https://docs.pytorch.org/docs/stable/generated/torch.nn.LayerNorm.html): "The variance is calculated via the biased estimator").

<!-- own:part10 layer_norm -->
```python
def layer_norm(rows, gamma, beta, eps=1e-5):
    """Per row: subtract the mean, divide by sqrt(variance + eps), scale and shift."""
    out = []
    for x in rows:
        mean = sum(x) / len(x)
        var = sum((v - mean) ** 2 for v in x) / len(x)
        std = math.sqrt(var + eps)
        out.append([gamma[i] * (x[i] - mean) / std + beta[i] for i in range(len(x))])
    return out
```

**Splitting and merging heads.**

<!-- own:part10 split_heads -->
```python
def split_heads(rows, H):
    """(T, D) -> (H, T, Dk): head h takes columns h*Dk .. (h+1)*Dk - 1 of every row."""
    Dk = len(rows[0]) // H
    return [[row[h * Dk:(h + 1) * Dk] for row in rows] for h in range(H)]
```

<!-- own:part10 merge_heads -->
```python
def merge_heads(heads):
    """(H, T, Dk) -> (T, D): for each position, head 0's numbers then head 1's."""
    T = len(heads[0])
    return [[x for head in heads for x in head[t]] for t in range(T)]
```

**The position table.**

<!-- own:part10 positional_encoding -->
```python
def positional_encoding(n, D):
    """Rows 0..n-1 of the sinusoid table: sin in even columns, cos in odd columns."""
    pe = []
    for pos in range(n):
        row = [0.0] * D
        for i in range(0, D, 2):
            div = math.exp(i * (-math.log(10000.0) / D))
            row[i] = math.sin(pos * div)
            row[i + 1] = math.cos(pos * div)
        pe.append(row)
    return pe
```

Try every tool on three numbers before it meets the model. `[run here]`

```python
import sys
sys.path.insert(0, "code/transformer_lbl")
import part10

print("dot        ", part10.dot([1.0, 2.0, 3.0], [4.0, 5.0, 6.0]))
print("linear     ", part10.linear([[1.0, 2.0, 3.0]], [[1.0, 0.0, 0.0], [0.5, 0.5, 0.5]], [10.0, 20.0]))
print("softmax    ", [round(v, 6) for v in part10.softmax([0.0, 1.0, 2.0])])
print("log_softmax", [round(v, 6) for v in part10.log_softmax([0.0, 1.0, 2.0])])
print("layer_norm ", [round(v, 6) for v in part10.layer_norm([[1.0, 2.0, 3.0]], [1.0, 1.0, 1.0], [0.0, 0.0, 0.0])[0]])
print("split      ", part10.split_heads([[1, 2, 3, 4], [5, 6, 7, 8]], 2))
print("merge      ", part10.merge_heads([[[1, 2], [5, 6]], [[3, 4], [7, 8]]]))
```

<!-- pyout -->
```
dot         32.0
linear      [[11.0, 23.0]]
softmax     [0.090031, 0.244728, 0.665241]
log_softmax [-2.407606, -1.407606, -0.407606]
layer_norm  [-1.224736, 0.0, 1.224736]
split       [[[1, 2], [5, 6]], [[3, 4], [7, 8]]]
merge       [[1, 2, 3, 4], [5, 6, 7, 8]]
```

Check the first line by hand: $1\times4 + 2\times5 + 3\times6 = 4 + 10 + 18 = 32$. Check `layer_norm`: the mean of 1, 2, 3 is 2; the squared distances are 1, 0, 1; the variance is $2/3$; the first output is $(1-2)/\sqrt{2/3 + 0.00001}$.

**How the weights leave PyTorch.** `read_weights` asks the model for every tensor and converts each to nested Python lists with `.tolist()` `[from docs]` ([torch.Tensor.tolist](https://docs.pytorch.org/docs/stable/generated/torch.Tensor.tolist.html): "Returns the tensor as a (nested) list"). After this call no tensor takes part in the computation.

<!-- own:part10 read_weights -->
```python
def read_weights(model):
    """Every parameter and buffer of the model as nested Python lists of floats."""
    return {name: t.detach().tolist() for name, t in model.state_dict().items()}
```

A 32-bit number becomes a 64-bit Python number with exactly the same value. `[run here]`

```python
import torch

w = torch.tensor([0.1], dtype=torch.float32)
x = w.tolist()[0]
print(type(x).__name__, repr(x))
print("equal to the Python number 0.1?", x == 0.1)
```

<!-- pyout -->
```
float 0.10000000149011612
equal to the Python number 0.1? False
```

Read the two lines. The 32-bit number nearest to 0.1 is 0.10000000149011612, and `.tolist()` hands over exactly that value: every 32-bit number is also a 64-bit number, so the conversion loses nothing. It is not the number Python gets when you type `0.1`. The lesson to keep: take the weights from the model; a weight retyped from a printed table is a different weight.

The small disagreements of section 10.15 do not come from this conversion, which is exact. They come from what happens afterwards. Both computations start from the same weights. The by-hand arithmetic rounds the result of each addition and multiplication to 64 bits (about 16 significant digits); the model rounds each result to 32 bits (about 7). One more difference: the by-hand code recomputes the position table with 64-bit sines and cosines, while the model stores it in 32 bits. That is why `src.pe` already differs by $3 \times 10^{-8}$ in section 10.15 before any weight is used.

## 10.3 The whole forward pass in one function

This is the function the lesson is about. Its body follows `Transformer.forward` (lines 306 to 312 of `code/transformer.py`, taught in [Part 5](00_transformer_line_by_line_5_decoder_and_full_model.md)) statement by statement.

<!-- own:part10 by_hand_forward -->
```python
def by_hand_forward(model, src, tgt_in, tgt_out=None, weights=None):
    """The forward pass of code/transformer.py for ONE sentence, in pure Python.

    src, tgt_in, tgt_out: lists of token ids (or (1, n) tensors). Returns a Ledger.
    Only the configuration and the weights are read from `model`; `weights` replaces
    them (used to nudge one weight). The order of operations is the model's own.
    """
    cfg = model.cfg
    assert cfg.n_layers == 1 and not cfg.pre_norm, "written for the one-layer post-norm tiny model"
    src, tgt_in, tgt_out = validate_inputs(model, src, tgt_in, tgt_out)
    W = weights if weights is not None else read_weights(model)
    H, pad = cfg.n_heads, cfg.pad_idx
    led = Ledger()
    # lines 309-310: the two masks
    src_keep = led.add("src_mask", (309, 309), [tok != pad for tok in src])
    tgt_mask = led.add("tgt_mask", (310, 310),
                       [[tgt_in[j] != pad and j <= i for j in range(len(tgt_in))]
                        for i in range(len(tgt_in))])
    # line 311 -> 301: encode
    x = embed_and_position(led, "src", W, src)
    memory = encoder_layer(led, W, x, src_keep, H)
    # line 312 -> 304: decode
    y = embed_and_position(led, "tgt", W, tgt_in)
    y = decoder_layer(led, W, y, memory, src_keep, tgt_mask, H)
    # line 312: the generator (no bias)
    logits = led.add("logits", (312, 312), linear(y, W["generator.weight"]))
    if tgt_out is not None:
        smoothed_loss(led, logits, tgt_out, eps=0.1, pad=pad)
    return led
```

Say the body aloud: "Build the source mask and the target mask. Embed the source and add positions. Run the encoder layer; call its output memory. Embed the decoder input and add positions. Run the decoder layer on it, with memory. Multiply by the output table to get logits. If targets were given, compute the loss."

The function handles one sentence and one layer. The `assert` requires one layer and post-norm. `validate_inputs` raises `ValueError` for a batch with more than one sentence or invalid token lists. For this tiny model, ids must be integers from 0 to 7. The source and decoder input must each contain 1 to 16 tokens. If targets are supplied, their length must equal the decoder input length and at least one target must be nonpadding. The real model handles larger batches and more layers; section 10.18 says what a second layer would add.

## 10.4 Stage 1: the masks (ledger entries 1 and 2)

**Lines responsible.** Line 309 calls `make_pad_mask` (lines 249 to 251) and line 310 calls `make_tgt_mask` (lines 260 to 262). [Part 2](00_transformer_line_by_line_2_attention_and_masks.md) teaches them.

**Say it aloud.** "The source mask is true where the source token is not padding. The target mask at row i, column j is true where j is at most i and token j is not padding."

**By hand.** These are the two statements in `by_hand_forward` under the comment `# lines 309-310`. The values:

<!-- cli:part10 stage-masks -->
```
src_mask   lines 309   shape (4,)
  [T T T F]
tgt_mask   lines 310   shape (3, 3)
  [T F F]
  [T T F]
  [T T T]
```

`T` means true: this key may be looked at. `F` means false: this key is blocked. Work the source mask from the tokens: `[3, 5, 4, 0]` gives `3 != 0` true, `5 != 0` true, `4 != 0` true, `0 != 0` false. Work row 1 of the target mask: column 0 has $0 \le 1$, true; column 1 has $1 \le 1$, true; column 2 has $2 \le 1$, false.

**Why it is there.** The paper says the decoder must "prevent positions from attending to subsequent positions" (§3.1) and implements this "by masking out (setting to −∞) all values in the input of the softmax which correspond to illegal connections" (§3.2.3). Without the target mask, position 0 of the decoder would read token 6 from `tgt_in[1]`, which is exactly the answer it must predict.

**Check yourself.** With `tgt_in = [1, 6, 0]`, what is row 2 of the target mask? *(Answer: `[T T F]`. Column 2 passes the test $2 \le 2$ but fails the padding test.)*

## 10.5 Stage 2: token ids become vectors (entries 3 to 6)

**Lines responsible.** Line 222 looks up rows of the table created on line 217 and multiplies by $\sqrt{D}$. Lines 232 to 240 build the position table. Line 243 adds it. [Part 1](00_transformer_line_by_line_1_config_embeddings_positions.md) teaches them.

**Say it aloud.** "For each token id, take that row of the embedding table. Multiply every entry by the square root of d-model. Add the position row for this position."

**The mathematics.** With token id $t_p$ at position $p$, table $E$ and position table $PE$:

$$x^{(0)}_p = \sqrt{D}\; E[t_p] + PE[p], \qquad PE[p][2i] = \sin\!\big(p / 10000^{2i/D}\big), \quad PE[p][2i+1] = \cos\!\big(p / 10000^{2i/D}\big).$$

The paper states the scale in §3.4 ("In the embedding layers, we multiply those weights by $\sqrt{d_\text{model}}$") and the sinusoids in §3.5.

**By hand.**

<!-- own:part10 embed_and_position -->
```python
def embed_and_position(led, tag, W, tokens):
    """Lines 217-222 and 232-243: look up rows, multiply by sqrt(D), add positions."""
    E = W[tag + "_embed.lut.weight"]
    D = len(E[0])
    rows = led.add(f"{tag}.emb_rows", (222, 222), [list(E[t]) for t in tokens])
    scaled = led.add(f"{tag}.emb_scaled", (222, 222),
                     [[v * math.sqrt(D) for v in row] for row in rows])
    pe = led.add(f"{tag}.pe", (232, 240), positional_encoding(len(tokens), D))
    return led.add(f"{tag}.x0", (243, 243), add_rows(scaled, pe))
```

The table that the rows come from:

<!-- cli:part10 table -->
```
src_embed.lut.weight (8 rows, one per token id; 4 columns):
  [+0.526025 +0.059208 +0.465936 +0.623267]
  [+0.807825 +0.171187 +0.004089 +0.154663]
  [+0.293622 +0.456474 -0.176368 -0.171502]
  [+0.190510 -0.227555 -1.122763 -0.520620]
  [-0.729161 -0.140833 -0.514983 -0.344205]
  [-0.016726 -0.713397 +0.116020 -0.865896]
  [+0.867191 +0.333451 -0.520674 -0.700902]
  [+0.465669 -0.203374 -0.454620 +0.279834]
```

Row 0 belongs to the padding id, and it is not zero. That needs an explanation. `nn.Embedding(..., padding_idx=0)` on line 217 does create the table with row 0 set to zero `[from docs]` ([torch.nn.Embedding](https://docs.pytorch.org/docs/stable/generated/torch.nn.Embedding.html)). Then `_init_weights` (lines 289 to 298) fills every entry of the table with fresh random numbers, row 0 included. The transcript shows the result: the padding token has an ordinary random row. As an input, that row cannot affect the loss, because the masks of section 10.4 stop every real position from reading a padding position. Test it: set row 0 to zero for the two input lookups only, and leave the output layer alone.

<!-- cli:part10 pad-row -->
```
padding row as the model has it : src.x0[3] = [+1.193170 -0.871577 +0.961868 +2.246084]   loss 2.160648898106
padding row zeroed on the input : src.x0[3] = [+0.141120 -0.989992 +0.029996 +0.999550]   loss 2.160648898106
loss changed by 0.0e+00
```

The vector at the padding position changes and the loss does not. As a row of the output layer, the same row does matter: section 10.13 returns to it. This is a fact about the implementation that only a printed table reveals.

The four entries for the source sentence:

<!-- cli:part10 stage-src-input -->
```
src.emb_rows   lines 222   shape (4, 4)
  [+0.190510 -0.227555 -1.122763 -0.520620]
  [-0.016726 -0.713397 +0.116020 -0.865896]
  [-0.729161 -0.140833 -0.514983 -0.344205]
  [+0.526025 +0.059208 +0.465936 +0.623267]
src.emb_scaled   lines 222   shape (4, 4)
  [+0.381020 -0.455109 -2.245525 -1.041240]
  [-0.033452 -1.426795 +0.232040 -1.731792]
  [-1.458322 -0.281666 -1.029966 -0.688410]
  [+1.052050 +0.118416 +0.931872 +1.246534]
src.pe   lines 232-240   shape (4, 4)
  [+0.000000 +1.000000 +0.000000 +1.000000]
  [+0.841471 +0.540302 +0.010000 +0.999950]
  [+0.909297 -0.416147 +0.019999 +0.999800]
  [+0.141120 -0.989992 +0.029996 +0.999550]
src.x0   lines 243   shape (4, 4)
  [+0.381020 +0.544891 -2.245525 -0.041240]
  [+0.808019 -0.886493 +0.242040 -0.731842]
  [-0.549025 -0.697813 -1.009967 +0.311390]
  [+1.193170 -0.871577 +0.961868 +2.246084]
```

**One entry by hand: position 1, token 5.**

<!-- cli:part10 worked-embedding -->
```
position 1 of the source holds token id 5; row 5 of the embedding table is
  [-0.016726 -0.713397 +0.116020 -0.865896]
line 222 multiplies by sqrt(d_model) = sqrt(4) = 2.000000:
    -0.016726 x 2.000000 = -0.033452
    -0.713397 x 2.000000 = -1.426795
    +0.116020 x 2.000000 = +0.232040
    -0.865896 x 2.000000 = -1.731792
src.emb_scaled[1] in the ledger:
  [-0.033452 -1.426795 +0.232040 -1.731792]
```

<!-- cli:part10 worked-position -->
```
position pos = 1, d_model D = 4
  columns 0 and 1: div = exp(0 x (-ln(10000)/4)) = exp(0 x -2.302585) = exp(-0.000000) = 1.000000
    PE[1][0] = sin(1 x 1.000000) = sin(1.000000) = +0.841471
    PE[1][1] = cos(1 x 1.000000) = cos(1.000000) = +0.540302
  columns 2 and 3: div = exp(2 x (-ln(10000)/4)) = exp(2 x -2.302585) = exp(-4.605170) = 0.010000
    PE[1][2] = sin(1 x 0.010000) = sin(0.010000) = +0.010000
    PE[1][3] = cos(1 x 0.010000) = cos(0.010000) = +0.999950
line 243 adds the position row to the scaled embedding row:
    x0[1][0] = -0.033452 + +0.841471 = +0.808019
    x0[1][1] = -1.426795 + +0.540302 = -0.886493
    x0[1][2] = +0.232040 + +0.010000 = +0.242040
    x0[1][3] = -1.731792 + +0.999950 = -0.731842
```

Use a calculator in radian mode for the sines and cosines. At position 0 the position row is always `[0, 1, 0, 1]`, because $\sin 0 = 0$ and $\cos 0 = 1$.

**Why the scale is there.** Run the model without it. The experiment divides the table by $\sqrt{D}$ before the lookup, so the product on line 222 gives back the unscaled rows. The output layer keeps the original table.

<!-- cli:part10 ablate-scale -->
```
with the sqrt(D) scale   : loss 2.160649
without it (inputs only) : loss 1.967628   src.x0[1] = [+0.824745 -0.173095 +0.126020 +0.134054]
```

The loss changes, so the scale is not decoration: it sets how large the token signal is next to the position signal, whose entries lie between −1 and 1. This run shows that the scale changes the output of an untrained model. It does not show which setting trains better.

**A common mistake.** Adding the position row before scaling, $\sqrt{D}\,(E[t_p] + PE[p])$, doubles the position signal here. For position 1, column 0 that gives $2 \times (-0.016726 + 0.841471) = 1.649490$ instead of $2 \times (-0.016726) + 0.841471 = 0.808019$.

**Check yourself.** Compute `src.x0[3][0]`, the first entry at the padding position. *(Answer: the token id is 0, so take row 0 of the table: $2 \times 0.526025 + \sin 3 \approx 1.052050 + 0.141120 = 1.193170$ (six decimal places), the first number of the last row of `src.x0`.)*

## 10.6 Stage 3: queries, keys and values (entries 7 to 12)

**Lines responsible.** Lines 101 to 103 apply three linear layers and split each result into heads with `_split` (lines 95 to 98). [Part 3](00_transformer_line_by_line_3_multi_head_attention.md) teaches them. Line 158 calls the block with the same tensor three times, which is what "self-attention" means ([Part 4](00_transformer_line_by_line_4_feed_forward_residual_norm_encoder.md)).

**Say it aloud.** "Q is w-q of the query input, split into heads. K is w-k of the key input, split. V is w-v of the value input, split."

**What each name holds.** A *query* is the vector a position uses to ask "which positions matter to me?". A *key* is the vector a position offers to be matched against queries. A *value* is the vector a position hands over when it is selected. Each is a table of shape (4, 4) before the split and (2, 4, 2) after: 2 heads, 4 positions, 2 numbers.

**The mathematics.** $Q = XW^{Q\top} + b^Q$, and the same form for $K$ and $V$ with their own weights (paper §3.2.2). Head $h$ owns columns $h \cdot D_k$ to $(h+1) \cdot D_k - 1$.

**By hand.** The whole attention block is one function. This section uses its first six statements; sections 10.7 and 10.8 use the rest.

<!-- own:part10 multi_head_attention -->
```python
def multi_head_attention(led, tag, W, pre, query, key, value, mask, H):
    """Lines 100-107 (which call lines 95-98 and 56-69). mask[i][j] True = keep."""
    Dk = len(query[0]) // H
    q_proj = led.add(f"{tag}.q_proj", (101, 101), linear(query, W[pre + "w_q.weight"], W[pre + "w_q.bias"]))
    k_proj = led.add(f"{tag}.k_proj", (102, 102), linear(key, W[pre + "w_k.weight"], W[pre + "w_k.bias"]))
    v_proj = led.add(f"{tag}.v_proj", (103, 103), linear(value, W[pre + "w_v.weight"], W[pre + "w_v.bias"]))
    q = led.add(f"{tag}.q", (97, 98), split_heads(q_proj, H))               # (H, Tq, Dk)
    k = led.add(f"{tag}.k", (97, 98), split_heads(k_proj, H))               # (H, Tk, Dk)
    v = led.add(f"{tag}.v", (97, 98), split_heads(v_proj, H))               # (H, Tk, Dk)
    Tq, Tk = len(query), len(key)
    scores = led.add(f"{tag}.scores", (56, 57),
                     [[[dot(q[h][i], k[h][j]) / math.sqrt(Dk) for j in range(Tk)]
                       for i in range(Tq)] for h in range(H)])               # (H, Tq, Tk)
    masked = led.add(f"{tag}.scores_masked", (58, 63),
                     [[[scores[h][i][j] if mask[i][j] else F32_MIN for j in range(Tk)]
                       for i in range(Tq)] for h in range(H)])
    attn = led.add(f"{tag}.attn", (64, 64),
                   [[softmax(masked[h][i]) for i in range(Tq)] for h in range(H)])
    heads_out = led.add(f"{tag}.heads_out", (69, 69),
                        [[[dot(attn[h][i], [v[h][j][c] for j in range(Tk)]) for c in range(Dk)]
                          for i in range(Tq)] for h in range(H)])            # (H, Tq, Dk)
    merged = led.add(f"{tag}.merged", (105, 106), merge_heads(heads_out))    # (Tq, D)
    return led.add(f"{tag}.out", (107, 107), linear(merged, W[pre + "w_o.weight"], W[pre + "w_o.bias"]))
```

<!-- cli:part10 stage-enc-qkv -->
```
enc.self.q_proj   lines 101   shape (4, 4)
  [-0.809145 -0.968097 +0.425299 +0.172204]
  [+0.804180 +0.571209 -0.238279 -1.608390]
  [-0.743115 +0.136478 +1.633746 -0.614511]
  [+1.021622 +1.017452 +0.514606 -2.413992]
enc.self.q   lines 97-98   shape (2, 4, 2)
  head 0:
    [-0.809145 -0.968097]
    [+0.804180 +0.571209]
    [-0.743115 +0.136478]
    [+1.021622 +1.017452]
  head 1:
    [+0.425299 +0.172204]
    [-0.238279 -1.608390]
    [+1.633746 -0.614511]
    [+0.514606 -2.413992]
enc.self.k   lines 97-98   shape (2, 4, 2)
  head 0:
    [-0.703881 +0.038856]
    [+0.443978 +0.093849]
    [-0.791746 +1.170364]
    [+2.732321 +2.072157]
  head 1:
    [-1.598322 +1.144477]
    [-0.271956 -0.038319]
    [+0.405967 +1.370856]
    [+2.370206 -0.063136]
enc.self.v   lines 97-98   shape (2, 4, 2)
  head 0:
    [-0.473715 +0.981330]
    [+0.332600 +0.517921]
    [+0.463006 -0.924251]
    [+1.406210 -1.574124]
  head 1:
    [-0.976763 -1.486455]
    [-1.776720 -1.453435]
    [-0.647665 -0.496757]
    [-0.666303 +1.188936]
```

**One entry by hand.**

<!-- cli:part10 worked-projection -->
```
x = src.x0[0] (the vector at source position 0):
  [+0.381020 +0.544891 -2.245525 -0.041240]
W = row 0 of encoder.layers.0.self_attn.w_q.weight:
  [+0.853368 -0.547926 +0.166037 -0.074743]
b = entry 0 of its bias: -0.465977
enc.self.q_proj[0][0] = W . x + b:
    W[0] x x[0] = +0.853368 x +0.381020 = +0.325151
    W[1] x x[1] = -0.547926 x +0.544891 = -0.298560
    W[2] x x[2] = +0.166037 x -2.245525 = -0.372841
    W[3] x x[3] = -0.074743 x -0.041240 = +0.003082
    sum = +0.325151 - 0.298560 - 0.372841 + 0.003082 = -0.343167
    plus bias: -0.343167 + -0.465977 = -0.809145
ledger enc.self.q_proj[0][0] = -0.809145
split into heads (lines 97-98): head 0 takes columns 0-1, head 1 takes columns 2-3
  q_proj[0]     = [-0.809145 -0.968097 +0.425299 +0.172204]
  q[head 0][0]  = [-0.809145 -0.968097]
  q[head 1][0]  = [+0.425299 +0.172204]
```

**Why three separate projections.** With one shared projection the query and the key of a position would be the same vector $u$. The score of a position with itself would then be $u \cdot u$, its squared length. A squared length is never negative, and no other key of the same length can score higher, because a dot product is largest when the two vectors point the same way. A longer key can still win. A maximal self-score does not imply that most attention goes to that position: ties, score gaps and the number of keys determine the softmax shares. Separate $W^Q$ and $W^K$ let "what I look for" differ from "what I offer".

**A common mistake.** Using column $j$ of the weight matrix instead of row $j$. For entry `[0][0]` that takes `W[0][0], W[1][0], W[2][0], W[3][0]`. PyTorch stores `weight` with shape (out_features, in_features) `[from docs]` ([torch.nn.Linear](https://docs.pytorch.org/docs/stable/generated/torch.nn.Linear.html)), so one output needs one row.

**Check yourself.** Which entries of `enc.self.q_proj[2]` does head 1 receive? *(Answer: columns 2 and 3 of row 2; they appear as `enc.self.q[head 1][2]`.)*

## 10.7 Stage 4: scores, mask, softmax (entries 13 to 15)

**Lines responsible.** Lines 56 and 57 compute the scores, lines 58 to 63 apply the mask, line 64 applies softmax. [Part 2](00_transformer_line_by_line_2_attention_and_masks.md) teaches them.

**Say it aloud.** "Scores equal Q times K-transpose, divided by the square root of d-k. Where the mask is false, put the most negative number. Take softmax along the last axis."

**The mathematics.** For one head, query position $i$ and key position $j$:

$$s_{ij} = \frac{q_i \cdot k_j}{\sqrt{d_k}}, \qquad a_{ij} = \frac{e^{s_{ij}}}{\sum_{j'} e^{s_{ij'}}}.$$

This is the inside of the paper's Equation 1, $\text{Attention}(Q,K,V) = \text{softmax}(QK^\top/\sqrt{d_k})\,V$ (§3.2.1). The score $s_{ij}$ is large when query $i$ and key $j$ point the same way. The weight $a_{ij}$ is the share of position $i$'s attention that goes to position $j$.

<!-- cli:part10 stage-enc-attn -->
```
enc.self.scores   lines 56-57   shape (2, 4, 4)
  head 0:
    [+0.376128 -0.318267 -0.348172 -2.981793]
    [-0.384562 +0.290371 +0.022497 +2.390666]
    [+0.373612 -0.224236 +0.528977 -1.235756]
    [-0.480526 +0.388248 +0.270061 +3.464624]
  head 1:
    [-0.341307 -0.086452 +0.289011 +0.705108]
    [-1.032318 +0.089402 -1.627480 -0.327548]
    [-2.343738 -0.297523 -0.126685 +2.765575]
    [-2.535164 -0.033552 -2.192258 +0.970245]
enc.self.scores_masked   lines 58-63   shape (2, 4, 4)
  head 0:
    [+0.376128 -0.318267 -0.348172     -3.4e38]
    [-0.384562 +0.290371 +0.022497     -3.4e38]
    [+0.373612 -0.224236 +0.528977     -3.4e38]
    [-0.480526 +0.388248 +0.270061     -3.4e38]
  head 1:
    [-0.341307 -0.086452 +0.289011     -3.4e38]
    [-1.032318 +0.089402 -1.627480     -3.4e38]
    [-2.343738 -0.297523 -0.126685     -3.4e38]
    [-2.535164 -0.033552 -2.192258     -3.4e38]
enc.self.attn   lines 64   shape (2, 4, 4)
  head 0:
    [+0.504022 +0.251697 +0.244281 +0.000000]
    [+0.223899 +0.439716 +0.336385 +0.000000]
    [+0.367907 +0.202347 +0.429747 +0.000000]
    [+0.181745 +0.433276 +0.384979 +0.000000]
  head 1:
    [+0.239895 +0.309531 +0.450574 +0.000000]
    [+0.216375 +0.664300 +0.119325 +0.000000]
    [+0.055807 +0.431868 +0.512324 +0.000000]
    [+0.068441 +0.835124 +0.096435 +0.000000]
enc.self.heads_out   lines 69   shape (2, 4, 2)
  head 0:
    [-0.041945 +0.399194]
    [+0.195933 +0.136553]
    [+0.091993 +0.068644]
    [+0.236260 +0.046937]
  head 1:
    [-1.076092 -1.030303]
    [-1.468904 -1.346424]
    [-1.153634 -0.965148]
    [-1.613089 -1.363437]
enc.self.merged   lines 105-106   shape (4, 4)
  [-0.041945 +0.399194 -1.076092 -1.030303]
  [+0.195933 +0.136553 -1.468904 -1.346424]
  [+0.091993 +0.068644 -1.153634 -0.965148]
  [+0.236260 +0.046937 -1.613089 -1.363437]
enc.self.out   lines 107   shape (4, 4)
  [+0.169817 +0.099810 +1.246991 -1.325592]
  [+0.056572 +0.063553 +1.411382 -1.412304]
  [+0.279599 +0.119381 +1.177403 -1.077357]
  [+0.128322 +0.025376 +1.424449 -1.406061]
```

**One row of scores by hand: head 0, query position 0.**

<!-- cli:part10 worked-scores -->
```
enc.self: head 0, query position 0
  q = [-0.809145 -0.968097]
  key position 0: k = [-0.703881 +0.038856]
    q[0] x k[0] = -0.809145 x -0.703881 = +0.569541
    q[1] x k[1] = -0.968097 x +0.038856 = -0.037616
    sum = +0.569541 - 0.037616 = +0.531925
    divide by sqrt(d_k) = sqrt(2) = 1.414214: +0.531925 / 1.414214 = +0.376128
  key position 1: k = [+0.443978 +0.093849]
    q[0] x k[0] = -0.809145 x +0.443978 = -0.359243
    q[1] x k[1] = -0.968097 x +0.093849 = -0.090855
    sum = -0.359243 - 0.090855 = -0.450098
    divide by sqrt(d_k) = sqrt(2) = 1.414214: -0.450098 / 1.414214 = -0.318267
  key position 2: k = [-0.791746 +1.170364]
    q[0] x k[0] = -0.809145 x -0.791746 = +0.640637
    q[1] x k[1] = -0.968097 x +1.170364 = -1.133026
    sum = +0.640637 - 1.133026 = -0.492389
    divide by sqrt(d_k) = sqrt(2) = 1.414214: -0.492389 / 1.414214 = -0.348172
  key position 3: k = [+2.732321 +2.072157]
    q[0] x k[0] = -0.809145 x +2.732321 = -2.210842
    q[1] x k[1] = -0.968097 x +2.072157 = -2.006049
    sum = -2.210842 - 2.006049 = -4.216892
    divide by sqrt(d_k) = sqrt(2) = 1.414214: -4.216892 / 1.414214 = -2.981793
enc.self.scores[head 0][0]        = [+0.376128 -0.318267 -0.348172 -2.981793]
enc.self.scores_masked[head 0][0] = [+0.376128 -0.318267 -0.348172     -3.4e38]
```

Key position 3 is the padding token. Its score is replaced by −3.4e38, which is `torch.finfo(torch.float32).min`, the most negative 32-bit number `[from docs]` ([Type Info](https://docs.pytorch.org/docs/stable/type_info.html): "The smallest representable number (typically -max)").

**The same row through softmax.**

<!-- cli:part10 worked-softmax -->
```
enc.self: head 0, query position 0
  masked scores = [+0.376128 -0.318267 -0.348172     -3.4e38]
  largest score m = +0.376128
    key 0: exp(+0.376128 - (+0.376128)) = exp(+0.000000) = 1.000000
    key 1: exp(-0.318267 - (+0.376128)) = exp(-0.694395) = 0.499376
    key 2: exp(-0.348172 - (+0.376128)) = exp(-0.724300) = 0.484664
    key 3: exp(-3.4e38 - (+0.376128)) = exp(-3.4e38) = 0.000000
  sum of the exponentials = 1.000000 + 0.499376 + 0.484664 + 0.000000 = 1.984040
    weight 0 = 1.000000 / 1.984040 = 0.504022
    weight 1 = 0.499376 / 1.984040 = 0.251697
    weight 2 = 0.484664 / 1.984040 = 0.244281
    weight 3 = 0.000000 / 1.984040 = 0.000000
  the weights add to 1.000000
```

The blocked key gets weight exactly 0, because $e$ raised to a huge negative number is 0 in floating-point arithmetic.

**Why the code does not use −∞.** A comment on lines 61 and 62 gives the reason: a row in which every key is blocked must not produce "not a number". Try both in pure Python. `[run here]`

```python
import math
import sys
sys.path.insert(0, "code/transformer_lbl")
import part10

print("all blocked, finfo.min:", part10.softmax([part10.F32_MIN] * 3))
try:
    print("all blocked, -inf     :", part10.softmax([-math.inf] * 3))
except Exception as err:
    print("all blocked, -inf     :", type(err).__name__, err)
m = -math.inf
print("the step that goes wrong: -inf - (-inf) =", m - m, "; exp of it =", math.exp(m - m))
```

<!-- pyout -->
```
all blocked, finfo.min: [0.1234567890053333, 0.1234567890053333, 0.1234567890053333]
all blocked, -inf     : [nan, nan, nan]
the step that goes wrong: -inf - (-inf) = nan ; exp of it = nan
```

Infinity minus infinity has no value, so the result is `nan`, "not a number". With the finite minimum, every exponent is $e^0 = 1$ and the row becomes uniform.

**A common mistake.** Dividing by $d_k$ instead of $\sqrt{d_k}$. For the first score that gives $0.531925 / 2 \approx 0.26596$ (five decimal places) instead of $0.376128$. If all components of $q$ and $k$ are mutually independent, have mean zero and variance one, their dot product has variance $d_k$. Its standard deviation is then $\sqrt{d_k}$, which motivates the paper's scale (§3.2.1, footnote 4; derived in [Chapter 8](08_math_deep_dive.md)). These assumptions motivate the scale; learned queries and keys need not satisfy them.

**Check yourself.** Row 3 of the attention weights belongs to the padding position as a query. Is it blocked? *(Answer: no. The mask blocks keys, that is columns. The padding position still computes a row of weights; that row never reaches the loss, because nothing reads the encoder's output at position 3 after the cross-attention mask blocks it as a key.)*

## 10.8 Stage 5: weighted sums, merge, output projection (entries 16 to 18)

**Lines responsible.** Line 69 multiplies the weights by the values. Lines 105 and 106 put the heads side by side. Line 107 applies `w_o`. [Part 2](00_transformer_line_by_line_2_attention_and_masks.md) and [Part 3](00_transformer_line_by_line_3_multi_head_attention.md) teach them.

**Say it aloud.** "The output is the attention weights times V. Transpose, make contiguous, view as B by T by D: that is the concatenation. Return w-o of that."

**The mathematics.** For one head, $o_i = \sum_j a_{ij}\, v_j$: the output at position $i$ is a weighted average of the value vectors, with the weights from the softmax. Then $\text{MultiHead} = \text{Concat}(\text{head}_1, \dots, \text{head}_h)\,W^O$ (§3.2.2).

The paper puts input features in the rows of $W^O$. PyTorch stores each output's weights in one row instead: $W^O = \texttt{w_o.weight}^{\top}$. The implementation also adds `w_o.bias`, which the paper's equation omits. Read the code's operation as "concatenated heads times the transpose of w-o's weight, plus w-o's bias".

**One entry by hand.**

<!-- cli:part10 worked-weighted-sum -->
```
enc.self: head 0, query position 0
  weights a = [+0.504022 +0.251697 +0.244281 +0.000000]
  column 0 of the head's values, v[:, 0] = [-0.473715 +0.332600 +0.463006 +1.406210]
    a[0] x v[0] = +0.504022 x -0.473715 = -0.238763
    a[1] x v[1] = +0.251697 x +0.332600 = +0.083714
    a[2] x v[2] = +0.244281 x +0.463006 = +0.113104
    a[3] x v[3] = +0.000000 x +1.406210 = +0.000000
    sum = -0.238763 + 0.083714 + 0.113104 + 0.000000 = -0.041945
  column 1 of the head's values, v[:, 1] = [+0.981330 +0.517921 -0.924251 -1.574124]
    a[0] x v[0] = +0.504022 x +0.981330 = +0.494612
    a[1] x v[1] = +0.251697 x +0.517921 = +0.130359
    a[2] x v[2] = +0.244281 x -0.924251 = -0.225777
    a[3] x v[3] = +0.000000 x -1.574124 = -0.000000
    sum = +0.494612 + 0.130359 - 0.225777 - 0.000000 = +0.399194
enc.self.heads_out[head 0][0] = [-0.041945 +0.399194]
merge (lines 105-106): position 0 gets head 0's numbers, then head 1's
  heads_out[head 0][0] = [-0.041945 +0.399194]
  heads_out[head 1][0] = [-1.076092 -1.030303]
  enc.self.merged[0]        = [-0.041945 +0.399194 -1.076092 -1.030303]
```

<!-- cli:part10 worked-output-projection -->
```
x = enc.self.merged[0]:
  [-0.041945 +0.399194 -1.076092 -1.030303]
W = row 0 of w_o.weight:
  [-0.730566 -0.326772 -0.595621 +0.820096]
enc.self.out[0][0] = W . x + b:
    W[0] x x[0] = -0.730566 x -0.041945 = +0.030643
    W[1] x x[1] = -0.326772 x +0.399194 = -0.130445
    W[2] x x[2] = -0.595621 x -1.076092 = +0.640943
    W[3] x x[3] = +0.820096 x -1.030303 = -0.844947
    sum = +0.030643 - 0.130445 + 0.640943 - 0.844947 = -0.303807
    plus bias: -0.303807 + +0.473623 = +0.169817
enc.self.out[0] in the ledger:
  [+0.169817 +0.099810 +1.246991 -1.325592]
```

**Why `w_o` is there.** After the merge, columns 0 and 1 hold only head 0's result and columns 2 and 3 only head 1's. `w_o` mixes them, so every output column can use both heads.

**Check yourself.** The weights for query 0 in head 0 are 0.504022, 0.251697, 0.244281, 0. Without computing, between which two numbers must `heads_out[head 0][0][0]` lie? *(Answer: between the smallest and the largest of the first three entries of that value column, because a weighted average with positive weights that add to 1 cannot leave the range of its inputs.)*

## 10.9 Stage 6: residual, LayerNorm, feed-forward (entries 19 to 25)

**Lines responsible.** Line 143 adds the sub-layer's output to its input and normalises. Line 123 is the feed-forward network. Lines 158 and 159 apply them in order. [Part 4](00_transformer_line_by_line_4_feed_forward_residual_norm_encoder.md) teaches them.

**Say it aloud.** "Return norm of x plus dropout of sublayer of x." And for line 123: "Return w-2 of dropout of ReLU of w-1 of x."

**The mathematics.** The paper writes each sub-layer as $\text{LayerNorm}(x + \text{Sublayer}(x))$ (§3.1). The addition is a *residual connection* (He, Zhang, Ren and Sun, 2015; [explainer](../paper/explainers/he_resnet_1512.03385.md)): the sub-layer only has to compute a correction to its input. The feed-forward network is $\text{FFN}(x) = \max(0, xW_1 + b_1)W_2 + b_2$ (§3.3, Equation 2). $\max(0, \cdot)$ is the *ReLU*: it replaces every negative number by 0.

**By hand.**

<!-- own:part10 residual_and_norm -->
```python
def residual_and_norm(led, tag, W, pre, x, sublayer_out):
    """Line 143 (post-norm branch): LayerNorm(x + sublayer(x)); dropout is 0 here."""
    res = led.add(f"{tag}.res", (143, 143), add_rows(x, sublayer_out))
    return led.add(f"{tag}.norm", (143, 143), layer_norm(res, W[pre + "norm.weight"], W[pre + "norm.bias"]))
```

<!-- own:part10 feed_forward -->
```python
def feed_forward(led, tag, W, pre, x):
    """Line 123: w_2(relu(w_1(x))); dropout is 0 here."""
    pre_act = led.add(f"{tag}.hidden_pre", (123, 123), linear(x, W[pre + "w_1.weight"], W[pre + "w_1.bias"]))
    hidden = led.add(f"{tag}.hidden", (123, 123), [[max(0.0, v) for v in row] for row in pre_act])
    return led.add(f"{tag}.out", (123, 123), linear(hidden, W[pre + "w_2.weight"], W[pre + "w_2.bias"]))
```

<!-- own:part10 encoder_layer -->
```python
def encoder_layer(led, W, x, src_keep, H):
    """Lines 157-159: self-attention sub-layer, then feed-forward sub-layer."""
    pre = "encoder.layers.0."
    mask = [src_keep for _ in x]                    # every query row may see the same keys
    a = multi_head_attention(led, "enc.self", W, pre + "self_attn.", x, x, x, mask, H)
    x = residual_and_norm(led, "enc.sub1", W, pre + "sub1.", x, a)
    f = feed_forward(led, "enc.ffn", W, pre + "ffn.", x)
    return residual_and_norm(led, "enc.sub2", W, pre + "sub2.", x, f)
```

<!-- cli:part10 stage-enc-sub1 -->
```
enc.sub1.res   lines 143   shape (4, 4)
  [+0.550837 +0.644701 -0.998534 -1.366832]
  [+0.864591 -0.822940 +1.653422 -2.144146]
  [-0.269425 -0.578432 +0.167436 -0.765967]
  [+1.321492 -0.846201 +2.386317 +0.840023]
enc.sub1.norm   lines 143   shape (4, 4)
  [+0.936664 +1.040921 -0.784254 -1.193331]
  [+0.662162 -0.481727 +1.196869 -1.377304]
  [+0.260977 -0.613950 +1.497914 -1.144941]
  [+0.339731 -1.519552 +1.253057 -0.073236]
```

**One row by hand: position 0.**

<!-- cli:part10 worked-residual-norm -->
```
residual (line 143): enc.sub1.res[0] = src.x0[0] + enc.self.out[0]
    +0.381020 + +0.169817 = +0.550837
    +0.544891 + +0.099810 = +0.644701
    -2.245525 + +1.246991 = -0.998534
    -0.041240 + -1.325592 = -1.366832
LayerNorm of that row (line 143, self.norm):
  mean = (+0.550837 +0.644701 -0.998534 -1.366832) / 4 = -1.169829 / 4 = -0.292457
  deviations (entry - mean)   = +0.843294 +0.937158 -0.706077 -1.074375
  squared deviations          = 0.711145 0.878265 0.498544 1.154282
  variance = 3.242236 / 4 = 0.810559
  sqrt(variance + eps) = sqrt(0.810559 + 0.00001) = 0.900316
    out[0] = gamma[0] x +0.843294 / 0.900316 + beta[0] = 1.0 x +0.936664 + 0.0 = +0.936664
    out[1] = gamma[1] x +0.937158 / 0.900316 + beta[1] = 1.0 x +1.040921 + 0.0 = +1.040921
    out[2] = gamma[2] x -0.706077 / 0.900316 + beta[2] = 1.0 x -0.784254 + 0.0 = -0.784254
    out[3] = gamma[3] x -1.074375 / 0.900316 + beta[3] = 1.0 x -1.193331 + 0.0 = -1.193331
enc.sub1.norm[0] in the ledger:
  [+0.936664 +1.040921 -0.784254 -1.193331]
```

In a freshly built model every `gamma` is 1 and every `beta` is 0, so the last step changes nothing yet. Training moves them.

**A common mistake.** Dividing the sum of squares by $n - 1$, as a statistics course teaches for a sample.

<!-- cli:part10 mistake-variance -->
```
divide by n = 4     : out[0] = +0.936664   (ledger +0.936664)
divide by n - 1 = 3 : out[0] = +0.811176   wrong by 0.125488
```

With only 4 numbers per row the error is large. With the paper's 512 it would be small and easy to miss.

**The feed-forward network and the second sub-layer.**

<!-- cli:part10 stage-enc-ffn -->
```
enc.ffn.hidden_pre   lines 123   shape (4, 8)
  [-0.204743 +0.858705 -0.636951 -1.621529 +0.330290 -1.004087 -0.166269 +0.042489]
  [+0.719381 +0.388456 +1.401401 -0.530951 +0.722885 -1.032201 +0.232129 -1.782919]
  [+0.766289 +0.321329 +1.705349 -0.090120 +0.663829 -0.921115 +0.466266 -1.677051]
  [+0.658264 -1.090572 +1.848736 -0.012480 +0.372774 +0.114149 +0.339814 -1.601568]
enc.ffn.hidden   lines 123   shape (4, 8)
  [+0.000000 +0.858705 +0.000000 +0.000000 +0.330290 +0.000000 +0.000000 +0.042489]
  [+0.719381 +0.388456 +1.401401 +0.000000 +0.722885 +0.000000 +0.232129 +0.000000]
  [+0.766289 +0.321329 +1.705349 +0.000000 +0.663829 +0.000000 +0.466266 +0.000000]
  [+0.658264 +0.000000 +1.848736 +0.000000 +0.372774 +0.114149 +0.339814 +0.000000]
enc.ffn.out   lines 123   shape (4, 4)
  [-0.239967 +0.291934 +0.780251 -0.133067]
  [+0.083310 -0.330701 +0.145473 +0.137769]
  [+0.011142 -0.339443 -0.072466 +0.320480]
  [+0.028373 -0.641056 -0.093339 +0.266267]
enc.sub2.res   lines 143   shape (4, 4)
  [+0.696697 +1.332855 -0.004003 -1.326398]
  [+0.745472 -0.812428 +1.342343 -1.239535]
  [+0.272120 -0.953393 +1.425448 -0.824461]
  [+0.368104 -2.160608 +1.159718 +0.193031]
enc.sub2.norm   lines 143   shape (4, 4)
  [+0.528621 +1.172960 -0.181090 -1.520490]
  [+0.690272 -0.769825 +1.249672 -1.170119]
  [+0.304091 -0.971331 +1.504388 -0.837149]
  [+0.385919 -1.655485 +1.024982 +0.244584]
```

<!-- cli:part10 worked-ffn -->
```
x = enc.sub1.norm[0]:
  [+0.936664 +1.040921 -0.784254 -1.193331]
W1 row 0:
  [+0.356606 +0.100112 +0.601647 +0.095054]
enc.ffn.hidden_pre[0][0] = W1[0] . x + b1[0]:
    W1[0] x x[0] = +0.356606 x +0.936664 = +0.334020
    W1[1] x x[1] = +0.100112 x +1.040921 = +0.104209
    W1[2] x x[2] = +0.601647 x -0.784254 = -0.471844
    W1[3] x x[3] = +0.095054 x -1.193331 = -0.113431
    sum = +0.334020 + 0.104209 - 0.471844 - 0.113431 = -0.147046
    plus bias: -0.147046 + -0.057697 = -0.204743
all 8 hidden numbers before ReLU, enc.ffn.hidden_pre[0]:
  [-0.204743 +0.858705 -0.636951 -1.621529 +0.330290 -1.004087 -0.166269 +0.042489]
ReLU: max(0, each number), enc.ffn.hidden[0]:
  [+0.000000 +0.858705 +0.000000 +0.000000 +0.330290 +0.000000 +0.000000 +0.042489]
W2 row 0:
  [-0.562509 -0.170093 +0.384644 -0.288910 +0.594000 -0.486600 -0.593808 -0.318848]
enc.ffn.out[0][0] = W2[0] . hidden + b2[0]:
    W2[0] x h[0] = -0.562509 x +0.000000 = -0.000000
    W2[1] x h[1] = -0.170093 x +0.858705 = -0.146060
    W2[2] x h[2] = +0.384644 x +0.000000 = +0.000000
    W2[3] x h[3] = -0.288910 x +0.000000 = -0.000000
    W2[4] x h[4] = +0.594000 x +0.330290 = +0.196192
    W2[5] x h[5] = -0.486600 x +0.000000 = -0.000000
    W2[6] x h[6] = -0.593808 x +0.000000 = -0.000000
    W2[7] x h[7] = -0.318848 x +0.042489 = -0.013548
    sum = -0.000000 - 0.146060 + 0.000000 - 0.000000 + 0.196192 - 0.000000 - 0.000000 - 0.013548 = +0.036584
    plus bias: +0.036584 + -0.276551 = -0.239967
```

`enc.sub2.norm` is the encoder's output. The code calls it `memory` (line 311). It has one row of 4 numbers per source position. The decoder reads it in section 10.12 and nowhere else.

**Check yourself.** How many of the 8 hidden numbers at position 0 did the ReLU set to zero? *(Answer: 5. Count the negative entries of `enc.ffn.hidden_pre[0]` in the transcript: −0.204743, −0.636951, −1.621529, −1.004087 and −0.166269, in columns 0, 2, 3, 5 and 6. Each becomes +0.000000 in `enc.ffn.hidden[0]`. The three positive entries, in columns 1, 4 and 7, pass through unchanged.)*

## 10.10 Stage 7: the decoder's input (entries 26 to 29)

**Lines responsible.** Line 304 applies `tgt_embed` and `pos_enc` to the decoder input; the lines inside are the same 222 and 243 as in section 10.5.

**Say it aloud.** "Decode: the decoder, applied to the position-encoded embedding of the target, with memory and both masks."

The by-hand code is the same function, `embed_and_position`, called with the tag `"tgt"`. The table is the same table.

<!-- cli:part10 stage-tgt-input -->
```
tgt.emb_rows   lines 222   shape (3, 4)
  [+0.807825 +0.171187 +0.004089 +0.154663]
  [+0.867191 +0.333451 -0.520674 -0.700902]
  [+0.465669 -0.203374 -0.454620 +0.279834]
tgt.emb_scaled   lines 222   shape (3, 4)
  [+1.615650 +0.342373 +0.008177 +0.309326]
  [+1.734382 +0.666901 -1.041347 -1.401804]
  [+0.931339 -0.406748 -0.909239 +0.559668]
tgt.pe   lines 232-240   shape (3, 4)
  [+0.000000 +1.000000 +0.000000 +1.000000]
  [+0.841471 +0.540302 +0.010000 +0.999950]
  [+0.909297 -0.416147 +0.019999 +0.999800]
tgt.x0   lines 243   shape (3, 4)
  [+1.615650 +1.342373 +0.008177 +1.309326]
  [+2.575853 +1.207204 -1.031347 -0.401854]
  [+1.840636 -0.822895 -0.889240 +1.559468]
```

Compare `tgt.pe` with `src.pe` in section 10.5: the rows are identical for equal positions. Position signals depend on the position only.

**Check yourself.** Why does `tgt.emb_rows[0]` equal row 1 of the table? *(Answer: `tgt_in[0]` is 1, the beginning mark.)*

## 10.11 Stage 8: masked self-attention in the decoder (entries 30 to 43)

**Lines responsible.** Line 191 calls the decoder's `self_attn` with the target mask, inside the first residual wrapper. [Part 5](00_transformer_line_by_line_5_decoder_and_full_model.md) teaches it. The arithmetic inside is lines 101 to 107, 56 to 69 and 143 again, with different weights.

**Say it aloud.** "x is sub-1 of x and a function that calls self-attention with y three times and the target mask."

<!-- own:part10 decoder_layer -->
```python
def decoder_layer(led, W, x, memory, src_keep, tgt_mask, H):
    """Lines 189-195: masked self-attention, cross-attention, feed-forward."""
    pre = "decoder.layers.0."
    a = multi_head_attention(led, "dec.self", W, pre + "self_attn.", x, x, x, tgt_mask, H)
    x = residual_and_norm(led, "dec.sub1", W, pre + "sub1.", x, a)
    cross_mask = [src_keep for _ in x]
    c = multi_head_attention(led, "dec.cross", W, pre + "cross_attn.", x, memory, memory, cross_mask, H)
    x = residual_and_norm(led, "dec.sub2", W, pre + "sub2.", x, c)
    f = feed_forward(led, "dec.ffn", W, pre + "ffn.", x)
    return residual_and_norm(led, "dec.sub3", W, pre + "sub3.", x, f)
```

<!-- cli:part10 stage-dec-self -->
```
dec.self.scores   lines 56-57   shape (2, 3, 3)
  head 0:
    [-0.070735 +0.040584 +0.529533]
    [+0.051234 +0.379600 +1.612015]
    [-0.492435 -0.152641 +1.563168]
  head 1:
    [-0.640331 -0.550628 -1.625884]
    [-1.802125 -2.532668 -4.268704]
    [+0.624530 +1.462051 +1.296755]
dec.self.scores_masked   lines 58-63   shape (2, 3, 3)
  head 0:
    [-0.070735     -3.4e38     -3.4e38]
    [+0.051234 +0.379600     -3.4e38]
    [-0.492435 -0.152641 +1.563168]
  head 1:
    [-0.640331     -3.4e38     -3.4e38]
    [-1.802125 -2.532668     -3.4e38]
    [+0.624530 +1.462051 +1.296755]
dec.self.attn   lines 64   shape (2, 3, 3)
  head 0:
    [+1.000000 +0.000000 +0.000000]
    [+0.418638 +0.581362 +0.000000]
    [+0.097884 +0.137493 +0.764623]
  head 1:
    [+1.000000 +0.000000 +0.000000]
    [+0.674925 +0.325075 +0.000000]
    [+0.189781 +0.438515 +0.371704]
dec.self.out   lines 107   shape (3, 4)
  [-2.035022 -0.544464 +0.462174 +1.346395]
  [-2.024534 -0.891056 +1.402037 +2.149731]
  [-2.066080 -1.967935 +1.707818 +2.098428]
dec.sub1.res   lines 143   shape (3, 4)
  [-0.419372 +0.797909 +0.470351 +2.655721]
  [+0.551318 +0.316147 +0.370690 +1.747877]
  [-0.225443 -2.790830 +0.818578 +3.657896]
dec.sub1.norm   lines 143   shape (3, 4)
  [-1.156893 -0.069870 -0.362377 +1.589141]
  [-0.333850 -0.736082 -0.642793 +1.712725]
  [-0.255550 -1.365785 +0.196275 +1.425060]
```

Read the masked scores. Row 0 keeps one score, row 1 keeps two, row 2 keeps three. That triangle is the target mask of section 10.4. Row 0 of the weights is `[1, 0, 0]` in both heads: the first position can look only at itself, so its weight is $e^0/e^0 = 1$ whatever the score.

**One row by hand: head 0, query position 1.**

<!-- cli:part10 worked-dec-self-scores -->
```
dec.self: head 0, query position 1
  q = [+1.599062 +1.786594]
  key position 0: k = [-0.208908 +0.227535]
    q[0] x k[0] = +1.599062 x -0.208908 = -0.334057
    q[1] x k[1] = +1.786594 x +0.227535 = +0.406513
    sum = -0.334057 + 0.406513 = +0.072456
    divide by sqrt(d_k) = sqrt(2) = 1.414214: +0.072456 / 1.414214 = +0.051234
  key position 1: k = [+0.039340 +0.265270]
    q[0] x k[0] = +1.599062 x +0.039340 = +0.062907
    q[1] x k[1] = +1.786594 x +0.265270 = +0.473929
    sum = +0.062907 + 0.473929 = +0.536836
    divide by sqrt(d_k) = sqrt(2) = 1.414214: +0.536836 / 1.414214 = +0.379600
  key position 2: k = [+1.171050 +0.227893]
    q[0] x k[0] = +1.599062 x +1.171050 = +1.872582
    q[1] x k[1] = +1.786594 x +0.227893 = +0.407152
    sum = +1.872582 + 0.407152 = +2.279734
    divide by sqrt(d_k) = sqrt(2) = 1.414214: +2.279734 / 1.414214 = +1.612015
dec.self.scores[head 0][1]        = [+0.051234 +0.379600 +1.612015]
dec.self.scores_masked[head 0][1] = [+0.051234 +0.379600     -3.4e38]
```

<!-- cli:part10 worked-dec-self-softmax -->
```
dec.self: head 0, query position 1
  masked scores = [+0.051234 +0.379600     -3.4e38]
  largest score m = +0.379600
    key 0: exp(+0.051234 - (+0.379600)) = exp(-0.328366) = 0.720099
    key 1: exp(+0.379600 - (+0.379600)) = exp(+0.000000) = 1.000000
    key 2: exp(-3.4e38 - (+0.379600)) = exp(-3.4e38) = 0.000000
  sum of the exponentials = 0.720099 + 1.000000 + 0.000000 = 1.720099
    weight 0 = 0.720099 / 1.720099 = 0.418638
    weight 1 = 1.000000 / 1.720099 = 0.581362
    weight 2 = 0.000000 / 1.720099 = 0.000000
  the weights add to 1.000000
```

**Why it is there.** Remove the mask and position 1 would put weight on position 2, the token it must predict next. Training would then teach the model to copy, and at generation time, when no future token exists, it would fail. This is the paper's "auto-regressive property" (§3.2.3).

**Check yourself.** In the unmasked scores, head 0 gives query 0 its largest score for key 2. What weight does key 2 receive after masking? *(Answer: 0. The mask is applied before the softmax, so a large blocked score has no effect.)*

## 10.12 Stage 9: cross-attention (entries 44 to 57)

**Lines responsible.** Line 193: queries come from the decoder, keys and values come from `memory`, and the mask is the source mask. [Part 5](00_transformer_line_by_line_5_decoder_and_full_model.md) teaches it.

**Say it aloud.** "x is sub-2 of x and a function that calls cross-attention with y as the query, memory as the key, memory as the value, and the source mask."

**What changes.** Only the inputs. The query table has T = 3 rows. The key and value tables have S = 4 rows. So the score table is 3 by 4: one row per decoder position, one column per source position. This is the only place where information moves from the source sentence to the output.

<!-- cli:part10 stage-dec-cross -->
```
dec.cross.q   lines 97-98   shape (2, 3, 2)
  head 0:
    [-1.714703 +0.386725]
    [-2.092227 +0.685474]
    [-1.916289 +0.265227]
  head 1:
    [-0.314800 -0.398162]
    [-0.262926 -1.115546]
    [-0.660145 -1.685858]
dec.cross.k   lines 97-98   shape (2, 4, 2)
  head 0:
    [+0.008011 -1.155832]
    [-1.821746 +0.069654]
    [-1.916061 +0.274266]
    [-1.039115 +1.617057]
  head 1:
    [+0.891236 +1.909366]
    [+1.416147 +1.685319]
    [+1.543469 +1.364106]
    [+0.705377 +0.239777]
dec.cross.scores   lines 56-57   shape (2, 3, 4)
  head 0:
    [-0.325783 +2.227875 +2.398181 +1.702099]
    [-0.572088 +2.728904 +2.967611 +2.321089]
    [-0.227625 +2.481568 +2.647739 +1.711293]
  head 1:
    [-0.735956 -0.789720 -0.727626 -0.224523]
    [-1.671823 -1.592682 -1.362977 -0.320280]
    [-2.692142 -2.670085 -2.346606 -0.615099]
dec.cross.scores_masked   lines 58-63   shape (2, 3, 4)
  head 0:
    [-0.325783 +2.227875 +2.398181     -3.4e38]
    [-0.572088 +2.728904 +2.967611     -3.4e38]
    [-0.227625 +2.481568 +2.647739     -3.4e38]
  head 1:
    [-0.735956 -0.789720 -0.727626     -3.4e38]
    [-1.671823 -1.592682 -1.362977     -3.4e38]
    [-2.692142 -2.670085 -2.346606     -3.4e38]
dec.cross.attn   lines 64   shape (2, 3, 4)
  head 0:
    [+0.034371 +0.441801 +0.523829 +0.000000]
    [+0.015975 +0.433566 +0.550458 +0.000000]
    [+0.029630 +0.444965 +0.525404 +0.000000]
  head 1:
    [+0.338293 +0.320585 +0.341122 +0.000000]
    [+0.290342 +0.314254 +0.395403 +0.000000]
    [+0.291117 +0.297609 +0.411274 +0.000000]
dec.cross.heads_out   lines 69   shape (2, 3, 2)
  head 0:
    [+2.652146 -0.488171]
    [+2.682835 -0.500632]
    [+2.661567 -0.492600]
  head 1:
    [+0.250464 -0.221420]
    [+0.244321 -0.228266]
    [+0.242963 -0.227407]
dec.cross.merged   lines 105-106   shape (3, 4)
  [+2.652146 -0.488171 +0.250464 -0.221420]
  [+2.682835 -0.500632 +0.244321 -0.228266]
  [+2.661567 -0.492600 +0.242963 -0.227407]
dec.cross.out   lines 107   shape (3, 4)
  [+2.477689 -0.768089 +1.867868 +0.339324]
  [+2.504425 -0.775707 +1.884223 +0.327842]
  [+2.488922 -0.768687 +1.871597 +0.332442]
dec.sub2.res   lines 143   shape (3, 4)
  [+1.320796 -0.837960 +1.505491 +1.928465]
  [+2.170575 -1.511789 +1.241429 +2.040567]
  [+2.233372 -2.134471 +2.067872 +1.757502]
dec.sub2.norm   lines 143   shape (3, 4)
  [+0.318650 -1.695083 +0.490937 +0.885496]
  [+0.798296 -1.681599 +0.172561 +0.710742]
  [+0.693085 -1.724290 +0.601489 +0.429716]
```

**One row by hand: head 0, decoder position 0.**

<!-- cli:part10 worked-cross-scores -->
```
dec.cross: head 0, query position 0
  q = [-1.714703 +0.386725]
  key position 0: k = [+0.008011 -1.155832]
    q[0] x k[0] = -1.714703 x +0.008011 = -0.013737
    q[1] x k[1] = +0.386725 x -1.155832 = -0.446989
    sum = -0.013737 - 0.446989 = -0.460727
    divide by sqrt(d_k) = sqrt(2) = 1.414214: -0.460727 / 1.414214 = -0.325783
  key position 1: k = [-1.821746 +0.069654]
    q[0] x k[0] = -1.714703 x -1.821746 = +3.123754
    q[1] x k[1] = +0.386725 x +0.069654 = +0.026937
    sum = +3.123754 + 0.026937 = +3.150691
    divide by sqrt(d_k) = sqrt(2) = 1.414214: +3.150691 / 1.414214 = +2.227875
  key position 2: k = [-1.916061 +0.274266]
    q[0] x k[0] = -1.714703 x -1.916061 = +3.285475
    q[1] x k[1] = +0.386725 x +0.274266 = +0.106066
    sum = +3.285475 + 0.106066 = +3.391540
    divide by sqrt(d_k) = sqrt(2) = 1.414214: +3.391540 / 1.414214 = +2.398181
  key position 3: k = [-1.039115 +1.617057]
    q[0] x k[0] = -1.714703 x -1.039115 = +1.781774
    q[1] x k[1] = +0.386725 x +1.617057 = +0.625357
    sum = +1.781774 + 0.625357 = +2.407131
    divide by sqrt(d_k) = sqrt(2) = 1.414214: +2.407131 / 1.414214 = +1.702099
dec.cross.scores[head 0][0]        = [-0.325783 +2.227875 +2.398181 +1.702099]
dec.cross.scores_masked[head 0][0] = [-0.325783 +2.227875 +2.398181     -3.4e38]
```

<!-- cli:part10 worked-cross-softmax -->
```
dec.cross: head 0, query position 0
  masked scores = [-0.325783 +2.227875 +2.398181     -3.4e38]
  largest score m = +2.398181
    key 0: exp(-0.325783 - (+2.398181)) = exp(-2.723964) = 0.065614
    key 1: exp(+2.227875 - (+2.398181)) = exp(-0.170306) = 0.843406
    key 2: exp(+2.398181 - (+2.398181)) = exp(+0.000000) = 1.000000
    key 3: exp(-3.4e38 - (+2.398181)) = exp(-3.4e38) = 0.000000
  sum of the exponentials = 0.065614 + 0.843406 + 1.000000 + 0.000000 = 1.909021
    weight 0 = 0.065614 / 1.909021 = 0.034371
    weight 1 = 0.843406 / 1.909021 = 0.441801
    weight 2 = 1.000000 / 1.909021 = 0.523829
    weight 3 = 0.000000 / 1.909021 = 0.000000
  the weights add to 1.000000
```

<!-- cli:part10 worked-cross-weighted-sum -->
```
dec.cross: head 0, query position 0
  weights a = [+0.034371 +0.441801 +0.523829 +0.000000]
  column 0 of the head's values, v[:, 0] = [+0.791056 +2.873633 +2.587457 +1.695712]
    a[0] x v[0] = +0.034371 x +0.791056 = +0.027189
    a[1] x v[1] = +0.441801 x +2.873633 = +1.269573
    a[2] x v[2] = +0.523829 x +2.587457 = +1.355385
    a[3] x v[3] = +0.000000 x +1.695712 = +0.000000
    sum = +0.027189 + 1.269573 + 1.355385 + 0.000000 = +2.652146
  column 1 of the head's values, v[:, 1] = [+0.367454 -0.643658 -0.413173 -0.829567]
    a[0] x v[0] = +0.034371 x +0.367454 = +0.012630
    a[1] x v[1] = +0.441801 x -0.643658 = -0.284369
    a[2] x v[2] = +0.523829 x -0.413173 = -0.216432
    a[3] x v[3] = +0.000000 x -0.829567 = -0.000000
    sum = +0.012630 - 0.284369 - 0.216432 - 0.000000 = -0.488171
dec.cross.heads_out[head 0][0] = [+2.652146 -0.488171]
merge (lines 105-106): position 0 gets head 0's numbers, then head 1's
  heads_out[head 0][0] = [+2.652146 -0.488171]
  heads_out[head 1][0] = [+0.250464 -0.221420]
  dec.cross.merged[0]        = [+2.652146 -0.488171 +0.250464 -0.221420]
```

Column 3 of every weight row is 0: no decoder position reads the padding position of the source. Section 10.16 picks its weight from the last step of this block, the output projection that turns `dec.cross.merged` into `dec.cross.out`.

**The decoder's feed-forward sub-layer** (line 195) repeats section 10.9 with the decoder's weights:

<!-- cli:part10 stage-dec-ffn -->
```
dec.ffn.hidden   lines 123   shape (3, 8)
  [+0.000000 +1.243380 +0.000000 +0.431941 +0.000000 +0.004501 +0.478975 +1.017645]
  [+0.153800 +1.237996 +0.000000 +0.677910 +0.000000 +0.000000 +0.647967 +1.101025]
  [+0.063436 +1.202891 +0.000000 +0.835116 +0.000000 +0.180565 +0.317325 +0.949080]
dec.ffn.out   lines 123   shape (3, 4)
  [+1.718101 +0.081770 -0.898338 -0.304392]
  [+1.857637 +0.208900 -1.039674 -0.267745]
  [+1.683190 +0.201825 -1.046606 -0.351896]
dec.sub3.res   lines 143   shape (3, 4)
  [+2.036751 -1.613313 -0.407400 +0.581104]
  [+2.655933 -1.472698 -0.867112 +0.442997]
  [+2.376275 -1.522465 -0.445117 +0.077820]
dec.sub3.norm   lines 143   shape (3, 4)
  [+1.410198 -1.316905 -0.415921 +0.322628]
  [+1.557637 -1.050031 -0.667539 +0.159933]
  [+1.583463 -1.154665 -0.398031 -0.030767]
```

**Check yourself.** The decoder has 3 positions and the source has 4. How many multiplications does one head need for the cross-attention scores? *(Answer: $3 \times 4$ scores, each a dot product of $D_k = 2$ entries: 24.)*

## 10.13 Stage 10: the logits (entry 63)

**Lines responsible.** Line 312 applies `self.generator`, a linear layer without bias (line 279) whose weight is the embedding table (line 287). [Part 5](00_transformer_line_by_line_5_decoder_and_full_model.md) teaches it.

**Say it aloud.** "Return the generator of the decoder's output."

**The mathematics.** A *logit* is an unnormalised score for one vocabulary entry. For decoder position $t$ and token $w$: $z_{t,w} = E[w] \cdot y_t$, the dot product of the token's embedding row with the decoder's final vector. A token scores high when its embedding points the same way as the vector the decoder produced. The paper describes the sharing in §3.4.

<!-- cli:part10 stage-logits -->
```
logits   lines 312   shape (3, 8)
  [+0.671119 +0.961955 -0.169044 +0.867339 -0.739656 +0.588272 +0.774217 +1.203879]
  [+0.545836 +1.100553 +0.068347 +1.201909 -0.699168 +0.507102 +1.236107 +1.287124]
  [+0.559942 +1.075112 +0.013341 +1.027328 -0.776415 +0.777711 +1.216950 +1.144542]
```

<!-- cli:part10 worked-logit -->
```
x = dec.sub3.norm[0] (the decoder's final vector at target position 0):
  [+1.410198 -1.316905 -0.415921 +0.322628]
E = row 6 of the tied embedding table (generator.weight[6]):
  [+0.867191 +0.333451 -0.520674 -0.700902]
logits[0][6] = E . x (no bias):
    E[0] x x[0] = +0.867191 x +1.410198 = +1.222911
    E[1] x x[1] = +0.333451 x -1.316905 = -0.439123
    E[2] x x[2] = -0.520674 x -0.415921 = +0.216559
    E[3] x x[3] = -0.700902 x +0.322628 = -0.226131
    sum = +1.222911 - 0.439123 + 0.216559 - 0.226131 = +0.774217
logits[0] in the ledger (one number per vocabulary entry 0..7):
  [+0.671119 +0.961955 -0.169044 +0.867339 -0.739656 +0.588272 +0.774217 +1.203879]
```

Column 0 is the padding token. It receives a logit like any other token, because row 0 of the table is not zero (section 10.5). Nothing in the forward pass forbids the model to predict padding. Training pushes its probability down, because padding is never the correct token at a scored position. It does not push it to zero: look at column 0 of `loss.true_dist` in section 10.14. The smoothed target gives the padding token the same small share, $0.1/7 \approx 0.014286$ (six decimal places), as every other wrong token, because lines 345 and 346 fill every column without an exception for padding.

**Check yourself.** Which token would greedy decoding choose at position 0? *(Answer: token 7. Read row 0 of the transcript and find the largest number: +1.203879, in column 7. Columns count from 0, and the column number is the token id. The correct token is 6, whose logit is +0.774217. An untrained model has no reason to choose it.)*

## 10.14 Stage 11: log-softmax and the label-smoothed loss (entries 64 to 67)

**Lines responsible.** Lines 341 to 349, `label_smoothed_loss`. [Part 6](00_transformer_line_by_line_6_loss_schedule_training_step.md) teaches them.

**Say it aloud.** "Log-p is the log-softmax of the logits. The true distribution is epsilon over V minus 1 everywhere, with 1 minus epsilon scattered at the target. The loss is minus the sum of true-dist times log-p. Keep the positions whose target is not padding. Return their mean."

**The mathematics.** With smoothing $\epsilon = 0.1$ (paper §5.4, "label smoothing of value $\epsilon_{ls} = 0.1$"), the target distribution for a position whose correct token is $c$ is $p_w = 1 - \epsilon$ for $w = c$ and $p_w = \epsilon/(V-1)$ otherwise. The loss at that position is the cross-entropy $-\sum_w p_w \log \hat p_w$, where $\log \hat p_w = z_w - \log\sum_{w'} e^{z_{w'}}$ is the log-softmax. The final loss is the mean over positions that are not padding.

**By hand.**

<!-- own:part10 smoothed_loss -->
```python
def smoothed_loss(led, logits, target, eps=0.1, pad=0):
    """Lines 341-349: log-softmax, smoothed targets, per-position loss, mean over kept."""
    V = len(logits[0])
    logp = led.add("loss.logp", (342, 342), [log_softmax(row) for row in logits])
    true_dist = led.add("loss.true_dist", (345, 346),
                        [[1.0 - eps if j == t else eps / (V - 1) for j in range(V)] for t in target])
    per_pos = led.add("loss.per_position", (347, 347),
                      [-sum(p * lp for p, lp in zip(true_dist[i], logp[i])) for i in range(len(target))])
    kept = [per_pos[i] for i in range(len(target)) if target[i] != pad]
    return led.add("loss", (348, 349), sum(kept) / len(kept))
```

<!-- cli:part10 stage-loss -->
```
loss.logp   lines 342   shape (3, 8)
  [-2.074762 -1.783927 -2.914926 -1.878542 -3.485537 -2.157609 -1.971664 -1.542002]
  [-2.363853 -1.809136 -2.841341 -1.707780 -3.608857 -2.402587 -1.673582 -1.622565]
  [-2.310358 -1.795189 -2.856960 -1.842973 -3.646716 -2.092590 -1.653351 -1.725759]
loss.true_dist   lines 345-346   shape (3, 8)
  [+0.014286 +0.014286 +0.014286 +0.014286 +0.014286 +0.014286 +0.900000 +0.014286]
  [+0.014286 +0.014286 +0.014286 +0.014286 +0.014286 +0.014286 +0.014286 +0.900000]
  [+0.014286 +0.014286 +0.900000 +0.014286 +0.014286 +0.014286 +0.014286 +0.014286]
loss.per_position   lines 347   shape (3,)
  [+2.000745 +1.694696 +2.786506]
loss   lines 348-349   shape ()
  +2.160649
```

**One position by hand.**

<!-- cli:part10 worked-loss -->
```
target position 0: the correct next token is id 6
  logits z = [+0.671119 +0.961955 -0.169044 +0.867339 -0.739656 +0.588272 +0.774217 +1.203879]
  largest logit m = +1.203879
    exp(z[0] - m) = exp(-0.532760) = 0.586983
    exp(z[1] - m) = exp(-0.241924) = 0.785116
    exp(z[2] - m) = exp(-1.372923) = 0.253365
    exp(z[3] - m) = exp(-0.336540) = 0.714237
    exp(z[4] - m) = exp(-1.943535) = 0.143197
    exp(z[5] - m) = exp(-0.615607) = 0.540313
    exp(z[6] - m) = exp(-0.429662) = 0.650729
    exp(z[7] - m) = exp(+0.000000) = 1.000000
  sum = 4.673940;  ln(sum) = 1.542002;  m + ln(sum) = +1.203879 + 1.542002 = +2.745881
    logp[0] = +0.671119 - (+2.745881) = -2.074762
    logp[1] = +0.961955 - (+2.745881) = -1.783927
    logp[2] = -0.169044 - (+2.745881) = -2.914926
    logp[3] = +0.867339 - (+2.745881) = -1.878542
    logp[4] = -0.739656 - (+2.745881) = -3.485537
    logp[5] = +0.588272 - (+2.745881) = -2.157609
    logp[6] = +0.774217 - (+2.745881) = -1.971664
    logp[7] = +1.203879 - (+2.745881) = -1.542002
  smoothed target (lines 345-346): 0.9 at token 6, 0.1 / 7 = 0.014286 elsewhere
    0.014286 x -2.074762 = -0.029639
    0.014286 x -1.783927 = -0.025485
    0.014286 x -2.914926 = -0.041642
    0.014286 x -1.878542 = -0.026836
    0.014286 x -3.485537 = -0.049793
    0.014286 x -2.157609 = -0.030823
    0.900000 x -1.971664 = -1.774498
    0.014286 x -1.542002 = -0.022029
  loss at position 0 = -(sum of those 8 products) = -(-2.000745) = 2.000745
  all positions: 2.000745 1.694696 2.786506
  no target is padding, so all 3 are kept (line 348)
  mean (line 349) = (2.000745 + 1.694696 + 2.786506) / 3 = 2.160649
```

The loss of this untrained model is 2.160649. For comparison, a model that gave all 8 tokens equal probability would have $\log\hat p_w = -\ln 8 \approx -2.079442$ (six decimal places) for every token and therefore a loss of 2.079442 at every position, because the target probabilities add to 1.

**A common mistake.** Spreading $\epsilon$ over all $V$ tokens, the target included. Every token then receives $0.1/8 = 0.0125$, and the correct token receives $0.9 + 0.0125 = 0.9125$. That is what PyTorch's built-in option `F.cross_entropy(..., label_smoothing=0.1)` does, as the docstring on lines 339 and 340 notes. It is a different convention, not an error in PyTorch; the mistake is to mix the two and then compare losses. On this example the built-in convention gives 2.159367 where this function gives 2.160649. `[run here]` with `OMP_NUM_THREADS=4 .venv/bin/python code/transformer_lbl/part10.py builtin-smoothing`:

<!-- cli:part10 builtin-smoothing -->
```
targets [6, 7, 2], V = 8, eps = 0.1, float64 copy of the model
this file  (0.1/(V-1) = 0.014286 to each wrong token, 0.9 to the target): loss 2.160649
F.cross_entropy(label_smoothing=0.1) (0.1/V = 0.012500 to every token): loss 2.159367
difference 0.001282
```

The two differ in the third decimal, which is enough to fail a comparison at $10^{-6}$. [Part 6](00_transformer_line_by_line_6_loss_schedule_training_step.md) compares the conventions in full.

**Check yourself.** Why can label smoothing never give a loss of 0? *(Answer: every token has a positive target probability, so the loss is smallest when the prediction equals the smoothed target. That minimum is the entropy of the target, $-0.9\ln 0.9 - 7 \times \tfrac{0.1}{7}\ln\tfrac{0.1}{7}$. Keep the fractions inside the logarithms until the final rounding: $-0.9\ln 0.9 \approx 0.094824$ and $-0.1\ln(0.1/7) \approx 0.424850$. The exact entropy rounds to 0.519674 at six decimal places. No prediction can score below that exact entropy at a position of this 8-token model.)*

## 10.15 Proof that nothing is hidden

The claim so far is "these 67 tables are what the real model computes". This section tests it.

**How the real values are captured.** A *forward hook* is a function that PyTorch calls each time a module finishes its `forward` `[from docs]` ([torch.nn.Module.register_forward_hook](https://docs.pytorch.org/docs/stable/generated/torch.nn.Module.html): "The hook will be called every time after forward() has computed an output"). The hook receives the module, its inputs and its output. A three-number example: `[run here]`

```python
import torch

torch.manual_seed(0)
layer = torch.nn.Linear(3, 2)
seen = {}
handle = layer.register_forward_hook(
    lambda module, args, output: seen.update(inp=args[0], out=output))
y = layer(torch.tensor([1.0, 2.0, 3.0]))
handle.remove()
print("input the hook saw :", seen["inp"].tolist())
print("output the hook saw:", [round(v, 6) for v in seen["out"].tolist()])
print("same as the returned value?", torch.equal(y, seen["out"]))
```

<!-- pyout -->
```
input the hook saw : [1.0, 2.0, 3.0]
output the hook saw: [-0.821886, 0.052605]
same as the returned value? True
```

Hooks see module inputs and outputs. Four kinds of value are local variables inside a function and never pass through a module: the scores before masking, the scores after masking, the per-head outputs, and the pieces of the loss. For those, `capture_real` uses Python's line tracer, `sys.settrace` `[from docs]` ([sys.settrace](https://docs.python.org/3/library/sys.html#sys.settrace)), which calls a function before each line runs and lets it read the local variables. A small example: `[run here]`

```python
import sys

def double_then_add(x):
    y = x * 2
    y = y + 1
    return y

seen = []

def tracer(frame, event, arg):
    if frame.f_code is not double_then_add.__code__:
        return None
    def local(frame, event, arg):
        if event == "line":
            seen.append((frame.f_lineno - double_then_add.__code__.co_firstlineno, dict(frame.f_locals)))
        return local
    return local

sys.settrace(tracer)
double_then_add(5)
sys.settrace(None)
for offset, local_values in seen:
    print("before line", offset, "of the function:", local_values)
```

<!-- pyout -->
```
before line 1 of the function: {'x': 5}
before line 2 of the function: {'x': 5, 'y': 10}
before line 3 of the function: {'x': 5, 'y': 11}
```

The name `y` holds 10 after the first statement and 11 after the second. The tracer sees both, although the function rebinds the name. `capture_real` reads `scores` the same way: once before line 58 (before masking) and once before line 64 (after masking).

<!-- own:part10 compare -->
```python
def compare(led, real):
    """[(name, max |by hand - real|)] for every ledger entry; missing names raise."""
    import torch
    rows = []
    for e in led.entries:
        r = real[e["name"]]
        mine = torch.tensor(e["values"], dtype=torch.float64)
        assert tuple(mine.shape) == tuple(r.shape), (e["name"], mine.shape, r.shape)
        rows.append((e["name"], float((mine - r.to(torch.float64)).abs().max())))
    return rows
```

**The result.** `[run here]` with `OMP_NUM_THREADS=4 .venv/bin/python code/transformer_lbl/part10.py check`

<!-- cli:part10 check -->
```
name                     max |by hand - real model|
src_mask                 0.0e+00
tgt_mask                 0.0e+00
src.emb_rows             0.0e+00
src.emb_scaled           0.0e+00
src.pe                   3.0e-08
src.x0                   7.0e-08
enc.self.q_proj          1.2e-07
enc.self.k_proj          2.5e-07
enc.self.v_proj          9.1e-08
enc.self.q               1.2e-07
enc.self.k               2.5e-07
enc.self.v               9.1e-08
enc.self.scores          4.7e-07
enc.self.scores_masked   3.0e-07
enc.self.attn            8.5e-08
enc.self.heads_out       1.3e-07
enc.self.merged          1.3e-07
enc.self.out             2.0e-07
enc.sub1.res             2.2e-07
enc.sub1.norm            3.8e-07
enc.ffn.hidden_pre       4.4e-07
enc.ffn.hidden           4.4e-07
enc.ffn.out              3.4e-07
enc.sub2.res             7.2e-07
enc.sub2.norm            4.8e-07
tgt.emb_rows             0.0e+00
tgt.emb_scaled           0.0e+00
tgt.pe                   3.0e-08
tgt.x0                   9.1e-08
dec.self.q_proj          1.6e-07
dec.self.k_proj          1.4e-07
dec.self.v_proj          2.7e-07
dec.self.q               1.6e-07
dec.self.k               1.4e-07
dec.self.v               2.7e-07
dec.self.scores          4.2e-07
dec.self.scores_masked   4.2e-07
dec.self.attn            1.0e-07
dec.self.heads_out       2.4e-07
dec.self.merged          2.4e-07
dec.self.out             2.1e-07
dec.sub1.res             2.8e-07
dec.sub1.norm            3.8e-07
dec.cross.q_proj         2.2e-07
dec.cross.k_proj         7.0e-07
dec.cross.v_proj         5.2e-07
dec.cross.q              2.2e-07
dec.cross.k              7.0e-07
dec.cross.v              5.2e-07
dec.cross.scores         5.6e-07
dec.cross.scores_masked  5.6e-07
dec.cross.attn           1.7e-07
dec.cross.heads_out      2.2e-07
dec.cross.merged         2.2e-07
dec.cross.out            2.4e-07
dec.sub2.res             2.8e-07
dec.sub2.norm            2.8e-07
dec.ffn.hidden_pre       1.7e-07
dec.ffn.hidden           1.7e-07
dec.ffn.out              1.3e-07
dec.sub3.res             3.2e-07
dec.sub3.norm            1.9e-07
logits                   2.3e-07
loss.logp                2.5e-07
loss.true_dist           2.4e-08
loss.per_position        2.1e-07
loss                     1.6e-07
67 entries compared; worst 7.2e-07 at enc.sub2.res; tolerance 1e-6: PASS
```

Every entry agrees to within 0.000001: the largest absolute difference between a by-hand number and the model's number is $7.2 \times 10^{-7}$. The disagreements that remain are rounding: the model keeps about 7 significant digits per operation and the by-hand arithmetic keeps about 16. The entries with difference 0.0e+00 are the masks and the embedding rows before and after the scale: a lookup involves no arithmetic, and multiplying by $\sqrt 4 = 2$ is exact in binary.

**What this establishes and what it does not.** It establishes that, for this model and this batch, the 67 by-hand tables equal the model's own intermediate values within $10^{-6}$. It does not prove equality for every possible input; sections 🔬 and 🛠 below repeat the check on other seeds and on a batch you choose.

## 10.16 Backwards for one weight

Training needs, for every weight $w$, the *gradient* $\partial L/\partial w$ ("the partial derivative of L with respect to w"): how much the loss $L$ changes per unit change of $w$, when the change is very small. Parts [8](00_transformer_line_by_line_8_backward_pass_part_1.md) and [9](00_transformer_line_by_line_9_backward_pass_part_2.md) derive the formulas that give every gradient in one backward pass. Here you measure one gradient directly, with no formula.

**The weight.** Row 0, column 1 of the output projection of the decoder's cross-attention: `decoder.layers.0.cross_attn.w_o.weight[0][1]`. It multiplies entry 1 of `dec.cross.merged[t]` and adds the product to entry 0 of `dec.cross.out[t]`, at every decoder position $t$.

<!-- own:part10 nudged_weights -->
```python
def nudged_weights(W, delta, chosen=CHOSEN):
    """A copy of the weights with `delta` added to the one chosen weight."""
    name, r, c = chosen
    W2 = dict(W)
    W2[name] = [list(row) for row in W[name]]
    W2[name][r][c] += delta
    return W2
```

**Step 1: nudge the weight and watch the ledger.** Add $h = 0.001$ to the weight, run the by-hand forward again, and compare every entry with the original.

<!-- cli:part10 nudge -->
```
chosen weight: decoder.layers.0.cross_attn.w_o.weight[0][1] = +0.230262; nudge h = 0.001
  #  name                     largest change of any number in the entry
 55  dec.cross.out            5.006e-04
 56  dec.sub2.res             5.006e-04
 57  dec.sub2.norm            3.300e-04
 58  dec.ffn.hidden_pre       2.213e-04
 59  dec.ffn.hidden           2.213e-04
 60  dec.ffn.out              1.363e-04
 61  dec.sub3.res             4.480e-04
 62  dec.sub3.norm            2.027e-04
 63  logits                   4.334e-04
 64  loss.logp                2.953e-04
 65  loss.true_dist           0.000e+00
 66  loss.per_position        2.603e-04
 67  loss                     7.928e-05
entries 1 to 54 do not change at all: they are computed before the weight is used
first hop, by hand: dec.cross.out[t][0] changes by h x dec.cross.merged[t][1]
    t=0: 0.001 x -0.488171 = -0.000488171   measured change -0.000488171
    t=1: 0.001 x -0.500632 = -0.000500632   measured change -0.000500632
    t=2: 0.001 x -0.492600 = -0.000492600   measured change -0.000492600
loss: 2.160648898 -> 2.160728175; change +7.928e-05; change / h = +0.079276
```

Read this transcript from the top.

- Entries 1 to 54 do not move. They are computed before the weight is used, so they cannot depend on it.
- Entry 55, `dec.cross.out`, moves first. The by-hand prediction is exact: the weight multiplies `merged[t][1]`, so the output changes by $h \times \text{merged}[t][1]$.
- Entry 57, the LayerNorm, spreads the change: only column 0 of entry 56 moved, but the mean and the variance of the row depend on column 0, so all four columns of entry 57 move.
- Entries 58 to 64 carry the change through the feed-forward network, the last LayerNorm, the logits and the log-probabilities.
- Entry 65, the target distribution, does not move. It depends on the targets only.
- Entry 67, the loss, moves by $+7.928 \times 10^{-5}$.

The ratio "change of loss divided by change of weight" is a first estimate of the gradient.

**Step 2: the central difference.** The estimate improves with a smaller nudge taken in both directions:

$$\frac{\partial L}{\partial w} \approx \frac{L(w+h) - L(w-h)}{2h}.$$

Say it: "the loss at w plus h, minus the loss at w minus h, divided by two h". The symbol $\approx$ reads "is approximately".

The error argument below assumes that the loss is smooth throughout the interval from $w-h$ to $w+h$. Here that means no affected ReLU input crosses zero: the ReLU has a corner there, so the Taylor argument would not apply. Check the signs in the `hidden_pre` entries for both nudges. The predicted error decrease also stops when floating-point rounding dominates.

Why both directions. Write $L'(w)$ ("L prime") for the gradient we want, and $L''(w)$ ("L double prime") for the rate at which that gradient itself changes, the *curvature*. For a small $h$, a Taylor expansion gives $L(w \pm h) = L(w) \pm hL'(w) + \tfrac{h^2}{2}L''(w) \pm \dots$. Read $\pm$ as "take the upper sign for $w + h$ and the lower sign for $w - h$". Now subtract the lower-sign line from the upper-sign line. $L(w)$ appears in both with the same sign and cancels. So does the $h^2$ term. What remains is $2hL'(w)$ plus terms of size $h^3$. Dividing by $2h$ leaves $L'(w)$ with an error of size $h^2$. With one direction only, $L(w+h) - L(w) = hL'(w) + \tfrac{h^2}{2}L''(w) + \dots$: the $h^2$ term survives, and after dividing by $h$ the error is $\tfrac{h}{2}L''(w)$, of size $h$. When the leading error term dominates and its coefficient is nonzero, halving $h$ makes the central error about a quarter as large and the one-sided error about half as large. Measured on this weight at $h = 10^{-5}$, against autograd on a 64-bit copy of the model: the one-sided estimate is wrong by $1.7 \times 10^{-7}$ and the central estimate by $1.4 \times 10^{-11}$. `[run here]` with `OMP_NUM_THREADS=4 .venv/bin/python code/transformer_lbl/part10.py fd-errors`:

<!-- cli:part10 fd-errors -->
```
decoder.layers.0.cross_attn.w_o.weight[0][1], float64 copy of the model, h = 1e-05
autograd                             : +0.079259866040
one-sided (L(w+h) - L(w)) / h        : +0.079260031383   error 1.7e-07
central   (L(w+h) - L(w-h)) / (2h)   : +0.079259866026   error 1.4e-11
```

For the Taylor expansion itself see [Math Foundations 3](00_math_foundations_3_calculus_optimization.md), item 22.

<!-- own:part10 finite_difference -->
```python
def finite_difference(model, h=1e-5, chosen=CHOSEN):
    """Central difference (L(w+h) - L(w-h)) / (2h) through the pure-Python forward."""
    up = loss_with_nudge(model, +h, chosen)["loss"]
    down = loss_with_nudge(model, -h, chosen)["loss"]
    return up, down, (up - down) / (2 * h)
```

<!-- cli:part10 grad -->
```
h = 1e-05
loss(w + h) = 2.160649690707
loss(w - h) = 2.160648105509
central difference = (2.160649690707 - 2.160648105509) / (2 x 1e-05) = +0.079259858
autograd, float64 copy of the model : +0.079259866   |difference| 7.8e-09
autograd, the float32 model         : +0.079259895   |difference| 3.7e-08
```

The measured gradient is +0.079260 to six decimal places. PyTorch's automatic differentiation, `loss.backward()` `[from docs]` ([torch.Tensor.backward](https://docs.pytorch.org/docs/stable/generated/torch.Tensor.backward.html): "Computes the gradient of current tensor wrt graph leaves"), differs by about $7.8 \times 10^{-9}$ on a 64-bit copy. Both results round to 0.0792599 at seven decimal places; at eight they round to 0.07925986 and 0.07925987. Calling `.double()` preserves the original position buffer's rounded values, while the by-hand forward recomputes those values with `math`. Thus even the 64-bit comparison uses slightly different constants. The gradient is positive: a sufficiently small decrease of this weight lowers the loss locally. Adam's later updates use a running gradient average, so they need not follow the current gradient's sign.

**What this establishes.** For one weight, the measured slope of the by-hand loss agrees with autograd's gradient within the reported error. Chapter 15 and Parts 8 and 9 do the same for every weight of a NumPy model with exact formulas; section 10.19 runs that check.

**Check yourself.** Why is the one-sided estimate (0.079276) larger than the central one (0.079260)? *(Answer: the one-sided estimate equals $L' + \tfrac{h}{2}L''$ plus smaller terms, so its error is about $\tfrac{h}{2}L''$. Using the estimates rounded to six decimal places, the difference is $0.079276 - 0.079260 = 1.6 \times 10^{-5}$ for $h = 10^{-3}$. Solve for the curvature: $L'' \approx 2 \times 1.6 \times 10^{-5} / 10^{-3} = 0.032$. It is positive, so the loss curves upwards along this weight, and a step to the right overestimates the slope.)*

## 10.17 One optimiser step for that weight

**Lines responsible.** Line 327 creates Adam with $\beta_1 = 0.9$, $\beta_2 = 0.98$, $\epsilon = 10^{-9}$; lines 320 and 321 compute the learning rate. [Part 6](00_transformer_line_by_line_6_loss_schedule_training_step.md) teaches them. The values are the paper's (§5.3).

**The mathematics.** Adam (Kingma and Ba, 2014; [explainer](../paper/explainers/kingma_adam_1412.6980.md)) keeps two running averages per weight, both starting at 0. At step $t$ with gradient $g$:

$$m_t = \beta_1 m_{t-1} + (1-\beta_1)\,g, \qquad v_t = \beta_2 v_{t-1} + (1-\beta_2)\,g^2,$$
$$\hat m_t = \frac{m_t}{1-\beta_1^t}, \qquad \hat v_t = \frac{v_t}{1-\beta_2^t}, \qquad w \leftarrow w - \text{lr}\cdot\frac{\hat m_t}{\sqrt{\hat v_t} + \epsilon}.$$

Say: "m is the running average of the gradient; v is the running average of its square; the hats undo the bias of starting from zero; the step is the learning rate times m-hat over root v-hat." PyTorch documents the same algorithm `[from docs]` ([torch.optim.Adam](https://docs.pytorch.org/docs/stable/generated/torch.optim.Adam.html)). The learning rate is the paper's Equation 3, $\text{lr} = d_\text{model}^{-0.5}\cdot\min(\text{step}^{-0.5},\ \text{step}\cdot\text{warmup}^{-1.5})$, at step 1 with warmup 4000. The $\min$ chooses between two branches. The second, $\text{step}\cdot\text{warmup}^{-1.5}$, rises in a straight line and is the smaller one for every step below 4000; this is the warmup. The first, $\text{step}^{-0.5}$, falls and is the smaller one from step 4000 onwards, where the two are equal ($4000^{-0.5} = 4000 \cdot 4000^{-1.5}$). Step 1 is on the warmup branch: $1 \times 4000^{-1.5} \approx 3.952847 \times 10^{-6}$ is far below $1^{-0.5} = 1$. `LambdaLR` multiplies the base rate of 1.0 by it `[from docs]` ([LambdaLR](https://docs.pytorch.org/docs/stable/generated/torch.optim.lr_scheduler.LambdaLR.html)).

<!-- own:part10 adam_first_step -->
```python
def adam_first_step(w, g, lr, beta1=0.9, beta2=0.98, eps=1e-9):
    """Adam's first update of one weight, every quantity returned for display."""
    m = (1 - beta1) * g                 # first moment, starting from 0
    v = (1 - beta2) * g * g             # second moment, starting from 0
    m_hat = m / (1 - beta1 ** 1)        # bias correction at step t = 1
    v_hat = v / (1 - beta2 ** 1)
    step = lr * m_hat / (math.sqrt(v_hat) + eps)
    return {"m": m, "v": v, "m_hat": m_hat, "v_hat": v_hat, "step": step, "w_new": w - step}
```

<!-- cli:part10 adam -->
```
w = +0.230262324214   g = dLoss/dw = +0.079259866040
learning rate at step 1 (line 321): d_model^-0.5 x min(1^-0.5, 1 x 4000^-1.5)
    = 0.5 x min(1, 3.952847e-06) = 1.976424e-06
m = (1 - 0.9) x g = 0.1 x +0.079259866 = +0.007925987
v = (1 - 0.98) x g^2 = 0.02 x 0.006282126 = 0.000125643
m_hat = m / (1 - 0.9^1) = +0.007925987 / 0.1 = +0.079259866
v_hat = v / (1 - 0.98^1) = 0.000125643 / 0.02 = 0.006282126
step = lr x m_hat / (sqrt(v_hat) + 1e-9) = 1.976424e-06 x +0.079259866 / (0.079259866 + 1e-9) = +1.976424e-06
w_new = w - step = +0.230260347790
torch.optim.Adam:  lr 1.976424e-06   w before +0.230262324214   w after +0.230260347790
|by hand - torch| = 0.0e+00
```

At the first step $\hat m = g$ and $\hat v = g^2$, so the step is $\text{lr} \cdot g/(|g| + \epsilon)$, which is almost exactly $\text{lr}$ times the sign of $g$. Every weight whose gradient magnitude is much larger than $\epsilon = 10^{-9}$ therefore moves by nearly the same distance, $1.976 \times 10^{-6}$, on step 1, whatever the size of its gradient. The by-hand result equals `torch.optim.Adam`'s to the last printed digit.

**The exception.** The condition "much larger than $\epsilon$" matters, and this model has weights that fail it. A weight whose gradient is exactly 0 does not move: $0/(0 + \epsilon) = 0$. That is the case for the feed-forward weights that lead into or out of a hidden unit which the ReLU set to zero at every position. A weight whose gradient is far below $\epsilon$ moves by a correspondingly tiny fraction of the learning rate, because then $|g| + \epsilon$ is almost all $\epsilon$. That is the case for the three key biases (`w_k.bias`), whose gradients are rounding noise near $10^{-18}$; section 10.19 explains why. A run of the real optimiser on all 464 weights, in 64-bit, confirms both cases. 36 feed-forward weights move by exactly 0. The 12 key-bias entries move by less than a millionth of the learning rate. The other 416 weights each move by between 0.9994 and 1.0000 times the learning rate. The split of the 48 into 36 and 12 belongs to the machine that printed this transcript, an x86_64 processor. A key-bias gradient is rounding noise, so on another processor one of them can come out as exactly 0, and that entry then counts among the weights that do not move: an aarch64 machine printed 37 and 11 on 2026-12-08. The sum, 48, and the other 416 were the same on both. `[run here]` with `OMP_NUM_THREADS=4 .venv/bin/python code/transformer_lbl/part10.py adam-all`; each row is one parameter tensor, with the smallest and the largest move of its entries divided by the learning rate:

<!-- cli:part10 adam-all -->
```
step 1, float64 copy of the model, lr = 1.976424e-06
parameter                                  entries  min |move|/lr  max |move|/lr
src_embed.lut.weight                            32       1.000000       1.000000
encoder.layers.0.self_attn.w_q.weight           16       0.999993       1.000000
encoder.layers.0.self_attn.w_q.bias              4       0.999996       1.000000
encoder.layers.0.self_attn.w_k.weight           16       0.999996       1.000000
encoder.layers.0.self_attn.w_k.bias              4       0.000000       0.000000
encoder.layers.0.self_attn.w_v.weight           16       0.999999       1.000000
encoder.layers.0.self_attn.w_v.bias              4       1.000000       1.000000
encoder.layers.0.self_attn.w_o.weight           16       0.999998       1.000000
encoder.layers.0.self_attn.w_o.bias              4       1.000000       1.000000
encoder.layers.0.ffn.w_1.weight                 32       0.000000       1.000000
encoder.layers.0.ffn.w_1.bias                    8       0.000000       1.000000
encoder.layers.0.ffn.w_2.weight                 32       0.000000       1.000000
encoder.layers.0.ffn.w_2.bias                    4       1.000000       1.000000
encoder.layers.0.sub1.norm.weight                4       1.000000       1.000000
encoder.layers.0.sub1.norm.bias                  4       1.000000       1.000000
encoder.layers.0.sub2.norm.weight                4       1.000000       1.000000
encoder.layers.0.sub2.norm.bias                  4       1.000000       1.000000
decoder.layers.0.self_attn.w_q.weight           16       0.999437       1.000000
decoder.layers.0.self_attn.w_q.bias              4       0.999982       1.000000
decoder.layers.0.self_attn.w_k.weight           16       0.999995       1.000000
decoder.layers.0.self_attn.w_k.bias              4       0.000000       0.000000
decoder.layers.0.self_attn.w_v.weight           16       0.999998       1.000000
decoder.layers.0.self_attn.w_v.bias              4       0.999998       1.000000
decoder.layers.0.self_attn.w_o.weight           16       0.999999       1.000000
decoder.layers.0.self_attn.w_o.bias              4       0.999999       1.000000
decoder.layers.0.cross_attn.w_q.weight          16       0.999902       1.000000
decoder.layers.0.cross_attn.w_q.bias             4       0.999999       1.000000
decoder.layers.0.cross_attn.w_k.weight          16       0.999993       1.000000
decoder.layers.0.cross_attn.w_k.bias             4       0.000000       0.000000
decoder.layers.0.cross_attn.w_v.weight          16       1.000000       1.000000
decoder.layers.0.cross_attn.w_v.bias             4       1.000000       1.000000
decoder.layers.0.cross_attn.w_o.weight          16       1.000000       1.000000
decoder.layers.0.cross_attn.w_o.bias             4       1.000000       1.000000
decoder.layers.0.ffn.w_1.weight                 32       0.000000       1.000000
decoder.layers.0.ffn.w_1.bias                    8       0.000000       1.000000
decoder.layers.0.ffn.w_2.weight                 32       0.000000       1.000000
decoder.layers.0.ffn.w_2.bias                    4       1.000000       1.000000
decoder.layers.0.sub1.norm.weight                4       0.999999       1.000000
decoder.layers.0.sub1.norm.bias                  4       1.000000       1.000000
decoder.layers.0.sub2.norm.weight                4       1.000000       1.000000
decoder.layers.0.sub2.norm.bias                  4       1.000000       1.000000
decoder.layers.0.sub3.norm.weight                4       1.000000       1.000000
decoder.layers.0.sub3.norm.bias                  4       1.000000       1.000000
all 464 weights: moved exactly 0: 36; moved more than 0 and less than 1e-6 x lr: 12;
    the other 416: between 0.9994 and 1.0000 x lr
```

**Check yourself.** What would the first step be if the gradient were 100 times larger? *(Answer: almost the same. With $g' = 100g$: $\hat m = g'$ and $\sqrt{\hat v} = |g'|$, so the step is $\text{lr}\cdot g'/(|g'| + \epsilon)$, and $g'/|g'|$ is still $+1$. Adam's first step depends on the sign of the gradient, not on its size, as long as the gradient magnitude is much larger than $\epsilon$.)*

## 10.18 From the tiny model to the paper's model

`code/transformer.py` builds the paper's base model from the same lines. Only the configuration numbers change (lines 28 to 38; paper Table 3, row "base").

| Number | Tiny | Base (paper Table 3) |
|---|---|---|
| V | 8 | 37000 (§5.1: "about 37000 tokens") |
| D | 4 | 512 |
| N | 1 | 6 |
| H | 2 | 8 |
| Dk | 2 | 64 |
| Dff | 8 | 2048 |
| dropout | 0.0 | 0.1 |

**Parameters, from formulas.** Count the numbers in each piece.

- A linear layer from $a$ inputs to $b$ outputs has $a \times b$ weights and $b$ biases.
- An attention block has four linear layers from $D$ to $D$: $4(D^2 + D)$.
- A feed-forward block has $D \to D_\text{ff}$ and $D_\text{ff} \to D$: $(D \cdot D_\text{ff} + D_\text{ff}) + (D_\text{ff} \cdot D + D)$.
- A LayerNorm has `gamma` and `beta`: $2D$.
- An encoder layer has one attention block, one feed-forward block and two LayerNorms. A decoder layer has two attention blocks, one feed-forward block and three LayerNorms.
- The embedding table, counted once because it is shared: $V \cdot D$.

For the tiny model: $4(16 + 4) = 80$; $(32 + 8) + (32 + 4) = 76$; $2 \times 4 = 8$; encoder layer $80 + 76 + 16 = 172$; decoder layer $160 + 76 + 24 = 260$; table $8 \times 4 = 32$; total $32 + 172 + 260 = 464$.

<!-- own:part10 parameter_formula -->
```python
def parameter_formula(V, D, Dff, N, tied=True):
    """Parameter count from the configuration alone; returns (total, parts)."""
    mha = 4 * (D * D + D)                       # four Linear(D, D) with bias
    ffn = (D * Dff + Dff) + (Dff * D + D)       # Linear(D, Dff) and Linear(Dff, D)
    ln = 2 * D                                  # gamma and beta
    enc = mha + ffn + 2 * ln
    dec = 2 * mha + ffn + 3 * ln
    emb = V * D if tied else 3 * V * D
    parts = {"embedding table (tied)": emb, "one attention block": mha, "one feed-forward block": ffn,
             "one LayerNorm": ln, "one encoder layer": enc, "one decoder layer": dec,
             f"encoder stack (N = {N})": N * enc, f"decoder stack (N = {N})": N * dec}
    return emb + N * enc + N * dec, parts
```

**Multiplications, from formulas.** Count the multiplications inside dot products for one sentence. A linear layer applied to $n$ rows costs $n \cdot a \cdot b$. The attention scores cost $H \cdot T_q \cdot T_k \cdot D_k = T_q T_k D$, and the weighted sums cost the same.

- Encoder layer: four projections $4SD^2$, scores and sums $2S^2D$, feed-forward $2SD\,D_\text{ff}$.
- Decoder self-attention: $4TD^2 + 2T^2D$.
- Cross-attention: the query and output projections act on $T$ rows, $2TD^2$; the key and value projections act on $S$ rows, $2SD^2$; scores and sums $2TSD$.
- Decoder feed-forward: $2TD\,D_\text{ff}$.
- Generator: $T \cdot D \cdot V$.

<!-- own:part10 multiply_formula -->
```python
def multiply_formula(V, D, Dff, N, S, T):
    """Multiplications inside dot products for one sentence; returns (total, parts)."""
    enc = 4 * S * D * D + 2 * S * S * D + 2 * S * D * Dff
    dec_self = 4 * T * D * D + 2 * T * T * D
    dec_cross = 2 * T * D * D + 2 * S * D * D + 2 * T * S * D
    dec_ffn = 2 * T * D * Dff
    gen = T * D * V
    parts = {"one encoder layer": enc, "decoder self-attention": dec_self,
             "decoder cross-attention": dec_cross, "decoder feed-forward": dec_ffn,
             "generator": gen}
    return N * enc + N * (dec_self + dec_cross + dec_ffn) + gen, parts
```

<!-- cli:part10 counts -->
```
--- tiny: V=8 D=4 H=2 Dk=2 Dff=8 N=1
parameters, from the formula:
    embedding table (tied)               32
    one attention block                  80
    one feed-forward block               76
    one LayerNorm                         8
    one encoder layer                   172
    one decoder layer                   260
    encoder stack (N = 1)               172
    decoder stack (N = 1)               260
    total                               464   count_parameters(model) = 464   equal
multiplications inside dot products, S=4 source tokens, T=3 target tokens:
    one encoder layer                     640
    decoder self-attention                264
    decoder cross-attention               320
    decoder feed-forward                  192
    generator                              96
    total (N layers)                    1,512
    counted while the by-hand forward ran: 1,512   equal
--- base: V=37000 D=512 H=8 Dk=64 Dff=2048 N=6
parameters, from the formula:
    embedding table (tied)       18,944,000
    one attention block           1,050,624
    one feed-forward block        2,099,712
    one LayerNorm                     1,024
    one encoder layer             3,152,384
    one decoder layer             4,204,032
    encoder stack (N = 6)        18,914,304
    decoder stack (N = 6)        25,224,192
    total                        63,082,496   count_parameters(model) = 63,082,496   equal
multiplications inside dot products, S=4 source tokens, T=3 target tokens:
    one encoder layer              12,599,296
    decoder self-attention          3,154,944
    decoder cross-attention         3,682,304
    decoder feed-forward            6,291,456
    generator                      56,832,000
    total (N layers)              211,200,000
multiplications inside dot products, S=30 source tokens, T=30 target tokens:
    one encoder layer              95,293,440
    decoder self-attention         32,378,880
    decoder cross-attention        32,378,880
    decoder feed-forward           62,914,560
    generator                     568,320,000
    total (N layers)            1,906,114,560
```

Three things to read from the transcript.

1. Both parameter formulas equal PyTorch's own count. The base total, 63,082,496, is this implementation's number; the paper's Table 3 prints 65 (million), and the cause of the difference is not established here (see Chapter 21 §21.12).
2. For the tiny model the formula for multiplications, 1,512, equals the number that `dot()` counted while the by-hand forward ran. The formula is therefore a count, not an estimate.
3. For the base model on the same 4-token and 3-token sentence the count is 211,200,000. On a sentence pair of 30 and 30 tokens (lengths chosen for illustration) it is about 1.9 thousand million. The generator is the largest single line of the table, because V is large. Read the line labels with care before you repeat that: the encoder and decoder lines are for one layer, and the base model has six. The six encoder layers together cost $6 \times 12{,}599{,}296 = 75{,}595{,}776$ on the short sentence and $6 \times 95{,}293{,}440 = 571{,}760{,}640$ on the 30-token pair. Both are more than the generator's 56,832,000 and 568,320,000. So the generator is the largest single operation, at 27% and 30% of the two totals, and the layer stacks together are the larger share.

**What a second layer would add.** Nothing new. Line 171 loops over the layers: the output of encoder layer 1 becomes the input of encoder layer 2, with a separate set of weights. Every decoder layer reads the same `memory`, the output of the last encoder layer. With dropout 0.1, training would also set each entry to zero with probability 0.1 at each dropout call, independently of the others (a tenth of the entries on average, not exactly a tenth), and scale the rest by $1/0.9$ so that the expected value stays the same; in evaluation mode dropout does nothing, as here.

**Check yourself.** Using the formula, how many parameters does one attention block of the base model have? *(Answer: $4(512^2 + 512) = 4 \times 262{,}656 = 1{,}050{,}624$, the transcript's "one attention block".)*

## 10.19 The NumPy demonstrations, run for real

Lines 615 to 883 of `code/09_transformer_numpy_backprop.py` are the demonstrations and the training code of the NumPy model whose backward pass Parts 8 and 9 teach. They are quoted here in order, each piece with what it does. The classes they use (`Attention`, `DecoderOnlyTransformer`, `SoftmaxCrossEntropy`, `Adam`, `check`, `causal_mask`) are taught in Parts [8](00_transformer_line_by_line_8_backward_pass_part_1.md) and [9](00_transformer_line_by_line_9_backward_pass_part_2.md).

### The worked example (lines 615 to 639)

<!-- lbl:code/09_transformer_numpy_backprop.py:615-619 -->
```python
# =============================================================================
# 15.7 (g) worked example: Chapter 6.3's Q, K, V, upstream gradient of ones
# =============================================================================


```

A comment banner. "15.7 (g)" is the section of Chapter 15 that discusses this example.

<!-- lbl:code/09_transformer_numpy_backprop.py:620-629 -->
```python
def worked_example(causal=False, verbose=True):
    Q = np.array([[2, 0], [0, 1], [1, 1]], float)
    K = np.array([[0, 1], [2, 0], [1, 1]], float)
    V = np.array([[1, 0], [0, 2], [1, 1]], float)
    att = Attention()
    mask = causal_mask(3) if causal else None
    O = att.forward(Q[None, None], K[None, None], V[None, None], mask)[0, 0]
    dO = np.ones_like(O)
    dQ, dK, dV = (g[0, 0] for g in att.backward(dO[None, None]))
    A = att.A[0, 0]
```

Say it: "Q, K and V are three-by-two arrays of floats. Make an attention object. The mask is causal if asked, otherwise none. `Q[None, None]` adds two leading axes of length 1, so the shape becomes (1, 1, 3, 2): batch 1, head 1. `[0, 0]` removes them again from the output." `dO` is the upstream gradient: the gradient of some later loss with respect to the output `O`, here set to all ones. `att.backward` returns the gradients with respect to Q, K and V, and `att.A` is the table of attention weights saved during the forward pass.

<!-- lbl:code/09_transformer_numpy_backprop.py:630-639 -->
```python
    dA = dO @ V.T                                           # the two intermediate gradients,
    dS = A * (dA - (dA * A).sum(axis=-1, keepdims=True))    # recomputed here for display
    out = dict(A=A, O=O, dV=dV, dA=dA, dS=dS, dQ=dQ, dK=dK)
    if verbose:
        print(f"  causal mask: {causal}")
        for k, v in out.items():
            print(f"  {k} =\n{np.array2string(v, precision=4, suppress_small=True, prefix='  ')}")
    return out


```

Lines 630 and 631 recompute two intermediate gradients for display: `dA = dO @ V.T` (the gradient at the attention weights) and the softmax rule `dS = A * (dA - sum(dA * A))` (the gradient at the scores). Line 632 collects the arrays in a dictionary and lines 633 to 636 print them. `[run here]`

<!-- cli:part10 np-worked -->
```
  causal mask: False
  A =
[[0.0454 0.7679 0.1867]
   [0.4011 0.1978 0.4011]
   [0.1978 0.4011 0.4011]]
  O =
[[0.2321 1.7225]
   [0.8022 0.7967]
   [0.5989 1.2033]]
  dV =
[[0.6443 0.6443]
   [1.3668 1.3668]
   [0.9889 0.9889]]
  dA =
[[1. 2. 2.]
   [1. 2. 2.]
   [1. 2. 2.]]
  dS =
[[-0.0433  0.0349  0.0085]
   [-0.2402  0.0793  0.1609]
   [-0.1587  0.0793  0.0793]]
  dQ =
[[ 0.0553 -0.0246]
   [ 0.226  -0.0561]
   [ 0.1683 -0.0561]]
  dK =
[[-0.1735 -0.2821]
   [ 0.1054  0.1122]
   [ 0.0681  0.1699]]
  --- same, with a causal mask ---
  causal mask: True
  A =
[[1.     0.     0.    ]
   [0.6698 0.3302 0.    ]
   [0.1978 0.4011 0.4011]]
  O =
[[1.     0.    ]
   [0.6698 0.6605]
   [0.5989 1.2033]]
  dV =
[[1.8675 1.8675]
   [0.7314 0.7314]
   [0.4011 0.4011]]
  dA =
[[1. 2. 2.]
   [1. 2. 2.]
   [1. 2. 2.]]
  dS =
[[ 0.      0.      0.    ]
   [-0.2212  0.2212  0.    ]
   [-0.1587  0.0793  0.0793]]
  dQ =
[[ 0.      0.    ]
   [ 0.3128 -0.1564]
   [ 0.1683 -0.0561]]
  dK =
[[-0.1122 -0.2686]
   [ 0.0561  0.2125]
   [ 0.0561  0.0561]]
```

Read the second half. With the causal mask, row 0 of `A` is `[1, 0, 0]`, as in section 10.11, and row 0 of `dS` and of `dQ` is all zeros: a position with only one permitted key has a fixed weight of 1, so its query cannot change the output.

### The bug gallery (lines 640 to 673)

<!-- lbl:code/09_transformer_numpy_backprop.py:640-644 -->
```python
# =============================================================================
# 15.10 What bugs look like
# =============================================================================


```

<!-- lbl:code/09_transformer_numpy_backprop.py:645-657 -->
```python
def bug_gallery(verbose=True):
    """Introduce one bug at a time into attention backward and report the error."""
    rng = np.random.default_rng(1)
    B, H, T, Dk = 1, 1, 4, 3
    Q, K, V = (rng.normal(size=(B, H, T, Dk)) for _ in range(3))
    R = rng.normal(size=(B, H, T, Dk)); mask = causal_mask(T)
    att = Attention()
    f = lambda: _objective(att.forward(Q, K, V, mask), R)
    f(); dQ, dK, dV = att.backward(R)
    A = att.A
    dA = R @ V.swapaxes(-1, -2)
    dS = A * (dA - (dA * A).sum(axis=-1, keepdims=True))
    sq = math.sqrt(Dk)
```

A random attention problem with 4 positions and 3 numbers per head. `f` is the scalar function whose gradient is checked: `_objective` sums the output times a fixed random array `R`, which makes the upstream gradient equal `R`. Line 653 runs the forward pass once and then the correct backward pass. Line 654 reads the attention weights that the forward pass saved. Lines 655 to 657 recompute `dA`, `dS` and $\sqrt{d_k}$ for building wrong formulas.

<!-- lbl:code/09_transformer_numpy_backprop.py:658-673 -->
```python
    bugs = {
        "correct dK": dK,
        "wrong transpose: dK = dS Q (not dS^T Q)": dS @ Q / sq,
        "forgot 1/sqrt(dk) in dK": dS.swapaxes(-1, -2) @ Q,
        "forgot softmax VJP: dS = A * dA": (A * dA).swapaxes(-1, -2) @ Q / sq,
        "forgot mask in forward": None,
    }
    errs = {}
    for label, g in bugs.items():
        if g is None:
            # recompute with no mask: dK of the unmasked function vs numeric of masked one
            att2 = Attention(); att2.forward(Q, K, V, None); _, g, _ = att2.backward(R)
        errs[label] = check(label, f, g, K, verbose=verbose)
    return errs


```

Each dictionary entry is one candidate for the gradient at K: the correct one, three deliberate mistakes, and `None` for "forgot the mask in the forward pass", which lines 667 to 669 compute from an unmasked attention. `check` compares each candidate with a central-difference gradient, the method of section 10.16. `[run here]`

<!-- cli:part10 np-bugs -->
```
  correct dK                         max rel err 0.00e+00   max abs err 8.9e-11
  wrong transpose: dK = dS Q (not dS^T Q) max rel err 1.00e+00   max abs err 5.2e-01
  forgot 1/sqrt(dk) in dK            max rel err 2.68e-01   max abs err 3.8e-01
  forgot softmax VJP: dS = A * dA    max rel err 1.00e+00   max abs err 2.7e+00
  forgot mask in forward             max rel err 1.00e+00   max abs err 8.9e-01
```

The correct formula reports zero because `rel_error` treats absolute differences below $10^{-10}$ as zero before taking the largest relative error. This is a noise threshold, not rounding by the print format. The reported maximum absolute error is still nonzero. The deliberate mistakes here have reported relative errors between 0.27 and 1; other bugs can produce smaller errors.

### The reversal task (lines 674 to 724)

<!-- lbl:code/09_transformer_numpy_backprop.py:674-683 -->
```python
# =============================================================================
# 15.11 Training: reverse a digit string, decoder-only format  "3 9 4 | 4 9 3"
# =============================================================================

DIGITS, SEP, PAD = 10, 10, 11          # vocab = 12 tokens
VOCAB = 12
N_MIN, N_MAX = 3, 5                    # digits per example
T_MAX = 2 * N_MAX + 1                  # d1..dn SEP r1..rn


```

The vocabulary has 12 tokens: digits 0 to 9, a separator (10) and padding (11). The assignment `DIGITS, SEP, PAD = 10, 10, 11` gives three names their values in one statement. A sequence has at most `T_MAX` = 11 tokens: 5 digits, the separator, 5 reversed digits.

<!-- lbl:code/09_transformer_numpy_backprop.py:684-694 -->
```python
def make_example(digits):
    """digits: list of ints -> (input ids, target ids), both length T_MAX - 1."""
    n = len(digits)
    seq = list(digits) + [SEP] + list(reversed(digits))     # length 2n + 1
    seq = seq + [PAD] * (T_MAX - len(seq))                  # right pad
    inp = np.array(seq[:-1]); tgt = np.array(seq[1:])
    tgt[: n] = PAD                                          # don't score the prefix (d2..dn, SEP)
    tgt[2 * n:] = PAD                                       # don't score padding
    return inp, tgt


```

`seq[:-1]` is every token but the last (the input) and `seq[1:]` is every token but the first (the target): the same shift by one as `tgt_in` and `tgt_out` in section 10.1. Lines 690 and 691 overwrite targets with the padding id where the model must not be scored. `[run here]`

<!-- cli:part10 np-example -->
```
digits  [3, 9, 4]
input   [3, 9, 4, 10, 4, 9, 3, 11, 11, 11]
target  [11, 11, 11, 4, 9, 3, 11, 11, 11, 11]
T_MAX = 11  VOCAB = 12  SEP = 10  PAD = 11
```

Only target positions 3, 4 and 5 are scored: after reading `3 9 4 |` the model must produce `4 9 3`.

<!-- lbl:code/09_transformer_numpy_backprop.py:695-706 -->
```python
def make_dataset(rng, size, exclude=frozenset()):
    xs, ys, keys = [], [], []
    while len(xs) < size:
        n = int(rng.integers(N_MIN, N_MAX + 1))
        digits = tuple(int(v) for v in rng.integers(0, DIGITS, n))
        if digits in exclude:
            continue
        inp, tgt = make_example(digits)
        xs.append(inp); ys.append(tgt); keys.append(digits)
    return np.stack(xs), np.stack(ys), keys


```

Draw random digit strings until `size` examples exist. `exclude` holds the test strings, so training never sees them; `continue` skips to the next draw.

<!-- lbl:code/09_transformer_numpy_backprop.py:707-724 -->
```python
def exact_match(model, keys):
    """Greedy-decode the reversal for each digit tuple; return fraction exactly right."""
    correct = 0
    by_len = {}
    for k in keys:
        by_len.setdefault(len(k), []).append(k)
    for n, group in by_len.items():
        prefix = np.array([list(k) + [SEP] for k in group])     # (B, n+1)
        for _ in range(n):
            logits = model.forward(prefix)                      # (B, t, V)
            nxt = logits[:, -1].argmax(-1)                      # (B,)
            prefix = np.concatenate([prefix, nxt[:, None]], 1)
        pred = prefix[:, n + 1:]
        truth = np.array([list(reversed(k)) for k in group])
        correct += int((pred == truth).all(1).sum())
    return correct / len(keys)


```

Exact match: group the test strings by length, give the model the digits and the separator, then generate $n$ tokens greedily. `logits[:, -1].argmax(-1)` reads "the logits at the last position, the index of the largest". An example counts only if every generated digit is right (`.all(1)`).

### Training (lines 725 to 751)

<!-- lbl:code/09_transformer_numpy_backprop.py:725-734 -->
```python
def train_reversal(steps=600, batch=64, lr=2e-3, warmup=100, d=64, H=4, n_layers=2,
                   d_ff=128, seed=0, verbose=True, eval_every=100, n_test=300):
    rng = np.random.default_rng(seed)
    test_x, test_y, test_keys = make_dataset(rng, n_test)
    held_out = frozenset(test_keys)
    model = DecoderOnlyTransformer(VOCAB, d, H, n_layers, d_ff, T_MAX, rng, pe="learned")
    loss_fn = SoftmaxCrossEntropy(ignore_index=PAD)
    opt = Adam(model, lr=lr)
    history = []
    t0 = time.time()
```

<!-- lbl:code/09_transformer_numpy_backprop.py:735-751 -->
```python
    if verbose:
        print(f"  model: d={d} H={H} layers={n_layers} d_ff={d_ff}  params={model.n_params()}")
    for step in range(1, steps + 1):
        x, y, _ = make_dataset(rng, batch, exclude=held_out)
        loss = loss_fn.forward(model.forward(x), y)         # forward
        model.zero_grad()
        model.backward(loss_fn.backward())                  # backward (ours)
        opt.step(lr=lr * min(1.0, step / warmup))           # Adam with linear warmup
        history.append(loss)
        if verbose and (step % eval_every == 0 or step == 1):
            acc = exact_match(model, test_keys)
            print(f"  step {step:5d}  loss {loss:.4f}  held-out exact match {acc:.3f}  "
                  f"({time.time() - t0:.0f}s)")
    acc = exact_match(model, test_keys)
    return model, history, acc


```

The loop on lines 737 to 743 is a complete training step: make a batch, forward, zero the stored gradients, backward, one Adam step with a learning rate that rises linearly for 100 steps. Sections 10.3 to 10.17 of this lesson did each of those once by hand. `[run here]`; the seconds in brackets vary from run to run and are printed as `(Ns)`.

<!-- cli:part10 np-train -->
```
  model: d=64 H=4 layers=2 d_ff=128  params=69312
  step     1  loss 2.8862  held-out exact match 0.000  (Ns)
  step   100  loss 0.2631  held-out exact match 0.607  (Ns)
  step   200  loss 0.0019  held-out exact match 1.000  (Ns)
  step   300  loss 0.0006  held-out exact match 1.000  (Ns)
  step   400  loss 0.0002  held-out exact match 1.000  (Ns)
  step   500  loss 0.0001  held-out exact match 1.000  (Ns)
  step   600  loss 0.0000  held-out exact match 1.000  (Ns)
  final held-out exact match: 1.000
  loss every 50 steps: 2.886 0.847 0.261 0.006 0.002 0.001 0.001 0.000 0.000 0.000 0.000 0.000
```

Held-out exact match rises from 0.000 to 1.000 by step 200. The model has 69,312 parameters and every gradient came from hand-written NumPy code.

### The cross-check against PyTorch (lines 752 to 819)

<!-- lbl:code/09_transformer_numpy_backprop.py:752-756 -->
```python
# =============================================================================
# 15.12 Cross-check against PyTorch autograd
# =============================================================================


```

<!-- lbl:code/09_transformer_numpy_backprop.py:757-773 -->
```python
def torch_reference(model, ids, targets, ignore_index):
    """Re-run the same model in PyTorch from the same weights; return
    (loss, {param name: gradient as numpy}) from autograd."""
    import torch
    import torch.nn.functional as F

    P = {n: torch.tensor(p, dtype=torch.float64, requires_grad=True)
         for n, p, _ in model.named_parameters()}
    B, T = ids.shape
    D, H = model.d, model.blocks[0].attn.H
    ids_t = torch.tensor(ids)
    x = P["embed.W"][ids_t]
    if "pe.W" in P:
        x = x + P["pe.W"][:T]
    else:
        x = x + torch.tensor(model.pe.pe[:T])
    mask = torch.tril(torch.ones(T, T, dtype=torch.bool))
```

`torch_reference` rebuilds the same model in PyTorch from the NumPy weights, in 64-bit precision, with `requires_grad=True` so that autograd records the computation.

<!-- lbl:code/09_transformer_numpy_backprop.py:774-794 -->
```python
    for i, blk in enumerate(model.blocks):
        pre = f"blocks.{i}."
        h = F.layer_norm(x, (D,), P[pre + "ln1.gamma"], P[pre + "ln1.beta"], blk.ln1.eps)
        q = (h @ P[pre + "attn.wq.W"] + P[pre + "attn.wq.b"]).view(B, T, H, D // H).transpose(1, 2)
        k = (h @ P[pre + "attn.wk.W"] + P[pre + "attn.wk.b"]).view(B, T, H, D // H).transpose(1, 2)
        v = (h @ P[pre + "attn.wv.W"] + P[pre + "attn.wv.b"]).view(B, T, H, D // H).transpose(1, 2)
        s = q @ k.transpose(-1, -2) / math.sqrt(D // H)
        s = s.masked_fill(~mask, float("-inf"))
        o = (torch.softmax(s, -1) @ v).transpose(1, 2).reshape(B, T, D)
        x = x + o @ P[pre + "attn.wo.W"] + P[pre + "attn.wo.b"]
        h = F.layer_norm(x, (D,), P[pre + "ln2.gamma"], P[pre + "ln2.beta"], blk.ln2.eps)
        f = torch.relu(h @ P[pre + "ffn.w1.W"] + P[pre + "ffn.w1.b"]) @ P[pre + "ffn.w2.W"] + P[pre + "ffn.w2.b"]
        x = x + f
    h = F.layer_norm(x, (D,), P["ln_f.gamma"], P["ln_f.beta"], model.ln_f.eps)
    logits = h @ (P["embed.W"].T if model.tie else P["head.W"])
    loss = F.cross_entropy(logits.reshape(-1, model.vocab), torch.tensor(targets).reshape(-1),
                           ignore_index=ignore_index)
    loss.backward()
    return loss.item(), {n: P[n].grad.numpy() for n in P}


```

These 21 lines, with the nine before them, are a whole forward pass and the backward call, and you can now read every one of them. Each block normalises first (`F.layer_norm`, the pre-norm arrangement, unlike line 143 of `code/transformer.py`), projects to q, k and v, splits into heads with `view` and `transpose`, computes scores, masks with $-\infty$, applies softmax, merges with `reshape`, and adds the result to `x`. Line 791 runs autograd and line 792 returns the gradients.

<!-- lbl:code/09_transformer_numpy_backprop.py:795-803 -->
```python
def compare_with_torch(model=None, verbose=True, seed=0):
    rng = np.random.default_rng(seed)
    if model is None:
        model = DecoderOnlyTransformer(VOCAB, 32, 4, 2, 64, T_MAX, rng, pe="learned")
    x, y, _ = make_dataset(rng, 8)
    loss_fn = SoftmaxCrossEntropy(ignore_index=PAD)
    ours = loss_fn.forward(model.forward(x), y)
    model.zero_grad(); model.backward(loss_fn.backward())
    ref_loss, ref = torch_reference(model, x, y, PAD)
```

<!-- lbl:code/09_transformer_numpy_backprop.py:804-819 -->
```python
    worst = 0.0
    rows = []
    for n, p, g in model.named_parameters():
        err = float(np.abs(g - ref[n]).max())
        scale = float(np.abs(ref[n]).max())
        rows.append((n, err, scale))
        worst = max(worst, err)
    if verbose:
        print(f"  loss  ours {ours:.12f}   torch {ref_loss:.12f}   |diff| {abs(ours - ref_loss):.1e}")
        print(f"  {'parameter':<24s} {'max |ours - torch|':>18s} {'max |torch|':>12s}")
        for n, err, scale in rows:
            print(f"  {n:<24s} {err:>18.1e} {scale:>12.3e}")
        print(f"  worst absolute difference over all parameters: {worst:.1e}")
    return abs(ours - ref_loss), worst


```

For every parameter, the largest absolute difference between the hand-written gradient and autograd's. `[run here]`

<!-- cli:part10 np-torch -->
```
  loss  ours 2.985801449946   torch 2.985801449946   |diff| 4.4e-16
  parameter                max |ours - torch|  max |torch|
  embed.W                             3.6e-16    6.011e-01
  pe.W                                4.2e-16    4.576e-01
  blocks.0.ln1.gamma                  8.3e-17    1.399e-01
  blocks.0.ln1.beta                   1.1e-16    2.254e-01
  blocks.0.attn.wq.W                  7.6e-17    7.309e-02
  blocks.0.attn.wq.b                  4.2e-17    4.719e-02
  blocks.0.attn.wk.W                  9.4e-17    8.597e-02
  blocks.0.attn.wk.b                  1.0e-17    1.328e-17
  blocks.0.attn.wv.W                  1.2e-16    1.515e-01
  blocks.0.attn.wv.b                  8.3e-17    1.504e-01
  blocks.0.attn.wo.W                  1.5e-16    1.690e-01
  blocks.0.attn.wo.b                  1.7e-16    1.690e-01
  blocks.0.ln2.gamma                  4.9e-17    4.553e-02
  blocks.0.ln2.beta                   4.5e-17    7.262e-02
  blocks.0.ffn.w1.W                   1.2e-16    1.134e-01
  blocks.0.ffn.w1.b                   3.5e-17    6.680e-02
  blocks.0.ffn.w2.W                   1.7e-16    1.783e-01
  blocks.0.ffn.w2.b                   6.2e-17    1.041e-01
  blocks.1.ln1.gamma                  5.6e-17    7.271e-02
  blocks.1.ln1.beta                   5.6e-17    8.051e-02
  blocks.1.attn.wq.W                  5.6e-17    4.028e-02
  blocks.1.attn.wq.b                  2.8e-17    1.875e-02
  blocks.1.attn.wk.W                  7.3e-17    3.518e-02
  blocks.1.attn.wk.b                  6.1e-18    6.288e-18
  blocks.1.attn.wv.W                  1.1e-16    1.550e-01
  blocks.1.attn.wv.b                  5.6e-17    8.830e-02
  blocks.1.attn.wo.W                  5.6e-17    1.168e-01
  blocks.1.attn.wo.b                  2.8e-17    6.753e-02
  blocks.1.ln2.gamma                  3.1e-17    4.040e-02
  blocks.1.ln2.beta                   2.1e-17    3.505e-02
  blocks.1.ffn.w1.W                   4.9e-17    8.977e-02
  blocks.1.ffn.w1.b                   1.2e-17    3.920e-02
  blocks.1.ffn.w2.W                   8.3e-17    1.172e-01
  blocks.1.ffn.w2.b                   1.7e-17    5.947e-02
  ln_f.gamma                          5.6e-17    8.787e-02
  ln_f.beta                           2.8e-17    7.986e-02
  head.W                              1.7e-16    3.291e-01
  worst absolute difference over all parameters: 4.2e-16
```

The worst difference over all parameters is of size $10^{-16}$, the rounding limit of 64-bit arithmetic. This is the whole-model version of section 10.16's single-weight check. Notice the two rows `attn.wk.b`: their largest gradient is itself of size $10^{-17}$. The key bias has no effect on the loss, because adding the same vector to every key shifts every score in a row by the same amount and softmax ignores a common shift.

### The plot and the main program (lines 820 to 883)

<!-- lbl:code/09_transformer_numpy_backprop.py:820-842 -->
```python
def plot_loss(history, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"figure.dpi": 130, "font.size": 10})
    fig, ax = plt.subplots(figsize=(6.4, 3.4))
    steps = np.arange(1, len(history) + 1)
    ax.plot(steps, history, lw=1.5, color="#3b6ea5")
    ax.set_yscale("log")
    ax.set(xlabel="training step", ylabel="cross-entropy (log scale)",
           title="Digit reversal, trained with hand-written NumPy backprop")
    for s in (1, 100, 300, len(history)):
        ax.annotate(f"{history[s - 1]:.3g}", (s, history[s - 1]), textcoords="offset points",
                    xytext=(6, 4), fontsize=8, color="#444444")
    ax.grid(alpha=0.25)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


```

`plot_loss` draws the training loss on a logarithmic axis and labels four points. `matplotlib.use("Agg")` selects a backend that writes files without a display.

<!-- lbl:code/09_transformer_numpy_backprop.py:843-847 -->
```python
# =============================================================================
# main
# =============================================================================


```

<!-- lbl:code/09_transformer_numpy_backprop.py:848-865 -->
```python
if __name__ == "__main__":
    np.set_printoptions(precision=4, suppress=True, linewidth=120)
    t_start = time.time()

    print("=== 1. Gradient checks (float64, central differences, eps=1e-5) ===")
    gradient_check_all()

    print("\n=== 2. Worked example: Chapter 6.3's Q, K, V with dO = ones ===")
    worked_example(causal=False)
    print("\n  --- same, with a causal mask ---")
    worked_example(causal=True)

    print("\n=== 3. What bugs look like in a gradient check (dK of attention) ===")
    bug_gallery()

    print("\n=== 4. Train on digit reversal with hand-written backprop + NumPy Adam ===")
    model, history, acc = train_reversal()
    print(f"  final held-out exact match: {acc:.3f}")
```

`if __name__ == "__main__":` is true only when the file is run as a program, not when it is imported. The program runs the five demonstrations in order.

<!-- lbl:code/09_transformer_numpy_backprop.py:866-883 -->
```python
    print("  loss every 50 steps:", " ".join(f"{history[i]:.3f}" for i in range(0, len(history), 50)))
    try:
        from pathlib import Path
        out = Path(__file__).resolve().parent.parent / "tutorial" / "figures" / "numpy_backprop_loss.png"
        plot_loss(history, out)
        print(f"  loss curve written to {out}")
    except ImportError:
        pass

    try:
        import torch  # noqa: F401
        print("\n=== 5. Cross-check our gradients against PyTorch autograd (fresh model, d=64) ===")
        fresh = DecoderOnlyTransformer(VOCAB, 64, 4, 2, 128, T_MAX, np.random.default_rng(0), pe="learned")
        compare_with_torch(fresh)
    except ImportError:
        print("\n(torch not installed; skipping autograd cross-check)")

    print(f"\ntotal time {time.time() - t_start:.0f}s")
```

Running the file itself writes `tutorial/figures/numpy_backprop_loss.png`. The transcripts above call the same functions through `part10.py` and write nothing.

---

### 🔬 Do: an experiment, end to end

**Research move: replication on fresh draws.** One agreement on one set of weights can be luck. Repeat the comparison of section 10.15 on five differently seeded models.

- **Hypothesis.** The by-hand forward pass and the real model agree on every ledger entry for any seed, because the lines of `code/transformer.py` are the whole computation.
- **Prediction.** For seeds 0 to 4 the largest absolute difference stays below $10^{-6}$, and the two losses agree to six decimals. Write your own prediction of the range first.
- **Design.** Variable: the seed of the model's random weights. Held fixed: the configuration, the batch, the code. Baseline: seed 0, the model traced above.
- **Metric.** The largest absolute difference between a by-hand number and the model's number, over all 67 entries, and the two loss values.
- **Error bar / variance source.** The range of the metric across the five seeds. The run itself is deterministic: the same seed gives the same numbers every time.
- **What would change your mind.** A difference above $10^{-6}$ triggers investigation. It can result from rounding, numerical sensitivity, different constants or an implementation error. Repeat in 64-bit with matching position values before blaming a missing operation. A discrepancy that persists after these controls is evidence against the implementation claim; a single absolute threshold does not identify its cause.

```bash
mkdir -p work/day0/transformer_lbl/part10
OMP_NUM_THREADS=4 .venv/bin/python code/transformer_lbl/part10.py seeds | tee work/day0/transformer_lbl/part10/seeds.txt
```

Reference output `[run here]`:

<!-- cli:part10 seeds -->
```
seed  worst difference  at entry                 loss by hand   loss real
   0           7.2e-07  enc.sub2.res             2.160649       2.160649
   1           6.9e-07  dec.cross.scores         2.573375       2.573375
   2           3.3e-07  dec.sub2.res             2.190984       2.190984
   3           4.3e-07  dec.cross.v_proj         2.552522       2.552522
   4           4.9e-07  loss.logp                2.763904       2.763904
range of the worst difference over 5 seeds: 3.3e-07 to 7.2e-07
```

**Analysis questions.** (1) Is the worst entry always the same one? (2) Is it nearer the start or the end of the ledger? (3) The differences are a few times $10^{-7}$; what size is one unit in the last place of a 32-bit number near 1? *(About $1.2 \times 10^{-7}$: the differences are a few rounding units.)*

**What it does not show.** Five seeds and one batch are not all inputs. The check covers evaluation mode with dropout 0, one layer, one sentence. It says nothing about whether the model can learn.

### 🛠 Build: the artefact

Build a ledger of your own: a different seed or different tokens, saved as a file, verified against the real model.

```bash
mkdir -p work/day0/transformer_lbl/part10
OMP_NUM_THREADS=4 .venv/bin/python code/transformer_lbl/part10.py save-ledger 7 3,4,6,5 1,5,3 5,3,2 work/day0/transformer_lbl/part10/my_ledger.json
```

The five arguments are the seed, the source ids, the decoder input ids, the target ids and the output path. Choose your own values under section 10.3's input contract: integer ids from 0 to 7, nonempty source and decoder input of at most 16 tokens each, matching target and decoder lengths, and at least one nonpadding target. Then pick one entry of each stage in your file and recompute it on paper with a calculator, in `work/day0/transformer_lbl/part10/by_hand.md`.

**Done when** this check passes on your own file:

```bash
OMP_NUM_THREADS=4 .venv/bin/python code/transformer_lbl/part10.py check-ledger work/day0/transformer_lbl/part10/my_ledger.json && echo DONE
```

The check requires each of the 67 expected names exactly once, correct shapes and source-line metadata, and finite numeric values. Masks must contain Booleans. It reloads your model in 64-bit and replaces its position buffer with the by-hand position values, then captures the real computation with hooks. It compares each numeric entry using $|\text{error}| \le 10^{-9} + 10^{-9}|\text{reference}|$. This tolerance allows floating-point rounding without mixing 32-bit and 64-bit computations. It is a tested tolerance for this tiny configuration, not a bound proved for all seeds. Masks must agree exactly. Masked scores must equal `F32_MIN`; the check maps the 64-bit model's finite-minimum sentinel to this stored value before comparison. It rejects the lesson's own case (seed 0 with the shared batch), so the transcripts above cannot be handed in: the file must be your own. It fails on a fresh clone because the file does not exist yet.

### 🗣 Speak: explain it out loud

**1. The 2-minute explanation.** Fill in and record (claim → why → evidence → caveat):

- *Claim:* "Every number a Transformer produces can be reproduced with a calculator; the code hides nothing."
- *Why:* "The forward pass is only ____ kinds of operation: ____."
- *Evidence:* "I recomputed ____ intermediate tables in pure Python and the largest difference from the real model was ____."
- *Caveat:* "This was one tiny model with ____; it shows the code is the whole computation, not that ____."

**2. Whiteboard task.** From memory, draw the data flow for one encoder layer and one decoder layer with the shape of every arrow for S = 4, T = 3, D = 4, H = 2. Then derive the parameter count 464 from the formulas of section 10.18 without looking.

**3. The 150-word abstract.** Write an abstract of at most 150 words in paper voice about the measured result of section 10.15: the precise claim (67 entries, tolerance, seeds), the method (pure-Python recomputation, hooks and a line tracer) and the hedge (one layer, one sentence, evaluation mode).

**4. The ten-minute spoken explanation.** Rehearse this script until you can give it without reading. It is written to be spoken at a steady pace in about ten minutes.

> **Minute 1: what the model is for.** "A Transformer is a function. It takes two lists of whole numbers. The first list is a source sentence, already cut into tokens. The second is the part of the output sentence written so far. It returns, for every position of the output, one score per word in the vocabulary. A high score means: this word is likely to come next. Everything between input and output is additions, multiplications, one exponential function, one square root, and a maximum with zero. I will go through it in the order the numbers flow."
>
> **Minute 2: tokens become vectors.** "Each token id selects one row of a table called the embedding table. The row is a list of d-model numbers; in the original paper d-model is 512. We multiply the row by the square root of d-model. Then we add a second list of the same length that depends only on the position: sines and cosines of the position at different wavelengths. Now each position holds a vector that says what the token is and where it stands. These signals supply explicit position information. Without them the encoder cannot distinguish source order. The decoder also receives an ordering constraint from its causal mask."
>
> **Minute 3: attention, the central operation.** "Attention lets each position collect information from other positions. Each position's vector is multiplied by three learned matrices to give a query, a key and a value. The query says what this position is looking for. The key says what a position offers. To decide how much position i takes from position j, we take the dot product of query i with key j and divide by the square root of the key length. That gives a score for every pair of positions. We turn each row of scores into weights with softmax, so that the weights are positive and add to one. The new vector for position i is the weighted average of all the value vectors."
>
> **Minute 4: masks.** "Two kinds of position must not be looked at. Padding positions are filler, so their scores are replaced by a hugely negative number before the softmax, and their weight becomes exactly zero. In the decoder, a position must not see later positions, because those are the words it is being trained to predict. So the score table gets the same treatment above the diagonal. That one triangular mask is what makes the model predict the next word instead of copying it."
>
> **Minute 5: several heads.** "The model does not do this once per layer; it does it h times in parallel, eight in the paper. The query, key and value vectors are cut into h equal pieces, and each piece runs its own attention with its own weights. Each of those is a head. One head can follow the previous word while another follows the subject of the sentence. The h results are placed side by side again and multiplied by one more matrix, which mixes the heads."
>
> **Minute 6: residual and normalisation.** "The result of attention is added to the vector that went in. That addition is a residual connection: the block only has to compute a correction. The addition has an identity path, but the following layer normalisation can still shrink or remove gradient directions. For each position, subtract the mean of its numbers and divide by the square root of variance plus epsilon, then apply a learned scale and shift. This keeps the numbers in a steady range through many layers."
>
> **Minute 7: the feed-forward network.** "Next, each position, on its own, goes through a small two-layer network: a matrix that widens the vector by a factor of four in the paper, a ReLU that sets negative numbers to zero, and a matrix that narrows it again. Attention moves information between positions; the feed-forward network transforms the information at one position. It is followed by the same residual addition and normalisation. Attention plus feed-forward is one encoder layer. The paper stacks six."
>
> **Minute 8: the decoder.** "The decoder layer has three parts instead of two. First, masked self-attention over the output written so far. Second, cross-attention: the queries come from the decoder, but the keys and values come from the encoder's final output. This is the only path from the source sentence to the output. Third, a feed-forward network. Each part has its residual addition and normalisation. After the last decoder layer, each position's vector is multiplied by the embedding table once more, used this time as an output layer, to give one score per vocabulary word. Those scores are the logits."
>
> **Minute 9: the loss and learning.** "For training we know the correct next word at every position. We turn the logits into log-probabilities with log-softmax. The loss is the average, over positions, of minus the log-probability of the correct word, with one refinement called label smoothing: the target puts 0.9 on the correct word and shares 0.1 among the others, so the model is not pushed to be infinitely sure. Then for every weight we compute the gradient, the slope of the loss with respect to that weight, with the chain rule, working backwards from the loss. The Adam optimiser updates each weight using a running average of gradients, scaled by a running average of their squares. A later update can point against the direction suggested by the current gradient. Its learning rate first rises and then falls."
>
> **Minute 10: evidence and limits.** "How do I know this description is complete? I wrote the forward pass in pure Python, lists and the math module only, and recorded 67 intermediate tables for a tiny model. I captured the same 67 tables from the real PyTorch model. They agree to within one millionth; the remainder is 32-bit rounding. I nudged one weight, measured the slope of the loss, and it differs from the 64-bit autograd gradient by about eight billionths; both round to the same value at seven decimal places. The paper's base model differs from my tiny model only in configuration numbers: its parameter count, 63 million in this implementation, follows from the same formulas. What my check does not show is why training works or what the heads learn; those are separate questions."

**5. Fifteen questions a senior researcher asks, with model answers.**

1. *Why divide the scores by $\sqrt{d_k}$ and not by $d_k$?* *If all components of both vectors are mutually independent, have mean zero and variance one, their dot product has variance $d_k$ and standard deviation $\sqrt{d_k}$. Dividing by it keeps the score variance at one under these assumptions and reduces the risk of softmax saturation (paper §3.2.1, footnote 4). Dividing by $d_k$ would shrink them too far and flatten the weights.*
2. *Your by-hand values differ from the model by $7 \times 10^{-7}$. Why is that not a bug?* *The by-hand code uses 64-bit arithmetic on the same 32-bit weights. One 32-bit rounding unit near 1 is $1.2 \times 10^{-7}$; a few accumulated units explain it. Error size alone cannot distinguish rounding from a bug. The $n-1$ variance mistake gives a large error here (0.125), but another bug could give a small one. Compare matching constants and precision before drawing a conclusion.*
3. *What breaks if you remove the positional encoding?* *Without position signals, encoder self-attention is permutation-equivariant: shuffling its inputs and padding mask shuffles its outputs the same way. Cross-attention cannot distinguish that reordering of source keys and values. The decoder still has its causal mask, which restricts each position to a different prefix; the same permutation claim does not hold under a fixed causal mask.*
4. *Why is the mask applied before the softmax and not after?* *Zeroing weights after the softmax leaves a row that no longer adds to 1 and lets the blocked scores influence the normaliser. Masking the scores makes the softmax redistribute all weight over permitted keys.*
5. *Why does the implementation use the most negative float and not $-\infty$?* *A fully masked row with $-\infty$ gives $\infty - \infty$, which is NaN, and one NaN spreads through the whole batch. The finite minimum gives a uniform row. I produced both cases in section 10.7.*
6. *Where does information cross from the source to the target?* *Only in cross-attention: keys and values are computed from the encoder output. In the ledger, entries 45, 46, 48 and 49 are the only decoder entries with four rows, one per source position.*
7. *Why tie the embedding table to the output layer?* *The paper does it (§3.4). It saves two further copies of the $V \cdot D$ table, each 18.9 million parameters in the base model, and makes "the vector for a word" and "the direction that scores that word" the same thing. It requires a shared vocabulary.*
8. *What does the residual connection do to the gradient?* *The derivative of $x + f(x)$ with respect to $x$ is the identity plus the derivative of $f$. In this post-norm model, the complete derivative is $J_{\mathrm{LN}}(I+J_f)$: the LayerNorm Jacobian times the identity plus the sub-layer Jacobian. A Jacobian is the matrix of output derivatives with respect to inputs. LayerNorm can shrink or annihilate directions. If $f=0$, shifting every input coordinate by the same amount leaves LayerNorm unchanged, so the derivative in that direction is zero.*
9. *Post-norm or pre-norm: which is this, and what changes?* *Post-norm, the paper's arrangement: normalise after the addition (line 143). Pre-norm normalises the sub-layer's input and leaves the residual path free of normalisation; it trains more stably in deep stacks and needs one final normalisation.*
10. *Your Adam step moved the weight by almost the learning rate. Is that a coincidence?* *No. At step 1 the bias-corrected moments are $g$ and $g^2$, so the update is $\text{lr}\cdot g/(|g|+\epsilon)$, approximately the learning rate times the sign of the gradient, for every weight whose gradient magnitude is much larger than epsilon; a weight with zero gradient (a dead ReLU unit, the key bias) does not move. Gradient size starts to matter only as the averages accumulate.*
11. *How would you test that your finite-difference gradient is trustworthy?* *Vary $h$ while checking that no affected ReLU input crosses zero: the central-difference error should fall as $h^2$ in a smooth interval until rounding dominates. Compare with autograd in 64-bit using matching position constants; 64-bit arithmetic also has a rounding limit. The earlier comparison with the original position buffer agrees within $8 \times 10^{-9}$ at $h = 10^{-5}$.*
12. *Where is the compute in the base model?* *For short sentences, in the generator ($T \cdot D \cdot V$) and the feed-forward blocks (the generator is the largest single operation, 27 to 30 % here; the twelve feed-forward blocks together are larger). The attention score term $T^2 D$ grows with the square of the length and takes over only for long sequences.*
13. *What does label smoothing cost?* *The loss can no longer reach 0; its floor is the entropy of the smoothed target. The paper reports that it hurts perplexity but improves accuracy and BLEU (§5.4).*
14. *Why does the key bias get a zero gradient in the NumPy cross-check?* *Adding a constant vector to every key adds the same amount to every score in a row. Softmax is unchanged by a common shift, so the loss does not depend on that bias.*
15. *What does this exercise not tell you?* *Anything about generalisation, training dynamics or what the heads represent. It verifies that the implementation is the stated arithmetic, on one tiny configuration in evaluation mode.*

### 📓 Act: the researcher's log

Copy `code/research/research_log_template.md` to `work/day0/transformer_lbl/part10/log.md` and fill in one entry.

- **Date:** ____
- **Question:** Is there any number in the model's forward pass that the visible lines of `code/transformer.py` do not explain?
- **Prediction:** your two predictions from the 🧠 block, copied before you saw section 10.15.
- **Result:** the worst difference and its entry for seed 0, the range over five seeds from your `seeds.txt`, and the `check-ledger` line for your own ledger.
- **Surprise:** ____ (for example: which entry was worst; that the first Adam step ignores the gradient's size).
- **Next:** ____

**Score the prediction.** Hit: your power of ten matched the measured worst difference. Near: one power of ten away. Miss: further. Score the "early or late" guess separately, and write one sentence on why a late entry is not always the worst.

**Open questions this lesson leaves.**

1. Why does training need a warmup at all? See Chapter 18, `18_optimization_deep_dive.md`, and the [Adam explainer](../paper/explainers/kingma_adam_1412.6980.md).
2. What do individual heads compute in a trained model? See Chapter 20, `20_inside_a_trained_transformer.md`.
3. How large can the 32-bit against 64-bit difference grow in a deep model? See Chapter 40, `40_numerics_and_mixed_precision.md`.
4. Why does the paper's Table 3 print 65 million parameters? See Chapter 21, `21_the_annotated_paper.md`.

**Submit for critique.** Paste your log entry, your 150-word abstract and your seeds table into Claude or Codex with `code/research/critique_prompt.md`. It asks for a senior-researcher review against `code/research/rubric.md`. Record the critique and a three-line response in `work/day0/transformer_lbl/part10/critique.md`.

---

## ✅ Check yourself

1. The ledger has 67 entries. Which is the first entry that depends on the source token ids, and which is the first decoder entry that depends on them? *(`src_mask`, entry 1. In the decoder, `dec.cross.k_proj`, entry 45, computed from the encoder output; entries 26 to 44 depend only on the decoder input.)*
2. Change the last source token from padding to token 4. Which entries of the encoder attention change shape? *(None. Shapes depend on the lengths only. The values change: column 3 of every weight row is no longer zero.)*
3. Recompute `enc.self.attn[head 0][0]` if the mask were not applied. *(Take the four unmasked scores of section 10.7, subtract the largest, 0.376128, and exponentiate: 1.000000, 0.499376, 0.484664 and, new, $e^{-2.981793 - 0.376128} = e^{-3.357921} \approx 0.034808$ (six decimal places). The sum is $1.984040 + 0.034808 = 2.018848$. Divide: 0.495332, 0.247357, 0.240070, 0.017241. The padding key would take 1.7% of the attention, and the three real keys would each lose a little.)*
4. The weight of section 10.16 sits in row 0 of `w_o`. Which column of `dec.cross.out` can it change directly? *(Column 0 only; row $r$ of the weight matrix produces output entry $r$.)*
5. Why do entries 1 to 54 not change when that weight is nudged, although some are in the decoder? *(They are computed before `dec.cross.out`. A forward pass has no feedback: a value depends only on values computed earlier.)*
6. How many multiplications does the generator need for the tiny model, and why is it the largest single line of the count for the base model? *($T \cdot D \cdot V = 3 \times 4 \times 8 = 96$. In the base model $V = 37000$ is far larger than $D = 512$ or $D_\text{ff} = 2048$: per target token the generator costs $D \cdot V$ multiplications and one feed-forward block $2 \cdot D \cdot D_\text{ff}$, and $37000 > 2 \times 2048$. It is the largest line, not the largest share: the six encoder layers together cost more, as section 10.18 shows.)*
7. State in one sentence what section 10.15 proves and what it does not. *(It proves that for this model and batch the by-hand tables equal the real intermediate values within $10^{-6}$; it does not prove it for all inputs, and it says nothing about learning.)*

## Sources

Accessed 2026-12-08. The supporting phrase for each is recorded in `runs/transformer_lbl_20261208/part10/sources_checked.md`.

**Primary sources**

1. Vaswani, Shazeer, Parmar, Uszkoreit, Jones, Gomez, Kaiser, Polosukhin. "Attention Is All You Need." arXiv:1706.03762, 2017. <https://arxiv.org/abs/1706.03762>; text on disk at `paper/attention_is_all_you_need.txt`. Sections 10.4 to 10.14, 10.17, 10.18.
2. Ba, Kiros, Hinton. "Layer Normalization." arXiv:1607.06450, 2016. <https://arxiv.org/abs/1607.06450>. Sections 10.2, 10.9.
3. He, Zhang, Ren, Sun. "Deep Residual Learning for Image Recognition." arXiv:1512.03385, 2015. <https://arxiv.org/abs/1512.03385>. Section 10.9.
4. Kingma, Ba. "Adam: A Method for Stochastic Optimization." arXiv:1412.6980, 2014. <https://arxiv.org/abs/1412.6980>. Section 10.17.
5. PyTorch documentation, `torch.nn.Linear`. <https://docs.pytorch.org/docs/stable/generated/torch.nn.Linear.html>. Sections 10.2, 10.6.
6. PyTorch documentation, `torch.nn.LayerNorm`. <https://docs.pytorch.org/docs/stable/generated/torch.nn.LayerNorm.html>. Sections 10.2, 10.9.
7. PyTorch documentation, `torch.nn.Embedding`. <https://docs.pytorch.org/docs/stable/generated/torch.nn.Embedding.html>. Section 10.5.
8. PyTorch documentation, Type Info (`torch.finfo`). <https://docs.pytorch.org/docs/stable/type_info.html>. Section 10.7.
9. PyTorch documentation, `torch.Tensor.tolist`. <https://docs.pytorch.org/docs/stable/generated/torch.Tensor.tolist.html>. Section 10.2.
10. PyTorch documentation, `torch.nn.Module` (`register_forward_hook`). <https://docs.pytorch.org/docs/stable/generated/torch.nn.Module.html>. Section 10.15.
11. PyTorch documentation, `torch.Tensor.backward`. <https://docs.pytorch.org/docs/stable/generated/torch.Tensor.backward.html>. Section 10.16.
12. PyTorch documentation, `torch.optim.Adam`. <https://docs.pytorch.org/docs/stable/generated/torch.optim.Adam.html>. Section 10.17.
13. PyTorch documentation, `torch.optim.lr_scheduler.LambdaLR`. <https://docs.pytorch.org/docs/stable/generated/torch.optim.lr_scheduler.LambdaLR.html>. Section 10.17.
14. Python documentation, `sys.settrace`. <https://docs.python.org/3/library/sys.html#sys.settrace>. Section 10.15.
15. Python documentation, `math`. <https://docs.python.org/3/library/math.html>. Section 10.2.

**Secondary sources to expand with**

- The Annotated Transformer (Harvard NLP), <https://nlp.seas.harvard.edu/annotated-transformer/>: the paper's text interleaved with a PyTorch implementation; compare its classes with `code/transformer.py`.
- [Chapter 15](15_backprop_by_hand.md) of this program: every gradient formula that section 10.16 measures.
- [Chapter 8](08_math_deep_dive.md) of this program: the derivations (variance of a dot product, the softmax Jacobian, the exact parameter count).
- Szegedy, Vanhoucke, Ioffe, Shlens, Wojna. "Rethinking the Inception Architecture for Computer Vision." arXiv:1512.00567, 2015, <https://arxiv.org/abs/1512.00567> ([explainer](../paper/explainers/szegedy_inception_v3_label_smoothing_1512.00567.md)): the paper's reference [36] for label smoothing.

**Unverified claims**

- That the Szegedy paper is where label smoothing was introduced: its title, authors and date were confirmed today, and the Transformer paper cites it for label smoothing (§5.4, reference [36]), but its body was not opened today. (unverified)
- The Annotated Transformer page loaded with its title today, but its body was not readable by the checking tool; the one-line description above is from earlier knowledge. (unverified)
- The `sys.settrace` description was checked against a summary of the documentation page, not a verbatim quotation; the behaviour itself is demonstrated by the runnable example in section 10.15.

Next: return to the [section map](00_transformer_line_by_line_0_map_and_how_to_read.md), or continue to [Chapter 15: Backpropagation through a whole Transformer, by hand →](15_backprop_by_hand.md)
