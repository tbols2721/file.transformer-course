# The Transformer, line by line 5: The decoder and the full model

> **Level:** 201. Assumes you can run a Python file and read a `class` ([Chapter 4](04_coding_from_zero.md)). Everything else is defined here at first use. Parts 1 to 4 of this section teach the pieces this lesson assembles; each is re-taught in two or three sentences where it is needed.
> **Goal:** Read every line of `DecoderLayer`, `Decoder` and `Transformer` in `code/transformer.py` aloud, state the type and shape of every name before and after each line, compute one cross-attention row and one logit by hand, and rebuild `forward` from separate steps that match the model exactly.
> **Code:** [part5.py](../code/transformer_lbl/part5.py) and [tests](../code/transformer_lbl/test_part5.py); the lines taught are [code/transformer.py](../code/transformer.py) 176–210 and 265–314 · notebook: [notebooks/nb00t_5_decoder_and_full_model.ipynb](../notebooks/nb00t_5_decoder_and_full_model.ipynb).
> **Time:** Four to six sittings of about 45 minutes. One numbered section per sitting is a good pace.

This is part 5 of the section "The Transformer, line by line". The section quotes and explains every line of the program's reference implementation of the paper "Attention Is All You Need" (Vaswani et al., 2017, arXiv:1706.03762). This part covers 85 lines: the decoder layer, the decoder stack, and the class that joins the embeddings, the encoder, the decoder and the output layer into one model.

**Where this part sits.**

| Part | File | What it gives this lesson |
|---|---|---|
| 0 | [the map and how to read tensor code](00_transformer_line_by_line_0_map_and_how_to_read.md) | the notation and the reading method |
| 1 | [configuration, embeddings, positions](00_transformer_line_by_line_1_config_embeddings_positions.md) | `TransformerConfig`, `Embeddings`, `PositionalEncoding` |
| 2 | [attention and masks](00_transformer_line_by_line_2_attention_and_masks.md) | `scaled_dot_product_attention`, `make_pad_mask`, `make_tgt_mask` |
| 3 | [multi-head attention](00_transformer_line_by_line_3_multi_head_attention.md) | `MultiHeadAttention` |
| 4 | [feed-forward, residual, normalisation, encoder](00_transformer_line_by_line_4_feed_forward_residual_norm_encoder.md) | `PositionwiseFeedForward`, `SublayerConnection`, `EncoderLayer`, `Encoder` |
| **5** | **this lesson** | `DecoderLayer`, `Decoder`, `Transformer` |
| 6 | [loss, schedule, training step](00_transformer_line_by_line_6_loss_schedule_training_step.md) | the softmax inside the loss, the shift that makes `tgt_in` and `tgt_out` |
| 7 | [greedy and beam decoding](00_transformer_line_by_line_7_greedy_and_beam_decoding.md) | how `encode` and `decode` are called one token at a time |

**The same ground, faster.** [Chapter 6](06_attention_intuition.md) explains the three uses of attention with a small example. [Chapter 7](07_transformer_architecture.md) walks through the paper's Figure 1, weight tying and teacher forcing in a few pages. [Chapter 8](08_math_deep_dive.md) derives the exact parameter count of the base model. [Chapter 9](09_build_it_yourself.md) has you type a simpler decoder yourself. [Chapter 10](10_training_and_inference.md) covers training against generation. [Chapter 15](15_backprop_by_hand.md) does the backward pass. This lesson is the slow version: one or two source lines at a time.

## 5.0 How to read this lesson

### The listing convention

Every quotation of the source file is announced by a comment that names the file and the line range. The test file checks that each quotation is still identical to the file, and that lines 176–210 and 265–314 are all quoted at least once.

### The tiny model and the tiny batch

Every number in this lesson comes from one small model and one small batch, shared by all parts of the section ([common.py](../code/transformer_lbl/common.py)). A **batch** is a group of examples processed together. A **token** is one unit of text, stored as an integer called its **token id**.

The shape letters, with the value each has in the tiny model:

| Letter | Say | Meaning | Value here |
|---|---|---|---|
| `B` | "batch size" | number of sentences in the batch | 1 |
| `S` | "source length" | number of token positions in the source sentence | 4 |
| `T` | "target length" | number of token positions in the decoder input | 3 |
| `D` | "d model" | length of the vector that represents one token (`d_model`) | 4 |
| `H` | "number of heads" | number of attention heads (`n_heads`) | 2 |
| `Dk` | "d k" | length of one head's query or key vector, `D / H` | 2 |
| `V` | "vocabulary size" | number of different token ids | 8 |

The other settings: one encoder layer and one decoder layer (`n_layers=1`), a feed-forward width of 8 (`d_ff=8`), dropout 0.0 (so nothing is random after construction), the paper's order of normalisation (`pre_norm=False`), and `pad_idx=0` (token id 0 is padding).

A **shape** is the tuple of sizes of a tensor, one size per dimension. We write shapes in round brackets. `(B, T, D)` is read "B by T by D". With the tiny values it is `(1, 3, 4)`: one sentence, three positions, four numbers per position.

### How to run the transcripts

Each transcript below is printed by one named item of `part5.py`. Run any of them from the repository root. The command is printed above each transcript. To see the list of names:

```bash
OMP_NUM_THREADS=4 .venv/bin/python code/transformer_lbl/part5.py --list
```

Every output labelled **[run here]** was produced on the CPU workstation with exactly the command shown. Statements labelled **[from docs]** quote the official documentation page that is linked; each page was opened on 2026-12-08.

### 🧠 Think: the question behind this lesson

The decoder has two sources of information: the target tokens it has produced so far, and the source sentence. How does one layer read both, and how is it prevented from reading what it must not read? Vaswani et al. (2017) answered with a layer of three sublayers and two masks ([paper explainer](../paper/explainers/attention_is_all_you_need_1706.03762.md)). Before them, the recurrent encoder–decoder models of Bahdanau et al. (2014) read the source through one attention step per output token and read their own past through a recurrent state.

The tiny source sentence is `[3, 5, 4, 0]`. Its last position is padding: a filler token that carries no meaning. The decoder's cross-attention produces, for each of the three target positions and each of the two heads, four weights over the four source positions. The weights in a row add to one.

Predict two things about the weight that lands on the padded position. (a) With the model as written: is it small, or exactly zero? (b) With the source mask removed: about how large is it on average over the six rows? A uniform spread over four positions is one quarter.

Prediction: ____ (write it in your log before continuing; section 5.4 measures (a), the 🔬 block measures (b) for three seeds)

## 5.1 The decoder's input: the target shifted right, and teacher forcing

This section owns no source line. It sets up what the decoder is given, because every later shape depends on it.

### The batch

**[run here]**

```bash
OMP_NUM_THREADS=4 .venv/bin/python code/transformer_lbl/part5.py batch
```

<!-- tlbl5:batch -->
```text
src     = [[3, 5, 4, 0]]   shape (1, 4) = (B, S)
tgt_in  = [[1, 6, 7]]      shape (1, 3) = (B, T)
tgt_out = [[6, 7, 2]]      shape (1, 3) = (B, T)

the whole target sentence   = [1, 6, 7, 2]   (1 <bos>, 6, 7, 2 <eos>)
tgt_in  = whole[:-1]        = [1, 6, 7]      equals tgt_in:  True
tgt_out = whole[1:]         = [6, 7, 2]      equals tgt_out: True
```

**What each name holds.**

- `src` is a tensor of integers with shape `(B, S) = (1, 4)`. It holds the source sentence: tokens 3, 5, 4 and one pad (0).
- `tgt_in` has shape `(B, T) = (1, 3)`. It is the **decoder input**: what the decoder reads.
- `tgt_out` has shape `(B, T) = (1, 3)`. It holds the **labels**: the token the model should predict at each position.

Token 1 is `<bos>`, "beginning of sequence". Token 2 is `<eos>`, "end of sequence". The whole target sentence is `[1, 6, 7, 2]`: begin, 6, 7, end. It has four tokens, and it yields three prediction tasks:

- after `<bos>`, predict 6;
- after `<bos>`, 6, predict 7;
- after `<bos>`, 6, 7, predict `<eos>`.

The decoder input is the whole sentence without its last token. The labels are the whole sentence without its first token. Position by position, the label is the token one place to the right of the input token.

**Say it aloud.** "`tgt_in` is the target shifted right: every label has moved one position to the right, and `<bos>` fills the empty first place."

**The Python mechanics: slicing.** `whole[:-1]` reads "whole, up to but not including the last". `whole[1:]` reads "whole, from index one to the end". Try it on a three-element list first, then on the target.

<!-- tlbl5:py -->
```python
letters = ["a", "b", "c"]
print(letters[:-1], letters[1:])

import torch
whole = torch.tensor([[1, 6, 7, 2]])        # (B, T + 1) = (1, 4)
tgt_in = whole[:, :-1]                      # every row, all columns but the last
tgt_out = whole[:, 1:]                      # every row, all columns but the first
print(tgt_in.tolist(), tuple(tgt_in.shape))
print(tgt_out.tolist(), tuple(tgt_out.shape))
```

<!-- tlbl5:pyout -->
```text
['a', 'b'] ['b', 'c']
[[1, 6, 7]] (1, 3)
[[6, 7, 2]] (1, 3)
```

`whole[:, :-1]` has two index expressions separated by a comma, one per dimension. The first, `:`, keeps every row. The second, `:-1`, keeps all columns except the last. **[from docs]** Python's tutorial introduces slices under ["Lists"](https://docs.python.org/3/tutorial/introduction.html#lists). The shift itself is not in the lines this lesson owns; the training script performs it and [part 6](00_transformer_line_by_line_6_loss_schedule_training_step.md) teaches those lines.

### Which positions each prediction may see

**[run here]**

```bash
OMP_NUM_THREADS=4 .venv/bin/python code/transformer_lbl/part5.py teacher-forcing
```

<!-- tlbl5:teacher-forcing -->
```text
tgt_mask shape (1, 1, 3, 3) = (B, 1, T, T); True = may look

  [True  False False]
  [True  True  False]
  [True  True  True ]

position t | decoder input tgt_in[t] | positions it may see | tokens it may see | label tgt_out[t]
    0      | 1 <bos>                 | [0]                  | [1]               | 6
    1      | 6                       | [0, 1]               | [1, 6]            | 7
    2      | 7                       | [0, 1, 2]            | [1, 6, 7]         | 2 <eos>
```

`tgt_mask` is the decoder's mask. It is built by `make_tgt_mask` ([part 2](00_transformer_line_by_line_2_attention_and_masks.md)): `True` means "this row may look at this column". Row `t` is the position that asks; column `j` is the position looked at.

**Read the table aloud, one row at a time.**

- "At position 0 the decoder input is `<bos>`. Position 0 may see position 0 only. From the token `<bos>` alone, and the source, the model must predict 6."
- "At position 1 the decoder input is 6. Position 1 may see positions 0 and 1: the tokens `<bos>` and 6. It must predict 7."
- "At position 2 the decoder input is 7. Position 2 may see positions 0, 1 and 2. It must predict `<eos>`."

Now look at what position 0 must *not* see. Its label is 6. Token 6 sits in the decoder input at position 1. If position 0 could look at position 1, it could copy its own answer. The mask's row 0 is `[True, False, False]`, so it cannot.

**The paper's words.** §3.1 says: "We also modify the self-attention sub-layer in the decoder stack to prevent positions from attending to subsequent positions. This masking, combined with fact that the output embeddings are offset by one position, ensures that the predictions for position i can depend only on the known outputs at positions less than i." The paper counts output positions from 1, so "positions less than i" there are our input positions `0` to `t`. Figure 1 of the paper labels the decoder's input "Outputs (shifted right)" (the label is inside the figure image, so the text file on disk does not contain it; [Chapter 7](07_transformer_architecture.md) reproduces it under that heading).

**Teacher forcing.** During training the decoder input is the *true* target, not the model's own earlier guesses. That practice is called **teacher forcing**: the "teacher" (the data) forces the correct earlier tokens into the input, whatever the model would have guessed. It has one large benefit: all `T` predictions are computed in one pass, because all `T` inputs are known in advance. During generation there is no true target, and the model's own outputs are fed back one at a time ([part 7](00_transformer_line_by_line_7_greedy_and_beam_decoding.md)).

**Why both the shift and the mask are needed.** The shift alone is not enough: without the mask, position 0 sees position 1 and copies. The mask alone is not enough: without the shift, the input at position `t` would be the label at position `t`, and the mask lets a position see itself. Section 5.3 runs the first experiment.

**Check yourself.** A target sentence is `[1, 4, 4, 3, 2]`. Write `tgt_in`, `tgt_out`, and the tokens the prediction at position 2 may see. *(`tgt_in = [1, 4, 4, 3]`, `tgt_out = [4, 4, 3, 2]`. Position 2 may see positions 0, 1, 2 of `tgt_in`: tokens 1, 4, 4. Its label is 3.)*

## 5.2 `DecoderLayer.__init__`: six parts (lines 176–187)

<!-- lbl:code/transformer.py:176-178 -->
```python
# ---------------------------------------------------------------------------
# Sec 3.1 -- Decoder layer and stack (adds masked self-attn + cross-attn)
# ---------------------------------------------------------------------------
```

Three comment lines. Python ignores every line that starts with `#`. The comment names the paper section (§3.1) and says what the decoder adds to the encoder layer: a masked self-attention and a cross-attention.

**The paper's words, §3.1.** "In addition to the two sub-layers in each encoder layer, the decoder inserts a third sub-layer, which performs multi-head attention over the output of the encoder stack."

A **sublayer** is one of the computing blocks inside a layer. The encoder layer has two: self-attention, then feed-forward. The decoder layer has three: masked self-attention, cross-attention, feed-forward.

<!-- lbl:code/transformer.py:179-181 -->
```python
class DecoderLayer(nn.Module):
    def __init__(self, cfg: TransformerConfig):
        super().__init__()
```

**Say it aloud.** "Class DecoderLayer, a subclass of n-n dot Module. Define dunder init, taking self and cfg, which is a TransformerConfig. Call the parent class's dunder init."

**The mechanics.**

- `class DecoderLayer(nn.Module):` defines a new type. The name in round brackets is its **parent class**: `DecoderLayer` inherits every method of `nn.Module`.
- `def __init__(self, cfg: TransformerConfig):` defines the **constructor**, the function Python runs when you write `DecoderLayer(cfg)`. `self` is the new object being built. `cfg: TransformerConfig` is a **type hint**: a note to the reader that `cfg` is expected to be a `TransformerConfig`. Python does not enforce it.
- `super().__init__()` runs `nn.Module`'s own constructor. It creates the empty registries in which PyTorch records parameters and submodules. **[from docs]** [`torch.nn.Module`](https://docs.pytorch.org/docs/stable/generated/torch.nn.Module.html): "an `__init__()` call to the parent class must be made before assignment on the child."

**What each name holds.** Before line 181, `self` is a bare object. After line 181, `self` can register submodules. `cfg` is the tiny configuration; it is only read.

**A common mistake: leaving out `super().__init__()`.** The next line then fails. Produced for real:

<!-- tlbl5:py -->
```python
import torch.nn as nn

class Broken(nn.Module):
    def __init__(self):
        self.layer = nn.Linear(1, 1)      # no super().__init__() first

try:
    Broken()
except AttributeError as e:
    print("AttributeError:", e)
```

<!-- tlbl5:pyout -->
```text
AttributeError: cannot assign module before Module.__init__() call
```

<!-- lbl:code/transformer.py:182-183 -->
```python
        self.self_attn = MultiHeadAttention(cfg.d_model, cfg.n_heads, cfg.dropout)
        self.cross_attn = MultiHeadAttention(cfg.d_model, cfg.n_heads, cfg.dropout)
```

**Say it aloud.** "self dot self-attn is a MultiHeadAttention built from cfg's d-model, cfg's n-heads and cfg's dropout. self dot cross-attn is a second MultiHeadAttention built from the same three numbers."

**What each name holds.** `MultiHeadAttention` is the class from [part 3](00_transformer_line_by_line_3_multi_head_attention.md). In three sentences: it holds four linear layers `w_q`, `w_k`, `w_v`, `w_o`, each mapping `D` numbers to `D` numbers. Its `forward(query, key, value, mask)` projects the three inputs, splits each into `H` heads of `Dk` numbers, runs scaled dot-product attention in every head, joins the heads and applies `w_o`. Its output has the shape of `query`.

The two objects are the same *class* with the same *sizes*, and they are different *objects* with different weights. Nothing in these two lines says "self" or "cross". The difference between self-attention and cross-attention is entirely in what `forward` passes to them (lines 191 and 193). In the tiny model each holds 80 numbers: four weight matrices of 4 × 4 = 16 and four bias vectors of 4, so 4 × (16 + 4) = 80.

**Why assignment to `self.` matters.** Assigning a module to an attribute of a module *registers* it. **[from docs]** [`torch.nn.Module`](https://docs.pytorch.org/docs/stable/generated/torch.nn.Module.html): "Submodules assigned in this way will be registered, and will also have their parameters converted when you call `to()`, etc." Registered means: `layer.parameters()` finds the weights, so the optimiser can train them.

<!-- lbl:code/transformer.py:184-184 -->
```python
        self.ffn = PositionwiseFeedForward(cfg.d_model, cfg.d_ff, cfg.dropout)
```

**Say it aloud.** "self dot f-f-n is a PositionwiseFeedForward built from d-model, d-f-f and dropout."

`PositionwiseFeedForward` is from [part 4](00_transformer_line_by_line_4_feed_forward_residual_norm_encoder.md): two linear layers with a ReLU between them (a **ReLU** replaces every negative number by 0 and keeps the rest), `D → d_ff → D`, applied to each position separately. In the tiny model it holds (4 × 8 + 8) + (8 × 4 + 4) = 40 + 36 = 76 numbers.

<!-- lbl:code/transformer.py:185-187 -->
```python
        self.sub1 = SublayerConnection(cfg.d_model, cfg.dropout, cfg.pre_norm)
        self.sub2 = SublayerConnection(cfg.d_model, cfg.dropout, cfg.pre_norm)
        self.sub3 = SublayerConnection(cfg.d_model, cfg.dropout, cfg.pre_norm)
```

**Say it aloud.** "self dot sub-one, sub-two and sub-three are three SublayerConnections, each built from d-model, dropout and the pre-norm flag."

`SublayerConnection` is also from part 4. It owns one layer normalisation and one dropout. Called as `sub(x, f)`, with `pre_norm=False`, it returns `LayerNorm(x + Dropout(f(x)))`: run the function `f` on `x`, then add the result to `x` (the **residual connection**). LayerNorm subtracts each position's mean and divides by the square root of its variance plus a small positive constant, `eps`. It then scales and shifts by learned vectors. The constant prevents division by zero; it also means the normalised standard deviation need not be exactly 1 (section 5.5). The second argument `f` is a *function*, not a tensor. That detail drives the `lambda` on line 191.

There is one `SublayerConnection` per sublayer because each owns its own `LayerNorm`, and each `LayerNorm` has its own 2 × `D` = 8 learned numbers.

**The paper's words, §3.1.** "Similar to the encoder, we employ residual connections around each of the sub-layers, followed by layer normalization." Residual connections are from He, Zhang, Ren and Sun (2016); layer normalisation is from Ba, Kiros and Hinton (2016). Both are in the Sources.

### The six attributes, counted

**[run here]**

```bash
OMP_NUM_THREADS=4 .venv/bin/python code/transformer_lbl/part5.py layer-init
```

<!-- tlbl5:layer-init -->
```text
type(layer) = DecoderLayer

attribute    class                      parameters
self_attn    MultiHeadAttention           80
cross_attn   MultiHeadAttention           80
ffn          PositionwiseFeedForward      76
sub1         SublayerConnection            8
sub2         SublayerConnection            8
sub3         SublayerConnection            8
             one DecoderLayer            260

name inside the layer            shape     numel
self_attn.w_q.weight             (4, 4)      16
self_attn.w_q.bias               (4,)         4
self_attn.w_k.weight             (4, 4)      16
self_attn.w_k.bias               (4,)         4
self_attn.w_v.weight             (4, 4)      16
self_attn.w_v.bias               (4,)         4
self_attn.w_o.weight             (4, 4)      16
self_attn.w_o.bias               (4,)         4
cross_attn.w_q.weight            (4, 4)      16
cross_attn.w_q.bias              (4,)         4
cross_attn.w_k.weight            (4, 4)      16
cross_attn.w_k.bias              (4,)         4
cross_attn.w_v.weight            (4, 4)      16
cross_attn.w_v.bias              (4,)         4
cross_attn.w_o.weight            (4, 4)      16
cross_attn.w_o.bias              (4,)         4
ffn.w_1.weight                   (8, 4)      32
ffn.w_1.bias                     (8,)         8
ffn.w_2.weight                   (4, 8)      32
ffn.w_2.bias                     (4,)         4
sub1.norm.weight                 (4,)         4
sub1.norm.bias                   (4,)         4
sub2.norm.weight                 (4,)         4
sub2.norm.bias                   (4,)         4
sub3.norm.weight                 (4,)         4
sub3.norm.bias                   (4,)         4
sum                                         260
```

**How to think.** An expert reading a constructor asks three questions in order. (1) Which objects hold weights? Here: two attentions, one feed-forward, three normalisations. (2) Do any two attributes share an object? Here: no. (3) What is the total, and can I get it by arithmetic? 80 + 80 + 76 + 8 + 8 + 8 = 260. The transcript's 26 tensors add to the same 260.

**Why the line is there: what an encoder layer lacks.** An `EncoderLayer` has lines identical to 182, 184, 185 and 186. The decoder adds exactly line 183 (the second attention) and line 187 (its residual-and-norm wrapper): 80 + 8 = 88 more parameters, 172 + 88 = 260.

**Check yourself.** With the paper's base sizes (`D = 512`, `d_ff = 2048`), how many parameters does one `MultiHeadAttention` hold? *(4 × (512 × 512 + 512) = 4 × 262,656 = 1,050,624.)*

## 5.3 `DecoderLayer.forward`, sublayer 1: masked self-attention (lines 188–191)

<!-- lbl:code/transformer.py:188-189 -->
```python

    def forward(self, x, memory, src_mask, tgt_mask):
```

Line 188 is blank; it separates the two methods.

**Say it aloud.** "Define forward, taking self, x, memory, source mask and target mask."

**What each name holds on entry.**

| Name | Type | Shape letters | Shape here | Meaning |
|---|---|---|---|---|
| `x` | float tensor | `(B, T, D)` | `(1, 3, 4)` | the decoder's running representation of the target positions |
| `memory` | float tensor | `(B, S, D)` | `(1, 4, 4)` | the encoder's output: one vector per source position |
| `src_mask` | boolean tensor | `(B, 1, 1, S)` | `(1, 1, 1, 4)` | `True` where the source token is real, `False` where it is padding |
| `tgt_mask` | boolean tensor | `(B, 1, T, T)` | `(1, 1, 3, 3)` | `True` where target row `t` may look at target column `j` |

"Memory" is the paper's own word for the encoder output seen from the decoder (§3.2.3: "the memory keys and values come from the output of the encoder"). `forward` is the method PyTorch runs when you call the object: `layer(x, memory, src_mask, tgt_mask)` runs `layer.forward(...)` with the same arguments.

For the first decoder layer, `x` is the embedded decoder input: each token's embedding row times √D, plus the positional encoding ([part 1](00_transformer_line_by_line_1_config_embeddings_positions.md)).

<!-- lbl:code/transformer.py:190-191 -->
```python
        # 1) masked self-attention: each target position sees only its past
        x = self.sub1(x, lambda y: self.self_attn(y, y, y, tgt_mask))
```

**Say it aloud.** "x becomes self dot sub-one of x and a function. The function takes y and returns self dot self-attn of y, y, y and the target mask."

**The Python mechanics: `lambda`.** `lambda y: expression` creates a small unnamed function of one argument `y` that returns `expression`. **[from docs]** [Python reference, lambdas](https://docs.python.org/3/reference/expressions.html#lambda): "Lambda expressions (sometimes called lambda forms) are used to create anonymous functions." Three-element practice first:

**[run here]**

```bash
OMP_NUM_THREADS=4 .venv/bin/python code/transformer_lbl/part5.py three-element-lambda
```

<!-- tlbl5:three-element-lambda -->
```text
double = lambda y: 2 * y
double(3)            -> 6
type(double)         -> function

def apply(x, f): return x + f(x)
apply(3, double)     -> 9      (3 + 2*3)

scale = 10
apply(3, lambda y: scale * y) -> 33   (3 + 10*3; the lambda reads `scale` from outside)

v = torch.tensor([1., 2., 3.])
apply(v, lambda y: y * y)     -> [2.0, 6.0, 12.0]
```

Two facts from that transcript carry over. First, a lambda is an ordinary function object: it can be passed as an argument and called later. Second, a lambda can read names from the surrounding code (`scale` above). On line 191 the lambda reads `self` and `tgt_mask` from the surrounding method.

**Why a lambda is needed here.** `self.sub1(x, f)` will call `f` with *one* argument. `self.self_attn` needs *four*: query, key, value, mask. The lambda is the adapter. It takes the one tensor `sub1` hands it, names it `y`, and passes it three times, with the mask as the fourth argument.

**Unfold the line.** With `pre_norm=False`, `self.sub1(x, f)` computes `norm(x + dropout(f(x)))`. So line 191 is these three steps:

1. `a = self.self_attn(x, x, x, tgt_mask)`: query = key = value = `x`. This is **self-attention**: the target positions look at the target positions.
2. `r = x + a`: the residual addition (dropout is 0.0 here, so it changes nothing).
3. `x = LayerNorm(r)`: normalise each position's four numbers.

**The mathematics.** For one head, the paper's Equation 1 is

$$\text{Attention}(Q, K, V) = \text{softmax}\!\left(\frac{QK^\top}{\sqrt{d_k}}\right)V .$$

**Say it aloud.** "Attention of Q, K and V equals the softmax of Q times K-transpose, divided by the square root of d-k, all times V."

$Q$ ("the queries") has one row per asking position. $K$ ("the keys") and $V$ ("the values") have one row per position looked at. $QK^\top$ is the table of dot products (a **dot product** multiplies two vectors entry by entry and adds the products): entry $(t, j)$ is the score of asking position $t$ for looked-at position $j$. $d_k$ is the length of a query vector (2 here). Softmax turns each row of scores into weights that are positive and add to 1. In self-attention all of $Q$, $K$, $V$ come from the same `x`, so the score table is `(T, T)` = 3 by 3. The mask replaces the score of every forbidden pair by the most negative number the data type can hold. With the ordinary finite scores here and at least one allowed column per row, softmax turns each masked score into weight 0; section 5.3 below checks the all-masked exception. Part 2 derives each step.

**The numbers.**

**[run here]**

```bash
OMP_NUM_THREADS=4 .venv/bin/python code/transformer_lbl/part5.py sublayer1
```

<!-- tlbl5:sublayer1 -->
```text
x (decoder input: embeddings + positions)   shape (1, 3, 4) = (B, T, D)
  [+1.6156 +1.3424 +0.0082 +1.3093]
  [+2.5759 +1.2072 -1.0313 -0.4019]
  [+1.8406 -0.8229 -0.8892 +1.5595]

self-attention weights   shape (1, 2, 3, 3) = (B, H, T, T)
 head 0  (row = target position asking, column = target position looked at)
  [+1.0000 +0.0000 +0.0000]
  [+0.4186 +0.5814 +0.0000]
  [+0.0979 +0.1375 +0.7646]
 head 1  (row = target position asking, column = target position looked at)
  [+1.0000 +0.0000 +0.0000]
  [+0.6749 +0.3251 +0.0000]
  [+0.1898 +0.4385 +0.3717]

largest weight above the diagonal (a look at the future): 0.0
row sums, head 0: [+1.0000 +1.0000 +1.0000]

self_attn(y, y, y, tgt_mask)   shape (1, 3, 4) = (B, T, D)
  [-2.0350 -0.5445 +0.4622 +1.3464]
  [-2.0245 -0.8911 +1.4020 +2.1497]
  [-2.0661 -1.9679 +1.7078 +2.0984]

x after sub1 = LayerNorm(x + self_attn(...))   shape (1, 3, 4) = (B, T, D)
  [-1.1569 -0.0699 -0.3624 +1.5891]
  [-0.3338 -0.7361 -0.6428 +1.7127]
  [-0.2556 -1.3658 +0.1963 +1.4251]
```

**Read the weights aloud.** Head 0, row 1: "position 1 puts 0.4186 on position 0, 0.5814 on itself, and exactly 0 on position 2, which is in its future." Row 0 is `[1, 0, 0]` in both heads: position 0 may see only itself, so all of its weight is there. The transcript confirms that the largest weight above the diagonal is 0.0.

**Shape ledger for this line.** `x` enters as `(1, 3, 4)`. Inside the attention the scores are `(B, H, T, T) = (1, 2, 3, 3)`. The mask `(1, 1, 3, 3)` has a 1 where the scores have `H = 2`; **broadcasting** stretches a size-1 dimension to match, so the same 3 by 3 mask applies to both heads. The attention returns `(1, 3, 4)`, the sum is `(1, 3, 4)`, the normalised result is `(1, 3, 4)`. This sublayer preserves the shape of `x`. Here both residual operands have shape `(B, T, D)`, so addition pairs their entries directly. PyTorch also permits addition of different, broadcast-compatible shapes. **[from docs]** The [broadcasting rules](https://docs.pytorch.org/docs/2.15/notes/broadcasting.html) compare sizes from the last dimension: each pair must match, have a size of 1, or have a missing dimension.

**Why the mask is there: run the experiment.** Change only the last decoder input token, from 7 to 5, and compare the logits (the model's final output scores, section 5.11) at each position.

**[run here]**

```bash
OMP_NUM_THREADS=4 .venv/bin/python code/transformer_lbl/part5.py ablate-causal
```

<!-- tlbl5:ablate-causal -->
```text
decoder input A = [[1, 6, 7]]    decoder input B = [[1, 6, 5]]   (only position 2 differs)

with the causal mask (the code as written)
  largest |logit A - logit B| at position 0, 1, 2: [0.0000 0.0000 0.3811]
with the causal mask removed (every position sees all three)
  largest |logit A - logit B| at position 0, 1, 2: [0.3725 0.1960 0.3811]
```

With the mask, positions 0 and 1 do not move at all: the difference is exactly 0.0000. Only position 2, which is allowed to see its own input, changes. With the mask removed, a change at position 2 moves the outputs at positions 0 and 1 by 0.3725 and 0.1960. That is the leak. In training, position 1's label *is* the token at input position 2, so an unmasked model learns to copy instead of to predict.

**A condition on this test: no randomness in the forward pass.** The tiny model has dropout 0.0, so two calls with the same input give the same output. A model with dropout above 0 must be put in **evaluation mode** first, with `model.eval()`, which switches dropout off. In training mode each call draws a new random dropout mask, so input A and input B differ at *every* position, masked or not, and the test proves nothing. Measured on a two-layer model with dropout 0.1: in evaluation mode the differences at positions 0, 1, 2 are 0.0000, 0.0000, 0.4072; in training mode they are 2.0226, 1.2316, 1.8522 (`runs/review_20261208/review-tlbl-a/part5_checks_output.txt`, section 6).

### What `tgt_mask` does when the target has padding

The tiny target has no padding, so the mask above shows only the causal rule. `make_tgt_mask` combines two masks with `&` ("and"): the padding mask of the target, shape `(B, 1, 1, T)`, and the causal mask, shape `(1, 1, T, T)`. Broadcasting gives `(B, 1, T, T)`. Entry `(t, j)` is `True` exactly when both rules allow it: `j ≤ t` (not the future) **and** token `j` is not padding.

**Say it aloud.** "Row t may look at column j when j is not after t and the token at j is real."

Three targets, printed with 1 for `True` and 0 for `False`: no padding, padding at the end, padding at the start.

<!-- tlbl5:py -->
```python
import sys; sys.path.insert(0, "code")
import torch
from transformer import make_tgt_mask

for tgt in ([1, 6, 7], [1, 6, 0], [0, 1, 6]):
    mask = make_tgt_mask(torch.tensor([tgt]))        # (B, 1, T, T) = (1, 1, 3, 3)
    print(tgt, mask[0, 0].int().tolist())
```

<!-- tlbl5:pyout -->
```text
[1, 6, 7] [[1, 0, 0], [1, 1, 0], [1, 1, 1]]
[1, 6, 0] [[1, 0, 0], [1, 1, 0], [1, 1, 0]]
[0, 1, 6] [[0, 0, 0], [0, 1, 0], [0, 1, 1]]
```

**Read the three results.**

1. `[1, 6, 0]`, padding at the end. The padding removes a *column*, not a row: column 2 is 0 in every row, so no position looks at the pad. Row 2, where the pad itself asks, is `[1, 1, 0]`. It still has two allowed columns, so the pad position still receives a valid set of weights (measured for head 0: 0.4362, 0.5638, 0.0000) and still produces an output vector and logits. Nothing in `forward` removes them. The loss ignores that position because its label is padding (part 6).
2. Why no row is empty in the first two cases: column 0 holds `<bos>`, a real token, and every row may look at column 0. So every row has at least one 1.
3. `[0, 1, 6]`, padding at the start. Row 0 is `[0, 0, 0]`: nothing is allowed. Part 2 showed what the attention code does with such a row: every score becomes the same most negative number, and the softmax gives equal weights to *all* columns. Measured here: row 0 becomes 0.3333, 0.3333, 0.3333, which includes positions 1 and 2, its future. Changing the last token from 6 to 5 then moves the logits at position 0 by 0.2438. The causal guarantee is broken for that row.

**The rule to keep.** "Each target position sees only its past" (the comment on line 190) is true when every sentence starts with a real token and padding comes after the real tokens. That is how this program builds its batches: the training script `code/02_train_reverse_task.py` writes `<bos>` at index 0 and leaves the padding on the right. If you ever pad on the left, check the mask for an all-`False` row. The three measurements are in `runs/review_20261208/review-tlbl-a/part5_checks_output.txt`, section 5.

**A common mistake on this line.** Writing `self.sub1(x, self.self_attn(x, x, x, tgt_mask))`, which passes a *tensor* where a *function* is expected. Produced for real:

<!-- tlbl5:py -->
```python
import sys; sys.path.insert(0, "code/transformer_lbl")
import common, torch
from transformer import make_tgt_mask

model = common.tiny_model()
layer = model.decoder.layers[0]
x = torch.zeros(1, 3, 4)
tgt_mask = make_tgt_mask(torch.tensor([[1, 6, 7]]))
try:
    layer.sub1(x, layer.self_attn(x, x, x, tgt_mask))    # a tensor, not a function
except TypeError as e:
    print("TypeError:", e)
```

<!-- tlbl5:pyout -->
```text
TypeError: 'Tensor' object is not callable
```

**Check yourself.** Why does line 191 write `y` three times and not `x` three times? *(Because `sub1` decides what the sublayer receives. With `pre_norm=True` it passes the normalised `x`, not `x` itself. Writing `y` lets the same line serve both orders. With `x` written inside the lambda, the pre-norm variant would silently attend over un-normalised inputs.)*

## 5.4 Sublayer 2: cross-attention (lines 192–193)

<!-- lbl:code/transformer.py:192-193 -->
```python
        # 2) encoder-decoder ("cross") attention: Q from decoder, K,V from encoder
        x = self.sub2(x, lambda y: self.cross_attn(y, memory, memory, src_mask))
```

**Say it aloud.** "x becomes self dot sub-two of x and a function. The function takes y and returns self dot cross-attn of y, memory, memory and the source mask."

Compare this line with line 191 one argument at a time.

| Argument | Line 191 (self-attention) | Line 193 (cross-attention) |
|---|---|---|
| query | `y` (target positions) | `y` (target positions) |
| key | `y` | `memory` (source positions) |
| value | `y` | `memory` |
| mask | `tgt_mask` | `src_mask` |

**The paper's words, §3.2.3.** "In "encoder-decoder attention" layers, the queries come from the previous decoder layer, and the memory keys and values come from the output of the encoder. This allows every position in the decoder to attend over all positions in the input sequence."

**What each name holds.** `y` is `x` after sublayer 1, shape `(B, T, D) = (1, 3, 4)`. `memory` has shape `(B, S, D) = (1, 4, 4)`. The lambda reads `memory` and `src_mask` from the surrounding method, as the earlier lambda read `tgt_mask`.

**The mathematics.** The same Equation 1, with different inputs. $Q$ has `T` = 3 rows (one per target position). $K$ and $V$ have `S` = 4 rows (one per source position). So $QK^\top$ is a `(T, S)` = 3 by 4 table: entry $(t, s)$ scores how much target position $t$ wants source position $s$. Each row is a set of four weights over the source. The output row for target position $t$ is the weighted average of the source value vectors: $\text{out}_t = \sum_{s} w_{t,s}\, v_s$.

**How to think: which mask, and why.** Ask "what are the columns of the score table?" The columns are the positions *looked at*. In sublayer 1 the columns are target positions, so the mask must say which target positions are allowed: `tgt_mask`. In sublayer 2 the columns are source positions, so the mask must say which source positions are real: `src_mask`. There is no causal rule here: the whole source sentence is known before the first target token, so every target position may read every real source position.

**The numbers.**

**[run here]**

```bash
OMP_NUM_THREADS=4 .venv/bin/python code/transformer_lbl/part5.py cross-attention
```

<!-- tlbl5:cross-attention -->
```text
x (after sub1)   shape (1, 3, 4) = (B, T, D)   -> the QUERY
memory           shape (1, 4, 4) = (B, S, D)   -> the KEY and the VALUE
  [+0.5286 +1.1730 -0.1811 -1.5205]
  [+0.6903 -0.7698 +1.2497 -1.1701]
  [+0.3041 -0.9713 +1.5044 -0.8371]
  [+0.3859 -1.6555 +1.0250 +0.2446]

src      = [[3, 5, 4, 0]]
src_mask = [[[[True, True, True, False]]]]   shape (1, 1, 1, 4) = (B, 1, 1, S)

cross-attention weights   shape (1, 2, 3, 4) = (B, H, T, S)
 head 0  (row = target position asking, column = source position looked at)
             s=0     s=1     s=2     s=3
  t=0  [+0.0344 +0.4418 +0.5238 +0.0000]
  t=1  [+0.0160 +0.4336 +0.5505 +0.0000]
  t=2  [+0.0296 +0.4450 +0.5254 +0.0000]
 head 1  (row = target position asking, column = source position looked at)
             s=0     s=1     s=2     s=3
  t=0  [+0.3383 +0.3206 +0.3411 +0.0000]
  t=1  [+0.2903 +0.3143 +0.3954 +0.0000]
  t=2  [+0.2911 +0.2976 +0.4113 +0.0000]

column s=3 (the padded source position), both heads: [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]
is every entry of that column exactly 0.0?  True
row sums, head 0: [+1.0000 +1.0000 +1.0000]

cross_attn(y, memory, memory, src_mask)   shape (1, 3, 4) = (B, T, D)
  [+2.4777 -0.7681 +1.8679 +0.3393]
  [+2.5044 -0.7757 +1.8842 +0.3278]
  [+2.4889 -0.7687 +1.8716 +0.3324]

x after sub2 = LayerNorm(x + cross_attn(...))   shape (1, 3, 4) = (B, T, D)
  [+0.3186 -1.6951 +0.4909 +0.8855]
  [+0.7983 -1.6816 +0.1726 +0.7107]
  [+0.6931 -1.7243 +0.6015 +0.4297]
```

**Read a row aloud.** Head 0, row `t=1`: "target position 1, whose input token is 6, puts 0.0160 of its attention on source position 0 (token 3), 0.4336 on source position 1 (token 5), 0.5505 on source position 2 (token 4), and exactly 0 on source position 3, the pad. The four weights add to 1."

This answers part (a) of the 🧠 prediction. The weight on the padded column is not small; it is exactly `0.0` in all six rows. The transcript tests it with `==`, not with a tolerance.

**Shape ledger.** Query `(1, 3, 4)`; key and value `(1, 4, 4)`. Split into heads: query `(B, H, T, Dk) = (1, 2, 3, 2)`, key `(B, H, S, Dk) = (1, 2, 4, 2)`. Scores `(B, H, T, S) = (1, 2, 3, 4)`. The mask `(B, 1, 1, S) = (1, 1, 1, 4)` broadcasts over the two size-1 dimensions: the same row of four booleans applies to every head and every target position. Output `(B, T, D) = (1, 3, 4)`: the shape of the *query*, never of the memory.

### One row by hand

Take head 0 and target position 1. The query and key vectors below are the first `Dk` = 2 numbers of `w_q(x)` and `w_k(memory)`; part 3 shows that the first half of the projected vector is head 0. Every multiplication and addition is written out.

**[run here]**

```bash
OMP_NUM_THREADS=4 .venv/bin/python code/transformer_lbl/part5.py cross-row-by-hand
```

<!-- tlbl5:cross-row-by-hand -->
```text
query  q = (W_q x[1] + b_q), head 0 half: [-2.0922 +0.6855]
key  k_0 = (W_k memory[0] + b_k), head 0 half: [+0.0080 -1.1558]
key  k_1 = (W_k memory[1] + b_k), head 0 half: [-1.8217 +0.0697]
key  k_2 = (W_k memory[2] + b_k), head 0 half: [-1.9161 +0.2743]
key  k_3 = (W_k memory[3] + b_k), head 0 half: [-1.0391 +1.6171]

score_j = (q . k_j) / sqrt(d_k), with d_k = 2 and sqrt(2) = 1.4142
  s=0: (-2.0922)(+0.0080) + (+0.6855)(-1.1558) = -0.0167 + -0.7923 = -0.8090;  / 1.4142 = -0.5721
  s=1: (-2.0922)(-1.8217) + (+0.6855)(+0.0697) = +3.8114 + +0.0478 = +3.8591;  / 1.4142 = +2.7288
  s=2: (-2.0922)(-1.9161) + (+0.6855)(+0.2743) = +4.0089 + +0.1880 = +4.1969;  / 1.4142 = +2.9677
  s=3: (-2.0922)(-1.0391) + (+0.6855)(+1.6171) = +2.1740 + +1.1085 = +3.2825;  / 1.4142 = +2.3211

mask row = [True, True, True, False]: a False column is replaced by the most negative float32,
  torch.finfo(torch.float32).min = -3.4028e+38
  s=0: exp(-0.5721) = 0.5644
  s=1: exp(+2.7288) = 15.3149
  s=2: exp(+2.9677) = 19.4463
  s=3: masked; exp(-3.4028e+38) = 0.0 exactly (it underflows)
sum of the exponentials = 0.5644 + 15.3149 + 19.4463 + 0.0000 = 35.3255
  weight s=0: 0.5644 / 35.3255 = 0.0160
  weight s=1: 15.3149 / 35.3255 = 0.4335
  weight s=2: 19.4463 / 35.3255 = 0.5505
  weight s=3: 0.0000 / 35.3255 = 0.0000

by hand : [0.0160 0.4335 0.5505 0.0000]
model   : [0.0160 0.4336 0.5505 0.0000]
largest difference: 3.0e-05  (the inputs were rounded to 4 decimals)
```

The steps, in words. (1) For each source position, multiply the query and the key entry by entry and add: that is the dot product. (2) Divide by √2. (3) The mask says column 3 is padding; its score is replaced by the most negative float32, and e raised to that power is exactly 0. (4) Raise e to each remaining score. (5) Divide each by their sum. The hand row agrees with the model's row to within 3.0e-05; the gap exists only because the hand inputs were rounded to four decimals.

**Why exactly zero and not merely tiny?** The masked score is about −3.4 × 10³⁸. The number e raised to that power is far smaller than the smallest positive float32 (about 1.4 × 10⁻⁴⁵), so the result is stored as 0.0. Stable softmax first subtracts the row maximum; the allowed scores here keep the masked scores extremely negative after that subtraction. This requires at least one real source token and finite computations without overflow. An all-pad source instead gives a uniform row, as in section 5.3. The transcript above tests the stored weights with `==` and finds exact zeros. Zero times a finite value vector is zero. That is why the next experiment can leave every logit exactly unchanged.

### Why `src_mask` is there

Replace the encoder's output vector at the padded position by random numbers, and see whether the decoder notices.

**[run here]**

```bash
OMP_NUM_THREADS=4 .venv/bin/python code/transformer_lbl/part5.py ablate-src-mask
```

<!-- tlbl5:ablate-src-mask -->
```text
the padded position's memory vector is replaced by random numbers:
  memory[3] before: [+0.3859 -1.6555 +1.0250 +0.2446]
  memory[3] after : [+3.3068 +1.3346 +0.3084 +3.1066]

cross-attention with src_mask (the code as written)
  weight on the padded column, head 0: [+0.0000 +0.0000 +0.0000]   head 1: [+0.0000 +0.0000 +0.0000]
  largest change in any logit when memory[3] is replaced: 0.0000   exactly equal: True
cross-attention with an all-True mask
  weight on the padded column, head 0: [+0.2071 +0.2238 +0.1708]   head 1: [+0.3607 +0.5287 +0.6991]
  largest change in any logit when memory[3] is replaced: 1.2990   exactly equal: False
```

With `src_mask`, the logits are exactly equal: the padded position's vector cannot reach the output. With an all-`True` mask, the padded column receives weights between 0.17 and 0.70, and replacing its vector moves a logit by 1.2990. In real batches, sentences of different lengths are padded to a common length, so without this mask a sentence's translation would depend on how long the *other* sentences in its batch are.

### Why sublayer 2 is there at all

**[run here]**

```bash
OMP_NUM_THREADS=4 .venv/bin/python code/transformer_lbl/part5.py ablate-no-cross
```

<!-- tlbl5:ablate-no-cross -->
```text
source A = [[3, 5, 4, 0]]    source B = [[7, 6, 3, 4]]    decoder input = [[1, 6, 7]]

decoder layer as written (three sublayers)
  largest |logit(source A) - logit(source B)| = 0.3501   exactly equal: False
decoder layer with sublayer 2 skipped
  largest |logit(source A) - logit(source B)| = 0.0000   exactly equal: True
```

With sublayer 2 skipped, two different source sentences give exactly equal logits. Cross-attention is the *only* path from the source sentence to the decoder. Sublayers 1 and 3 read nothing but `x`.

### Common mistakes on this line

**[run here]**

```bash
OMP_NUM_THREADS=4 .venv/bin/python code/transformer_lbl/part5.py mistake-wrong-mask
```

<!-- tlbl5:mistake-wrong-mask -->
```text
layer.cross_attn(x, memory, memory, tgt_mask)      # tgt_mask where src_mask belongs
  scores shape (B, H, T, S) = (1, 2, 3, 4); tgt_mask shape = (1, 1, 3, 3)
  RuntimeError: The size of tensor a (3) must match the size of tensor b (4) at non-singleton dimension 3

layer(memory, x, src_mask, tgt_mask)               # x and memory swapped
  RuntimeError: The size of tensor a (3) must match the size of tensor b (4) at non-singleton dimension 3
```

Both mistakes give the same message. Read it as a shape sentence: "at dimension 3 (the last one), one tensor has size 3 and the other has size 4". In the first case the scores are `(1, 2, 3, 4)` and the wrong mask is `(1, 1, 3, 3)`: 4 source columns against 3 mask columns. Here the mistake is loud only because `S ≠ T`. When the source and target happen to have equal length, passing `tgt_mask` to cross-attention raises no error and silently hides source positions. That is the dangerous version; test with `S ≠ T`.

**Check yourself.** A batch has `B = 2`, `S = 5`, `T = 7`, `H = 8`. What is the shape of the cross-attention weights, and of the mask that is applied to them? *(Weights `(B, H, T, S) = (2, 8, 7, 5)`. Mask `(B, 1, 1, S) = (2, 1, 1, 5)`.)*

## 5.5 Sublayer 3: the feed-forward network, and the whole layer (lines 194–197)

<!-- lbl:code/transformer.py:194-195 -->
```python
        # 3) position-wise feed-forward
        return self.sub3(x, self.ffn)
```

**Say it aloud.** "Return self dot sub-three of x and self dot f-f-n."

**Why there is no lambda here.** `sub3` needs a function of one argument. `self.ffn` already is one: a module is callable, and `self.ffn(y)` takes exactly one tensor. So the module itself is passed. Note what is *not* written: `self.ffn(x)` with brackets would call it and pass a tensor, the mistake shown in section 5.3.

**Unfold the line.** `f = self.ffn(x)`, then `r = x + f`, then `return LayerNorm(r)`.

**The mathematics.** The paper's Equation 2: $\text{FFN}(x) = \max(0,\, xW_1 + b_1)\,W_2 + b_2$. It is applied to each position's vector separately, so position 0's output depends on position 0's input only. Part 4 computes one entry by hand.

**[run here]**

```bash
OMP_NUM_THREADS=4 .venv/bin/python code/transformer_lbl/part5.py sublayer3
```

<!-- tlbl5:sublayer3 -->
```text
ffn(x)   shape (1, 3, 4) = (B, T, D)
  [+1.7181 +0.0818 -0.8983 -0.3044]
  [+1.8576 +0.2089 -1.0397 -0.2677]
  [+1.6832 +0.2018 -1.0466 -0.3519]

x after sub3 = LayerNorm(x + ffn(x))   shape (1, 3, 4) = (B, T, D)
  [+1.4102 -1.3169 -0.4159 +0.3226]
  [+1.5576 -1.0500 -0.6675 +0.1599]
  [+1.5835 -1.1547 -0.3980 -0.0308]

mean of each row: [+0.0000 -0.0000 +0.0000]
biased standard deviation of each row: [+1.0000 +1.0000 +1.0000]
```

The last two lines show means approximately zero and standard deviations that round to 1 at four decimal places. The learned scale and shift still hold their initial values, so they change nothing yet. If an input row has biased variance $v$ (the average squared distance from its mean), the normalised row has variance $v/(v+\epsilon)$ in exact arithmetic. Here `eps`, written $\epsilon$ and read "epsilon", is `1e-5`. It is added inside the square root, so the variance is below 1, not exactly 1. A constant row has $v=0$ and normalises to zeros at these initial scale and shift values. **[from docs]** [`torch.nn.LayerNorm`](https://docs.pytorch.org/docs/stable/generated/torch.nn.LayerNorm.html) gives the formula and the "learnable per-element affine parameters initialized to ones (for weights) and zeros (for biases)".

**Why the line is there.** Attention only *averages* value vectors; once the weights are fixed, an average of vectors is a linear operation on them. (Attention as a whole is not linear in `x`, because the weights themselves come from a softmax of `x`. What it cannot do is change a value vector in any way other than mixing it with others.) The feed-forward network adds a non-linear step (the `max(0, ·)`) that acts on each position's vector by itself. The paper states the structure (§3.3) without an ablation that removes it.

<!-- lbl:code/transformer.py:196-197 -->
```python


```

Two blank lines. By Python convention ([PEP 8](https://peps.python.org/pep-0008/#blank-lines)) two blank lines separate top-level definitions.

### The whole layer, one ledger

**[run here]**

```bash
OMP_NUM_THREADS=4 .venv/bin/python code/transformer_lbl/part5.py layer-ledger
```

<!-- tlbl5:layer-ledger -->
```text
step                                       shape          letters
x on entry                                 (1, 3, 4)      (B, T, D)
memory                                     (1, 4, 4)      (B, S, D)
src_mask                                   (1, 1, 1, 4)   (B, 1, 1, S)
tgt_mask                                   (1, 1, 3, 3)   (B, 1, T, T)
self_attn(y, y, y, tgt_mask)               (1, 3, 4)      (B, T, D)
  its weights                              (1, 2, 3, 3)   (B, H, T, T)
x after sub1                               (1, 3, 4)      (B, T, D)
cross_attn(y, memory, memory, src_mask)    (1, 3, 4)      (B, T, D)
  its weights                              (1, 2, 3, 4)   (B, H, T, S)
x after sub2                               (1, 3, 4)      (B, T, D)
ffn(x)                                     (1, 3, 4)      (B, T, D)
x after sub3 (returned)                    (1, 3, 4)      (B, T, D)

layer(x, memory, src_mask, tgt_mask) equals the three unfolded steps exactly: True
```

The last line is the check that matters: calling the layer once gives the same shape and exactly equal numerical entries as doing the three steps separately. `torch.equal` uses no tolerance. It does not check identical storage bits: positive and negative floating-point zero compare equal, and equal values can compare equal across different data types. **[from docs]** [`torch.equal`](https://docs.pytorch.org/docs/stable/generated/torch.equal.html): "`True` if two tensors have the same size and elements, `False` otherwise."

**How to think: the three questions for any decoder layer.** (1) Who asks? Always the target positions; `x` is the query in both attentions. (2) Who is looked at? Sublayer 1: the target's own past. Sublayer 2: the source. (3) What is hidden? Sublayer 1: the future and target padding. Sublayer 2: source padding.

**Check yourself.** Sublayer 3 has no mask. Can a padded or a future position leak through it? *(No. The feed-forward network mixes nothing across positions: output position `t` is computed from input position `t` alone.)*

## 5.6 The `Decoder` stack (lines 198–210)

<!-- lbl:code/transformer.py:198-200 -->
```python
class Decoder(nn.Module):
    def __init__(self, cfg: TransformerConfig):
        super().__init__()
```

**Say it aloud.** "Class Decoder, a subclass of n-n dot Module. Define dunder init, taking self and cfg. Call the parent's dunder init." The mechanics are those of lines 179–181.

<!-- lbl:code/transformer.py:201-202 -->
```python
        self.layers = nn.ModuleList(
            [copy.deepcopy(DecoderLayer(cfg)) for _ in range(cfg.n_layers)])
```

**Say it aloud.** "self dot layers is an n-n ModuleList of a list: a deep copy of a new DecoderLayer of cfg, once for each underscore in range of cfg's n-layers."

This one statement spans two lines; the open bracket after `nn.ModuleList` lets it continue. It uses four pieces of Python. Take them from the inside out.

**1. `range(cfg.n_layers)`** produces the integers 0, 1, …, `n_layers − 1`. In the tiny model `n_layers` is 1, so it produces only 0. In the paper's base model it is 6 (§3.1: "a stack of N = 6 identical layers").

**2. `[... for _ in range(...)]`** is a **list comprehension**: it builds a list by evaluating the expression on the left once per value on the right. **[from docs]** [Python tutorial, list comprehensions](https://docs.python.org/3/tutorial/datastructures.html#list-comprehensions): "List comprehensions provide a concise way to create lists." The name `_` is an ordinary variable name. By convention it says "I do not use this value": the loop only counts.

**3. `copy.deepcopy(DecoderLayer(cfg))`**. `DecoderLayer(cfg)` builds a new layer with new random weights. `copy.deepcopy` then makes an independent copy of it. **[from docs]** [`copy`](https://docs.python.org/3/library/copy.html): "A deep copy constructs a new compound object and then, recursively, inserts copies into it of the objects found in the original."

**[run here]**

```bash
OMP_NUM_THREADS=4 .venv/bin/python code/transformer_lbl/part5.py three-element-deepcopy
```

<!-- tlbl5:three-element-deepcopy -->
```text
a = [1, [2, 3]];  b = a;  c = copy.deepcopy(a);  b[1][0] = 99
a = [1, [99, 3]]    (changed: b is the same object, `b is a` is True)
c = [1, [2, 3]]     (unchanged: a separate copy, `c is a` is False, `c[1] is a[1]` is False)

lin = nn.Linear(2, 1);  twin = copy.deepcopy(lin)
twin.weight is lin.weight -> False;  equal values -> True
after twin.weight += 1:  lin.weight = [-0.0053 +0.3793]   twin.weight = [+0.9947 +1.3793]
```

Is the deep copy needed here? Each pass through the comprehension already calls `DecoderLayer(cfg)` afresh, so each layer is already a separate object with separately drawn weights. The copy of a fresh object is harmless and changes nothing you can measure. The idiom comes from code that builds *one* layer and copies it N times (The Annotated Transformer's `clones` helper does that); there the deep copy is essential, because without it all N entries would be the same object with shared weights.

**4. `nn.ModuleList([...])`** wraps the Python list so that PyTorch can see the layers inside it. **[from docs]** [`torch.nn.ModuleList`](https://docs.pytorch.org/docs/stable/generated/torch.nn.ModuleList.html): "ModuleList can be indexed like a regular Python list, but modules it contains are properly registered, and will be visible by all Module methods."

**A common mistake: a plain list.** Three one-weight layers, kept two ways:

**[run here]**

```bash
OMP_NUM_THREADS=4 .venv/bin/python code/transformer_lbl/part5.py three-element-modulelist
```

<!-- tlbl5:three-element-modulelist -->
```text
three nn.Linear(1, 1) layers, 2 parameters each (one weight, one bias)
kept in a plain Python list : parameters the module can see = 0
kept in an nn.ModuleList    : parameters the module can see = 6
len(b.layers) = 3; type(b.layers[0]) = Linear
names: layers.0.weight, layers.0.bias, layers.1.weight, layers.1.bias, layers.2.weight, layers.2.bias
Adam(a.parameters()): ValueError: optimizer got an empty parameter list
```

With a plain list the module sees 0 parameters. Constructing `torch.optim.Adam(a.parameters())` raises the `ValueError` shown above. In a larger model with other registered parameters, optimiser construction can succeed while silently omitting the layers in the plain list. Those layers are also absent from the model's `state_dict()`. With `nn.ModuleList` the module sees all 6 parameters, under the names `layers.0.weight`, and so on. That naming pattern is why the tiny model's parameters are called `decoder.layers.0.self_attn.w_q.weight`.

<!-- lbl:code/transformer.py:203-203 -->
```python
        self.norm = nn.LayerNorm(cfg.d_model) if cfg.pre_norm else nn.Identity()
```

**Say it aloud.** "self dot norm is an n-n LayerNorm of d-model if cfg's pre-norm is true, otherwise an n-n Identity."

**The mechanics.** `A if condition else B` is a **conditional expression** ([Python reference](https://docs.python.org/3/reference/expressions.html#conditional-expressions)): it evaluates to `A` when the condition is true and to `B` otherwise. `nn.Identity()` is a module that returns its input unchanged. **[from docs]** [`torch.nn.Identity`](https://docs.pytorch.org/docs/stable/generated/torch.nn.Identity.html): "A placeholder identity operator that is argument-insensitive."

**Why the line is there.** With the paper's order (post-norm, `pre_norm=False`), every sublayer *ends* with a layer normalisation, so the stack's output is already normalised and nothing more is needed. With the modern order (pre-norm), each sublayer normalises its *input* and adds the result to an un-normalised running sum; the sum that leaves the last layer has never been normalised, so the stack adds one final `LayerNorm`. Using `nn.Identity` in the first case lets line 208 call `self.norm(x)` in both cases without an `if`. [Chapter 7](07_transformer_architecture.md) compares the two orders.

<!-- lbl:code/transformer.py:204-205 -->
```python

    def forward(self, x, memory, src_mask, tgt_mask):
```

Line 204 is blank. **Say it aloud.** "Define forward, taking self, x, memory, source mask and target mask." The four arguments have the shapes of section 5.3's table.

<!-- lbl:code/transformer.py:206-207 -->
```python
        for layer in self.layers:
            x = layer(x, memory, src_mask, tgt_mask)
```

**Say it aloud.** "For each layer in self dot layers: x becomes layer of x, memory, source mask and target mask."

**What each name holds.** `layer` is one `DecoderLayer` per pass. `x` enters each pass as `(B, T, D)` and leaves as `(B, T, D)`: each layer's output is the next layer's input. `memory`, `src_mask` and `tgt_mask` are the *same* three tensors in every pass. Every decoder layer reads the *final* encoder output, not the output of the matching encoder layer.

**The mathematics.** With $N$ layers this is function composition: $x_N = \text{layer}_N(\cdots \text{layer}_2(\text{layer}_1(x_0)))$, each also given the same memory and masks. **Say it aloud.** "x-N is layer N of layer N minus one of, and so on down to, layer one of x-zero." The innermost function runs first. With $N = 1$, the loop body runs once.

<!-- lbl:code/transformer.py:208-210 -->
```python
        return self.norm(x)


```

**Say it aloud.** "Return self dot norm of x." Lines 209 and 210 are blank.

**[run here]**

```bash
OMP_NUM_THREADS=4 .venv/bin/python code/transformer_lbl/part5.py decoder-stack
```

<!-- tlbl5:decoder-stack -->
```text
type(model.decoder.layers) = ModuleList; len = 1
type(model.decoder.norm)   = Identity   (cfg.pre_norm = False)
parameters in model.decoder = 260

decoder(x, memory, src_mask, tgt_mask) shape (1, 3, 4) = (B, T, D)
equals layer 0's output, passed through nn.Identity: True
nn.Identity()(tensor([1., 2., 3.])) -> [1.0, 2.0, 3.0]; same object: True

a Decoder with n_layers = 2:
  len(layers) = 2; parameters = 520 = 2 x 260
  layers[0] is layers[1] -> False
  layers[0].self_attn.w_q.weight is layers[1].self_attn.w_q.weight -> False
  same numbers in the two w_q matrices -> False
  layers[0] w_q row 0: [-0.0037 +0.2682 -0.4115 -0.3680]
  layers[1] w_q row 0: [+0.2243 -0.3534 -0.2119 +0.1471]

a Decoder with pre_norm = True:
  type(norm) = LayerNorm; parameters = 268 = 260 + 8
```

**Reading the transcript.**

- In the tiny model the decoder is one layer followed by an identity, so `decoder(...)` equals the layer's output exactly, and `nn.Identity` returns the very same object it was given.
- A two-layer decoder has 2 × 260 = 520 parameters. Its two layers are different objects, and their `w_q` matrices hold different numbers. (This stand-alone `Decoder` shows PyTorch's default initial values; inside a `Transformer` the matrices are re-drawn by `_init_weights`, section 5.9.)
- With `pre_norm=True` the final normalisation is a real `LayerNorm`, which adds 8 parameters: 260 + 8 = 268.

**Check yourself.** How many `LayerNorm` modules does the paper's base decoder contain, with `N = 6` and post-norm? *(Three per layer, six layers: 18. The stack's own `norm` is an `Identity`.)*

## 5.7 `Transformer.__init__`: the attributes (lines 265–279)

<!-- lbl:code/transformer.py:265-267 -->
```python
# ---------------------------------------------------------------------------
# Figure 1 -- The full encoder-decoder Transformer
# ---------------------------------------------------------------------------
```

Three comment lines. Figure 1 is the paper's diagram of the whole model: encoder on the left, decoder on the right, embeddings below, a linear layer and a softmax on top.

<!-- lbl:code/transformer.py:268-270 -->
```python
class Transformer(nn.Module):
    def __init__(self, cfg: TransformerConfig):
        super().__init__()
```

**Say it aloud.** "Class Transformer, a subclass of n-n dot Module. Define dunder init, taking self and cfg. Call the parent's dunder init."

<!-- lbl:code/transformer.py:271-271 -->
```python
        self.cfg = cfg
```

**Say it aloud.** "self dot cfg is cfg." The model keeps its configuration. `forward` reads `self.cfg.pad_idx` from it, and `_init_weights` reads `self.cfg.d_model`. A `TransformerConfig` is not a module and not a tensor, so the assignment registers nothing; it stores a reference.

<!-- lbl:code/transformer.py:272-273 -->
```python
        self.src_embed = Embeddings(cfg.src_vocab, cfg.d_model, cfg.pad_idx)
        self.tgt_embed = Embeddings(cfg.tgt_vocab, cfg.d_model, cfg.pad_idx)
```

**Say it aloud.** "self dot source-embed is an Embeddings of the source vocabulary size, d-model and the pad index. self dot target-embed is an Embeddings of the target vocabulary size, d-model and the pad index."

`Embeddings` is from [part 1](00_transformer_line_by_line_1_config_embeddings_positions.md). In three sentences: it holds one table, `lut` ("look-up table"), of shape `(V, D)`: one row of `D` numbers per token id. Called on a tensor of token ids of shape `(B, S)`, it returns the matching rows, shape `(B, S, D)`, multiplied by √D. In the tiny model each table is 8 × 4 = 32 numbers.

At this point there are **two** tables, two different objects. Section 5.8 makes them one.

<!-- lbl:code/transformer.py:274-274 -->
```python
        self.pos_enc = PositionalEncoding(cfg.d_model, cfg.dropout, cfg.max_len)
```

**Say it aloud.** "self dot pos-enc is a PositionalEncoding of d-model, dropout and max-len."

`PositionalEncoding` (part 1) holds a fixed table of sines and cosines, shape `(1, max_len, D) = (1, 16, 4)`, and adds its first rows to the embeddings. After the addition it applies dropout (rate 0.0 in the tiny model, so nothing changes here). The table is stored as a **buffer**: saved with the model, never trained. It contributes 0 parameters. There is **one** `pos_enc`, used for both the source and the target (lines 301 and 304). So the source and the target share one table and one dropout module; in training mode each of the two calls still draws its own random mask.

<!-- lbl:code/transformer.py:275-276 -->
```python
        self.encoder = Encoder(cfg)
        self.decoder = Decoder(cfg)
```

**Say it aloud.** "self dot encoder is an Encoder of cfg. self dot decoder is a Decoder of cfg."

The `Encoder` (part 4) is a stack of `EncoderLayer`s: 172 parameters in the tiny model. The `Decoder` is section 5.6: 260 parameters.

<!-- lbl:code/transformer.py:277-279 -->
```python
        # "learned linear transformation and softmax ... to predicted
        # next-token probabilities" (Sec 3.4). No bias: each logit is a dot product.
        self.generator = nn.Linear(cfg.d_model, cfg.tgt_vocab, bias=False)
```

**Say it aloud.** "self dot generator is an n-n Linear from d-model to the target vocabulary size, with bias equal to False."

**The paper's words, §3.4.** "We also use the usual learned linear transformation and softmax function to convert the decoder output to predicted next-token probabilities." The comment quotes part of that sentence. This layer is the "learned linear transformation". The softmax is not here (section 5.12).

**The Python and PyTorch mechanics: `nn.Linear`.** **[from docs]** [`torch.nn.Linear`](https://docs.pytorch.org/docs/stable/generated/torch.nn.Linear.html): "Applies an affine linear transformation to the incoming data: $y = xA^T + b$", with the weight "of shape (out_features, in_features)", and `bias`: "If set to `False`, the layer will not learn an additive bias." Three numbers in, two numbers out, by hand:

**[run here]**

```bash
OMP_NUM_THREADS=4 .venv/bin/python code/transformer_lbl/part5.py three-element-linear
```

<!-- tlbl5:three-element-linear -->
```text
lin = nn.Linear(3, 2, bias=False)        # 3 numbers in, 2 numbers out
lin.weight (set by hand), shape (2, 3) = (out_features, in_features):
  [+1.0 +0.0 +2.0]
  [+0.0 -1.0 +1.0]
lin.bias = None
x = [1., 2., 3.]
lin(x) = [7.0, 1.0]
  output 0 = (1)(1) + (0)(2) + (2)(3) = 1 + 0 + 6 = 7
  output 1 = (0)(1) + (-1)(2) + (1)(3) = 0 - 2 + 3 = 1
number of parameters = 6
```

Each output is the dot product of the input with one *row* of the weight. With `bias=False` nothing is added.

**What each name holds.** `self.generator.weight` has shape `(out_features, in_features) = (V, D) = (8, 4)`. That is the *same shape* as an embedding table, `(V, D)`. This is what makes tying possible: a table with one row per token can serve as the output layer's weight with no transposing.

**[run here]**

```bash
OMP_NUM_THREADS=4 .venv/bin/python code/transformer_lbl/part5.py generator
```

<!-- tlbl5:generator -->
```text
model.generator = Linear(in_features=4, out_features=8, bias=False)
generator.weight shape (8, 4) = (V, D);  generator.bias = None

decoder output   shape (1, 3, 4) = (B, T, D)
logits = generator(decoder output)   shape (1, 3, 8) = (B, T, V)
dec_out @ generator.weight.T equals generator(dec_out) exactly: True
```

**The mathematics.** For a decoder output vector $d_t \in \mathbb{R}^D$ at position $t$ and a weight matrix $W \in \mathbb{R}^{V \times D}$ with rows $W_v$:

Read $\in$ as "belongs to" and $\mathbb{R}$ as "the real numbers". Say "$d_t$ belongs to R to the D": it is a vector of $D$ real numbers. Say "W belongs to R to the V by D": it is a matrix with $V$ rows and $D$ columns. These superscripts describe shapes, not powers of the entries.

$$\text{logit}_{t,v} = d_t \cdot W_v = \sum_{i=1}^{D} d_{t,i}\, W_{v,i} .$$

A **logit** is an unnormalised score: one real number per vocabulary token, larger meaning "more likely". The layer turns `(B, T, D) = (1, 3, 4)` into `(B, T, V) = (1, 3, 8)`: for each position, eight scores.

**Why no bias.** This implementation omits the output bias, so each logit is just a dot product. The source comment states that dot-product interpretation. Weight tying also works with `bias=True`: the weight shares the embedding parameter while the generator keeps its own untied bias. **[from docs]** [`nn.Linear`](https://docs.pytorch.org/docs/stable/generated/torch.nn.Linear.html) lists weight and bias as separate parameters. Here that bias would add 8 parameters. The paper does not say whether its output layer had a bias.

### All the attributes

**[run here]**

```bash
OMP_NUM_THREADS=4 .venv/bin/python code/transformer_lbl/part5.py attributes
```

<!-- tlbl5:attributes -->
```text
attribute    class                 parameters reached through it
src_embed    Embeddings              32
tgt_embed    Embeddings              32
pos_enc      PositionalEncoding       0
encoder      Encoder                172
decoder      Decoder                260
generator    Linear                  32

model.cfg = TransformerConfig(src_vocab=8, tgt_vocab=8, d_model=4, n_layers=1, n_heads=2, d_ff=8, dropout=0.0, max_len=16, share_embeddings=True, pre_norm=False, pad_idx=0)

buffer pos_enc.pe: shape (1, 16, 4) = (1, max_len, D); requires_grad = False; counted as a parameter: False
```

**How to think.** Read the column of counts and ask "do these add to the model's total?" 32 + 32 + 0 + 172 + 260 + 32 = 528, but the model has 464 parameters. The gap, 64, is two tables of 32. The next section explains why three attributes reach one table.

## 5.8 Weight tying (lines 280–287)

<!-- lbl:code/transformer.py:280-281 -->
```python

        self._init_weights()
```

Line 280 is blank. **Say it aloud.** "Call self dot underscore init weights." This runs the method defined on lines 289–298, which redraws every weight matrix. Its content is section 5.9. Remember only that it runs *here*, before the next lines. Section 5.10 shows why the order matters.

<!-- lbl:code/transformer.py:282-282 -->
```python
        if cfg.share_embeddings:
```

**Say it aloud.** "If cfg's share-embeddings is true:" The indented lines below run only then. `share_embeddings` is `True` in the tiny model and in the default (base) configuration.

<!-- lbl:code/transformer.py:283-285 -->
```python
            # "we share the same weight matrix between the two embedding
            # layers and the pre-softmax linear transformation" (Sec 3.4)
            assert cfg.src_vocab == cfg.tgt_vocab, "tying needs a shared vocab"
```

**Say it aloud.** "Assert that cfg's source vocabulary equals cfg's target vocabulary; otherwise the message is: tying needs a shared vocab."

**The paper's words, §3.4.** "In our model, we share the same weight matrix between the two embedding layers and the pre-softmax linear transformation, similar to [30]." Reference [30] is Press and Wolf, "Using the Output Embedding to Improve Language Models" (EACL 2017). The comment on lines 283–284 quotes the sentence.

**The mechanics: `assert`.** `assert condition, message` does nothing when the condition is true and stops the program with an `AssertionError` carrying the message when it is false. **[from docs]** [Python reference, the assert statement](https://docs.python.org/3/reference/simple_stmts.html#the-assert-statement): the extended form "is equivalent to `if __debug__: if not expression1: raise AssertionError(expression2)`". (Running Python with `-O` sets `__debug__` to false and removes every assertion.)

**Why the line is there.** One table can serve both languages only if both use the same token ids: row `v` must mean the same token on the source side and the target side. The paper's English–German data used one shared vocabulary (§5.1: "a shared source-target vocabulary of about 37000 tokens"). If the two sizes differ, the two tables have different shapes, and the assertion stops the build with a clear sentence. Note that the assertion checks sizes only: two different vocabularies of equal size would pass it and produce a model that confuses unrelated tokens.

<!-- lbl:code/transformer.py:286-287 -->
```python
            self.tgt_embed.lut.weight = self.src_embed.lut.weight
            self.generator.weight = self.src_embed.lut.weight
```

**Say it aloud.** "self dot target-embed dot lut dot weight is self dot source-embed dot lut dot weight. self dot generator dot weight is self dot source-embed dot lut dot weight." Say "is", not "gets a copy of".

### What assignment does in Python

An assignment `name = object` makes the name refer to the object. It does not copy. **[from docs]** [`copy`](https://docs.python.org/3/library/copy.html): "Assignment statements in Python do not copy objects, they create bindings between a target and an object." Two tools show it:

- `a is b` is true exactly when `a` and `b` are the same object. **[from docs]** [Identity comparisons](https://docs.python.org/3/reference/expressions.html#is-not): "`x is y` is true if and only if x and y are the same object."
- `id(a)` returns an integer that identifies the object. **[from docs]** [`id`](https://docs.python.org/3/builtins/functions.html#id): "This is an integer which is guaranteed to be unique and constant for this object during its lifetime." The integer itself differs from run to run, so compare ids; do not memorise them.

**[run here]**

```bash
OMP_NUM_THREADS=4 .venv/bin/python code/transformer_lbl/part5.py three-element-identity
```

<!-- tlbl5:three-element-identity -->
```text
a = [1, 2, 3];  b = a;  c = [1, 2, 3]
b is a -> True      c is a -> False      c == a -> True
id(b) == id(a) -> True      id(c) == id(a) -> False
b[0] = 99
a = [99, 2, 3]      c = [1, 2, 3]
```

`b = a` made a second *name* for one list, so changing it through `b` changed what `a` shows. `c` was built separately: equal contents (`==`), different object (`is`), unaffected.

### The same thing on the model

Line 286 has an attribute on the left, `self.tgt_embed.lut.weight`. Before the line, that attribute refers to the target table. After it, the attribute refers to the *source* table. The old target table has no name left and Python discards it. Line 287 does the same for the generator. `nn.Module` accepts the assignment because the right-hand side is an `nn.Parameter`, the tensor type that modules register as trainable. **[from docs]** [`torch.nn.parameter.Parameter`](https://docs.pytorch.org/docs/stable/generated/torch.nn.parameter.Parameter.html): "when they're assigned as Module attributes they are automatically added to the list of its parameters".

**[run here]**

```bash
OMP_NUM_THREADS=4 .venv/bin/python code/transformer_lbl/part5.py tying-identity
```

<!-- tlbl5:tying-identity -->
```text
TIED model (share_embeddings=True)
  model.tgt_embed.lut.weight is model.src_embed.lut.weight -> True
  model.generator.weight     is model.src_embed.lut.weight -> True
  the three id() values are equal -> True
  shape (8, 4) = (V, D); type = Parameter
  'src_embed.lut.weight' in named_parameters() -> True
  'tgt_embed.lut.weight' in named_parameters() -> False
  'generator.weight'     in named_parameters() -> False
  count_parameters(model) = 464

UNTIED twin (same seed, share_embeddings=False)
  tgt_embed.lut.weight is src_embed.lut.weight -> False
  generator.weight     is src_embed.lut.weight -> False
  three different id() values -> True
  count_parameters(twin) = 528
  difference = 64 = 2 x V x D = 2 x 8 x 4
```

**Reading the transcript.** In the tied model, all three attributes are one object: `is` gives `True` and the three ids are equal. `named_parameters()` lists that object once, under the first name it meets, so the other two names are absent and the count is 464. The untied twin (the same seed with `share_embeddings=False`) has three objects and 528 parameters. The difference is 64 = 2 × 8 × 4: two tables saved.

Try it yourself:

<!-- tlbl5:py -->
```python
import sys; sys.path.insert(0, "code/transformer_lbl")
import common

model = common.tiny_model()
E = model.src_embed.lut.weight
print(model.tgt_embed.lut.weight is E, model.generator.weight is E)
print(id(model.tgt_embed.lut.weight) == id(E), id(model.generator.weight) == id(E))
print(sum(p.numel() for p in model.parameters()))
```

<!-- tlbl5:pyout -->
```text
True True
True True
464
```

### A gradient step through one changes the others

A **gradient** is the table of slopes that says how the loss changes when each weight changes; a training step moves each weight a little against its slope. The loss used here is plain cross-entropy on the tiny batch (part 6 teaches the loss). The point is only where the gradient lands.

**[run here]**

```bash
OMP_NUM_THREADS=4 .venv/bin/python code/transformer_lbl/part5.py tying-gradient
```

<!-- tlbl5:tying-gradient -->
```text
loss on the tied model   = 2.150396
loss on the untied twin  = 2.150396   (same numbers in three separate matrices)

TIED model: one tensor, so one gradient
  model.generator.weight.grad is model.src_embed.lut.weight.grad -> True
  grad, shape (V, D) = (8, 4):
    [+0.1602 -0.1262 -0.0515 +0.0175]
    [+0.1953 -0.1289 -0.0979 +0.0304]
    [-0.4417 +0.3186 +0.1046 +0.0186]
    [+0.2693 -0.1937 -0.0539 -0.0353]
    [-0.0557 -0.0008 -0.0299 -0.0867]
    [+0.2034 -0.1698 -0.1288 -0.0626]
    [-0.1622 +0.1158 +0.0622 -0.1222]
    [-0.2313 +0.1303 +0.1220 -0.0137]

UNTIED twin: three tensors, three gradients
  rows that are not all zero in each gradient:
    src_embed.lut.weight.grad: rows [3, 4, 5]
    tgt_embed.lut.weight.grad: rows [1, 6, 7]
    generator.weight.grad    : rows [0, 1, 2, 3, 4, 5, 6, 7]
  largest |tied grad - (src grad + tgt grad + generator grad)| = 0.0e+00

one gradient-descent step written through the generator:  model.generator.weight -= 0.1 * grad
  src_embed.lut.weight[6] before: [+0.8672 +0.3335 -0.5207 -0.7009]
  src_embed.lut.weight[6] after : [+0.8834 +0.3219 -0.5269 -0.6887]
  tgt_embed.lut.weight[6] after : [+0.8834 +0.3219 -0.5269 -0.6887]
  the embedding changed although the step named only the generator: True
```

**Reading the transcript, in order.**

1. The tied model and the twin (given the same numbers in three separate tables) have the same loss, 2.150396. Tying does not change the forward computation; it changes what is *shared*.
2. The tied model has one tensor and so one gradient. `generator.weight.grad` *is* `src_embed.lut.weight.grad`.
3. In the twin, the three gradients show which rows each role touches. The source table's gradient is non-zero only in rows 3, 4, 5: the real source tokens. (The gradient of row 0, the pad, stays zero although token 0 is in the source: `nn.Embedding`'s `padding_idx` blocks it. **[from docs]** [`torch.nn.Embedding`](https://docs.pytorch.org/docs/stable/generated/torch.nn.Embedding.html): "the entries at `padding_idx` do not contribute to the gradient".) The target table's gradient is non-zero in rows 1, 6, 7: the decoder input tokens. The generator's gradient is non-zero in *all eight* rows, because every token's logit enters the softmax at every position.
4. The tied gradient equals the sum of the three, with a largest difference of 0.0. This is the chain rule (the rule for the slope of a function of a function, [Chapter 15](15_backprop_by_hand.md)) for a quantity that is used in three places: the three slopes add.
5. One step written through `model.generator.weight` changes row 6 as read through `src_embed` and through `tgt_embed`. There is nothing to synchronise, because there is only one table.

A consequence of point 3 worth noticing: in the tied model the pad row (row 0) *does* receive a gradient, through its role as an output row. `padding_idx` protects it only in its role as an input row.

### The consequence: a logit is a dot product with an embedding row

With tying, the output weight $W$ *is* the embedding table $E$. So

$$\text{logit}_{t,v} = d_t \cdot E_v .$$

In words: the score of token $v$ at position $t$ is the dot product of the decoder's output vector with token $v$'s own embedding row. For nonzero vectors it equals $\lVert d_t\rVert\,\lVert E_v\rVert\cos\theta$: "length of d-t, times length of E-v, times the cosine of the angle between them". The score depends on both alignment and lengths. Among embedding rows of equal length, the most aligned row scores highest. These rows need not have equal lengths, so alignment alone does not determine the next-token ranking. If either vector is zero, the dot product is zero and the angle is undefined.

**One logit by hand**: position 0, token 6 (the correct label at position 0).

**[run here]**

```bash
OMP_NUM_THREADS=4 .venv/bin/python code/transformer_lbl/part5.py logit-by-hand
```

<!-- tlbl5:logit-by-hand -->
```text
the shared matrix E = model.src_embed.lut.weight, shape (8, 4) = (V, D)
  [+0.5260 +0.0592 +0.4659 +0.6233]
  [+0.8078 +0.1712 +0.0041 +0.1547]
  [+0.2936 +0.4565 -0.1764 -0.1715]
  [+0.1905 -0.2276 -1.1228 -0.5206]
  [-0.7292 -0.1408 -0.5150 -0.3442]
  [-0.0167 -0.7134 +0.1160 -0.8659]
  [+0.8672 +0.3335 -0.5207 -0.7009]
  [+0.4657 -0.2034 -0.4546 +0.2798]

decoder output at position 0:        d = [+1.4102 -1.3169 -0.4159 +0.3226]
embedding row of token 6:           e = [+0.8672 +0.3335 -0.5207 -0.7009]

logit[0][6] = d . e
  = (+1.4102)(+0.8672) + (-1.3169)(+0.3335) + (-0.4159)(-0.5207) + (+0.3226)(-0.7009)
  = (+1.2229) + (-0.4392) + (+0.2166) + (-0.2261)
  = +0.7742

model: logits[0, 0, 6] = +0.7742
difference: 2.9e-05  (the inputs were rounded to 4 decimals)
```

Four multiplications, three additions: +0.7742. The model's `logits[0, 0, 6]` is +0.7742.

### Why tie, and what changes if you do not

- **Parameters.** In the tiny model tying saves 64 of 528. In the base model each table is 37,000 × 512 = 18,944,000 numbers; tying saves two of them, 37,888,000 parameters, and leaves the 63,082,496 that [Chapter 8](08_math_deep_dive.md) counts.
- **Quality.** Press and Wolf (2017) report that tying the input embedding and the output layer improves language models. For translation models they tie the decoder's input embedding and output layer, and, when source and target share one subword vocabulary, they also tie the encoder's input embedding; they call that "three-way weight tying" (their §3 and Table 8). Lines 286–287 are that three-way version. The Transformer paper adopts it with the words "similar to [30]" and reports no ablation of its own.
- **Scale.** The same matrix is read in two ways with different scales. As an input table its rows are multiplied by √D (§3.4: "In the embedding layers, we multiply those weights by √d_model"). As the output layer it is used unscaled. Section 5.9 returns to this.

### Common mistakes on these lines

**[run here]**

```bash
OMP_NUM_THREADS=4 .venv/bin/python code/transformer_lbl/part5.py mistake-tying
```

<!-- tlbl5:mistake-tying -->
```text
Transformer(TransformerConfig(src_vocab=8, tgt_vocab=10, ..., share_embeddings=True))
  AssertionError: tying needs a shared vocab

model.generator.weight = torch.zeros(8, 4)        # a plain tensor, not an nn.Parameter
  TypeError: cannot assign 'torch.FloatTensor' as parameter 'weight' (torch.nn.Parameter or None expected)

model.generator.weight = nn.Parameter(model.src_embed.lut.weight.clone())   # a copy, not the same object
  equal numbers today -> True
  same object         -> False
  count_parameters    -> 496   (32 more than the tied 464)
```

- Different vocabulary sizes: the assertion's own message.
- Assigning a plain tensor: PyTorch refuses, because a registered parameter may only be replaced by an `nn.Parameter` (or `None`).
- Assigning a *copy* (`.clone()`): no error. The numbers are equal today, the objects are different, the count is 496, and after the first training step the "tied" matrices drift apart. `is` is the test that catches it; `==` on the values does not.

**Check yourself.** After line 287, which of these is true: (a) the generator holds a copy of the embedding; (b) there are three matrices that are kept equal after every step; (c) there is one matrix with three names? *((c). Line 287 is an assignment, so no copy is made, and nothing ever has to be kept equal.)*

## 5.9 `_init_weights`: where the first numbers come from (lines 288–298)

A network's weights must start somewhere. **Initialisation** is the rule that chooses the starting numbers. This method applies two rules: one for the embedding tables, one for every other matrix.

<!-- lbl:code/transformer.py:288-289 -->
```python

    def _init_weights(self):
```

Line 288 is blank. **Say it aloud.** "Define underscore init weights, taking self." The leading underscore is a convention: "this method is for the class's own use". Python does not enforce it.

<!-- lbl:code/transformer.py:290-292 -->
```python
        # Xavier/Glorot uniform for non-embedding weight matrices.
        # Embeddings get N(0, D^-0.5), with D^-0.5 the standard deviation,
        # so the sqrt(D) scaling gives unit variance over initial draws.
```

Three comment lines state this file's plan. "Xavier/Glorot uniform for non-embedding weight matrices" names the rule of Glorot and Bengio (2010); Xavier Glorot is the first author, so the rule goes by either name. "N(0, D^-0.5)" is read "a normal distribution with mean zero and standard deviation D to the power minus one half". After multiplication by the square root of D, the distribution has unit variance over initial draws. A finite sampled table need not have variance exactly one. The branches below implement these two rules; tying later makes the generator share the embedding draw.

<!-- lbl:code/transformer.py:293-294 -->
```python
        for name, p in self.named_parameters():
            if p.dim() > 1:
```

**Say it aloud.** "For each name and p in self dot named-parameters: if p dot dim is greater than one:"

**The mechanics.**

- `self.named_parameters()` yields pairs: the dotted name of a parameter and the parameter tensor. **[from docs]** [`Module.named_parameters`](https://docs.pytorch.org/docs/stable/generated/torch.nn.Module.html): "Return an iterator over module parameters, yielding both the name of the parameter as well as the parameter itself." Its argument `remove_duplicate` defaults to `True`: a tensor reachable under two names is yielded once.
- `for name, p in ...` unpacks each pair into two names.
- `p.dim()` is the number of dimensions of the tensor. **[from docs]** [`Tensor.dim`](https://docs.pytorch.org/docs/stable/generated/torch.Tensor.dim.html): "Returns the number of dimensions of `self` tensor." A matrix has `dim() == 2`. A bias vector has `dim() == 1`.

So `p.dim() > 1` reads "p is a matrix, not a vector". What the loop sees, at the moment it runs:

**[run here]**

```bash
OMP_NUM_THREADS=4 .venv/bin/python code/transformer_lbl/part5.py named-parameters
```

<!-- tlbl5:named-parameters -->
```text
what the loop in _init_weights sees (the model one line before tying)

name                                   shape    dim  p.dim() > 1   'lut' in name   initialiser
src_embed.lut.weight                   (8, 4)     2  True          True            normal_(std=D**-0.5)
tgt_embed.lut.weight                   (8, 4)     2  True          True            normal_(std=D**-0.5)
encoder.layers.0.self_attn.w_q.weight  (4, 4)     2  True          False           xavier_uniform_
encoder.layers.0.self_attn.w_q.bias    (4,)       1  False         False           left alone
encoder.layers.0.self_attn.w_k.weight  (4, 4)     2  True          False           xavier_uniform_
encoder.layers.0.self_attn.w_k.bias    (4,)       1  False         False           left alone
encoder.layers.0.self_attn.w_v.weight  (4, 4)     2  True          False           xavier_uniform_
encoder.layers.0.self_attn.w_v.bias    (4,)       1  False         False           left alone
encoder.layers.0.self_attn.w_o.weight  (4, 4)     2  True          False           xavier_uniform_
encoder.layers.0.self_attn.w_o.bias    (4,)       1  False         False           left alone
encoder.layers.0.ffn.w_1.weight        (8, 4)     2  True          False           xavier_uniform_
encoder.layers.0.ffn.w_1.bias          (8,)       1  False         False           left alone
encoder.layers.0.ffn.w_2.weight        (4, 8)     2  True          False           xavier_uniform_
encoder.layers.0.ffn.w_2.bias          (4,)       1  False         False           left alone
encoder.layers.0.sub1.norm.weight      (4,)       1  False         False           left alone
encoder.layers.0.sub1.norm.bias        (4,)       1  False         False           left alone
encoder.layers.0.sub2.norm.weight      (4,)       1  False         False           left alone
encoder.layers.0.sub2.norm.bias        (4,)       1  False         False           left alone
decoder.layers.0.self_attn.w_q.weight  (4, 4)     2  True          False           xavier_uniform_
decoder.layers.0.self_attn.w_q.bias    (4,)       1  False         False           left alone
decoder.layers.0.self_attn.w_k.weight  (4, 4)     2  True          False           xavier_uniform_
decoder.layers.0.self_attn.w_k.bias    (4,)       1  False         False           left alone
decoder.layers.0.self_attn.w_v.weight  (4, 4)     2  True          False           xavier_uniform_
decoder.layers.0.self_attn.w_v.bias    (4,)       1  False         False           left alone
decoder.layers.0.self_attn.w_o.weight  (4, 4)     2  True          False           xavier_uniform_
decoder.layers.0.self_attn.w_o.bias    (4,)       1  False         False           left alone
decoder.layers.0.cross_attn.w_q.weight (4, 4)     2  True          False           xavier_uniform_
decoder.layers.0.cross_attn.w_q.bias   (4,)       1  False         False           left alone
decoder.layers.0.cross_attn.w_k.weight (4, 4)     2  True          False           xavier_uniform_
decoder.layers.0.cross_attn.w_k.bias   (4,)       1  False         False           left alone
decoder.layers.0.cross_attn.w_v.weight (4, 4)     2  True          False           xavier_uniform_
decoder.layers.0.cross_attn.w_v.bias   (4,)       1  False         False           left alone
decoder.layers.0.cross_attn.w_o.weight (4, 4)     2  True          False           xavier_uniform_
decoder.layers.0.cross_attn.w_o.bias   (4,)       1  False         False           left alone
decoder.layers.0.ffn.w_1.weight        (8, 4)     2  True          False           xavier_uniform_
decoder.layers.0.ffn.w_1.bias          (8,)       1  False         False           left alone
decoder.layers.0.ffn.w_2.weight        (4, 8)     2  True          False           xavier_uniform_
decoder.layers.0.ffn.w_2.bias          (4,)       1  False         False           left alone
decoder.layers.0.sub1.norm.weight      (4,)       1  False         False           left alone
decoder.layers.0.sub1.norm.bias        (4,)       1  False         False           left alone
decoder.layers.0.sub2.norm.weight      (4,)       1  False         False           left alone
decoder.layers.0.sub2.norm.bias        (4,)       1  False         False           left alone
decoder.layers.0.sub3.norm.weight      (4,)       1  False         False           left alone
decoder.layers.0.sub3.norm.bias        (4,)       1  False         False           left alone
generator.weight                       (8, 4)     2  True          False           xavier_uniform_

45 tensors: 19 with dim 2 (re-initialised), 26 with dim 1 (biases and LayerNorm vectors, left alone)
```

**Reading the transcript.** There are 45 tensors. The 19 with two dimensions are redrawn. The 26 with one dimension are left alone: the biases of the linear layers and the two vectors of each `LayerNorm`. Three tables appear separately (`src_embed.lut.weight`, `tgt_embed.lut.weight`, `generator.weight`), because at this moment tying has not happened yet.

**Why vectors are skipped.** Two reasons. The `LayerNorm` vectors must keep their defaults (scale 1, shift 0) so that normalisation starts as plain normalisation. And the Xavier rule is not defined for a vector. Remove the test and it fails:

**[run here]**

```bash
OMP_NUM_THREADS=4 .venv/bin/python code/transformer_lbl/part5.py mistake-dim
```

<!-- tlbl5:mistake-dim -->
```text
nn.init.xavier_uniform_(bias)       # what `p.dim() > 1` protects against
  bias shape (8,), bias.dim() = 1
  ValueError: Fan in and fan out can not be computed for tensor with fewer than 2 dimensions
```

"Fan in" and "fan out" are defined in the next subsection.

<!-- lbl:code/transformer.py:295-298 -->
```python
                if "lut" in name:
                    nn.init.normal_(p, mean=0.0, std=self.cfg.d_model ** -0.5)
                else:
                    nn.init.xavier_uniform_(p)
```

**Say it aloud.** "If the string 'lut' is in name: fill p from a normal distribution with mean zero and standard deviation d-model to the power minus one half. Otherwise: fill p with Xavier uniform values."

**The mechanics.**

- `"lut" in name` tests whether the text `lut` occurs anywhere in the name. `"src_embed.lut.weight"` contains it; `"generator.weight"` does not. This is how the code recognises an embedding table. It depends on the attribute being *called* `lut`; rename the attribute and the embeddings would silently receive the other rule.
- `self.cfg.d_model ** -0.5`: `**` is "to the power". $D^{-0.5} = 1/\sqrt{D}$. With `D = 4` it is 0.5.
- `nn.init.normal_(p, mean, std)` and `nn.init.xavier_uniform_(p)` overwrite the tensor in place. In PyTorch a trailing underscore in a function name means "modifies its argument". **[from docs]** [`torch.nn.init`](https://docs.pytorch.org/docs/stable/nn.init.html): `normal_` will "Fill the input Tensor with values drawn from the normal distribution"; `xavier_uniform_` gives "values sampled from $\mathcal{U}(-a, a)$ where $a = \text{gain} \times \sqrt{6 / (\text{fan\_in} + \text{fan\_out})}$. Also known as Glorot initialization." The default gain is 1.

### Xavier (Glorot) uniform, derived

**The question.** A linear layer computes each output as a sum of inputs times weights. If the weights are too large, the outputs are larger than the inputs, and after many layers the numbers explode. If too small, they shrink towards zero. Which size keeps them steady?

**Setting.** One layer with $n_\text{in}$ inputs $x_1, \dots, x_{n_\text{in}}$ and $n_\text{out}$ outputs. Output $i$ is

$$y_i = \sum_{j=1}^{n_\text{in}} W_{ij}\, x_j .$$

$n_\text{in}$ is called the **fan in** (how many inputs feed one output) and $n_\text{out}$ the **fan out** (how many outputs one input feeds). For a PyTorch weight of shape `(out, in)`, fan in is the second size and fan out is the first.

**Assumptions.** (A1) The weights $W_{ij}$ are drawn independently, with mean 0 and variance $\sigma^2$. (A2) The inputs $x_j$ are independent of the weights and of each other, with mean 0 and the same variance $\text{Var}(x)$. (A3) No bias and no non-linearity. **Variance**, written $\text{Var}$, is the average squared distance from the mean; for a mean-zero quantity, $\text{Var}(z) = E[z^2]$, where $E$ is "the average of".

**Step 1: the variance of one product.** For one term $W_{ij} x_j$:

$$\text{Var}(W_{ij} x_j) = E[W_{ij}^2 x_j^2] - \big(E[W_{ij} x_j]\big)^2 .$$

By independence (A2) the average of a product is the product of the averages. So $E[W_{ij} x_j] = E[W_{ij}]\,E[x_j] = 0 \cdot 0 = 0$, and $E[W_{ij}^2 x_j^2] = E[W_{ij}^2]\,E[x_j^2] = \sigma^2\, \text{Var}(x)$. Therefore

$$\text{Var}(W_{ij} x_j) = \sigma^2\, \text{Var}(x) .$$

**Step 2: the variance of the sum.** Two terms are **uncorrelated** when the average of their product equals the product of their averages. Take two different terms, $W_{ij} x_j$ and $W_{ik} x_k$. The two weights are independent of each other and of the inputs (A1, A2), so $E[W_{ij} x_j W_{ik} x_k] = E[W_{ij}]\,E[W_{ik}]\,E[x_j x_k] = 0 \cdot 0 \cdot E[x_j x_k] = 0$, which is the product of the two averages (each is 0, from step 1). So the $n_\text{in}$ terms are uncorrelated, and the variance of a sum of uncorrelated terms is the sum of their variances. All $n_\text{in}$ variances are equal (step 1), so the sum is $n_\text{in}$ times one of them:

$$\text{Var}(y_i) = n_\text{in}\, \sigma^2\, \text{Var}(x) .$$

**Step 3: the forward condition.** The output has the same variance as the input exactly when

$$n_\text{in}\, \sigma^2 = 1 .$$

**Step 4: the backward condition.** Training sends gradients backwards through the same weights. Let $L$ be the scalar loss. Read $\partial L/\partial x_j$ as "the partial derivative of L with respect to x-j": the local rate at which the loss changes when input coordinate $x_j$ changes and the other input coordinates stay fixed. It is entry $j$ of the input gradient vector. Likewise, $\partial L/\partial y_i$ is entry $i$ of the output gradient. The chain rule adds the contribution through each output, giving

$$\frac{\partial L}{\partial x_j} = \sum_{i=1}^{n_\text{out}} W_{ij}\,\frac{\partial L}{\partial y_i} .$$

Say "the input gradient at j is the sum over outputs i of W-i-j times the output gradient at i". [Math Foundations 3, partial derivatives and gradients](00_math_foundations_3_calculus_optimization.md#partials) develops the notation. Assume in the same way that the incoming gradients $\partial L/\partial y_i$ have mean 0, share one variance and are independent of the weights. Then the same two steps, with $n_\text{out}$ terms, give $\text{Var}(\partial L/\partial x_j) = n_\text{out}\, \sigma^2\, \text{Var}(\partial L/\partial y)$. Gradients keep their size exactly when

$$n_\text{out}\, \sigma^2 = 1 .$$

**Step 5: the compromise.** Both conditions hold only if $n_\text{in} = n_\text{out}$. Otherwise choose the variance whose reciprocal is the average of the two fans:

$$\sigma^2 = \frac{2}{n_\text{in} + n_\text{out}} .$$

This is Equation 12 of Glorot and Bengio (2010): "As a compromise between these two constraints, we might want to have" exactly this variance.

**Step 6: from a variance to a uniform range.** Draw $w$ uniformly from $-a$ to $a$, with $a>0$. A **probability density** assigns probability per unit length: the probability of an interval is the area under the density over that interval. Here the density is constant at $1/(2a)$ across an interval of width $2a$, so the total area is 1. Symmetry gives mean 0, so variance is the average of $w^2$.

A **definite integral** adds the contributions from arbitrarily small pieces of an interval. Read $\int_{-a}^{a} w^2\frac{1}{2a}\,dw$ as "the integral from minus a to a of w squared times the density, with respect to w". It computes that average. An **antiderivative** reverses differentiation: $w^3/3$ differentiates to $w^2$. The evaluation brackets $[w^3/3]_{-a}^{a}$ mean "evaluate at a, then subtract the value at minus a". For the prerequisites, see [Math Foundations 3, integrals](00_math_foundations_3_calculus_optimization.md#integrals) and [Math Foundations 4, densities](00_math_foundations_4_probability_statistics_information.md#7-densities-and-continuous-variables). Now the calculation is

$$\text{Var}(w) = \int_{-a}^{a} w^2\, \frac{1}{2a}\, dw = \frac{1}{2a}\left[\frac{w^3}{3}\right]_{-a}^{a} = \frac{1}{2a}\cdot\frac{a^3 - (-a)^3}{3} = \frac{1}{2a}\cdot\frac{2a^3}{3} = \frac{a^2}{3} .$$

Set this equal to the target variance and solve for $a$:

$$\frac{a^2}{3} = \frac{2}{n_\text{in} + n_\text{out}} \;\Rightarrow\; a^2 = \frac{6}{n_\text{in} + n_\text{out}} \;\Rightarrow\; a = \sqrt{\frac{6}{n_\text{in} + n_\text{out}}} .$$

This is the paper's Equation 16, which it names "the normalized initialization", and it is the bound in PyTorch's documentation with gain 1.

**Say it aloud.** "a equals the square root of six over fan-in plus fan-out. Draw every weight uniformly between minus a and a."

**Check the derivation numerically.**

**[run here]**

```bash
OMP_NUM_THREADS=4 .venv/bin/python code/transformer_lbl/part5.py xavier-derivation-check
```

<!-- tlbl5:xavier-derivation-check -->
```text
1. variance of U(-a, a) is a^2/3.  a = 0.5: a^2/3 = 0.25/3 = 0.083333
   2,000,000 samples of U(-0.5, 0.5): measured variance = 0.083338

2. a square matrix, 512 in and 512 out, xavier_uniform_:
   bound sqrt(6/1024) = 0.076547; largest |w| = 0.076546
   target variance 2/1024 = 0.001953; measured = 0.001959
   forward:  Var(output) / Var(input)  = 1.0016   (theory n_in  x Var(W) = 512 x 2/1024 = 1)
   backward: Var(grad in) / Var(grad out) = 1.0045   (theory n_out x Var(W) = 512 x 2/1024 = 1)

3. a rectangular matrix, 256 in and 1024 out, xavier_uniform_:
   target variance 2/1280 = 0.001563; measured = 0.001562
   forward:  Var(output) / Var(input)  = 0.3997   (theory 256 x 2/1280 = 0.4)
   backward: Var(grad in) / Var(grad out) = 1.5983   (theory 1024 x 2/1280 = 1.6)
```

- Check 1 confirms step 6: 0.25 / 3 = 0.083333, measured 0.083338.
- Check 2 confirms steps 1 to 4 for a square layer: both ratios are 1 to within half a percent, and the largest weight sits just inside the bound.
- Check 3 shows the compromise at work for a layer that widens from 256 to 1024: the forward ratio is 0.4 and the backward ratio 1.6. Neither is 1; the rule splits the difference.

**What the derivation does not cover.** Assumption A3 removes the non-linearity; Glorot and Bengio argued for networks that start in the near-linear part of a tanh. A Transformer has ReLUs, softmax attention, residual additions and layer normalisations, none of which the argument models. Treat the rule as a sensible starting size, not as a proof that signals stay steady through this model. [Chapter 18](18_optimization_deep_dive.md) measures several initialisations.

### The tiny model against the bound

A 4 × 4 matrix: $a = \sqrt{6/(4+4)} = \sqrt{0.75} = 0.8660$. An 8 × 4 or 4 × 8 matrix: $a = \sqrt{6/12} = \sqrt{0.5} = 0.7071$. The formula is symmetric in the two fans, so the orientation does not matter.

**[run here]**

```bash
OMP_NUM_THREADS=4 .venv/bin/python code/transformer_lbl/part5.py xavier-measure
```

<!-- tlbl5:xavier-measure -->
```text
measured on the untied twin (share_embeddings=False): there generator.weight keeps its own Xavier draw
matrix                               shape (out, in)  bound = sqrt(6/(in+out))   largest |w|   inside
encoder.layers.0.self_attn.w_q.weight (4, 4)           sqrt(6/8) = 0.8660       0.8534        True
encoder.layers.0.self_attn.w_k.weight (4, 4)           sqrt(6/8) = 0.8660       0.8431        True
encoder.layers.0.self_attn.w_v.weight (4, 4)           sqrt(6/8) = 0.8660       0.8204        True
encoder.layers.0.self_attn.w_o.weight (4, 4)           sqrt(6/8) = 0.8660       0.8201        True
encoder.layers.0.ffn.w_1.weight      (8, 4)           sqrt(6/12) = 0.7071       0.6899        True
encoder.layers.0.ffn.w_2.weight      (4, 8)           sqrt(6/12) = 0.7071       0.6840        True
decoder.layers.0.self_attn.w_q.weight (4, 4)           sqrt(6/8) = 0.8660       0.8203        True
decoder.layers.0.self_attn.w_k.weight (4, 4)           sqrt(6/8) = 0.8660       0.7746        True
decoder.layers.0.self_attn.w_v.weight (4, 4)           sqrt(6/8) = 0.8660       0.8458        True
decoder.layers.0.self_attn.w_o.weight (4, 4)           sqrt(6/8) = 0.8660       0.7372        True
decoder.layers.0.cross_attn.w_q.weight (4, 4)           sqrt(6/8) = 0.8660       0.7442        True
decoder.layers.0.cross_attn.w_k.weight (4, 4)           sqrt(6/8) = 0.8660       0.7829        True
decoder.layers.0.cross_attn.w_v.weight (4, 4)           sqrt(6/8) = 0.8660       0.8646        True
decoder.layers.0.cross_attn.w_o.weight (4, 4)           sqrt(6/8) = 0.8660       0.8612        True
decoder.layers.0.ffn.w_1.weight      (8, 4)           sqrt(6/12) = 0.7071       0.7003        True
decoder.layers.0.ffn.w_2.weight      (4, 8)           sqrt(6/12) = 0.7071       0.6996        True
generator.weight                     (8, 4)           sqrt(6/12) = 0.7071       0.7070        True

every Xavier-initialised entry lies inside its bound: True

one matrix in full, decoder.layers.0.cross_attn.w_q.weight (bound 0.8660):
  [+0.4076 +0.7442 +0.5744 -0.4543]
  [-0.0949 -0.2725 -0.6964 +0.0004]
  [+0.6516 +0.7296 +0.0808 +0.1967]
  [-0.3749 +0.6537 -0.3604 -0.6016]

biases and LayerNorm vectors keep PyTorch's defaults:
  LayerNorm weight = [1.0, 1.0, 1.0, 1.0]   bias = [0.0, 0.0, 0.0, 0.0]
  a Linear(4, 4) bias = [+0.2243 -0.3534 -0.2119 +0.1471]   (default U(-1/sqrt(4), 1/sqrt(4)) = U(-0.5, 0.5); largest |b| = 0.3534)
```

All 17 Xavier-initialised matrices have every entry inside their bound. One caution about the last row. The table measures the *untied twin* of the tiny model (the same seed with `share_embeddings=False`, introduced in section 5.8), because only there does `generator.weight` still hold its own Xavier draw. In the tied tiny model the other 16 matrices are exactly equal to the twin's, and `generator.weight` is the embedding table, which does **not** obey this bound; section 5.10 measures that. Compute a bound yourself and test one matrix:

<!-- tlbl5:py -->
```python
import sys; sys.path.insert(0, "code/transformer_lbl")
import math, common

model = common.tiny_model()
w = model.decoder.layers[0].ffn.w_1.weight           # shape (out, in) = (8, 4)
fan_out, fan_in = w.shape
bound = math.sqrt(6 / (fan_in + fan_out))
print(tuple(w.shape), round(bound, 4), round(float(w.detach().abs().max()), 4))
print(bool((w.detach().abs() <= bound).all()))
```

<!-- tlbl5:pyout -->
```text
(8, 4) 0.7071 0.7003
True
```

**Why the line is there: what PyTorch would have done otherwise.** Without `_init_weights`, each `nn.Linear` keeps its default: **[from docs]** [`torch.nn.Linear`](https://docs.pytorch.org/docs/stable/generated/torch.nn.Linear.html) weights "are initialized from $\mathcal{U}(-\sqrt{k}, \sqrt{k})$, where $k = \frac{1}{\text{in\_features}}$". For a 4 × 4 layer that is a bound of $\sqrt{1/4} = 0.5$ against Xavier's 0.8660. The biases are never touched by `_init_weights`, so they still show the default: the transcript's bias lies inside (−0.5, 0.5).

### The embedding rule: N(0, D^-0.5)

**[run here]**

```bash
OMP_NUM_THREADS=4 .venv/bin/python code/transformer_lbl/part5.py embedding-init
```

<!-- tlbl5:embedding-init -->
```text
std asked for: D ** -0.5 = 4 ** -0.5 = 0.5

src_embed.lut.weight after _init_weights, shape (8, 4) = (V, D):
  [+0.5260 +0.0592 +0.4659 +0.6233]
  [+0.8078 +0.1712 +0.0041 +0.1547]
  [+0.2936 +0.4565 -0.1764 -0.1715]
  [+0.1905 -0.2276 -1.1228 -0.5206]
  [-0.7292 -0.1408 -0.5150 -0.3442]
  [-0.0167 -0.7134 +0.1160 -0.8659]
  [+0.8672 +0.3335 -0.5207 -0.7009]
  [+0.4657 -0.2034 -0.4546 +0.2798]

measured over these 32 numbers: mean = -0.0503, standard deviation = 0.5036
row 0 (the <pad> row): [+0.5260 +0.0592 +0.4659 +0.6233]   all zero: False

the base model's size, V = 37000 and D = 512:
  std asked for 512 ** -0.5 = 0.044194; measured = 0.044194
  after the forward pass multiplies by sqrt(512) = 22.6274: measured std = 1.0000
```

**The reasoning in the comment.** `Embeddings.forward` multiplies the table's rows by $\sqrt{D}$. If each entry has standard deviation $D^{-0.5}$, the product has standard deviation $\sqrt{D} \cdot D^{-0.5} = 1$, because multiplying a quantity by a constant multiplies its standard deviation by that constant. So each coordinate of an embedded token starts with variance 1, the same scale as the sines and cosines of the positional encoding that are added to it (which lie between −1 and 1).

**The measurement.** In the tiny table, the 32 numbers have standard deviation 0.5036 against the 0.5 asked for; 32 samples give a rough estimate. At the base model's size the measured value is 0.044194 against 512^-0.5 = 0.044194, and after the √512 scaling it is 1.0000.

**Something to notice: the pad row.** Row 0 is not zero. `nn.Embedding(..., padding_idx=0)` does create a zero row. **[from docs]** [`torch.nn.Embedding`](https://docs.pytorch.org/docs/stable/generated/torch.nn.Embedding.html): "For a newly constructed Embedding, the embedding vector at `padding_idx` will default to all zeros, but can be updated to another value to be used as the padding vector." Line 296 then overwrites the whole table, the pad row included. With at least one real source token, right-padded targets that start with a real token, and the finite computations used here, this does not corrupt the model's outputs: section 5.4 showed that a padded source position receives exactly zero attention weight, `tgt_mask` hides a padded target position from every other position in the same way (section 5.3), and the loss ignores padded labels (part 6). It does mean "the pad embedding is zero" is false for this implementation.

The same documentation page says the row at `padding_idx` "is not updated during training, i.e. it remains as a fixed \"pad\"". Read that as a statement about the lookup gradient. In an *untied* model, the pad rows of the two embedding tables get zero lookup gradients. Updates driven only by those gradients leave the rows unchanged. But **weight decay**, an optimiser update that shrinks weights towards zero, can still change these nonzero rows even with zero gradients. In the *tied* model, section 5.8 showed another route: row 0 of the shared table receives a gradient through its role as an output row (`+0.1602 −0.1262 −0.0515 +0.0175` in that transcript), so a gradient step moves it too. `padding_idx` controls the lookup's gradient; it does not freeze the parameter against every update.

**Check yourself.** For the base model's feed-forward matrix `w_1`, shape `(2048, 512)`, what is the Xavier bound? *($\sqrt{6/(512+2048)} = \sqrt{6/2560} = \sqrt{0.00234375} \approx 0.0484$.)*

## 5.10 The order subtlety: initialise first, tie second

Lines 281 to 287 run in this order: `_init_weights()`, then the two tying assignments. Trace what happens to the three `(V, D)` matrices.

**[run here]**

```bash
OMP_NUM_THREADS=4 .venv/bin/python code/transformer_lbl/part5.py init-order
```

<!-- tlbl5:init-order -->
```text
STATE 1: after self._init_weights(), before the `if cfg.share_embeddings:` block
(the untied twin holds exactly this state: same seed, same random draws)

  src_embed.lut.weight   row 6 = [+0.8672 +0.3335 -0.5207 -0.7009]   drawn from N(0, 0.5)
  tgt_embed.lut.weight   row 6 = [-0.2019 -0.1631 +0.3741 -0.0976]   drawn from N(0, 0.5)
  generator.weight       row 6 = [-0.6268 -0.0449 +0.2359 +0.2121]   drawn from Xavier U(-0.7071, 0.7071)
  number of different objects among the three: 3

STATE 2: after the two tying assignments (the tied model)
  src_embed.lut.weight   row 6 = [+0.8672 +0.3335 -0.5207 -0.7009]
  tgt_embed.lut.weight   row 6 = [+0.8672 +0.3335 -0.5207 -0.7009]
  generator.weight       row 6 = [+0.8672 +0.3335 -0.5207 -0.7009]
  number of different objects among the three: 1

the survivor is the matrix drawn for src_embed: True
every other parameter (42 tensors) is exactly equal in the tied model and the twin: True
largest |generator.weight| in the tied model = 1.1228; Xavier's bound for an (8, 4) matrix = 0.7071

the base model (V = 37000, D = 512): what the output layer's standard deviation is, and what Xavier would have given
  inherited from the embedding: 512 ** -0.5 = 0.04419
  Xavier for a (37000, 512) matrix: bound sqrt(6/37512) = 0.01265, std = bound/sqrt(3) = 0.00730
  ratio = 6.05
```

**The trace, step by step.**

1. Lines 272, 273 and 279 create three separate matrices.
2. Line 281 runs the loop. It visits `src_embed.lut.weight` (name contains `lut`: normal, standard deviation 0.5), then `tgt_embed.lut.weight` (also normal), and last `generator.weight` (name does not contain `lut`: Xavier, bound 0.7071). State 1 shows row 6 of each: three different rows, three different objects.
3. Line 286 points `tgt_embed.lut.weight` at the source table. The target table's freshly drawn numbers are discarded.
4. Line 287 points `generator.weight` at the source table. The generator's freshly drawn Xavier numbers are discarded.
5. State 2: one object, and it is the matrix that was drawn for `src_embed`.

**The consequence.** The output layer does **not** have Xavier weights. It has the embedding's normal weights. The tiny model shows it directly: the largest entry of `generator.weight` is 1.1228, outside the 0.7071 bound that an Xavier draw can never exceed. At the base model's size the difference is a factor of 6.05 in standard deviation: 0.04419 inherited from the embedding rule, against the 0.00730 that Xavier would give a `(37000, 512)` matrix.

**How do we know State 1 is real, since the code never pauses there?** Tying draws no random numbers; it only re-points two names. So a model built with the same seed and `share_embeddings=False` stops exactly at State 1. The transcript confirms it: all 42 other parameter tensors are exactly equal between the two models, and the survivor equals the twin's source table.

**What if the order were reversed?** If tying ran first, `named_parameters()` would yield the shared matrix once, under the name `src_embed.lut.weight` (section 5.8 showed the other two names disappear). The loop would give it the normal rule, once. The *distribution* of every matrix would be the same as now. The *numbers* would differ, because two fewer matrices would be drawn and every later draw would come from a different point in the random stream. So the present order costs two wasted draws and nothing else; the thing to remember is which rule the survivor received.

**A common mistake in reasoning.** "Every matrix except the embeddings is Xavier-initialised, the generator is not an embedding, so the generator is Xavier-initialised." Each step sounds right and the conclusion is false for a tied model. The check that settles it is one line: compare `generator.weight.abs().max()` with the Xavier bound.

**Check yourself.** In an *untied* model (`share_embeddings=False`), which rule does `generator.weight` keep? *(Xavier: its name does not contain `lut`, and nothing replaces it afterwards. The untied twin's `generator.weight` has a largest entry of 0.7070, inside the 0.7071 bound.)*

## 5.11 `encode`, `decode` and `forward` as compositions (lines 299–314)

The three remaining methods contain no new arithmetic. Each is a **composition**: the output of one call is written directly as the argument of the next. To read a composition, unfold it from the *innermost* bracket outwards and give every intermediate result a name.

### `encode` (lines 299–301)

<!-- lbl:code/transformer.py:299-301 -->
```python

    def encode(self, src, src_mask):
        return self.encoder(self.pos_enc(self.src_embed(src)), src_mask)
```

Line 299 is blank. **Say it aloud.** "Define encode, taking self, source and source mask. Return self dot encoder of: self dot pos-enc of: self dot source-embed of source; and the source mask."

**Unfold it.** The innermost call is `self.src_embed(src)`.

1. `a = self.src_embed(src)`: look up each token id's row and multiply by √D. `(B, S)` → `(B, S, D)`.
2. `b = self.pos_enc(a)`: add the positional encoding of positions 0 to S−1, then apply dropout (rate 0.0 here, so it changes nothing). `(B, S, D)` → `(B, S, D)`.
3. `memory = self.encoder(b, src_mask)`: run the encoder stack. `(B, S, D)` → `(B, S, D)`.

**[run here]**

```bash
OMP_NUM_THREADS=4 .venv/bin/python code/transformer_lbl/part5.py encode
```

<!-- tlbl5:encode -->
```text
src = [[3, 5, 4, 0]]   shape (1, 4) = (B, S)

step 1  a = model.src_embed(src)          shape (1, 4, 4) = (B, S, D)
  [+0.3810 -0.4551 -2.2455 -1.0412]
  [-0.0335 -1.4268 +0.2320 -1.7318]
  [-1.4583 -0.2817 -1.0300 -0.6884]
  [+1.0520 +0.1184 +0.9319 +1.2465]
step 2  b = model.pos_enc(a)              shape (1, 4, 4) = (B, S, D)
  [+0.3810 +0.5449 -2.2455 -0.0412]
  [+0.8080 -0.8865 +0.2420 -0.7318]
  [-0.5490 -0.6978 -1.0100 +0.3114]
  [+1.1932 -0.8716 +0.9619 +2.2461]
step 3  memory = model.encoder(b, src_mask)   shape (1, 4, 4) = (B, S, D)
  [+0.5286 +1.1730 -0.1811 -1.5205]
  [+0.6903 -0.7698 +1.2497 -1.1701]
  [+0.3041 -0.9713 +1.5044 -0.8371]
  [+0.3859 -1.6555 +1.0250 +0.2446]

model.encode(src, src_mask) equals step 3 exactly: True
```

**Check one number by hand.** Step 1, first row, first entry: token 3's embedding row starts with +0.1905 (the table printed in section 5.8), and √D = √4 = 2, so 0.1905 × 2 = 0.3810. The transcript shows +0.3810. Step 2, first row: position 0's positional encoding is sin(0) = 0 in the even columns and cos(0) = 1 in the odd columns, so the row `[+0.3810, −0.4551, −2.2455, −1.0412]` becomes `[+0.3810, +0.5449, −2.2455, −0.0412]`: columns 1 and 3 each gained exactly 1.

**The mathematics.** $\text{memory} = \text{Encoder}\big(\text{PE}(\sqrt{D}\,E[\text{src}]),\ \text{src\_mask}\big)$, where $E[\text{src}]$ means "the rows of the table $E$ selected by the source token ids".

**Why `encode` is a separate method.** At generation time the source is encoded *once* and the result is reused for every new target token ([part 7](00_transformer_line_by_line_7_greedy_and_beam_decoding.md) calls `model.encode` once and `model.decode` in a loop). If the encoder were only reachable through `forward`, it would be recomputed for every token.

### `decode` (lines 302–304)

<!-- lbl:code/transformer.py:302-304 -->
```python

    def decode(self, tgt, memory, src_mask, tgt_mask):
        return self.decoder(self.pos_enc(self.tgt_embed(tgt)), memory, src_mask, tgt_mask)
```

Line 302 is blank. **Say it aloud.** "Define decode, taking self, target, memory, source mask and target mask. Return self dot decoder of: self dot pos-enc of: self dot target-embed of target; then memory, the source mask and the target mask."

**Unfold it.**

1. `a = self.tgt_embed(tgt)`: `(B, T)` → `(B, T, D)`. With tying this reads the same table as `src_embed`.
2. `b = self.pos_enc(a)`: the *same* `pos_enc` object as in `encode`, now adding positions 0 to T−1.
3. `out = self.decoder(b, memory, src_mask, tgt_mask)`: section 5.6. `(B, T, D)` → `(B, T, D)`.

**[run here]**

```bash
OMP_NUM_THREADS=4 .venv/bin/python code/transformer_lbl/part5.py decode
```

<!-- tlbl5:decode -->
```text
tgt = [[1, 6, 7]]   shape (1, 3) = (B, T)

step 1  a = model.tgt_embed(tgt)          shape (1, 3, 4) = (B, T, D)
  [+1.6156 +0.3424 +0.0082 +0.3093]
  [+1.7344 +0.6669 -1.0413 -1.4018]
  [+0.9313 -0.4067 -0.9092 +0.5597]
step 2  b = model.pos_enc(a)              shape (1, 3, 4) = (B, T, D)
  [+1.6156 +1.3424 +0.0082 +1.3093]
  [+2.5759 +1.2072 -1.0313 -0.4019]
  [+1.8406 -0.8229 -0.8892 +1.5595]
step 3  out = model.decoder(b, memory, src_mask, tgt_mask)   shape (1, 3, 4) = (B, T, D)
  [+1.4102 -1.3169 -0.4159 +0.3226]
  [+1.5576 -1.0500 -0.6675 +0.1599]
  [+1.5835 -1.1547 -0.3980 -0.0308]

model.decode(tgt, memory, src_mask, tgt_mask) equals step 3 exactly: True
```

Note what `decode` returns: decoder output vectors of size `D`, **not** logits. The generator is applied by the caller. Part 7 relies on that: it applies the generator to the last position only.

### `forward` (lines 305–314)

<!-- lbl:code/transformer.py:305-308 -->
```python

    def forward(self, src, tgt):
        """src: (B, S) token ids, tgt: (B, T) *shifted-right* target ids.
        Returns logits (B, T, V). Softmax is applied inside the loss."""
```

Line 305 is blank. **Say it aloud.** "Define forward, taking self, source and target." Lines 307–308 are the **docstring**: a string placed first in a function, which Python stores as its documentation. It states the contract:

- `src: (B, S) token ids`: integers.
- `tgt: (B, T) *shifted-right* target ids`: the caller must pass `tgt_in`, not the whole target and not the labels.
- "Returns logits (B, T, V). Softmax is applied inside the loss."

<!-- lbl:code/transformer.py:309-310 -->
```python
        src_mask = make_pad_mask(src, self.cfg.pad_idx)
        tgt_mask = make_tgt_mask(tgt, self.cfg.pad_idx)
```

**Say it aloud.** "Source mask is make-pad-mask of source and the pad index. Target mask is make-target-mask of target and the pad index."

Both functions are from [part 2](00_transformer_line_by_line_2_attention_and_masks.md). `make_pad_mask` compares each token id with the pad index and reshapes `(B, S)` to `(B, 1, 1, S)`. `make_tgt_mask` combines the target's padding mask with the lower-triangular causal mask into `(B, 1, T, T)`. The model builds its own masks from the token ids, so the caller cannot pass a mask that disagrees with the tokens.

<!-- lbl:code/transformer.py:311-311 -->
```python
        memory = self.encode(src, src_mask)
```

**Say it aloud.** "Memory is self dot encode of source and the source mask." These are the three steps of `encode` above.

<!-- lbl:code/transformer.py:312-314 -->
```python
        return self.generator(self.decode(tgt, memory, src_mask, tgt_mask))


```

**Say it aloud.** "Return self dot generator of: self dot decode of target, memory, the source mask and the target mask." Lines 313 and 314 are blank.

Notice that `src_mask` is used twice: once inside `encode` (the encoder's self-attention must not look at source padding) and once inside `decode` (the decoder's cross-attention must not either).

### The whole forward pass, 21 named steps

**[run here]**

```bash
OMP_NUM_THREADS=4 .venv/bin/python code/transformer_lbl/part5.py forward-ledger
```

<!-- tlbl5:forward-ledger -->
```text
 #  step                           shape          letters
 1  src                            (1, 4)         (B, S)
 2  tgt                            (1, 3)         (B, T)
 3  src_mask                       (1, 1, 1, 4)   (B, 1, 1, S)
 4  tgt_mask                       (1, 1, 3, 3)   (B, 1, T, T)
 5  src_embed(src)                 (1, 4, 4)      (B, S, D)
 6  pos_enc(...)                   (1, 4, 4)      (B, S, D)
 7  encoder layer 0, self_attn     (1, 4, 4)      (B, S, D)
 8  encoder layer 0, after sub1    (1, 4, 4)      (B, S, D)
 9  encoder layer 0, ffn           (1, 4, 4)      (B, S, D)
10  encoder layer 0, after sub2    (1, 4, 4)      (B, S, D)
11  memory = encoder.norm(...)     (1, 4, 4)      (B, S, D)
12  tgt_embed(tgt)                 (1, 3, 4)      (B, T, D)
13  pos_enc(...)                   (1, 3, 4)      (B, T, D)
14  decoder layer 0, self_attn     (1, 3, 4)      (B, T, D)
15  decoder layer 0, after sub1    (1, 3, 4)      (B, T, D)
16  decoder layer 0, cross_attn    (1, 3, 4)      (B, T, D)
17  decoder layer 0, after sub2    (1, 3, 4)      (B, T, D)
18  decoder layer 0, ffn           (1, 3, 4)      (B, T, D)
19  decoder layer 0, after sub3    (1, 3, 4)      (B, T, D)
20  decoder.norm(...)              (1, 3, 4)      (B, T, D)
21  logits = generator(...)        (1, 3, 8)      (B, T, V)

model(src, tgt_in) equals the unfolded logits exactly (torch.equal): True
largest absolute difference: 0.0
```

**Read the ledger for its pattern.** Steps 5 to 11 all carry `S` in the middle: the source side. Steps 12 to 20 all carry `T`: the target side. `S` never appears after step 11 and `T` never before step 12; the only place the two meet is *inside* step 16, the cross-attention, whose weights are `(B, H, T, S)`. `D` is constant from step 5 to step 20. The last step exchanges `D` for `V`.

The final line is the end-to-end check: `model(src, tgt_in)` equals the 21-step version with `torch.equal`, and the largest absolute difference is 0.0.

**Do it yourself.** This block rebuilds `forward` from the model's own parts and compares. Type it; do not paste it.

<!-- tlbl5:py -->
```python
import sys; sys.path.insert(0, "code/transformer_lbl")
import torch, common
from transformer import make_pad_mask, make_tgt_mask

model = common.tiny_model()
src, tgt_in, tgt_out = common.tiny_batch()
enc, dec = model.encoder.layers[0], model.decoder.layers[0]

with torch.no_grad():
    src_mask = make_pad_mask(src, 0)                                  # (B, 1, 1, S)
    tgt_mask = make_tgt_mask(tgt_in, 0)                               # (B, 1, T, T)
    x = model.pos_enc(model.src_embed(src))                           # (B, S, D)
    x = enc.sub1.norm(x + enc.self_attn(x, x, x, src_mask))           # (B, S, D)
    memory = enc.sub2.norm(x + enc.ffn(x))                            # (B, S, D)
    y = model.pos_enc(model.tgt_embed(tgt_in))                        # (B, T, D)
    y = dec.sub1.norm(y + dec.self_attn(y, y, y, tgt_mask))           # (B, T, D)
    y = dec.sub2.norm(y + dec.cross_attn(y, memory, memory, src_mask))  # (B, T, D)
    y = dec.sub3.norm(y + dec.ffn(y))                                 # (B, T, D)
    logits = model.generator(y)                                       # (B, T, V)
    print(tuple(logits.shape), torch.equal(logits, model(src, tgt_in)))
```

<!-- tlbl5:pyout -->
```text
(1, 3, 8) True
```

(The block leaves out dropout, which is 0.0 in the tiny model, and the two `nn.Identity` stack norms, which change nothing. It is valid for the post-norm order only.)

### The logits, in full

**[run here]**

```bash
OMP_NUM_THREADS=4 .venv/bin/python code/transformer_lbl/part5.py logits
```

<!-- tlbl5:logits -->
```text
logits = model(src, tgt_in)   shape (1, 3, 8) = (B, T, V)

        token 0  token 1  token 2  token 3  token 4  token 5  token 6  token 7
  t=0   +0.6711  +0.9620  -0.1690  +0.8673  -0.7397  +0.5883  +0.7742  +1.2039
  t=1   +0.5458  +1.1006  +0.0683  +1.2019  -0.6992  +0.5071  +1.2361  +1.2871
  t=2   +0.5599  +1.0751  +0.0133  +1.0273  -0.7764  +0.7777  +1.2170  +1.1445

sum of each row: [+4.1581 +5.2478 +5.0385]   (not 1: these are not probabilities)
argmax of each row: [7, 7, 6]    labels tgt_out: [6, 7, 2]
```

`(B, T, V) = (1, 3, 8)`: one sentence, three positions, eight scores each. Row `t` is the model's scoring of every vocabulary token as the *next* token after seeing input positions 0 to `t`.

### One position turned into probabilities

The softmax of a row $z$ is $p_v = e^{z_v} / \sum_{u} e^{z_u}$. **Say it aloud.** "p of v equals e to the z-v, divided by the sum over every token u of e to the z-u." In steps: raise e to each logit, add the eight results, divide each result by that sum. Position 0, every step:

**[run here]**

```bash
OMP_NUM_THREADS=4 .venv/bin/python code/transformer_lbl/part5.py softmax-one-position
```

<!-- tlbl5:softmax-one-position -->
```text
logits at position 0: [+0.6711 +0.9620 -0.1690 +0.8673 -0.7397 +0.5883 +0.7742 +1.2039]

  token 0: exp(+0.6711) = 1.9564
  token 1: exp(+0.9620) = 2.6169
  token 2: exp(-0.1690) = 0.8445
  token 3: exp(+0.8673) = 2.3805
  token 4: exp(-0.7397) = 0.4773
  token 5: exp(+0.5883) = 1.8009
  token 6: exp(+0.7742) = 2.1689
  token 7: exp(+1.2039) = 3.3331
sum = 1.9564 + 2.6169 + 0.8445 + 2.3805 + 0.4773 + 1.8009 + 2.1689 + 3.3331 = 15.5784

  P(token 0) = 1.9564 / 15.5784 = 0.1256
  P(token 1) = 2.6169 / 15.5784 = 0.1680
  P(token 2) = 0.8445 / 15.5784 = 0.0542
  P(token 3) = 2.3805 / 15.5784 = 0.1528
  P(token 4) = 0.4773 / 15.5784 = 0.0306
  P(token 5) = 1.8009 / 15.5784 = 0.1156
  P(token 6) = 2.1689 / 15.5784 = 0.1392
  P(token 7) = 3.3331 / 15.5784 = 0.2140
sum of the probabilities = 1.0000

model: logits[0, 0].softmax(-1) = [0.1256 0.1680 0.0542 0.1528 0.0306 0.1156 0.1392 0.2140]
largest difference from the hand column: 6.8e-06

most probable token at position 0: 7 with probability 0.2140
the label tgt_out[0] is 6; the model gives it probability 0.1392
a uniform guess over V = 8 tokens would give 1/8 = 0.1250
```

**Read the result aloud.** "After `<bos>` and the source sentence, this untrained model's most probable next token is 7, with probability 0.2140. The correct token, 6, gets 0.1392." A uniform guess would give 0.1250 to each of the eight. The model's weights are random, so its prediction means nothing yet; what you can read is that no token is strongly preferred: the eight probabilities lie between 0.0306 and 0.2140, around the uniform 0.1250. They are not exactly uniform, because the random weights give random logits.

## 5.12 What is not in `forward`, and where it lives

**[run here]**

```bash
OMP_NUM_THREADS=4 .venv/bin/python code/transformer_lbl/part5.py not-in-forward
```

<!-- tlbl5:not-in-forward -->
```text
1. no softmax inside forward
   row sums of model(src, tgt_in): [+4.1581 +5.2478 +5.0385]
   row sums after .softmax(-1)   : [+1.0000 +1.0000 +1.0000]

2. no loss inside forward
   type of the return value: Tensor, shape (1, 3, 8); forward never receives tgt_out
   label_smoothed_loss(logits, tgt_out) = 2.1606   (computed outside, sibling lesson 6)

3. no shift inside forward
   model(src, [[1, 6, 7, 2]]) (the whole target, unshifted) returns shape (1, 4, 8)
   the labels have shape (1, 3): 4 predictions for 3 labels
   its first three positions equal model(src, tgt_in): True   (the causal mask at work)
```

| Not in `forward` | Evidence above | Where it lives |
|---|---|---|
| The softmax | each row of the output adds to 4.1581, 5.2478, 5.0385, not to 1 | inside the loss: `label_smoothed_loss` calls `log_softmax` ([part 6](00_transformer_line_by_line_6_loss_schedule_training_step.md)). At generation time, `argmax` or `log_softmax` is applied by the decoding functions ([part 7](00_transformer_line_by_line_7_greedy_and_beam_decoding.md)) |
| The loss | `forward` takes `src` and `tgt` only; it never sees `tgt_out` | `label_smoothed_loss(logits, tgt_out)`, called by the training loop (part 6) |
| The shift | given the whole target `[1, 6, 7, 2]`, `forward` returns 4 predictions for 3 labels | the training script slices the batch into `tgt_in` and `tgt_out` (part 6) |

**Why the softmax is left out.** The argmax of the logits is the argmax of the probabilities, because softmax preserves order; and a loss computed from logits with `log_softmax` is numerically safer than taking the logarithm of probabilities that may have rounded to 0. So returning logits loses nothing and avoids a rounding problem.

**A common mistake.** Passing the whole target to `forward` and then computing a loss against a 3-label tensor fails with a shape error (from `label_smoothed_loss`: `IndexError: The shape of the mask [3] at index 0 does not match the shape of the indexed tensor [4]`, 3 labels against 4 predictions); "fixing" it by dropping the last *prediction* instead of the last *input token* silently works here, because the causal mask makes the first three predictions identical (the last line of the transcript). It still wastes one position of computation and hides a misunderstanding of the contract. Follow the docstring: pass the shifted-right target.

## 5.13 The parameter count, reconciled

**[run here]**

```bash
OMP_NUM_THREADS=4 .venv/bin/python code/transformer_lbl/part5.py parameter-count
```

<!-- tlbl5:parameter-count -->
```text
component                                            arithmetic                                     count
shared matrix (src_embed = tgt_embed = generator)    V x D = 8 x 4                                     32
pos_enc (a buffer, not a parameter)                  0                                                  0
encoder layer: self_attn                             4 x (D x D + D) = 4 x (16 + 4)                    80
encoder layer: ffn                                   (D x d_ff + d_ff) + (d_ff x D + D) = 40 + 36      76
encoder layer: 2 LayerNorms                          2 x (D + D) = 2 x 8                               16
encoder.norm (nn.Identity)                           0                                                  0
decoder layer: self_attn                             4 x (16 + 4)                                      80
decoder layer: cross_attn                            4 x (16 + 4)                                      80
decoder layer: ffn                                   40 + 36                                           76
decoder layer: 3 LayerNorms                          3 x 8                                             24
decoder.norm (nn.Identity)                           0                                                  0
sum of the rows                                                                                       464
count_parameters(model)                                                                               464

encoder total = 172; decoder total = 260; shared matrix = 32
172 + 260 + 32 = 464
sum over the three attributes separately (src_embed + tgt_embed + generator each count the shared matrix): 32 + 32 + 32 = 96, which is 64 too many
```

**Read the table as an audit.** Every row is a product of sizes you can now justify: a linear layer from `n` to `m` numbers holds `n × m` weights and `m` biases; a `LayerNorm` over `D` numbers holds `D` scales and `D` shifts; the shared table holds `V × D`. The rows add to 464, and `count_parameters(model)` reports 464. The last line is the trap from section 5.7: adding the three attributes that reach the shared table counts it three times and overshoots by 64.

**Scaling the same arithmetic to the base model** (V = 37,000, D = 512, d_ff = 2048, six layers each side). Every row of the table above, with the larger sizes:

- One attention: 4 × (512 × 512 + 512) = 4 × 262,656 = 1,050,624.
- One feed-forward network: (512 × 2048 + 2048) + (2048 × 512 + 512) = 1,050,624 + 1,049,088 = 2,099,712.
- One `LayerNorm`: 512 + 512 = 1,024.
- One encoder layer: one attention, one feed-forward network, two `LayerNorm`s: 1,050,624 + 2,099,712 + 2,048 = 3,152,384. Six layers: 18,914,304.
- One decoder layer: two attentions, one feed-forward network, three `LayerNorm`s: 2,101,248 + 2,099,712 + 3,072 = 4,204,032. Six layers: 25,224,192.
- The shared table, counted once: 37,000 × 512 = 18,944,000.
- Zero from each of: the generator's bias (there is none), the two stack norms (`nn.Identity`), the positional encoding (a buffer).
- Total: 18,914,304 + 25,224,192 + 18,944,000 = 63,082,496.

**Say it aloud.** "About 63.1 million: 18.9 million in the encoder, 25.2 million in the decoder, 18.9 million in the one shared table." This is the number that [Chapter 8](08_math_deep_dive.md) derives and `code/test_transformer.py` asserts. The same rows with the "big" sizes (D = 1024, d_ff = 4096) give 214,245,376. Running `code/transformer.py` builds both models and prints 63.1M and 214.2M beside the paper's figures (output saved in `runs/review_20261208/review-tlbl-a/part5_transformer_main_output.txt`; the term-by-term check is section 2 of `runs/review_20261208/review-tlbl-a/part5_checks_output.txt`).

The paper's Table 3 prints "65" (million) for the base model and "213" for the big model. Our base count is below the paper's and our big count is above it, so one cause, such as a slightly larger vocabulary, cannot explain both. The cause of the gap is not established ([Chapter 21](21_the_annotated_paper.md) discusses it).

### 🔬 Do: does the source mask do its job for every set of weights?

**Research move: an intervention with a control arm.** One arm is the code as written; one arm changes exactly one thing, the mask handed to cross-attention. Everything else (weights, batch, the replacement vector) is held equal within a seed.

**Hypothesis.** For these non-overflowing runs, with at least one real source token per sentence, `src_mask` makes the attention weight on padded source columns exactly zero. Replacing their finite memory vectors then leaves the logits unchanged. With an all-`True` mask, we predict a measurable effect; that is not guaranteed for arbitrary weights. Keep your 🧠 prediction for (b) unchanged and write your decision rule before you run: the masked arm must be exactly 0; the unmasked arm must exceed 1e-3.

**Design.** The **metric** has two parts: the attention weight on padded columns (maximum over rows and heads in the masked arm; the mean over rows and heads of the total weight on padded columns in the unmasked arm), and the largest absolute change in any logit when the encoder output at the padded positions is replaced by random vectors. The variance source is the seed: seeds 0, 1 and 2 give three different sets of random weights, and the spread across seeds is the error bar on "about how large".

Run the reference batch, then a source sentence of your own: choose 2–16 token ids in 0..7, including at least one 0 for padding and at least one nonzero id. An all-pad source has no allowed column and produces uniform attention instead of zero weights, as the all-masked target row did in section 5.3. The experiment rejects it. The length limit comes from the tiny model's positional encoding. The second command writes `results.json` under your work folder:

```bash
OMP_NUM_THREADS=4 .venv/bin/python code/transformer_lbl/part5.py do-experiment
OMP_NUM_THREADS=4 .venv/bin/python code/transformer_lbl/part5.py experiment --src 3 5 0 0 --out work/day0/transformer_lbl/part5
```

Reference output of the first command **[run here]**:

<!-- tlbl5:do-experiment -->
```text
seed | arm                   | weight on padded columns | largest logit change when padded memory is replaced
   0 | src_mask (as written) | max  0.0000              | 0.0000
   0 | all-True mask         | mean 0.3650              | 0.6031
   1 | src_mask (as written) | max  0.0000              | 0.0000
   1 | all-True mask         | mean 0.1421              | 1.0076
   2 | src_mask (as written) | max  0.0000              | 0.0000
   2 | all-True mask         | mean 0.2541              | 0.2430
```

| seed | arm | weight on padded columns | largest logit change | your prediction | interpretation |
|---|---|---|---|---|---|
| | | | | | |

**Analysis questions.** (1) Why is the masked arm 0.0000 for every seed, when the weights differ? (2) The unmasked weights are 0.3650, 0.1421 and 0.2541; what does that range (0.14 to 0.37) say about your prediction of "one quarter"? (3) The logit change does not rank the seeds the same way as the weight; why might a larger weight not give a larger change?

**What would change your mind.** A single non-zero masked metric within the stated input and numerical conditions would falsify the hypothesis: the claim is "exactly zero", so one counterexample is enough. A near-zero unmasked arm would mean the experiment has no power to see a leak. All-pad sources are outside the stated conditions, not evidence against this narrower claim.

**What this does not show.** The model is untrained and tiny. The experiment shows that the mask *works mechanically*; it does not show how much a trained model's translations would degrade without it, or that padding is handled correctly elsewhere (the loss, the encoder's self-attention).

### 🛠 Build: the artefact

Keep three things under `work/day0/transformer_lbl/part5/`: the `results.json` from your own source sentence, a file `forward_unfolded.py` in which you have typed the section 5.11 block from memory and extended it to print every intermediate shape, and your `log.md`. The author's evidence is in `runs/transformer_lbl_20261208/part5/`; compare with it, do not copy it. The check below rejects a run on the lesson's own batch.

**Done when** this prints `ok` twice. Run the block in Bash. `set -o pipefail` makes a pipeline fail if any command in it fails, including Python after it has printed `True`. The first command checks your `results.json`: a source sentence of your own, three seeds, masked arm exactly zero, unmasked arm above 1e-3. The second runs your unfolded forward pass, which must print `True`, and checks that your log holds a scored prediction (the last `grep` rejects the unedited template line). These `grep` commands consume their full input; `>/dev/null` hides their output.

```bash
set -o pipefail
OMP_NUM_THREADS=4 .venv/bin/python code/transformer_lbl/part5.py experiment --check work/day0/transformer_lbl/part5
OMP_NUM_THREADS=4 .venv/bin/python work/day0/transformer_lbl/part5/forward_unfolded.py | grep True >/dev/null \
  && grep -E "^Prediction score: *(hit|near|miss)" work/day0/transformer_lbl/part5/log.md | grep -v "hit / near" >/dev/null && echo ok
```

### 🗣 Speak: explain it out loud

**1. The 2-minute "how the decoder reads two things" script.** Fill it in, record it, listen once, and cross out any sentence your numbers do not support.

- *Claim (20 s):* "A decoder layer reads the target's past through ____ and the source through ____; with the source mask the padded source position receives a weight of ____."
- *Why (40 s):* "In cross-attention the query comes from ____ and the keys and values come from ____, so the score table has shape ____. The mask replaces ____ with ____, and the softmax turns that into ____."
- *Evidence (40 s):* "Over three seeds the masked arm gave ____; the unmasked arm gave weights of ____, ____ and ____ and logit changes of ____."
- *Caveat (20 s):* "The model was untrained, so this does not show ____."

**2. Whiteboard, from memory.** Draw one decoder layer as three boxes with their residual arrows. Label each attention box with its query, key, value and mask, and write the shape of its weight table with the letters B, H, T, S. Then write the two tying assignments and draw the three names pointing at one box. Repeat tomorrow and in a week.

**3. Abstract (150 words, paper voice).** Write your own from your numbers first. Then compare with this reference version:

> We test whether the source padding mask isolates padded positions in the encoder–decoder attention of a one-layer Transformer (model width 4, two heads, vocabulary 8, no dropout). For three seeds of random weights we compare the model as written with a variant whose cross-attention mask is all true. With the mask, the attention weight on the padded source column is exactly 0 in every head and row, and replacing the encoder output at that position by random vectors leaves all logits exactly equal. Without it, the padded column receives a mean weight of 0.37, 0.14 and 0.25, and the same replacement moves a logit by 0.60, 1.01 and 0.24. The mask therefore removes the dependence completely, not approximately. The models are untrained, so the size of the unmasked effect says nothing about translation quality; the result establishes the mechanism only.

**4. The senior researcher's follow-up question.** Expect: *"You showed exact zeros. Is that a property of the mathematics or of float32?"* Answer aloud before reading on. *(Both, and it matters which. In exact arithmetic a score of minus infinity gives weight zero. This code uses the most negative float32 instead of minus infinity, so in exact arithmetic the weight would be a tiny positive number; with at least one allowed column and the finite scores here, it is exactly zero because that tiny number underflows float32. The comment on the masking line in part 2 explains the choice: a fully masked row then gives a uniform row, not NaN. To test the claim, repeat in float64 and check the zeros survive.)*

**5. More research-discussion questions.**

- *"Why not tie only the target embedding and the output layer?"* *(That is what Press and Wolf studied, and it needs no shared vocabulary. Tying the source table as well needs source and target token ids to mean the same thing; with separate vocabularies it is impossible, and the assertion on line 285 guards the sizes.)*
- *"What breaks if `_init_weights` runs after tying?"* *(Nothing breaks: the shared matrix would still get the embedding rule. The random numbers would differ. The useful habit is to check which rule the output layer ended up with, by measurement.)*

### 📓 Act: the researcher's log

Create `work/day0/transformer_lbl/part5/log.md` with this entry (the fields of [`research_log_template.md`](../code/research/research_log_template.md)):

```text
# Research log entry: The Transformer, line by line 5
Date (include timezone):
Question:    How much cross-attention weight lands on a padded source position, with and without src_mask?
Prediction:  (🧠, written before section 5.4) (a) small / exactly zero: __   (b) mean weight without the mask: __
Setup:       code/transformer_lbl/part5.py experiment --src __ --out work/day0/transformer_lbl/part5; CPU, OMP_NUM_THREADS=4; seeds 0, 1, 2
Result:      masked arm __; unmasked weights __, __, __; logit changes __, __, __
Interpretation (what you saw, kept separate from why you think it happened):
Surprise:    the number I got most wrong, and why
Prediction score: hit / near / miss
Decision:    continue / revise / stop, and why
Next:        one experiment that would tell two explanations apart
```

**Score the prediction.** (a) is a hit only if you wrote "exactly zero". (b) is a hit if your number lies inside the range your three seeds produced, near if within a factor of two.

**Open questions this lesson leaves.**

- Does the unmasked leak matter after training, or does a trained model learn to ignore pad vectors? Train the reverse task of [part 6](00_transformer_line_by_line_6_loss_schedule_training_step.md) with and without the mask.
- Does the output layer's inherited embedding scale (section 5.10) help or hurt early training? [Chapter 18](18_optimization_deep_dive.md) has the tools; the [Glorot and Bengio explainer](../paper/explainers/glorot_bengio_init_web.md) and the [Press and Wolf explainer](../paper/explainers/press_wolf_weight_tying_1608.05859.md) have the arguments.
- Why does every decoder layer read the *last* encoder layer's output? The paper states it (§3.2.3) and does not test alternatives.

**Submit for critique.** Paste your log entry, your abstract and your results table into Claude or Codex with [`critique_prompt.md`](../code/research/critique_prompt.md), which asks for a senior-researcher review against [`rubric.md`](../code/research/rubric.md). Record the critique and your three-line response in the log.

## ✅ Check yourself

1. In `DecoderLayer.forward`, which tensor is the query in both attention calls, and what are the key and value in each? *(The query is the running `x` (the lambda's `y`) in both. Sublayer 1: key = value = `y`. Sublayer 2: key = value = `memory`.)*
2. The cross-attention weights have shape `(1, 2, 3, 4)`. Name each of the four sizes. *(Batch size 1, 2 heads, 3 target positions asking, 4 source positions looked at.)*
3. Why is `self.ffn` passed to `sub3` without a lambda, while the attentions need one? *(`sub3` calls its second argument with one tensor. `self.ffn` takes one tensor. The attentions take four arguments, so a lambda supplies the other three.)*
4. After construction, `model.generator.weight is model.src_embed.lut.weight` prints `True`. What does `count_parameters` do with the shared matrix? *(It counts it once: `parameters()` yields each distinct tensor once.)*
5. Compute the Xavier bound for a `(4, 4)` matrix. *($\sqrt{6/8} = \sqrt{0.75} \approx 0.8660$.)*
6. In the tied tiny model, is `generator.weight` inside the Xavier bound 0.7071? Why? *(No: its largest entry is 1.1228. After tying it is the embedding table, drawn from a normal distribution with standard deviation 0.5.)*
7. `forward` returns a tensor whose rows do not add to 1. Is that a bug? *(No. `forward` returns logits; the softmax is applied in the loss or in the decoding function.)*
8. A changed-input transfer: with `src = [[3, 0, 0, 0]]`, which columns of the cross-attention weights are exactly zero, and what is the weight in column 0? *(Columns 1, 2, 3 are zero. Each row must add to 1, so column 0 is exactly 1 in every row and head. Check with `part5.py experiment --src 3 0 0 0`: the masked arm prints 0.0000.)*

## Sources

All pages were opened on 2026-12-08. The original supporting phrases are recorded in `runs/transformer_lbl_20261208/part5/sources_checked.md`. The outside-review source checks (local/historical artifact omitted) supplement that record for the corrected explanations.

### Primary sources

1. Vaswani, Shazeer, Parmar, Uszkoreit, Jones, Gomez, Kaiser, Polosukhin. "Attention Is All You Need." 2017. arXiv:1706.03762. <https://arxiv.org/abs/1706.03762>. Text on disk: `paper/attention_is_all_you_need.txt`. Used in 5.1 (§3.1), 5.2 (§3.1), 5.4 (§3.2.3), 5.6 (§3.1), 5.7 and 5.8 (§3.4, §5.1), 5.13 (Table 3).
2. Glorot, Bengio. "Understanding the difficulty of training deep feedforward neural networks." AISTATS 2010, PMLR 9:249–256. <https://proceedings.mlr.press/v9/glorot10a.html>. Equations 12 and 16. Used in 5.9.
3. Press, Wolf. "Using the Output Embedding to Improve Language Models." EACL 2017 (short papers), arXiv:1608.05859. <https://arxiv.org/abs/1608.05859>. The paper's reference [30]. Used in 5.8.
4. Ba, Kiros, Hinton. "Layer Normalization." 2016. arXiv:1607.06450. <https://arxiv.org/abs/1607.06450>. Used in 5.2.
5. He, Zhang, Ren, Sun. "Deep Residual Learning for Image Recognition." CVPR 2016, arXiv:1512.03385. <https://arxiv.org/abs/1512.03385>. Used in 5.2.
6. Bahdanau, Cho, Bengio. "Neural Machine Translation by Jointly Learning to Align and Translate." 2014. arXiv:1409.0473. <https://arxiv.org/abs/1409.0473>. The paper's reference [2]. Used in the 🧠 block.
7. PyTorch documentation (PyTorch Foundation), stable: [`nn.Module`](https://docs.pytorch.org/docs/stable/generated/torch.nn.Module.html) (5.2, 5.9); [`nn.ModuleList`](https://docs.pytorch.org/docs/stable/generated/torch.nn.ModuleList.html) (5.6); [`nn.Identity`](https://docs.pytorch.org/docs/stable/generated/torch.nn.Identity.html) (5.6); [`nn.LayerNorm`](https://docs.pytorch.org/docs/stable/generated/torch.nn.LayerNorm.html) (5.5); [`nn.Linear`](https://docs.pytorch.org/docs/stable/generated/torch.nn.Linear.html) (5.7, 5.9); [`nn.Embedding`](https://docs.pytorch.org/docs/stable/generated/torch.nn.Embedding.html) (5.8, 5.9); [`nn.init`](https://docs.pytorch.org/docs/stable/nn.init.html) (5.9); [`Tensor.dim`](https://docs.pytorch.org/docs/stable/generated/torch.Tensor.dim.html) (5.9); [`nn.parameter.Parameter`](https://docs.pytorch.org/docs/stable/generated/torch.nn.parameter.Parameter.html) (5.8); [`torch.equal`](https://docs.pytorch.org/docs/stable/generated/torch.equal.html) (5.5, 5.11); [`nn.functional.softmax`](https://docs.pytorch.org/docs/stable/generated/torch.nn.functional.softmax.html) (5.11).
8. Python documentation (Python Software Foundation): [`copy`](https://docs.python.org/3/library/copy.html) (5.6, 5.8); [lambda expressions](https://docs.python.org/3/reference/expressions.html#lambda) (5.3); [the assert statement](https://docs.python.org/3/reference/simple_stmts.html#the-assert-statement) (5.8); [identity comparisons](https://docs.python.org/3/reference/expressions.html#is-not) and [`id`](https://docs.python.org/3/builtins/functions.html#id) (5.8); [list comprehensions](https://docs.python.org/3/tutorial/datastructures.html#list-comprehensions) (5.6); [lists and slices](https://docs.python.org/3/tutorial/introduction.html#lists) (5.1); [PEP 8, blank lines](https://peps.python.org/pep-0008/#blank-lines) (5.5).
9. tensor2tensor (the authors' library; archived 2023), `tensor2tensor/layers/modalities.py`, function `get_weights`: `tf.random_normal_initializer(0.0, hidden_dim**-0.5)`. <https://github.com/tensorflow/tensor2tensor>. Used in 5.9 for the embedding rule.

### Secondary sources to expand with

- [The Annotated Transformer](https://nlp.seas.harvard.edu/annotated-transformer/) (Harvard NLP): the same model as one annotated notebook; its `DecoderLayer` names the attentions `self_attn` and `src_attn`, and it initialises with `xavier_uniform_` for `p.dim() > 1`.
- [Dive into Deep Learning, §4.4 "Numerical Stability and Initialization"](https://d2l.ai/chapter_multilayer-perceptrons/numerical-stability-and-init.html): the Xavier derivation with exercises.
- [Dive into Deep Learning, chapter 11 "Transformers"](https://d2l.ai/chapter_transformers/index.html): encoder–decoder attention with runnable code in several frameworks.
- [Stanford CS224N](https://web.stanford.edu/class/cs224n/): lectures on attention and Transformers, with assignments.
- In this program: [Chapter 7](07_transformer_architecture.md) (architecture), [Chapter 8](08_math_deep_dive.md) (parameter count, proofs), [Chapter 18](18_optimization_deep_dive.md) (initialisation measured), [Chapter 21](21_the_annotated_paper.md) (the paper paragraph by paragraph).

### Unverified claims

- The name "teacher forcing" is commonly credited to Williams and Zipser, "A Learning Algorithm for Continually Running Fully Recurrent Neural Networks", *Neural Computation* 1(2), 1989 (<https://doi.org/10.1162/neco.1989.1.2.270>). The bibliographic record was confirmed; the full text could not be opened, so the attribution of the term is **(unverified)**.
- Figure 1's label "Outputs (shifted right)" is inside the figure image and is not in the text file on disk; it was not re-read from the PDF today. **(unverified today)**

Next: [The Transformer, line by line 6: loss, schedule and the training step →](00_transformer_line_by_line_6_loss_schedule_training_step.md)
