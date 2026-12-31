# The Transformer, line by line 1: configuration, embeddings and positions

> **Level:** 101. Part 1 of the section "The Transformer, line by line". Assumes you can run a Python file ([Chapter 4](04_coding_from_zero.md)) and have seen a vector and a matrix ([Chapter 2](02_math_from_zero.md)). Every other term is defined here at first use.
> **Goal:** Read lines 23–45, 211–245 and 412–427 of `code/transformer.py` aloud, say what every name holds and what shape it has, compute any entry of the embedding output and of the positional table by hand, and count the model's parameters without running it.
> **Code:** `code/transformer.py` (the lines taught; do not edit it), `code/transformer_lbl/part1.py` (prints every transcript below), `code/transformer_lbl/test_part1.py` (the checks), `code/transformer_lbl/common.py` (the shared tiny model) · notebook: [notebooks/nb00t_1_config_embeddings_positions.ipynb](../notebooks/nb00t_1_config_embeddings_positions.ipynb)
> **Time:** 5–7 hours with the typing. Take it in three sittings: configuration; embeddings; positions and counting.

---

## L1.0 How to use this lesson

This lesson teaches 74 lines of one file. They are the first lines that run when a Transformer is built: the list of settings, the table that turns a token number into a vector, the table that tells the model where each token sits, and the function that counts what the model has to learn. The other lessons of the section teach the other lines. The map is in [part 0](00_transformer_line_by_line_0_map_and_how_to_read.md), attention comes next in [part 2](00_transformer_line_by_line_2_attention_and_masks.md), and the model that puts these pieces together is in [part 5](00_transformer_line_by_line_5_decoder_and_full_model.md).

The faster treatments of the same ground are [Chapter 7](07_transformer_architecture.md) §7.2–7.4 (hyperparameters, embeddings, positional encoding), [Chapter 8](08_math_deep_dive.md) §8.12 (the exact parameter count), [Chapter 9](09_build_it_yourself.md) step 7 (you type a positional encoding yourself) and [Chapter 21](21_the_annotated_paper.md) §21.8, §21.9 and §21.12 (the paper's own paragraphs). Read those when you want the short version. This lesson is the slow version: every line gets the same eight questions.

**The eight questions asked of every line.** (1) The line, quoted from the file. (2) *Say it aloud*: the line as an English sentence. (3) *What each name holds*: type, shape and real numbers. (4) *The mathematics* the line implements, with one entry done by hand. (5) *The mechanics*: what the Python or PyTorch call does, on a three-element example first, with the official documentation page. (6) *Why the line is there*: what breaks without it. (7) *A common mistake* and the exact message or wrong number it produces. (8) *Check yourself*, with the answer.

**The words and letters used in this lesson.**

- A **token** is one unit of text after the text is cut up: a word, a piece of a word or a symbol. A **token id** is the whole number that stands for one token. The **vocabulary** is the list of all tokens; its size is written **V**.
- A **tensor** is a block of numbers with a **shape**. The shape `(1, 4)` means 1 row of 4 numbers. The shape `(8, 4)` means 8 rows of 4 numbers each (a matrix). The shape `(1, 4, 4)` means 1 block that holds 4 rows of 4 numbers.
- **B** is the batch size: how many sentences are processed together. **S** is the source length: how many tokens the input sentence has. **T** is the target length: how many tokens the output sentence has so far. **D** is `d_model`, the number of entries in the vector that represents one token. **H** is the number of attention heads. **Dk** is `D / H`. **L** is `max_len`, the number of positions the positional table holds.
- **PyTorch** (imported as `torch`) is the library that provides tensors and automatic gradients. A **module** is a PyTorch object that holds numbers and a `forward` method that computes with them. A **parameter** is a tensor the training process changes. A **gradient** is the tensor that tells training in which direction to change a parameter.

**The shared tiny model.** Every lesson in the section uses the same small model, so that every tensor fits on the screen. It comes from `code/transformer_lbl/common.py`: `tiny_config()` sets V = 8, D = 4, H = 2, one layer, `d_ff` = 8, dropout 0.0, L = 16; `tiny_model()` seeds the random number generator with 0 and builds the model; `tiny_batch()` returns the source sentence `[[3, 5, 4, 0]]` (B = 1, S = 4; the last id, 0, is padding), the decoder input `[[1, 6, 7]]` (T = 3) and the target `[[6, 7, 2]]`.

Token 1 means “begin the output”; token 2 means “end the output”. The **decoder** predicts the next token from the tokens supplied so far. During training we supply the correct preceding tokens: input 1 predicts 6, input 6 predicts 7, and input 7 predicts 2. This is why the input and target are shifted by one place. A mask, taught in part 2, prevents a position from reading later input tokens.

**Sine and cosine** turn an angle into coordinates on a circle of radius 1. Starting at the positive horizontal axis, turn counterclockwise by angle $\theta$ (“theta”). The point has horizontal coordinate $\cos\theta$ and vertical coordinate $\sin\theta$. In **radians**, $\theta$ is the signed arc length on this circle; clockwise turns have negative angles. §L1.7 draws the circle and uses its equation.

**How to run the examples.** Every Python block below runs as written from the repository root. Each one starts with the same eight lines: they put the `code/` folder on Python's search path, import PyTorch and the file under study, and ask PyTorch to print four decimals. Save a block as a file and run it, or run the named item directly:

```bash
OMP_NUM_THREADS=4 .venv/bin/python code/transformer_lbl/part1.py --list        # the names of all items
OMP_NUM_THREADS=4 .venv/bin/python code/transformer_lbl/part1.py pe_table      # one item
```

The label **[run here]** means the output under it was produced on the author's laptop (x86 CPU, torch 2.15.0, four threads) by exactly that block, and a test compares the two every time the suite runs. **[from docs]** means the sentence restates an official documentation page that was opened on 2026-12-08; the link follows. Quotations from the paper come from `paper/attention_is_all_you_need.txt` (Vaswani et al., 2017, arXiv:1706.03762), cited by section.

### 🧠 Think: the question behind this chapter

The lines in this lesson answer one research question: **a network computes with vectors, but text is a sequence of symbols in an order. How do you turn "symbol number 3, in first place" into a vector without losing either fact?** Vaswani et al. (2017) asked it because their model had "no recurrence and no convolution" (§3.5; [paper explainer](../paper/explainers/attention_is_all_you_need_1706.03762.md)), so its unrestricted encoder attention needed a position signal. The decoder also has the causal mask described in §L1.9. Before them, Gehring et al. (2017) had used a second learned table, one row per position ([explainer](../paper/explainers/gehring_convs2s_1705.03122.md)). The paper adds a fixed table of sines and cosines to the token vectors instead, and multiplies the token vectors by $\sqrt{d_\text{model}}$ first (§3.4).

That multiplication is the part to predict. In the base model a token vector has 512 entries, and the file under study draws each one at random with a small spread. A positional vector also has 512 entries, each a sine or a cosine.

**Your prediction.** Without the multiplication, is the length of a token vector in the base model larger than, about equal to, or much smaller than the length of the positional vector that gets added to it? Give a rough ratio. With the multiplication, which one is longer?

Prediction: ____ (write it in your log before continuing; §L1.7 measures both ratios)

---

## L1.1 The configuration: lines 23 to 27

<!-- lbl:code/transformer.py:23-25 -->
```python
# ---------------------------------------------------------------------------
# Configuration (Table 3, "base" row)
# ---------------------------------------------------------------------------
```

**Say it aloud.** "Comment: a ruled line. Comment: configuration, Table 3, base row. Comment: a ruled line."

**What these lines do.** Nothing runs. A line that starts with `#` is a **comment**: Python ignores it. The comment tells you where the numbers that follow come from: the row named "base" in Table 3 of the paper. That row reads, in the paper's text file: `base 6 512 2048 8 64 64 0.1 0.1 100K 4.92 25.8 65`, under the column heads $N$, $d_\text{model}$, $d_\text{ff}$, $h$, $d_k$, $d_v$, $P_\text{drop}$, $\epsilon_{ls}$, train steps, PPL (dev), BLEU (dev), params ×10⁶.

**How to think.** An expert who opens an unfamiliar model file asks first: *where are the settings, and which paper table do they copy?* A configuration block that cites its table can be checked number by number. That is what we do next.

<!-- lbl:code/transformer.py:26-27 -->
```python
@dataclass
class TransformerConfig:
```

**Say it aloud.** "At dataclass. Class TransformerConfig, colon." In full: "apply the decorator named dataclass to the class named TransformerConfig that is defined next".

**The mechanics: `class`.** A **class** is a blueprint for objects. `class TransformerConfig:` starts the blueprint; the indented lines under it belong to it. An object made from the blueprint is an **instance**. You make one by calling the class: `TransformerConfig()`.

**The mechanics: `@dataclass`.** A **decorator** is a function that takes a class (or a function) and returns a changed one. The line `@dataclass` above a class means "after you build this class, pass it through the function `dataclass` and keep what comes back". The name was imported on line 16 of the file (`from dataclasses import dataclass`, taught in part 0). **[from docs]** The decorator "examines the class to find fields"; a field is "a class variable that has a type annotation". It then writes methods for you, among them `__init__()` (the method that runs when you create an instance and stores the values), `__repr__()` (the method that produces the text shown when you print the instance) and `__eq__()` (the method that decides whether two instances are equal) ([dataclasses](https://docs.python.org/3/library/dataclasses.html)).

A two-field example first. The block defines the same two-number record twice: once as an ordinary class where we write `__init__` ourselves, once as a dataclass.

<!-- part1:dataclass_demo -->
```python
import math, sys
sys.path.insert(0, "code")                      # run from the repository root
import torch
import torch.nn as nn
from transformer import (TransformerConfig, Transformer, Embeddings,
                         PositionalEncoding, count_parameters)
from transformer_lbl.common import tiny_config, tiny_model, tiny_batch
torch.set_printoptions(precision=4, sci_mode=False)

from dataclasses import dataclass

class PlainPoint:                      # an ordinary class: we write __init__ ourselves
    def __init__(self, x=0, y=0):
        self.x = x
        self.y = y

@dataclass
class Point:                           # a dataclass: Python writes __init__ for us
    x: int = 0
    y: int = 0

print("plain class    :", repr(PlainPoint(1, 2)).split(" at ")[0], "at 0x...>")
print("dataclass      :", Point(1, 2))
print("defaults       :", Point())
print("by keyword     :", Point(y=5))
print("equal by value :", Point(1, 2) == Point(1, 2), "| plain:", PlainPoint(1, 2) == PlainPoint(1, 2))
import inspect
print("generated __init__ signature:", inspect.signature(Point.__init__))
```

Output **[run here]**:

```text
plain class    : <__main__.PlainPoint object at 0x...>
dataclass      : Point(x=1, y=2)
defaults       : Point(x=0, y=0)
by keyword     : Point(x=0, y=5)
equal by value : True | plain: False
generated __init__ signature: (self, x: int = 0, y: int = 0) -> None
```

Read the output line by line. The plain class prints as an address in memory, which tells you nothing. The dataclass prints its field names and values. `Point()` uses the defaults. `Point(y=5)` changes one field and keeps the other default. Two dataclass instances with the same values are equal; two plain instances are not, because Python compares plain objects by identity. The last line shows the `__init__` that Python wrote: it takes `x` and `y`, each with default `0`.

**Why the line is there.** Remove `@dataclass` and the eleven lines that follow become plain class variables: `TransformerConfig(d_model=4)` then fails with `TypeError: TransformerConfig() takes no arguments`, because no `__init__` accepts the keyword. The decorator is what turns a list of annotated names into a record you can fill in.

**A common mistake.** Writing a field with no annotation under `@dataclass`. A line `d_model = 512` without `: int` is not a field; the decorator skips it, and the generated `__init__` does not accept it. The annotation is what marks a field.

**Check yourself.** What three things does `@dataclass` write for `TransformerConfig`? *(An `__init__` that takes the eleven fields as keyword arguments with defaults, a `__repr__` that prints them, and an `__eq__` that compares two configurations field by field.)*

## L1.2 The eleven fields: lines 28 to 39

Each field line has the same grammar: `name: type = default  # comment`. Say it as "name, of type type, defaults to default". The type after the colon is an **annotation**: a note for the reader and for tools. Python does not enforce it (the mistake list at the end of this section shows that).

<!-- lbl:code/transformer.py:28-29 -->
```python
    src_vocab: int = 37000      # Sec 5.1: shared BPE vocab of ~37k for EN-DE
    tgt_vocab: int = 37000
```

**Say it aloud.** "Source vocab, an integer, defaults to thirty-seven thousand. Target vocab, an integer, defaults to thirty-seven thousand."

**What each name holds.** `src_vocab` is V for the source language: the number of different token ids the encoder can receive, so the number of rows in the source embedding table. `tgt_vocab` is V for the target language: the number of rows in the target table and the number of scores the model produces for each output position. In the tiny model both are 8.

**What the paper says.** §5.1: "Sentences were encoded using byte-pair encoding [3], which has a shared source-target vocabulary of about 37000 tokens." Byte-pair encoding (BPE) is the method that cuts words into frequent pieces ([Chapter 14](14_tokenization_from_scratch.md)). "EN-DE" is English to German. "Shared" means one vocabulary serves both languages, which is why the two defaults are equal. Note the word "about": the paper never gives the exact size. The file uses 37,000. This matters again in §L1.14.

**Why two fields when the numbers are equal.** A task with separate vocabularies sets them apart. If they differ, weight sharing is impossible, and line 285 of the file refuses it with `tying needs a shared vocab`.

<!-- lbl:code/transformer.py:30-30 -->
```python
    d_model: int = 512          # Sec 3.1
```

**Say it aloud.** "d model, an integer, defaults to five hundred twelve."

**What it holds.** `d_model` is D: the number of entries in the vector that represents one token at every stage of the model. §3.1: "all sub-layers in the model, as well as the embedding layers, produce outputs of dimension $d_\text{model} = 512$." One width everywhere is what lets each layer add its result to its input. Tiny model: 4.

<!-- lbl:code/transformer.py:31-32 -->
```python
    n_layers: int = 6           # N in Sec 3.1
    n_heads: int = 8            # h in Sec 3.2.2
```

**Say it aloud.** "n layers, an integer, defaults to six. n heads, an integer, defaults to eight."

**What they hold.** `n_layers` is the paper's $N$: "The encoder is composed of a stack of N = 6 identical layers" (§3.1), and the decoder likewise. One field sets both stacks. `n_heads` is the paper's $h$: "we employ h = 8 parallel attention layers, or heads" (§3.2.2). The width of one head is $d_k = d_\text{model}/h = 512/8 = 64$, the $d_k$ column of Table 3. `d_model` must divide evenly by `n_heads`. Tiny model: 1 layer, 2 heads, so Dk = 2. Heads are taught in [part 3](00_transformer_line_by_line_3_multi_head_attention.md).

<!-- lbl:code/transformer.py:33-34 -->
```python
    d_ff: int = 2048            # Sec 3.3
    dropout: float = 0.1        # P_drop in Sec 5.4
```

**Say it aloud.** "d f f, an integer, defaults to two thousand forty-eight. Dropout, a float, defaults to zero point one."

**What they hold.** `d_ff` is the width of the hidden layer inside each feed-forward block: "the inner-layer has dimensionality $d_\text{ff} = 2048$" (§3.3), four times `d_model` ([part 4](00_transformer_line_by_line_4_feed_forward_residual_norm_encoder.md)). `dropout` is $P_\text{drop}$, a probability: during training each number that passes a dropout point is set to zero with this probability (§L1.11 shows it). §5.4: "For the base model, we use a rate of $P_\text{drop} = 0.1$." A **float** is a number with a decimal point. The tiny model uses `dropout=0.0`, so that every run prints the same numbers.

<!-- lbl:code/transformer.py:35-35 -->
```python
    max_len: int = 5000         # longest sequence we precompute positions for
```

**Say it aloud.** "max len, an integer, defaults to five thousand."

**What it holds.** L, the number of rows in the positional table built on lines 232 to 240. This number is not in the paper: it is a choice of this file. The table costs L × D numbers of memory (5000 × 512 = 2,560,000 in the base model) and no learning. A sentence longer than `max_len` cannot be encoded; §L1.11 produces the error. Tiny model: 16.

<!-- lbl:code/transformer.py:36-37 -->
```python
    share_embeddings: bool = True  # Sec 3.4: tie src emb, tgt emb, pre-softmax
    pre_norm: bool = False      # False = paper (post-LN). True = modern pre-LN.
```

**Say it aloud.** "Share embeddings, a boolean, defaults to True. Pre norm, a boolean, defaults to False."

**What they hold.** A **boolean** (`bool`) is `True` or `False`. `share_embeddings` switches on the paper's weight sharing, §3.4: "we share the same weight matrix between the two embedding layers and the pre-softmax linear transformation, similar to [30]". Reference [30] is Press and Wolf (2017) ([explainer](../paper/explainers/press_wolf_weight_tying_1608.05859.md)). "Tie" means the three places use one matrix in memory, not three copies; §L1.13 shows what that does to the count. `pre_norm` chooses where layer normalisation sits. `False` is the paper's order. `True` is the order most later models use; it is not in the paper ([part 4](00_transformer_line_by_line_4_feed_forward_residual_norm_encoder.md)).

<!-- lbl:code/transformer.py:38-39 -->
```python
    pad_idx: int = 0

```

**Say it aloud.** "pad i d x, an integer, defaults to zero." Then a blank line.

**What it holds.** The token id reserved for **padding**. Sentences in one batch have different lengths; the short ones are filled up with this id so the batch is a rectangle. The id 0 means "nothing here". Three places use it: the embedding table (§L1.8), the masks ([part 2](00_transformer_line_by_line_2_attention_and_masks.md)) and the loss ([part 6](00_transformer_line_by_line_6_loss_schedule_training_step.md)). The paper does not name a padding id; 0 is this file's convention. The blank line separates the fields from the method that follows.

**All eleven fields at once.** The block reads the fields out of the dataclass itself with `dataclasses.fields`, for the base defaults, the big variant of the next section and the tiny model.

<!-- part1:config_fields -->
```python
import math, sys
sys.path.insert(0, "code")                      # run from the repository root
import torch
import torch.nn as nn
from transformer import (TransformerConfig, Transformer, Embeddings,
                         PositionalEncoding, count_parameters)
from transformer_lbl.common import tiny_config, tiny_model, tiny_batch
torch.set_printoptions(precision=4, sci_mode=False)

from dataclasses import fields
base, big, tiny = TransformerConfig(), TransformerConfig.big(), tiny_config()
print(f"{'field':<17}{'type':<7}{'base':>7}{'big':>7}{'tiny':>7}")
for f in fields(TransformerConfig):
    print(f"{f.name:<17}{f.type.__name__:<7}{getattr(base, f.name)!s:>7}"
          f"{getattr(big, f.name)!s:>7}{getattr(tiny, f.name)!s:>7}")
print("d_k = d_model / n_heads:", base.d_model // base.n_heads,
      big.d_model // big.n_heads, tiny.d_model // tiny.n_heads)
```

Output **[run here]**:

```text
field            type      base    big   tiny
src_vocab        int      37000  37000      8
tgt_vocab        int      37000  37000      8
d_model          int        512   1024      4
n_layers         int          6      6      1
n_heads          int          8     16      2
d_ff             int       2048   4096      8
dropout          float      0.1    0.3    0.0
max_len          int       5000   5000     16
share_embeddings bool      True   True   True
pre_norm         bool     False  False  False
pad_idx          int          0      0      0
d_k = d_model / n_heads: 64 64 2
```

Compare the `base` column with the paper's base row quoted in §L1.1: $N$ = 6, $d_\text{model}$ = 512, $d_\text{ff}$ = 2048, $h$ = 8, $P_\text{drop}$ = 0.1. Five numbers match five columns. Two Table 3 columns have no field here: $d_k$ and $d_v$ are computed (the last output line), and $\epsilon_{ls}$ = 0.1, the label-smoothing value, is the default argument of the loss function on line 336 ([part 6](00_transformer_line_by_line_6_loss_schedule_training_step.md)).

**How to think.** Sort every field into one of two kinds as you read: *from the paper* (`src_vocab`, `tgt_vocab`, `d_model`, `n_layers`, `n_heads`, `d_ff`, `dropout`, `share_embeddings`) and *chosen by this file* (`max_len`, `pre_norm`, `pad_idx`). When you reproduce a paper, the second kind is where your result can silently differ from the original.

## L1.3 The big variant: lines 40 to 45

<!-- lbl:code/transformer.py:40-41 -->
```python
    @classmethod
    def big(cls, **kw):
```

**Say it aloud.** "At classmethod. Define big, taking c l s and star-star k w."

**The mechanics: `def` and `@classmethod`.** `def big(...)` defines a function inside the class: a **method**. An ordinary method receives the instance as its first argument, by convention named `self`. **[from docs]** `classmethod` will "Transform a method into a class method. A class method receives the class as an implicit first argument, just like an instance method receives the instance." ([built-in functions](https://docs.python.org/3/library/functions.html#classmethod)). So in `TransformerConfig.big()`, the name `cls` holds the class `TransformerConfig` itself. You call it on the class, before any instance exists. A class method that returns a new instance is called an **alternative constructor**.

**The mechanics: `**kw`.** **[from docs]** "When a final formal parameter of the form `**name` is present, it receives a dictionary" containing all keyword arguments that match no other parameter ([Python tutorial, keyword arguments](https://docs.python.org/3/tutorial/controlflow.html)). A **dictionary** maps names to values. So `big(src_vocab=100)` puts `{'src_vocab': 100}` in `kw`, and `big()` puts `{}` there.

<!-- lbl:code/transformer.py:42-43 -->
```python
        """Table 3, "big" row."""
        return cls(d_model=1024, n_heads=16, d_ff=4096, dropout=0.3, **kw)
```

**Say it aloud.** "Docstring: Table 3, big row. Return c l s called with d model equals one thousand twenty-four, n heads equals sixteen, d f f equals four thousand ninety-six, dropout equals zero point three, and star-star k w."

**What the line does.** A string on the first line of a function is its **docstring**: documentation, not computation. The `return` line calls the class (`cls(...)` is `TransformerConfig(...)`) with four fields changed. In a call, `**kw` works in the other direction: **[from docs]** "dictionaries can deliver keyword arguments with the `**`-operator" ([Python tutorial, unpacking argument lists](https://docs.python.org/3/tutorial/controlflow.html)). The dictionary is unpacked back into keyword arguments, so anything else the caller asked for is passed through.

**What the paper says.** The big row of Table 3 reads `big 6 1024 4096 16 0.3 300K 4.33 26.4 213`: $N$ = 6, $d_\text{model}$ = 1024, $d_\text{ff}$ = 4096, $h$ = 16, $P_\text{drop}$ = 0.3, and 213 ×10⁶ parameters. The table's caption says "Unlisted values are identical to those of the base model", which is why `big` changes four fields and leaves the rest. $d_k$ stays $1024/16 = 64$. One caveat from §6.1: "The Transformer (big) model trained for English-to-French used dropout rate $P_\text{drop} = 0.1$, instead of 0.3." The 0.3 is the English-to-German setting.

<!-- part1:config_big -->
```python
import math, sys
sys.path.insert(0, "code")                      # run from the repository root
import torch
import torch.nn as nn
from transformer import (TransformerConfig, Transformer, Embeddings,
                         PositionalEncoding, count_parameters)
from transformer_lbl.common import tiny_config, tiny_model, tiny_batch
torch.set_printoptions(precision=4, sci_mode=False)

big = TransformerConfig.big()
print(big)
print("type:", type(big).__name__)
small_vocab_big = TransformerConfig.big(src_vocab=100, tgt_vocab=100)
print("big with a keyword override:", small_vocab_big.src_vocab, small_vocab_big.d_model)

def show(**kw):                        # **kw collects keyword arguments into a dict
    return kw
print("show(a=1, b=2) ->", show(a=1, b=2))
print("show() ->", show())
```

Output **[run here]**:

```text
TransformerConfig(src_vocab=37000, tgt_vocab=37000, d_model=1024, n_layers=6, n_heads=16, d_ff=4096, dropout=0.3, max_len=5000, share_embeddings=True, pre_norm=False, pad_idx=0)
type: TransformerConfig
big with a keyword override: 100 1024
show(a=1, b=2) -> {'a': 1, 'b': 2}
show() -> {}
```

The first line is the dataclass's generated `__repr__`. The override line shows `**kw` passing `src_vocab=100` through while `d_model` stays 1024.

<!-- lbl:code/transformer.py:44-45 -->
```python


```

Two blank lines. Python's style guide separates top-level definitions with two blank lines; they end the class visually. Lines 46 to 210 belong to parts 2 to 5.

**Common mistakes with the configuration.** Each line of this block makes one mistake on purpose and prints what happens.

<!-- part1:config_mistakes -->
```python
import math, sys
sys.path.insert(0, "code")                      # run from the repository root
import torch
import torch.nn as nn
from transformer import (TransformerConfig, Transformer, Embeddings,
                         PositionalEncoding, count_parameters)
from transformer_lbl.common import tiny_config, tiny_model, tiny_batch
torch.set_printoptions(precision=4, sci_mode=False)

try:
    TransformerConfig.big(d_model=256)
except TypeError as e:
    print("1. TypeError:", e)
c = TransformerConfig(512)             # positional: 512 lands in the FIRST field
print("2. TransformerConfig(512) ->", "src_vocab =", c.src_vocab, "| d_model =", c.d_model)
c = TransformerConfig(d_model="512")   # the annotation is not enforced
print("3. d_model stored as", type(c.d_model).__name__, repr(c.d_model))
try:
    Transformer(TransformerConfig(src_vocab=8, tgt_vocab=8, d_model=6, n_heads=4))
except AssertionError as e:
    print("4. AssertionError:", e)
try:
    TransformerConfig(d_modle=512)     # a typing slip in the field name
except TypeError as e:
    print("5. TypeError:", e)
```

Output **[run here]**:

```text
1. TypeError: transformer.TransformerConfig() got multiple values for keyword argument 'd_model'
2. TransformerConfig(512) -> src_vocab = 512 | d_model = 512
3. d_model stored as str '512'
4. AssertionError: d_model must be divisible by n_heads
5. TypeError: TransformerConfig.__init__() got an unexpected keyword argument 'd_modle'. Did you mean 'd_model'?
```

1. `big(d_model=256)` fails: `big` already passes `d_model=1024`, and `**kw` adds a second `d_model`. A call cannot receive one keyword twice.
2. `TransformerConfig(512)` gives no error and the wrong model. A value passed by position fills the *first* field, so 512 became the vocabulary size and `d_model` kept its default. Always pass configuration fields by name.
3. `d_model="512"` is accepted. The annotation `int` is not checked. The text `'512'` would fail much later, inside the model.
4. A width of 6 with 4 heads passes the configuration and fails when the model is built, at the `assert` on line 85. The configuration object checks nothing by itself.
5. A misspelt field name fails at once, and Python 3.13 suggests the right one. This is the one mistake the dataclass catches for you.

**Check yourself.** What does `TransformerConfig.big(n_layers=2).d_ff` return, and why? *(4096. `big` sets `d_ff=4096`; `n_layers=2` travels through `**kw` and changes only the number of layers.)*

---

## L1.4 The `Embeddings` class: lines 211 to 216

<!-- lbl:code/transformer.py:211-213 -->
```python
# ---------------------------------------------------------------------------
# Sec 3.4 -- Embeddings (scaled by sqrt(d_model)); Sec 3.5 -- Positional enc.
# ---------------------------------------------------------------------------
```

**Say it aloud.** "Comment: section 3.4, embeddings, scaled by the square root of d model; section 3.5, positional encoding."

Three comment lines again. They name the two paper sections that the next 32 lines implement. Keep `paper/attention_is_all_you_need.txt` open at line 253 (§3.4) and line 276 (§3.5).

<!-- lbl:code/transformer.py:214-216 -->
```python
class Embeddings(nn.Module):
    def __init__(self, vocab, d_model, pad_idx=0):
        super().__init__()
```

**Say it aloud.** "Class Embeddings, a subclass of n n dot Module. Define init, taking self, vocab, d model, and pad i d x which defaults to zero. Call super, then call its init."

**What each name holds.** `vocab` is V (8 in the tiny model), `d_model` is D (4), `pad_idx` is the padding id (0). `self` is the new `Embeddings` object being built.

**The mechanics: `nn.Module` and `super().__init__()`.** `nn` is `torch.nn`, PyTorch's neural-network package (line 19). `class Embeddings(nn.Module)` says that `Embeddings` **inherits** from `nn.Module`: it gets everything a module can do, and adds its own parts. `__init__` is the method that runs when you write `Embeddings(8, 4)`. `super()` means "my parent class", so `super().__init__()` runs `nn.Module`'s own `__init__` first. That call creates the empty registries in which a module records its parameters, its buffers and its sub-modules. Without them the module cannot hold anything. A three-line example shows what happens when the call is missing:

<!-- part1:module_init_demo -->
```python
import math, sys
sys.path.insert(0, "code")                      # run from the repository root
import torch
import torch.nn as nn
from transformer import (TransformerConfig, Transformer, Embeddings,
                         PositionalEncoding, count_parameters)
from transformer_lbl.common import tiny_config, tiny_model, tiny_batch
torch.set_printoptions(precision=4, sci_mode=False)

class Good(nn.Module):
    def __init__(self):
        super().__init__()             # nn.Module sets up its registries first
        self.table = nn.Embedding(3, 2)

class Bad(nn.Module):
    def __init__(self):
        self.table = nn.Embedding(3, 2)   # no super().__init__() before this line

g = Good()
print("Good registers:", [name for name, _ in g.named_parameters()])
try:
    Bad()
except AttributeError as e:
    print("Bad -> AttributeError:", e)
```

Output **[run here]**:

```text
Good registers: ['table.weight']
Bad -> AttributeError: cannot assign module before Module.__init__() call
```

`Good` registered its table: the parameter has the name `table.weight`. `Bad` stopped with `cannot assign module before Module.__init__() call`. That message is the common mistake on line 216: it means you forgot `super().__init__()`, or wrote it after the first `self.something = nn.Something(...)`. **[from docs]** `nn.Module` is the class every neural-network module inherits from, and its `parameters()` method will "Return an iterator over module parameters" ([torch.nn.Module](https://docs.pytorch.org/docs/stable/generated/torch.nn.Module.html)).

**Check yourself.** Why does `super().__init__()` take no arguments here? *(`nn.Module.__init__` needs none. The three arguments `vocab`, `d_model`, `pad_idx` are used by the lines that follow, not by the parent.)*

## L1.5 The lookup table: lines 217 to 218

<!-- lbl:code/transformer.py:217-218 -->
```python
        self.lut = nn.Embedding(vocab, d_model, padding_idx=pad_idx)
        self.d_model = d_model
```

**Say it aloud.** "self dot l u t is an n n Embedding with vocab rows and d model columns, with padding index pad i d x. self dot d model is d model." The name `lut` stands for *lookup table*.

**What each name holds.** `self.lut` is an `nn.Embedding` module. It owns one parameter, `self.lut.weight`: a matrix with V rows and D columns. In the tiny model that is 8 rows of 4 numbers, 32 numbers in all. `self.d_model` is the plain integer 4, stored because `forward` needs it on line 222.

**The mechanics.** **[from docs]** `nn.Embedding` is "A simple lookup table that stores embeddings of a fixed dictionary and size." Its first argument is the number of rows, its second the length of each row ([torch.nn.Embedding](https://docs.pytorch.org/docs/stable/generated/torch.nn.Embedding.html)). An **embedding** is the vector that stands for one token; the table has one row per token id. Here is the tiny model's table, all of it:

<!-- part1:embedding_matrix -->
```python
import math, sys
sys.path.insert(0, "code")                      # run from the repository root
import torch
import torch.nn as nn
from transformer import (TransformerConfig, Transformer, Embeddings,
                         PositionalEncoding, count_parameters)
from transformer_lbl.common import tiny_config, tiny_model, tiny_batch
torch.set_printoptions(precision=4, sci_mode=False)

model = tiny_model()
emb = model.src_embed                  # an Embeddings object (lines 214-222)
W = emb.lut.weight                     # the V x D matrix
print(type(emb).__name__, "holds", emb.lut)
print("emb.d_model =", emb.d_model)
print("W.shape =", tuple(W.shape), "| dtype", W.dtype, "| requires_grad", W.requires_grad)
print(W.detach())
```

Output **[run here]**:

```text
Embeddings holds Embedding(8, 4, padding_idx=0)
emb.d_model = 4
W.shape = (8, 4) | dtype torch.float32 | requires_grad True
tensor([[ 0.5260,  0.0592,  0.4659,  0.6233],
        [ 0.8078,  0.1712,  0.0041,  0.1547],
        [ 0.2936,  0.4565, -0.1764, -0.1715],
        [ 0.1905, -0.2276, -1.1228, -0.5206],
        [-0.7292, -0.1408, -0.5150, -0.3442],
        [-0.0167, -0.7134,  0.1160, -0.8659],
        [ 0.8672,  0.3335, -0.5207, -0.7009],
        [ 0.4657, -0.2034, -0.4546,  0.2798]])
```

Row 0 is the vector for token id 0, row 3 for token id 3, row 7 for token id 7. There is no row 8. The numbers are random: no training has happened yet. `requires_grad True` says the matrix is a parameter that training will change. (`.detach()` in the block returns the same numbers without the gradient bookkeeping, so that the print is clean.)

**Where these particular numbers come from.** `nn.Embedding` first fills the matrix from a normal distribution. Then the model's `_init_weights` method (lines 289 to 298, taught in [part 5](00_transformer_line_by_line_5_decoder_and_full_model.md)) overwrites every embedding matrix with fresh draws whose standard deviation is $D^{-0.5}$. §L1.7 measures that. Remember one consequence now: the overwrite also refills row 0.

## L1.6 A token id is a row number: lines 219 to 222

<!-- lbl:code/transformer.py:219-220 -->
```python

    def forward(self, x):
```

**Say it aloud.** A blank line, then "Define forward, taking self and x."

**What each name holds.** `x` is a tensor of token ids: whole numbers of type `int64`, shape (B, S) for a source batch or (B, T) for a target batch. For the tiny batch, `x` is `[[3, 5, 4, 0]]` with shape (1, 4).

**The mechanics.** `forward` is the method that does the module's computation. You never call it by name. You call the module, `emb(x)`, and `nn.Module` runs `forward(x)` for you (plus any hooks). That convention holds for every class in the file.

<!-- lbl:code/transformer.py:221-222 -->
```python
        # "In the embedding layers, we multiply those weights by sqrt(d_model)."
        return self.lut(x) * math.sqrt(self.d_model)
```

**Say it aloud.** "Comment: a quotation from the paper. Return self dot l u t of x, times the square root of self dot d model."

This one line does two things. First the lookup, `self.lut(x)`. Then the scaling, `* math.sqrt(self.d_model)`. Take them in order.

### The lookup: selecting rows

The rule is short: **token id $v$ selects row $v$ of the matrix**. Write the matrix as $E$ with V rows and D columns, and write $E_{v}$ for its row $v$. For a sentence of ids $x_1, \dots, x_S$ the output has one row per position, and row $s$ of the output is $E_{x_s}$. Shapes: ids (B, S) go in, vectors (B, S, D) come out. The lookup adds one axis of length D at the end.

<!-- part1:lookup_rows -->
```python
import math, sys
sys.path.insert(0, "code")                      # run from the repository root
import torch
import torch.nn as nn
from transformer import (TransformerConfig, Transformer, Embeddings,
                         PositionalEncoding, count_parameters)
from transformer_lbl.common import tiny_config, tiny_model, tiny_batch
torch.set_printoptions(precision=4, sci_mode=False)

model = tiny_model()
src, _, _ = tiny_batch()               # tensor([[3, 5, 4, 0]]), shape (B=1, S=4)
W = model.src_embed.lut.weight.detach()
out = model.src_embed.lut(src).detach()
print("src =", src.tolist(), "shape", tuple(src.shape), "dtype", src.dtype)
print("lut(src).shape =", tuple(out.shape))
print(out)
for s, token in enumerate(src[0].tolist()):
    print(f"position {s}: token id {token} -> row {token} of W:", W[token],
          "| same as lut output:", torch.equal(out[0, s], W[token]))
```

Output **[run here]**:

```text
src = [[3, 5, 4, 0]] shape (1, 4) dtype torch.int64
lut(src).shape = (1, 4, 4)
tensor([[[ 0.1905, -0.2276, -1.1228, -0.5206],
         [-0.0167, -0.7134,  0.1160, -0.8659],
         [-0.7292, -0.1408, -0.5150, -0.3442],
         [ 0.5260,  0.0592,  0.4659,  0.6233]]])
position 0: token id 3 -> row 3 of W: tensor([ 0.1905, -0.2276, -1.1228, -0.5206]) | same as lut output: True
position 1: token id 5 -> row 5 of W: tensor([-0.0167, -0.7134,  0.1160, -0.8659]) | same as lut output: True
position 2: token id 4 -> row 4 of W: tensor([-0.7292, -0.1408, -0.5150, -0.3442]) | same as lut output: True
position 3: token id 0 -> row 0 of W: tensor([0.5260, 0.0592, 0.4659, 0.6233]) | same as lut output: True
```

The input has shape (1, 4): one sentence, four token ids. The output has shape (1, 4, 4): one sentence, four positions, a vector of four numbers for each. Position 0 holds token id 3 and receives row 3 of the table. Position 3 holds the padding id 0 and receives row 0. Nothing is computed. Rows are copied.

### The same thing as a matrix product

The mathematics writes this lookup as a product, and you need to see both forms are one. A **one-hot vector** for token id $v$ is a list of V numbers that are all 0 except a 1 in place $v$. For $v = 3$ and V = 8 it is $(0,0,0,1,0,0,0,0)$, counting from place 0. Call it $o$. The product of the row vector $o$ with the matrix $E$ is, for each column $j$,

$$(oE)_j = \sum_{v=0}^{V-1} o_v \, E_{v,j}.$$

Say it: "entry $j$ of $o$ times $E$ is the sum, over all vocabulary rows $v$, of $o_v$ times the entry of $E$ in row $v$, column $j$". Every $o_v$ is 0 except one, so every term vanishes except one, and the sum is $E_{3,j}$. The product picks out row 3. **[from docs]** `torch.nn.functional.one_hot` builds these vectors: it takes a tensor of index values and returns a tensor with one more axis that is 1 at the index and 0 elsewhere ([one_hot](https://docs.pytorch.org/docs/stable/generated/torch.nn.functional.one_hot.html)).

<!-- part1:onehot_equivalence -->
```python
import math, sys
sys.path.insert(0, "code")                      # run from the repository root
import torch
import torch.nn as nn
from transformer import (TransformerConfig, Transformer, Embeddings,
                         PositionalEncoding, count_parameters)
from transformer_lbl.common import tiny_config, tiny_model, tiny_batch
torch.set_printoptions(precision=4, sci_mode=False)

import torch.nn.functional as F
model = tiny_model()
src, _, _ = tiny_batch()
W = model.src_embed.lut.weight.detach()
onehot = F.one_hot(src, num_classes=8).float()      # (1, 4, 8)
print("one-hot for token id 3:", onehot[0, 0].tolist())
by_matmul = onehot @ W                              # (1, 4, 8) @ (8, 4) -> (1, 4, 4)
by_lookup = model.src_embed.lut(src).detach()
print("one-hot @ W:")
print(by_matmul)
print("identical to the lookup:", torch.equal(by_matmul, by_lookup))
# entry (position 0, column 0) by hand: sum over the 8 vocabulary rows
terms = [f"{int(onehot[0, 0, v])}*({W[v, 0]:.4f})" for v in range(8)]
print("by hand:", " + ".join(terms))
print("       =", f"{sum(float(onehot[0, 0, v]) * float(W[v, 0]) for v in range(8)):.4f}")
```

Output **[run here]**:

```text
one-hot for token id 3: [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0]
one-hot @ W:
tensor([[[ 0.1905, -0.2276, -1.1228, -0.5206],
         [-0.0167, -0.7134,  0.1160, -0.8659],
         [-0.7292, -0.1408, -0.5150, -0.3442],
         [ 0.5260,  0.0592,  0.4659,  0.6233]]])
identical to the lookup: True
by hand: 0*(0.5260) + 0*(0.8078) + 0*(0.2936) + 1*(0.1905) + 0*(-0.7292) + 0*(-0.0167) + 0*(0.8672) + 0*(0.4657)
       = 0.1905
```

The product gives the same tensor as the lookup, bit for bit. The last two lines write out column 0 for position 0: eight products, seven of them zero, and the sum is 0.1905, the entry in row 3, column 0 of the table in §L1.5.

**Why the code uses the lookup and not the product.** The product multiplies and adds V × D numbers per token to copy D of them. With V = 37,000 and D = 512 that is 18,944,000 multiplications to read 512 numbers. The lookup reads the 512 directly. The one-hot form is how papers write the operation; the lookup is how every program computes it. The one-hot form also explains the gradient in §L1.8: a row that is multiplied by 0 gets no gradient.

**Common mistakes on the lookup.**

<!-- part1:embedding_mistakes -->
```python
import math, sys
sys.path.insert(0, "code")                      # run from the repository root
import torch
import torch.nn as nn
from transformer import (TransformerConfig, Transformer, Embeddings,
                         PositionalEncoding, count_parameters)
from transformer_lbl.common import tiny_config, tiny_model, tiny_batch
torch.set_printoptions(precision=4, sci_mode=False)

emb = tiny_model().src_embed
try:
    emb(torch.tensor([[3.0, 5.0]]))                 # float ids
except RuntimeError as e:
    print("1. RuntimeError:", str(e).split(";")[0])
try:
    emb(torch.tensor([[3, 8]]))                     # id 8, but rows are 0..7
except IndexError as e:
    print("2. IndexError:", e)
unscaled = emb.lut(torch.tensor([[3]]))             # forgot the scaling: wrong numbers, no error
print("3. lut only:", unscaled.detach()[0, 0], "| forward:", emb(torch.tensor([[3]])).detach()[0, 0])
```

Output **[run here]**:

```text
1. RuntimeError: Expected tensor for argument #1 'indices' to have one of the following scalar types: Long, Int
2. IndexError: index out of range in self
3. lut only: tensor([ 0.1905, -0.2276, -1.1228, -0.5206]) | forward: tensor([ 0.3810, -0.4551, -2.2455, -1.0412])
```

1. Token ids must be integers. `3.0` is not a row number.
2. Id 8 does not exist in a table with rows 0 to 7. The message `index out of range in self` almost always means a token id is at least V, typically because the tokenizer's vocabulary is larger than `src_vocab`.
3. Calling `emb.lut(x)` instead of `emb(x)` skips the scaling. There is no error; every number is half what it should be in the tiny model.

**Check yourself.** The decoder input of the tiny batch is `[[1, 6, 7]]`. What is the shape of `model.tgt_embed.lut(tgt_in)`, and what is its entry at position 1, column 0? *(Shape (1, 3, 4). Position 1 holds id 6, so the entry is row 6, column 0 of the table: 0.8672. The target table is the same matrix as the source table, because the tiny model shares embeddings.)*

## L1.7 Why multiply by the square root of `d_model`

The second half of line 222 is `* math.sqrt(self.d_model)`.

**The mechanics.** `math` is Python's standard mathematics module (line 15). **[from docs]** `math.sqrt(x)` will "Return the square root of x." ([math](https://docs.python.org/3/library/math.html)). It returns one ordinary Python float. Multiplying a tensor by one number multiplies every entry by it. The shape does not change: (B, S, D) in, (B, S, D) out.

**The mathematics.** With $E$ the embedding matrix and $x_s$ the token id at position $s$, line 222 computes

$$\text{output}_s = \sqrt{d_\text{model}} \; E_{x_s}.$$

In the tiny model $\sqrt{d_\text{model}} = \sqrt{4} = 2$, so every looked-up number is doubled.

<!-- part1:sqrt_scale -->
```python
import math, sys
sys.path.insert(0, "code")                      # run from the repository root
import torch
import torch.nn as nn
from transformer import (TransformerConfig, Transformer, Embeddings,
                         PositionalEncoding, count_parameters)
from transformer_lbl.common import tiny_config, tiny_model, tiny_batch
torch.set_printoptions(precision=4, sci_mode=False)

model = tiny_model()
src, _, _ = tiny_batch()
emb = model.src_embed
looked_up = emb.lut(src).detach()
scaled = emb(src).detach()                          # runs forward(): line 222
print("math.sqrt(emb.d_model) = math.sqrt(4) =", math.sqrt(emb.d_model))
print("lut(src):")
print(looked_up)
print("Embeddings.forward(src) = lut(src) * 2.0:")
print(scaled)
a = float(looked_up[0, 0, 0])
print(f"by hand, entry [0, 0, 0]: lookup ≈ {a:.4f}; doubled ≈ {a * 2.0:.4f}  | tensor: {float(scaled[0, 0, 0]):.4f}")
print("every entry doubled:", torch.equal(scaled, looked_up * 2.0))
```

Output **[run here]**:

```text
math.sqrt(emb.d_model) = math.sqrt(4) = 2.0
lut(src):
tensor([[[ 0.1905, -0.2276, -1.1228, -0.5206],
         [-0.0167, -0.7134,  0.1160, -0.8659],
         [-0.7292, -0.1408, -0.5150, -0.3442],
         [ 0.5260,  0.0592,  0.4659,  0.6233]]])
Embeddings.forward(src) = lut(src) * 2.0:
tensor([[[ 0.3810, -0.4551, -2.2455, -1.0412],
         [-0.0335, -1.4268,  0.2320, -1.7318],
         [-1.4583, -0.2817, -1.0300, -0.6884],
         [ 1.0520,  0.1184,  0.9319,  1.2465]]])
by hand, entry [0, 0, 0]: lookup ≈ 0.1905; doubled ≈ 0.3810  | tensor: 0.3810
every entry doubled: True
```

By hand, entry [0, 0, 0] (sentence 0, position 0, column 0): the lookup rounds to 0.1905. Doubling the stored entry rounds to 0.3810. The rounded check 0.1905 × 2 = 0.3810 agrees here; round only the result when computing from the stored value. This (1, 4, 4) tensor is the value named `x` for the rest of the lesson: it is what the positional encoding receives.

**What the paper says, and what it does not say.** §3.4 ends: "In the embedding layers, we multiply those weights by $\sqrt{d_\text{model}}$." That sentence is the whole instruction. The paper gives no reason. What follows separates what the file's comment says, what we measure, and what is a common interpretation.

**What the file's comment says.** Lines 290 to 292 (part 5 owns them) read: "Embeddings get N(0, D^-0.5) so that after the sqrt(D) scaling they have unit variance." Here N(0, D^-0.5) means: random numbers from a normal (bell-curve) distribution with mean 0 and **standard deviation** $D^{-0.5} = 1/\sqrt{D}$. The line that does it is `nn.init.normal_(p, mean=0.0, std=self.cfg.d_model ** -0.5)`. **[from docs]** `nn.init.normal_` will "Fill the input Tensor with values drawn from the normal distribution" with the given mean and standard deviation ([torch.nn.init](https://docs.pytorch.org/docs/stable/nn.init.html)).

**The derivation: what scaling does to the variance.** The **mean** of a random number $X$, written $\mathbb{E}[X]$, is its long-run average. The **variance** is the average squared distance from the mean: $\operatorname{Var}(X) = \mathbb{E}[(X - \mathbb{E}[X])^2]$. The standard deviation is the square root of the variance. Let $a$ be a fixed number. Then, step by step:

1. $\mathbb{E}[aX] = a\,\mathbb{E}[X]$. Multiplying every value by $a$ multiplies the average by $a$.
2. $\operatorname{Var}(aX) = \mathbb{E}\big[(aX - a\,\mathbb{E}[X])^2\big]$, by the definition with step 1.
3. $= \mathbb{E}\big[a^2 (X - \mathbb{E}[X])^2\big]$, taking $a$ out of the bracket and squaring it.
4. $= a^2\, \mathbb{E}\big[(X - \mathbb{E}[X])^2\big] = a^2 \operatorname{Var}(X)$, by step 1 again with the fixed number $a^2$.

Now put in the numbers. Each entry of $E$ has standard deviation $D^{-0.5}$, so variance $(D^{-0.5})^2 = D^{-1} = 1/D$. The scaling uses $a = \sqrt{D}$, so $a^2 = D$. The scaled entry has variance $D \times \frac{1}{D} = 1$. For the tiny model: standard deviation $4^{-0.5} = 0.5$, variance $0.25$, and after multiplying by 2 the variance is $4 \times 0.25 = 1$. The derivation is exact for the distribution. A finite matrix only comes close.

**Which variance the code measures.** For $n$ sampled entries $w_j$, their mean is $\bar w = \sum_j w_j/n$. The bar means “sample mean”; $\sum_j$ means “add over all entries”. Dividing $\sum_j(w_j-\bar w)^2$ by $n$ gives the variance of this finite list. To estimate the variance of the distribution that supplied independent entries, `W.var()` instead uses the **sample variance** $s^2 = \sum_j(w_j-\bar w)^2/(n-1)$, for $n>1$. Estimating the mean from the same data makes the deviations sum to zero: once $n-1$ deviations are known, their sum fixes the last. Dividing by $n-1$ removes the downward bias of dividing by $n$. **[from docs]** The default is `correction=1` ([torch.var](https://docs.pytorch.org/docs/2.15/generated/torch.var.html), checked 2026-12-08). `correction=0` uses $n$. Both definitions multiply by $a^2$ when the entries multiply by $a$.

The block measures the sample variance and then compares the two denominators on its first draw:

<!-- part1:variance_before_after -->
```python
import math, sys
sys.path.insert(0, "code")                      # run from the repository root
import torch
import torch.nn as nn
from transformer import (TransformerConfig, Transformer, Embeddings,
                         PositionalEncoding, count_parameters)
from transformer_lbl.common import tiny_config, tiny_model, tiny_batch
torch.set_printoptions(precision=4, sci_mode=False)

print(f"{'D':>5}{'V':>7}{'std=D^-0.5':>12}{'1/D':>10}{'var before':>12}{'var after':>11}")
for V, D in ((8, 4), (37000, 512), (37000, 1024)):
    torch.manual_seed(0)
    W = torch.empty(V, D)
    nn.init.normal_(W, mean=0.0, std=D ** -0.5)     # what _init_weights does to "lut"
    before = W.var().item()
    after = (W * math.sqrt(D)).var().item()
    print(f"{D:>5}{V:>7}{D ** -0.5:>12.6f}{1 / D:>10.6f}{before:>12.6f}{after:>11.4f}")
W = tiny_model().src_embed.lut.weight.detach()
print("the tiny model's own matrix: var before", f"{W.var().item():.4f}",
      "| after x2:", f"{(W * 2).var().item():.4f}", "(only 32 numbers, so it is noisy)")
torch.manual_seed(0)
W = torch.empty(8, 4).normal_(std=0.5)           # (8, 4), the first draw above
print(f"first draw, divide by n: {W.var(correction=0).item():.12f}; "
      f"divide by n-1: {W.var(correction=1).item():.12f}")
```

Output **[run here]**:

```text
    D      V  std=D^-0.5       1/D  var before  var after
    4      8    0.500000  0.250000    0.261268     1.0451
  512  37000    0.044194  0.001953    0.001953     1.0000
 1024  37000    0.031250  0.000977    0.000977     1.0002
the tiny model's own matrix: var before 0.2536 | after x2: 1.0144 (only 32 numbers, so it is noisy)
first draw, divide by n: 0.253103047609; divide by n-1: 0.261267662048
```

With 37,000 × 512 numbers the measured variance before scaling equals $1/D$ to six decimals, and after scaling it is 1.0000. With the tiny model's 32 numbers the result is 1.0451 for a fresh draw and 1.0144 for the tiny model's own matrix: right on average, noisy for one small sample. For the first draw, the finite-list variance is about 0.253103047609; multiplying by $32/31$ gives about 0.261267662048, the sample estimate. These decimals are rounded. The 🔬 block in §L1.12 repeats this over five seeds.

**Why a sine–cosine pair has length one.** The circle from §L1.0 looks like this (the point is shown in the first quadrant):

```text
                 y
                 ^
             .---|---.
           .'    |    * (cos θ, sin θ)
          /      |   / \
         |       |  /   |
         |       O------*----> x
         |       |      |   start: (1, 0)
          \      |     /
           '.    |   .'
             '---|--'
```

Every point on this circle satisfies $x^2+y^2=1$. Substituting its coordinates gives $\cos^2\theta+\sin^2\theta=1$. Read $\sin^2\theta$ as “the square of sine theta”, not “sine of theta squared”. At angle 0 the point is $(1,0)$, so a pair stored in the table's **sine–cosine order** is $(0,1)$. The following numerical check illustrates the identity; the circle equation explains why it holds for every angle.

<!-- part1:unit_circle -->
```python
import math, sys
sys.path.insert(0, "code")                      # run from the repository root
import torch
import torch.nn as nn
from transformer import (TransformerConfig, Transformer, Embeddings,
                         PositionalEncoding, count_parameters)
from transformer_lbl.common import tiny_config, tiny_model, tiny_batch
torch.set_printoptions(precision=4, sci_mode=False)

for angle in (0.0, math.pi / 2, math.pi):
    c, s = math.cos(angle), math.sin(angle)
    print(f"angle {angle:.6f} rad: (cos, sin) ≈ ({c:.6f}, {s:.6f}); "
          f"sin² + cos² ≈ {s*s+c*c:.6f}")
```

Output **[run here]**:

```text
angle 0.000000 rad: (cos, sin) ≈ (1.000000, 0.000000); sin² + cos² ≈ 1.000000
angle 1.570796 rad: (cos, sin) ≈ (0.000000, 1.000000); sin² + cos² ≈ 1.000000
angle 3.141593 rad: (cos, sin) ≈ (-1.000000, 0.000000); sin² + cos² ≈ 1.000000
```

**Why the line is there: what changes without it.** The next step adds a positional vector to each token vector (§L1.11). Every entry of a positional vector is a sine or a cosine, and they come in pairs with $\sin^2 + \cos^2 = 1$. A vector of D entries holds D/2 pairs, so its squared length is exactly $D/2$ and its length is $\sqrt{D/2}$. (The **length**, or **norm**, of a vector is the square root of the sum of its squared entries.) The block measures the average length of an embedding row, with and without the scaling, against the length of a positional row:

<!-- part1:scale_vs_position -->
```python
import math, sys
sys.path.insert(0, "code")                      # run from the repository root
import torch
import torch.nn as nn
from transformer import (TransformerConfig, Transformer, Embeddings,
                         PositionalEncoding, count_parameters)
from transformer_lbl.common import tiny_config, tiny_model, tiny_batch
torch.set_printoptions(precision=4, sci_mode=False)

print(f"{'D':>5}{'|PE row|':>10}{'|emb row| unscaled':>20}{'scaled':>9}{'unscaled/PE':>13}{'scaled/PE':>11}")
for D in (4, 512):
    torch.manual_seed(0)
    emb = Embeddings(1000, D)
    nn.init.normal_(emb.lut.weight, mean=0.0, std=D ** -0.5)
    pe = PositionalEncoding(D, 0.0, max_len=64).pe[0]          # (64, D)
    ids = torch.arange(1, 1000)
    unscaled = emb.lut(ids).norm(dim=-1).mean().item()
    scaled = emb(ids).norm(dim=-1).mean().item()
    pe_norm = pe.norm(dim=-1).mean().item()
    print(f"{D:>5}{pe_norm:>10.3f}{unscaled:>20.3f}{scaled:>9.3f}"
          f"{unscaled / pe_norm:>13.3f}{scaled / pe_norm:>11.3f}")
print("sqrt(D/2) for D = 4, 512:", f"{math.sqrt(2):.3f}", f"{math.sqrt(256):.3f}")
```

Output **[run here]**:

```text
    D  |PE row|  |emb row| unscaled   scaled  unscaled/PE  scaled/PE
    4     1.414               0.956    1.912        0.676      1.352
  512    16.000               0.998   22.592        0.062      1.412
sqrt(D/2) for D = 4, 512: 1.414 16.000
```

This answers the 🧠 prediction. For D = 512 an unscaled embedding row has length 0.998, close to 1 (512 entries of variance 1/512), and the positional row has length 16.000. The token vector would be 0.062 of the positional vector: about one sixteenth. The sum would be nearly all position and almost no token. With the scaling the token row has length 22.592 and the ratio is 1.412: the token is the larger part. *A common interpretation*, then, is that the scaling keeps the token's identity from being drowned by the position signal. The paper does not state this reason; we measured the sizes, not the paper's intent.

**Why not simply draw the matrix with variance 1 and skip the multiplication?** The paper does not say. *A common interpretation* points at weight sharing: the same matrix is used a second time, unscaled, as the output layer (line 287, part 5). The multiplication lets one matrix be small in the output layer and large at the input. That the file does this is a fact you can read on lines 222 and 287. That this is the *reason* for the paper's design is an interpretation, not a statement of the paper.

**A common mistake.** Reading `N(0, D^-0.5)` as "variance $D^{-0.5}$". In the file's line 296 the number is passed as `std=`, the standard deviation. With variance $D^{-0.5}$ the scaled variance would be $D \times D^{-0.5} = \sqrt{D} \approx 22.6$ for D = 512, not 1.

**Check yourself.** For the big model, D = 1024. What is the standard deviation of an embedding entry at initialisation, and what is $\sqrt{D}$? *(Standard deviation $1024^{-0.5} = 1/32 = 0.03125$; $\sqrt{1024} = 32$. Their product is 1, so the scaled entries have standard deviation 1. The table's third row confirms 0.031250.)*

## L1.8 What `padding_idx` does to the gradient, and lines 223 to 224

Go back to line 217: `nn.Embedding(vocab, d_model, padding_idx=pad_idx)`. The keyword `padding_idx=0` tells the table that row 0 stands for "nothing here".

**[from docs]** With `padding_idx` set, "the entries at padding_idx do not contribute to the gradient"; therefore "the embedding vector at padding_idx is not updated during training", and for a newly constructed table "the embedding vector at padding_idx will default to all zeros" ([torch.nn.Embedding](https://docs.pytorch.org/docs/stable/generated/torch.nn.Embedding.html)).

**What a gradient is here.** Training computes one number, the loss, and then asks of every parameter entry: "if this entry grew a little, how much would the loss grow?" The answers form a tensor of the same shape as the parameter, its **gradient**, stored in `.grad` after `.backward()` runs. For a lookup table the gradient has one row per token id. A row is non-zero only if that token id appeared in the input: the one-hot form in §L1.6 shows why, since unused rows were multiplied by 0. In the block, the stand-in loss is the sum of all output numbers, so each use of a row adds 1 to each of that row's four gradient entries.

<!-- part1:padding_grad -->
```python
import math, sys
sys.path.insert(0, "code")                      # run from the repository root
import torch
import torch.nn as nn
from transformer import (TransformerConfig, Transformer, Embeddings,
                         PositionalEncoding, count_parameters)
from transformer_lbl.common import tiny_config, tiny_model, tiny_batch
torch.set_printoptions(precision=4, sci_mode=False)

torch.manual_seed(0)
fresh = nn.Embedding(8, 4, padding_idx=0)
print("A. fresh nn.Embedding, row 0 (the pad row):", fresh.weight[0].tolist())
ids = torch.tensor([[3, 5, 4, 0]])
fresh(ids).sum().backward()
print("   gradient, one row per token id (row sums):", fresh.weight.grad.sum(dim=1).tolist())

torch.manual_seed(0)
plain = nn.Embedding(8, 4)                          # no padding_idx
plain(ids).sum().backward()
print("B. without padding_idx, gradient row sums:   ", plain.weight.grad.sum(dim=1).tolist())

model = tiny_model()
W = model.src_embed.lut.weight
print("C. the tiny model's pad row after _init_weights:", W[0].detach())
model.src_embed(ids).sum().backward()
print("   gradient through src_embed only, row sums:", W.grad.sum(dim=1).tolist())
W.grad = None
src, tgt_in, _ = tiny_batch()
model(src, tgt_in).sum().backward()
print("   gradient through the whole tied model, |row 0|:", f"{W.grad[0].norm().item():.4f}")
print("   generator.weight is the same tensor:", model.generator.weight is W)
```

Output **[run here]**:

```text
A. fresh nn.Embedding, row 0 (the pad row): [0.0, 0.0, 0.0, 0.0]
   gradient, one row per token id (row sums): [0.0, 0.0, 0.0, 4.0, 4.0, 4.0, 0.0, 0.0]
B. without padding_idx, gradient row sums:    [4.0, 0.0, 0.0, 4.0, 4.0, 4.0, 0.0, 0.0]
C. the tiny model's pad row after _init_weights: tensor([0.5260, 0.0592, 0.4659, 0.6233])
   gradient through src_embed only, row sums: [0.0, 0.0, 0.0, 8.0, 8.0, 8.0, 0.0, 0.0]
   gradient through the whole tied model, |row 0|: 5.9594
   generator.weight is the same tensor: True
```

Read it in three parts.

**A.** A fresh `nn.Embedding(8, 4, padding_idx=0)` has a zero row 0. After the backward pass for the ids `[3, 5, 4, 0]`, rows 3, 4 and 5 each have gradient entries summing to 4 (four columns, 1 each). Row 0 was used, yet its gradient is 0.

**B.** Without `padding_idx`, row 0 receives gradient 4 like the others. That is what the keyword changes: the padding row is cut out of the gradient.

**C.** In the tiny model the story has two extra facts, and both are properties of this file that you can now see for yourself. First, the pad row is **not** zero: it is `[0.5260, 0.0592, 0.4659, 0.6233]`. `nn.Embedding` zeroed it, and then `_init_weights` (line 296) refilled every row of every `lut` matrix, row 0 included. So a padding token does feed a non-zero vector into the model; what keeps padding harmless is the mask of [part 2](00_transformer_line_by_line_2_attention_and_masks.md), which stops every other position from reading it. Second, the gradient through the embedding alone is still 0 for row 0 (the row sums are 8 instead of 4 because the scaling doubles them). But through the whole tied model, row 0 has a gradient of length 5.9594. The reason is the last line: the output layer `generator.weight` is the same tensor, and the output layer uses every row for every prediction. `padding_idx` cuts row 0 out of the lookup's gradient only, not out of the shared matrix's other use.

**Why the keyword is there.** It records that the pad id is not a word and keeps the lookup from pushing its row around. In this file the masks carry the real weight, so the model works either way; the measured effect is exactly what part C shows.

**A common mistake.** Assuming "padding embeds to the zero vector" because the documentation says the row defaults to zeros. Any later initialisation that touches the whole matrix removes the zeros, as here. Check with one line: `model.src_embed.lut.weight[0]`.

**Check yourself.** In part A, why are the gradient row sums 4.0 and not 1.0? *(The loss is the sum of all outputs. Row 3 was copied once into the output, and the copy has 4 entries; each contributes a derivative of 1, so the row's four gradient entries are 1 each and sum to 4.)*

<!-- lbl:code/transformer.py:223-224 -->
```python


```

Two blank lines end the `Embeddings` class.

---

## L1.9 The `PositionalEncoding` class: lines 225 to 231

The embedding of a token is the same wherever the token stands. `[3, 5, 4]` and `[4, 5, 3]` produce the same three vectors in a different order. Without positional information, unrestricted encoder self-attention is **permutation equivariant**: shuffling the input shuffles the output in the same way. This statement assumes dropout is off, as in the tiny model, and any padding mask moves with the tokens. The model needs a signal that identifies each position. The paper's answer, §3.5: "we add 'positional encodings' to the input embeddings at the bottoms of the encoder and decoder stacks. The positional encodings have the same dimension $d_\text{model}$ as the embeddings, so that the two can be summed."

The decoder's **causal mask** lets each position read only itself and earlier positions. Keeping that mask fixed while shuffling tokens can change the result beyond a shuffle. For two positions with equal attention scores, the allowed values are averaged. Values $[1,2]$ therefore give $[1,1.5]$. Swapping the inputs gives $[2,1.5]$; swapping the original outputs gives $[1.5,1]$. These differ. The block checks this with the functions taught in part 2:

<!-- part1:causal_order -->
```python
import math, sys
sys.path.insert(0, "code")                      # run from the repository root
import torch
import torch.nn as nn
from transformer import (TransformerConfig, Transformer, Embeddings,
                         PositionalEncoding, count_parameters)
from transformer_lbl.common import tiny_config, tiny_model, tiny_batch
torch.set_printoptions(precision=4, sci_mode=False)

from transformer import scaled_dot_product_attention, make_causal_mask
q = torch.zeros(1, 1, 2, 1)                    # (B, H, positions, width), equal scores
v = torch.tensor([1.0, 2.0]).reshape(1, 1, 2, 1)  # same shape
mask = make_causal_mask(2)                    # (1, 1, 2, 2), only current/past positions
out = scaled_dot_product_attention(q, q, v, mask)[0]  # (1, 1, 2, 1)
swapped = scaled_dot_product_attention(q, q, v.flip(-2), mask)[0]  # (1, 1, 2, 1)
print("causal output:", out.flatten().tolist())
print("swap input, keep mask:", swapped.flatten().tolist())
print("swap original output:", out.flip(-2).flatten().tolist())
```

Output **[run here]**:

```text
causal output: [1.0, 1.5]
swap input, keep mask: [2.0, 1.5]
swap original output: [1.5, 1.0]
```

<!-- lbl:code/transformer.py:225-227 -->
```python
class PositionalEncoding(nn.Module):
    """PE(pos, 2i) = sin(pos / 10000^(2i/D)),  PE(pos, 2i+1) = cos(same).
    Added to the embeddings, then dropout (Sec 5.4)."""
```

**Say it aloud.** "Class PositionalEncoding, a subclass of n n dot Module. Docstring: P E of pos and two i equals the sine of pos divided by ten thousand to the power two i over D. P E of pos and two i plus one equals the cosine of the same. Added to the embeddings, then dropout, section 5.4."

**The mathematics the docstring states.** The paper's formula (§3.5) is

$$PE_{(pos,\,2i)} = \sin\!\left(\frac{pos}{10000^{2i/d_\text{model}}}\right), \qquad PE_{(pos,\,2i+1)} = \cos\!\left(\frac{pos}{10000^{2i/d_\text{model}}}\right).$$

Every symbol: $PE$ is a table with one row per position and $d_\text{model}$ columns. $pos$ is the position of a token in its sentence, counted from 0. $i$ is the number of a *pair* of columns, counted from 0 up to $d_\text{model}/2 - 1$. Column $2i$ is the even column of pair $i$ and holds a sine. Column $2i+1$ is the odd column of the same pair and holds a cosine of the same angle. The **angle** is $pos$ divided by $10000^{2i/d_\text{model}}$, measured in **radians** (a full turn is $2\pi \approx 6.2832$ radians). The paper says "where pos is the position and i is the dimension"; read "dimension" as "pair index", since the formula uses both $2i$ and $2i+1$.

For the tiny model, D = 4, so there are two pairs. Pair 0 ($i = 0$): divisor $10000^{0/4} = 1$; columns 0 and 1 hold $\sin(pos)$ and $\cos(pos)$. Pair 1 ($i = 1$): divisor $10000^{2/4} = 10000^{0.5} = 100$; columns 2 and 3 hold $\sin(pos/100)$ and $\cos(pos/100)$.

<!-- lbl:code/transformer.py:228-231 -->
```python

    def __init__(self, d_model, dropout, max_len=5000):
        super().__init__()
        self.dropout = nn.Dropout(dropout)
```

**Say it aloud.** A blank line. "Define init, taking self, d model, dropout, and max len which defaults to five thousand. Call the parent's init. self dot dropout is an n n Dropout with probability dropout."

**What each name holds.** `d_model` is D (4), `dropout` is the probability $P_\text{drop}$ (0.0 in the tiny model, 0.1 in base), `max_len` is L (16). `self.dropout` is an `nn.Dropout` module. It has no parameters; it only remembers the probability. The model builds this class once, on line 274: `PositionalEncoding(cfg.d_model, cfg.dropout, cfg.max_len)`. `super().__init__()` is needed for the same reason as on line 216.

**The mechanics: dropout.** **[from docs]** During training, `nn.Dropout` "randomly zeroes some of the elements of the input tensor with probability p"; the outputs that survive "are scaled by a factor of" $\frac{1}{1-p}$; and "during evaluation the module simply computes an identity function" ([torch.nn.Dropout](https://docs.pytorch.org/docs/stable/generated/torch.nn.Dropout.html)). The method comes from Srivastava et al. (2014) ([explainer](../paper/explainers/srivastava_dropout_web.md)). §L1.11 runs it on real numbers.

## L1.10 Building the table: lines 232 to 238

### Line 232: the positions as a column

<!-- lbl:code/transformer.py:232-232 -->
```python
        pos = torch.arange(max_len).unsqueeze(1).float()                # (L, 1)
```

**Say it aloud.** "pos is torch a-range of max len, unsqueezed at axis one, converted to float. Shape L by one."

**The mechanics, on three elements.** Three calls are chained; each returns a tensor and the next call acts on it.

- **[from docs]** `torch.arange(n)` returns a one-dimensional tensor "with values from the interval [start, end) taken with common difference step"; with one argument, start is 0 and step is 1 ([torch.arange](https://docs.pytorch.org/docs/stable/generated/torch.arange.html)). The square bracket means 0 is included; the round bracket means `n` is not. So `torch.arange(3)` is `[0, 1, 2]`.
- **[from docs]** `unsqueeze` "Returns a new tensor with a dimension of size one inserted at the specified position." ([torch.unsqueeze](https://docs.pytorch.org/docs/stable/generated/torch.unsqueeze.html)). `.unsqueeze(1)` turns shape (3,) into shape (3, 1): a column, three rows of one number each.
- **[from docs]** "`self.float()` is equivalent to `self.to(torch.float32)`." ([Tensor.float](https://docs.pytorch.org/docs/stable/generated/torch.Tensor.float.html)). It makes the intended dtype explicit. Here multiplication by the floating-point `div` would promote integer positions to that floating-point dtype anyway. `torch.sin` also accepts integer input; the block checks this. The conversion is not required to make either operation work.

<!-- part1:arange_unsqueeze -->
```python
import math, sys
sys.path.insert(0, "code")                      # run from the repository root
import torch
import torch.nn as nn
from transformer import (TransformerConfig, Transformer, Embeddings,
                         PositionalEncoding, count_parameters)
from transformer_lbl.common import tiny_config, tiny_model, tiny_batch
torch.set_printoptions(precision=4, sci_mode=False)

a = torch.arange(3)
print("torch.arange(3)              ->", a, "| shape", tuple(a.shape), "| dtype", a.dtype)
b = a.unsqueeze(1)
print("torch.arange(3).unsqueeze(1) -> shape", tuple(b.shape))
print(b)
c = b.float()
print(".float()                     -> dtype", c.dtype)
print(c)
print("unsqueeze(0) instead         -> shape", tuple(a.unsqueeze(0).shape), a.unsqueeze(0).tolist())
pos = torch.arange(16).unsqueeze(1).float()         # line 232 with max_len = 16
print("line 232 with max_len=16: pos.shape =", tuple(pos.shape), "| first 4 rows:", pos[:4].tolist())
print("integer positions * float32 factors ->", (b * torch.tensor([1.0, 0.01])).dtype)
print("torch.sin accepts integer input:", torch.sin(a))
```

Output **[run here]**:

```text
torch.arange(3)              -> tensor([0, 1, 2]) | shape (3,) | dtype torch.int64
torch.arange(3).unsqueeze(1) -> shape (3, 1)
tensor([[0],
        [1],
        [2]])
.float()                     -> dtype torch.float32
tensor([[0.],
        [1.],
        [2.]])
unsqueeze(0) instead         -> shape (1, 3) [[0, 1, 2]]
line 232 with max_len=16: pos.shape = (16, 1) | first 4 rows: [[0.0], [1.0], [2.0], [3.0]]
integer positions * float32 factors -> torch.float32
torch.sin accepts integer input: tensor([0.0000, 0.8415, 0.9093])
```

**What `pos` holds.** For the tiny model: a tensor of shape (16, 1), float32, holding the positions 0.0, 1.0, …, 15.0, one per row. The trailing comment `# (L, 1)` on the line is the shape; this file puts such a comment on most lines that build a tensor (line 236, for example, has none).

**Why the line is there, and why a column.** `pos` is the $pos$ of the formula for every position at once. It is a column so that line 237 can multiply it with a *row* of divisors and get every (position, pair) combination in one step. The output above shows `unsqueeze(0)` instead gives shape (1, 3), a row; that is the common mistake here, and with it line 237 would fail or silently compute a table of the wrong shape.

**Check yourself.** What are the shape and the last entry of `torch.arange(5000).unsqueeze(1).float()`? *(Shape (5000, 1); the last entry is 4999.0, because the count starts at 0 and stops before 5000.)*

### Lines 233 to 235: the divisors, by exp and log

<!-- lbl:code/transformer.py:233-235 -->
```python
        # 1/10000^(2i/D) computed as exp(-2i * ln(10000)/D) for stability
        div = torch.exp(torch.arange(0, d_model, 2).float()
                        * (-math.log(10000.0) / d_model))               # (D/2,)
```

**Say it aloud.** "Comment: one over ten thousand to the two i over D, computed as e to the minus two i times the natural log of ten thousand over D, for stability. div is torch exp of: torch a-range from zero to d model in steps of two, as float, times, open bracket, minus math log of ten thousand, divided by d model, close bracket. Shape D over two." The statement spans two lines; the open bracket of `torch.exp(` lets it continue.

**What it must compute.** The formula divides $pos$ by $10000^{2i/D}$. Dividing by a number is multiplying by one over it. So the code prepares, for each pair $i$, the multiplier

$$\text{div}_i = \frac{1}{10000^{2i/D}}.$$

**The derivation: why the exp-log expression is the same number.** Two definitions first. $e \approx 2.71828$ is a fixed number, the base of natural logarithms. $\exp(y)$ means $e^y$. The **natural logarithm** $\ln(a)$ is the power to which $e$ must be raised to give $a$; so by definition $e^{\ln a} = a$. Now, step by step:

1. $\dfrac{1}{10000^{2i/D}} = 10000^{-2i/D}$. One over a power is the power with the opposite sign: $1/a^b = a^{-b}$.
2. $10000 = e^{\ln 10000}$. This is the definition of $\ln$.
3. So $10000^{-2i/D} = \left(e^{\ln 10000}\right)^{-2i/D}$, replacing 10000 by step 2.
4. $= e^{\,(\ln 10000)\cdot(-2i/D)}$. A power of a power multiplies the exponents: $(a^b)^c = a^{bc}$.
5. $= \exp\!\left(2i \cdot \dfrac{-\ln 10000}{D}\right)$, regrouping the product in the exponent.

Step 5 is the code, piece for piece: `torch.arange(0, d_model, 2).float()` is the values $2i$; `(-math.log(10000.0) / d_model)` is $\frac{-\ln 10000}{D}$; `torch.exp` is $\exp$.

**The mechanics.** `torch.arange(0, d_model, 2)` has three arguments: start 0, stop before `d_model`, step 2. For D = 4 it is `[0, 2]`: exactly the numbers $2i$ for $i = 0, 1$, and exactly the even column numbers. **[from docs]** `math.log`: "With one argument, return the natural logarithm of x (to base e)." ([math](https://docs.python.org/3/library/math.html)). **[from docs]** `torch.exp` "Returns a new tensor with the exponential of the elements of the input tensor" ([torch.exp](https://docs.pytorch.org/docs/stable/generated/torch.exp.html)). The bracketed part is one Python float, computed once; the tensor is multiplied by it entry by entry.

**By hand, tiny model, calculator level.** Keep six decimal places in these intermediate steps: $\ln 10000 \approx 9.210340$. Divide by D = 4: $9.210340 / 4 = 2.302585$; with the minus sign, $-2.302585$. For $i = 0$: $2i = 0$; $0 \times (-2.302585) = 0$; $e^0 = 1$. For $i = 1$: $2i = 2$; $2 \times (-2.302585) = -4.605170$; $e^{-4.605170} \approx 0.01$. Directly from the formula: $1/10000^{0/4} = 1/1 = 1$ and $1/10000^{2/4} = 1/100 = 0.01$. The two routes agree.

<!-- part1:div_term -->
```python
import math, sys
sys.path.insert(0, "code")                      # run from the repository root
import torch
import torch.nn as nn
from transformer import (TransformerConfig, Transformer, Embeddings,
                         PositionalEncoding, count_parameters)
from transformer_lbl.common import tiny_config, tiny_model, tiny_batch
torch.set_printoptions(precision=4, sci_mode=False)

d_model = 4
two_i = torch.arange(0, d_model, 2).float()
print("torch.arange(0, 4, 2).float()   ->", two_i, " (the values 2i for i = 0, 1)")
c = -math.log(10000.0) / d_model
print(f"math.log(10000.0)               -> {math.log(10000.0):.6f}")
print(f"-math.log(10000.0) / 4          -> {c:.6f}")
print("two_i * that                    ->", two_i * c)
div = torch.exp(two_i * c)
print("torch.exp(...) = div            ->", div)
direct = torch.tensor([1 / 10000 ** (2 * i / d_model) for i in range(d_model // 2)])
print("1 / 10000 ** (2i/4), directly   ->", direct)
print("max |difference|, D = 4         ->", f"{(div - direct).abs().max().item():.3e}")
D = 512
div512 = torch.exp(torch.arange(0, D, 2).float() * (-math.log(10000.0) / D))
direct512 = torch.tensor([1 / 10000 ** (2 * i / D) for i in range(D // 2)], dtype=torch.float64)
print("D = 512: shape", tuple(div512.shape), "| first", f"{div512[0].item():.6f}",
      "| last", f"{div512[-1].item():.6e}",
      "| max relative difference", f"{((div512.double() - direct512).abs() / direct512).max().item():.3e}")
```

Output **[run here]**:

```text
torch.arange(0, 4, 2).float()   -> tensor([0., 2.])  (the values 2i for i = 0, 1)
math.log(10000.0)               -> 9.210340
-math.log(10000.0) / 4          -> -2.302585
two_i * that                    -> tensor([-0.0000, -4.6052])
torch.exp(...) = div            -> tensor([1.0000, 0.0100])
1 / 10000 ** (2i/4), directly   -> tensor([1.0000, 0.0100])
max |difference|, D = 4         -> 0.000e+00
D = 512: shape (256,) | first 1.000000 | last 1.036633e-04 | max relative difference 5.658e-07
```

**What `div` holds.** Tiny model: a tensor of shape (2,), that is (D/2,), with the values `[1.0000, 0.0100]`. Base model: shape (256,), from 1.000000 down to 1.036633e-04.

**About "for stability".** The comment says the exp-log form is used "for stability". Measured here, the two forms agree exactly for D = 4 and to a relative difference of 5.658e-07 for D = 512, which is the size of float32 rounding. So on these sizes we did not observe a case where the direct form fails; the exp-log form is the convention this implementation follows, and the measured fact is agreement within float32 rounding at these sizes.

**A common mistake.** Writing `torch.arange(0, d_model // 2)` (the values $i$, here `[0, 1]`) instead of `torch.arange(0, d_model, 2)` (the values $2i$, here `[0, 2]`). The code runs, the shape is right, and the divisors are wrong: for D = 4 the second one becomes $e^{-2.302585} \approx 0.1$ instead of 0.01. Another: `math.log10` in place of `math.log`. `math.log10(10000.0)` is 4, not 9.210340.

**Check yourself.** For D = 512, what is `div[1]`? *($2i = 2$; $\exp(-2\ln(10000)/512) \approx \exp(-0.035978) \approx 0.964662$. Its inverse, 1.036633, is the ratio between neighbouring wavelengths that §L1.10's wavelength block prints.)*

### Line 236: an empty table

<!-- lbl:code/transformer.py:236-236 -->
```python
        pe = torch.zeros(max_len, d_model)
```

**Say it aloud.** "p e is torch zeros with max len rows and d model columns."

**[from docs]** `torch.zeros` "Returns a tensor filled with the scalar value 0, with the shape defined by the variable argument size." ([torch.zeros](https://docs.pytorch.org/docs/stable/generated/torch.zeros.html)). `pe` is now a (16, 4) tensor of zeros in the tiny model, (5000, 512) in base. It exists so that the next two lines have somewhere to write: one line fills the even columns, the other the odd ones.

### Lines 237 to 238: sine into even columns, cosine into odd columns

<!-- lbl:code/transformer.py:237-238 -->
```python
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div)
```

**Say it aloud.** "p e, all rows, columns zero onward in steps of two, is assigned torch sine of pos times div. p e, all rows, columns one onward in steps of two, is assigned torch cosine of pos times div."

Three ideas meet on these two lines: broadcasting in `pos * div`, the functions `torch.sin` and `torch.cos`, and the slices `0::2` and `1::2`.

**Broadcasting.** `pos` has shape (L, 1) and `div` has shape (D/2,). They are not the same shape, yet PyTorch multiplies them. **[from docs]** Two tensors can be combined when, "iterating over the dimension sizes, starting at the trailing dimension, the dimension sizes must either be equal, one of them is 1, or one of them does not exist" ([broadcasting semantics](https://docs.pytorch.org/docs/stable/notes/broadcasting.html)). Line the shapes up from the right: (L, 1) against (D/2,). Last axis: 1 against D/2; one of them is 1, so the 1 is stretched to D/2. Next axis: L against "does not exist"; the missing axis is treated as 1 and stretched to L. The result has shape (L, D/2), and its entry in row $pos$, column $i$ is $pos \times \text{div}_i$: the angle of the formula.

**The slices.** A slice `start:stop:step` selects every `step`-th item from `start` up to but not including `stop`. Leaving `stop` empty means "to the end". **[from docs]** A slice is "up to three expressions separated by colons. Any of the expressions may be omitted" ([Python reference, expressions](https://docs.python.org/3/reference/expressions.html)). So `0::2` is the indices 0, 2, 4, …: the even ones. `1::2` is 1, 3, 5, …: the odd ones. In `pe[:, 0::2]` the first `:` means "all rows" and the part after the comma picks the columns.

<!-- part1:slicing_demo -->
```python
import math, sys
sys.path.insert(0, "code")                      # run from the repository root
import torch
import torch.nn as nn
from transformer import (TransformerConfig, Transformer, Embeddings,
                         PositionalEncoding, count_parameters)
from transformer_lbl.common import tiny_config, tiny_model, tiny_batch
torch.set_printoptions(precision=4, sci_mode=False)

letters = ["a", "b", "c", "d", "e", "f"]
print("letters[0::2] ->", letters[0::2], "| letters[1::2] ->", letters[1::2])
pe = torch.zeros(3, 4)
print("pe[:, 0::2].shape ->", tuple(pe[:, 0::2].shape), "(columns 0 and 2)")
pe[:, 0::2] = torch.tensor([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]])
pe[:, 1::2] = -torch.tensor([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]])
print(pe)
try:
    pe[:, 0::2] = torch.zeros(3, 3)                 # three columns into two slots
except RuntimeError as e:
    print("RuntimeError:", e)
```

Output **[run here]**:

```text
letters[0::2] -> ['a', 'c', 'e'] | letters[1::2] -> ['b', 'd', 'f']
pe[:, 0::2].shape -> (3, 2) (columns 0 and 2)
tensor([[ 1., -1.,  2., -2.],
        [ 3., -3.,  4., -4.],
        [ 5., -5.,  6., -6.]])
RuntimeError: The expanded size of the tensor (2) must match the existing size (3) at non-singleton dimension 1.  Target sizes: [3, 2].  Tensor sizes: [3, 3]
```

The error at the end is the common mistake on these lines: the right-hand side has three columns and the slice has two slots. With an odd `d_model` the real code fails in the same way on line 238, because `1::2` has one column fewer than `div` has entries. The formula needs pairs, so `d_model` must be even.

**[from docs]** `torch.sin` "Returns a new tensor with the sine of the elements in the input tensor, where each value in this input tensor is in radians." `torch.cos` does the same for the cosine ([torch.sin](https://docs.pytorch.org/docs/stable/generated/torch.sin.html), [torch.cos](https://docs.pytorch.org/docs/stable/generated/torch.cos.html)). Both act on every entry separately and keep the shape.

<!-- part1:outer_broadcast -->
```python
import math, sys
sys.path.insert(0, "code")                      # run from the repository root
import torch
import torch.nn as nn
from transformer import (TransformerConfig, Transformer, Embeddings,
                         PositionalEncoding, count_parameters)
from transformer_lbl.common import tiny_config, tiny_model, tiny_batch
torch.set_printoptions(precision=4, sci_mode=False)

col = torch.tensor([[0.0], [1.0], [2.0]])           # shape (3, 1)
row = torch.tensor([1.0, 0.01])                     # shape (2,)
print("(3, 1) * (2,) -> shape", tuple((col * row).shape))
print(col * row)
pos = torch.arange(16).unsqueeze(1).float()         # (16, 1)
div = torch.exp(torch.arange(0, 4, 2).float() * (-math.log(10000.0) / 4))   # (2,)
angles = pos * div                                  # (16, 2)
print("pos * div -> shape", tuple(angles.shape), "| rows 0 to 3:")
print(angles[:4])
print("sin of rows 0 to 3:")
print(torch.sin(angles[:4]))
print("cos of rows 0 to 3:")
print(torch.cos(angles[:4]))
```

Output **[run here]**:

```text
(3, 1) * (2,) -> shape (3, 2)
tensor([[0.0000, 0.0000],
        [1.0000, 0.0100],
        [2.0000, 0.0200]])
pos * div -> shape (16, 2) | rows 0 to 3:
tensor([[0.0000, 0.0000],
        [1.0000, 0.0100],
        [2.0000, 0.0200],
        [3.0000, 0.0300]])
sin of rows 0 to 3:
tensor([[0.0000, 0.0000],
        [0.8415, 0.0100],
        [0.9093, 0.0200],
        [0.1411, 0.0300]])
cos of rows 0 to 3:
tensor([[ 1.0000,  1.0000],
        [ 0.5403,  0.9999],
        [-0.4161,  0.9998],
        [-0.9900,  0.9996]])
```

**What each name holds after line 238.** `pos * div` is (16, 2): column 0 is $pos \times 1$, column 1 is $pos \times 0.01$. Its sine, (16, 2), goes into columns 0 and 2 of `pe`. Its cosine, (16, 2), goes into columns 1 and 3. `pe` is the finished (16, 4) table.

### The full table of the tiny model

<!-- part1:pe_table -->
```python
import math, sys
sys.path.insert(0, "code")                      # run from the repository root
import torch
import torch.nn as nn
from transformer import (TransformerConfig, Transformer, Embeddings,
                         PositionalEncoding, count_parameters)
from transformer_lbl.common import tiny_config, tiny_model, tiny_batch
torch.set_printoptions(precision=4, sci_mode=False)

model = tiny_model()
pe = model.pos_enc.pe                               # the registered buffer
print("pe.shape =", tuple(pe.shape), "= (1, L, D) with L = max_len = 16, D = 4")
print("columns:        sin(pos)  cos(pos)  sin(pos/100)  cos(pos/100)")
for pos in range(16):
    r = pe[0, pos]
    print(f"pos {pos:>2}:        {r[0]:>8.4f}  {r[1]:>8.4f}  {r[2]:>12.4f}  {r[3]:>12.4f}")
```

Output **[run here]**:

```text
pe.shape = (1, 16, 4) = (1, L, D) with L = max_len = 16, D = 4
columns:        sin(pos)  cos(pos)  sin(pos/100)  cos(pos/100)
pos  0:          0.0000    1.0000        0.0000        1.0000
pos  1:          0.8415    0.5403        0.0100        0.9999
pos  2:          0.9093   -0.4161        0.0200        0.9998
pos  3:          0.1411   -0.9900        0.0300        0.9996
pos  4:         -0.7568   -0.6536        0.0400        0.9992
pos  5:         -0.9589    0.2837        0.0500        0.9988
pos  6:         -0.2794    0.9602        0.0600        0.9982
pos  7:          0.6570    0.7539        0.0699        0.9976
pos  8:          0.9894   -0.1455        0.0799        0.9968
pos  9:          0.4121   -0.9111        0.0899        0.9960
pos 10:         -0.5440   -0.8391        0.0998        0.9950
pos 11:         -1.0000    0.0044        0.1098        0.9940
pos 12:         -0.5366    0.8439        0.1197        0.9928
pos 13:          0.4202    0.9074        0.1296        0.9916
pos 14:          0.9906    0.1367        0.1395        0.9902
pos 15:          0.6503   -0.7597        0.1494        0.9888
```

Look down the columns. Column 0 swings between −1 and 1 every few positions. Column 2 creeps up by about 0.01 per position. Row 0 is always `[0, 1, 0, 1]`, since $\sin 0 = 0$ and $\cos 0 = 1$. No two rows are equal, so each position has its own vector.

### One row by hand

Take $pos = 3$, the fourth row. A calculator in radian mode is enough.

- Column 0 is even, $2i = 0$, so $i = 0$. Divisor: $10000^{0/4} = 10000^0 = 1$. Angle: $3/1 = 3$ radians (171.89 degrees, a little less than half a turn). $\sin(3) \approx 0.141120$.
- Column 1 is odd, $2i + 1 = 1$, so $i = 0$ again. Same angle. $\cos(3) \approx -0.989992$.
- Column 2 is even, $2i = 2$, so $i = 1$. Divisor: $10000^{2/4} = 10000^{0.5} = \sqrt{10000} = 100$. Angle: $3/100 = 0.03$ radians. $\sin(0.03) \approx 0.029996$.
- Column 3 is odd, $2i + 1 = 3$, so $i = 1$. Same angle. $\cos(0.03) \approx 0.999550$.

For the small angle you do not even need the sine key. For small $x$, $\sin x \approx x - x^3/6$ and $\cos x \approx 1 - x^2/2$. With $x = 0.03$: $x^3 = 0.000027$, $x^3/6 = 0.0000045$, so $\sin(0.03) \approx 0.03 - 0.0000045 = 0.0299955$; $x^2 = 0.0009$, $x^2/2 = 0.00045$, so $\cos(0.03) \approx 1 - 0.00045 = 0.99955$.

<!-- part1:pe_by_hand -->
```python
import math, sys
sys.path.insert(0, "code")                      # run from the repository root
import torch
import torch.nn as nn
from transformer import (TransformerConfig, Transformer, Embeddings,
                         PositionalEncoding, count_parameters)
from transformer_lbl.common import tiny_config, tiny_model, tiny_batch
torch.set_printoptions(precision=4, sci_mode=False)

pos, D = 3, 4
pe = tiny_model().pos_enc.pe
for col in range(D):
    i = col // 2                                    # the pair index
    denom = 10000 ** (2 * i / D)
    angle = pos / denom
    fn = math.sin if col % 2 == 0 else math.cos
    print(f"column {col}: i = {i}, 10000^(2*{i}/4) = {denom:g}, angle = 3/{denom:g} = {angle:g} rad, "
          f"{fn.__name__}({angle:g}) ≈ {fn(angle):.6f} | pe[0, 3, {col}] ≈ {pe[0, pos, col].item():.6f}")
x = 0.03
print(f"calculator check of sin(0.03): x - x^3/6 = {x} - {x ** 3 / 6:.7f} = {x - x ** 3 / 6:.7f}")
print(f"calculator check of cos(0.03): 1 - x^2/2 = 1 - {x ** 2 / 2:.5f} = {1 - x ** 2 / 2:.5f}")
print("3 rad in degrees:", f"{math.degrees(3):.2f}")
angle32 = 3 * torch.exp(torch.tensor(2.0) * (-math.log(10000.0) / 4))  # scalar
print(f"table angle in float32: {angle32.item():.12f}")
print(f"math.sin(0.03): {math.sin(0.03):.12f}; stored in float32: "
      f"{torch.tensor(math.sin(0.03)).item():.12f}; table: {pe[0, 3, 2].item():.12f}")
```

Output **[run here]**:

```text
column 0: i = 0, 10000^(2*0/4) = 1, angle = 3/1 = 3 rad, sin(3) ≈ 0.141120 | pe[0, 3, 0] ≈ 0.141120
column 1: i = 0, 10000^(2*0/4) = 1, angle = 3/1 = 3 rad, cos(3) ≈ -0.989992 | pe[0, 3, 1] ≈ -0.989992
column 2: i = 1, 10000^(2*1/4) = 100, angle = 3/100 = 0.03 rad, sin(0.03) ≈ 0.029996 | pe[0, 3, 2] ≈ 0.029995
column 3: i = 1, 10000^(2*1/4) = 100, angle = 3/100 = 0.03 rad, cos(0.03) ≈ 0.999550 | pe[0, 3, 3] ≈ 0.999550
calculator check of sin(0.03): x - x^3/6 = 0.03 - 0.0000045 = 0.0299955
calculator check of cos(0.03): 1 - x^2/2 = 1 - 0.00045 = 0.99955
3 rad in degrees: 171.89
table angle in float32: 0.029999999329
math.sin(0.03): 0.029995500202; stored in float32: 0.029995501041; table: 0.029995499179
```

The hand calculation and row 3 agree within rounding error. The visible difference, 0.029996 against 0.029995 in column 2, comes from float32 rounding during the calculation, including the angle, rather than just storing the final sine. `math.sin(0.03)` is approximately 0.029995500202. Storing that result in float32 gives about 0.029995501041, while the table gives about 0.029995499179. The last two values lie on opposite sides of the six-decimal rounding boundary. The block prints the intermediate angle and all three results.

### Wavelengths: from 2π towards 10000·2π

Each column is a wave along the position axis. Its **wavelength** is the number of positions after which it repeats. A sine repeats when its angle grows by $2\pi$. The angle of pair $i$ is $pos / 10000^{2i/D}$, so it grows by $2\pi$ when $pos$ grows by

$$\lambda_i = 2\pi \cdot 10000^{2i/D}.$$

The paper: "The wavelengths form a geometric progression from $2\pi$ to $10000 \cdot 2\pi$." A **geometric progression** is a list in which each item is the previous one times a fixed ratio; here the ratio is $10000^{2/D}$.

<!-- part1:wavelengths -->
```python
import math, sys
sys.path.insert(0, "code")                      # run from the repository root
import torch
import torch.nn as nn
from transformer import (TransformerConfig, Transformer, Embeddings,
                         PositionalEncoding, count_parameters)
from transformer_lbl.common import tiny_config, tiny_model, tiny_batch
torch.set_printoptions(precision=4, sci_mode=False)

for D in (4, 512):
    lam = [2 * math.pi * 10000 ** (2 * i / D) for i in range(D // 2)]
    print(f"D = {D}: {D // 2} wavelengths; shortest {lam[0]:.4f}, longest {lam[-1]:.2f}, "
          f"ratio between neighbours {lam[1] / lam[0]:.6f}")
print(f"2*pi = {2 * math.pi:.4f} | 10000 * 2*pi = {10000 * 2 * math.pi:.2f}")
pe = PositionalEncoding(4, 0.0, max_len=700).pe[0]
print("column 0 at pos 0, 1, ..., 7:", [f"{v:.3f}" for v in pe[:8, 0].tolist()])
print("column 2 at pos 0, 157, 314, 471, 628:", [f"{pe[p, 2].item():.3f}" for p in (0, 157, 314, 471, 628)])
```

Output **[run here]**:

```text
D = 4: 2 wavelengths; shortest 6.2832, longest 628.32, ratio between neighbours 100.000000
D = 512: 256 wavelengths; shortest 6.2832, longest 60611.48, ratio between neighbours 1.036633
2*pi = 6.2832 | 10000 * 2*pi = 62831.85
column 0 at pos 0, 1, ..., 7: ['0.000', '0.841', '0.909', '0.141', '-0.757', '-0.959', '-0.279', '0.657']
column 2 at pos 0, 157, 314, 471, 628: ['0.000', '1.000', '0.002', '-1.000', '-0.003']
```

Tiny model: two wavelengths, 6.2832 positions and 628.32 positions. Column 0 nearly repeats after 6 positions (0.000 at position 0, −0.279 at position 6, since $2\pi$ is not a whole number). Column 2 needs 628 positions for one cycle: 0 at position 0, 1.000 at 157 (a quarter), back near 0 at 314, −1.000 at 471, near 0 at 628. Base model: 256 wavelengths, each 1.036633 times the previous.

One precise point. The longest wavelength in the base model is 60611.48, not $10000 \cdot 2\pi \approx 62831.85$. The last pair has $i = 255$, so its exponent is $2i/D = 510/512$, just short of 1. The paper's "to $10000 \cdot 2\pi$" is the limit that the progression approaches; the last column stops one ratio step before it ($62831.85 / 1.036633 \approx 60611.48$).

**How to think.** Read the table as a set of clock hands. The fast columns tell near positions apart: neighbours differ a lot. The slow columns tell far positions apart: they barely move from one position to the next and never repeat within a sentence. Together they give every position a distinct reading, like the second, minute and hour hands of a clock.

### PE(pos + k) is a linear function of PE(pos)

The paper's reason for choosing sinusoids: "we hypothesized it would allow the model to easily learn to attend by relative positions, since for any fixed offset k, $PE_{pos+k}$ can be represented as a linear function of $PE_{pos}$." A **linear function** of a vector is a multiplication by a fixed matrix. The claim: for each offset $k$ there is one matrix $M_k$, which does not depend on $pos$, with $PE_{pos+k} = M_k\, PE_{pos}$. Here is the derivation.

Work with one pair of columns. Write $\omega = 1/10000^{2i/D}$ for the pair's multiplier (the Greek letter omega; it is `div[i]`). The pair at position $pos$ is $(\sin(\omega\, pos),\ \cos(\omega\, pos))$. Abbreviate $a = \omega\, pos$ and $b = \omega\, k$. The pair at position $pos + k$ has angle $\omega (pos + k) = a + b$.

The **angle-addition formulas** from trigonometry are

$$\sin(a + b) = \sin a \cos b + \cos a \sin b, \qquad \cos(a + b) = \cos a \cos b - \sin a \sin b.$$

1. The new sine is $\sin(a+b) = (\cos b)\cdot \sin a + (\sin b)\cdot \cos a$.
2. The new cosine is $\cos(a+b) = (-\sin b)\cdot \sin a + (\cos b)\cdot \cos a$.
3. Both are sums of the *old* pair $(\sin a, \cos a)$ with coefficients that contain only $b$. Written as a matrix product:

$$\begin{pmatrix}\sin(a+b)\\ \cos(a+b)\end{pmatrix} = \begin{pmatrix}\cos b & \sin b\\ -\sin b & \cos b\end{pmatrix}\begin{pmatrix}\sin a\\ \cos a\end{pmatrix}.$$

4. The matrix contains $b = \omega k$ only. It does not contain $pos$. So one matrix works for every position.
5. This 2 × 2 matrix is a **rotation matrix**: it preserves length. In Cartesian coordinates $(x,y)=(\sin a,\cos a)$, it turns clockwise by $b$, or counterclockwise by $-b$. The sign comes from storing sine before cosine. For the whole vector, put one such 2 × 2 block per pair on the diagonal of a D × D matrix $M_k$ and zeros elsewhere.

The block builds $M_3$ for the tiny model (pair 0 turns clockwise by $3 \times 1 = 3$ radians, pair 1 by $3 \times 0.01 = 0.03$ radians) and tests it on every position.

**What the two matrix checks mean.** $M^\top$ (“M transpose”) exchanges rows and columns. The **identity matrix** $I$ has ones on its diagonal and zeros elsewhere, so $Iv=v$. A matrix is **orthogonal** if $M^\top M=I$. Then $\|Mv\|^2=v^\top M^\top Mv=v^\top v=\|v\|^2$: every vector keeps its length. The **determinant** is the signed factor by which a matrix changes area (or volume in more dimensions). For a 2 × 2 matrix with rows $(a,b)$ and $(c,d)$ it is $ad-bc$. Our block has determinant $\cos^2 b+\sin^2 b=1$. The positive sign preserves orientation; a reflection would have determinant −1. These are exact algebraic facts. `torch.allclose` and the printed determinant check their numerical counterparts within floating-point precision.

<!-- part1:rotation -->
```python
import math, sys
sys.path.insert(0, "code")                      # run from the repository root
import torch
import torch.nn as nn
from transformer import (TransformerConfig, Transformer, Embeddings,
                         PositionalEncoding, count_parameters)
from transformer_lbl.common import tiny_config, tiny_model, tiny_batch
torch.set_printoptions(precision=4, sci_mode=False)

pe = tiny_model().pos_enc.pe[0].double()            # (16, 4)
D, k = 4, 3
omega = [1 / 10000 ** (2 * i / D) for i in range(D // 2)]      # [1.0, 0.01]
M = torch.zeros(D, D, dtype=torch.float64)
for i, w in enumerate(omega):
    c, s = math.cos(k * w), math.sin(k * w)
    M[2 * i, 2 * i], M[2 * i, 2 * i + 1] = c, s
    M[2 * i + 1, 2 * i], M[2 * i + 1, 2 * i + 1] = -s, c
print("M for offset k = 3:")
print(M)
for pos in (0, 2, 9):
    print(f"pos {pos}: M @ PE({pos}) =", (M @ pe[pos]).float(), "| PE(", pos + k, ") =", pe[pos + k].float())
worst = max((M @ pe[p] - pe[p + k]).abs().max().item() for p in range(16 - k))
print(f"largest error over pos = 0..12: {worst:.2e}")
print("M^T M = identity:", torch.allclose(M.T @ M, torch.eye(D, dtype=torch.float64)),
      "| det M =", f"{torch.linalg.det(M).item():.6f}")
c, s = math.cos(3.0), math.sin(3.0)
a = 2.0                                             # the angle of PE(2) in columns 0, 1
print(f"by hand, column 0 of PE(5): sin(2)cos(3) + cos(2)sin(3) ≈ "
      f"{math.sin(a):.4f}*{c:.4f} + {math.cos(a):.4f}*{s:.4f} ≈ {math.sin(a) * c + math.cos(a) * s:.4f}"
      f" | sin(5) ≈ {math.sin(5.0):.4f}")
from decimal import Decimal
rounded = Decimal("0.9093") * Decimal("-0.9900") + Decimal("-0.4161") * Decimal("0.1411")
print("exact arithmetic on the displayed four-decimal terms:", rounded)
quarter_turn = torch.tensor([[0, 1], [-1, 0]])  # (2, 2), exact matrix for b = pi/2
print("b = pi/2: (1, 0) maps to", (quarter_turn @ torch.tensor([1, 0])).tolist())
```

Output **[run here]**:

```text
M for offset k = 3:
tensor([[-0.9900,  0.1411,  0.0000,  0.0000],
        [-0.1411, -0.9900,  0.0000,  0.0000],
        [ 0.0000,  0.0000,  0.9996,  0.0300],
        [ 0.0000,  0.0000, -0.0300,  0.9996]], dtype=torch.float64)
pos 0: M @ PE(0) = tensor([ 0.1411, -0.9900,  0.0300,  0.9996]) | PE( 3 ) = tensor([ 0.1411, -0.9900,  0.0300,  0.9996])
pos 2: M @ PE(2) = tensor([-0.9589,  0.2837,  0.0500,  0.9988]) | PE( 5 ) = tensor([-0.9589,  0.2837,  0.0500,  0.9988])
pos 9: M @ PE(9) = tensor([-0.5366,  0.8439,  0.1197,  0.9928]) | PE( 12 ) = tensor([-0.5366,  0.8439,  0.1197,  0.9928])
largest error over pos = 0..12: 4.11e-08
M^T M = identity: True | det M = 1.000000
by hand, column 0 of PE(5): sin(2)cos(3) + cos(2)sin(3) ≈ 0.9093*-0.9900 + -0.4161*0.1411 ≈ -0.9589 | sin(5) ≈ -0.9589
exact arithmetic on the displayed four-decimal terms: -0.95891871
b = pi/2: (1, 0) maps to [0, -1]
```

The same matrix maps PE(0) to PE(3), PE(2) to PE(5) and PE(9) to PE(12), within the table's rounding error. Over all thirteen positions for which $pos + 3$ is in the table, the largest error is 4.11e-08. The table was computed and stored in float32; converting it to float64 cannot recover those lost digits. The orthogonality check passes and the determinant prints as 1.000000. For the hand calculation, $\sin 2\cos 3+\cos 2\sin 3=\sin 5\approx-0.9589$. Substituting the displayed four-decimal terms gives $0.9093\times(-0.9900)+(-0.4161)\times0.1411=-0.95891871\approx-0.9589$. Round only the final result for a more accurate calculation. The quarter-turn check maps $(1,0)$ to $(0,-1)$, which confirms the clockwise direction.

**What this shows and what it does not.** The derivation proves the paper's algebraic statement; the finite numerical check supports the implementation on these positions. It does not show that a trained model uses the property; the paper itself says "hypothesized". The faster proof is in [Chapter 8](08_math_deep_dive.md) §8.7.

**Check yourself.** What is $M_0$, the matrix for offset 0? *($b = 0$ for every pair, $\cos 0 = 1$, $\sin 0 = 0$, so every block is the 2 × 2 identity and $M_0$ is the identity matrix: shifting by nothing changes nothing.)*

## L1.11 Storing and adding the table: lines 239 to 245

<!-- lbl:code/transformer.py:239-240 -->
```python
        # A buffer moves with .to(device) and is saved, but is not trained.
        self.register_buffer("pe", pe.unsqueeze(0))                     # (1, L, D)
```

**Say it aloud.** "Comment: a buffer moves with dot-to device and is saved, but is not trained. self dot register buffer, with the name p e in quotes, and p e unsqueezed at axis zero. Shape one by L by D."

**What each name holds.** `pe.unsqueeze(0)` inserts an axis of length 1 at the front: (16, 4) becomes (1, 16, 4). The new first axis is the batch axis, so that the table lines up with a batch of embeddings (B, S, D). After the line, `self.pe` is that (1, L, D) tensor.

**The mechanics: three kinds of tensor on a module.** A module can hold a tensor in three ways.

- A **parameter** (`nn.Parameter`): trained, saved, moved. **[from docs]** "Parameters are Tensor subclasses" that, assigned as module attributes, "are automatically added to the list of its parameters, and will appear e.g. in parameters() iterator" ([Parameter](https://docs.pytorch.org/docs/stable/generated/torch.nn.parameter.Parameter.html)).
- A **buffer** (`register_buffer`): not trained, saved, moved. **[from docs]** A buffer is not a parameter but "is part of the module's state", and "Buffers, by default, are persistent and will be saved alongside parameters." ([torch.nn.Module](https://docs.pytorch.org/docs/stable/generated/torch.nn.Module.html)).
- A plain attribute (`self.pe = pe`): not trained, **not** saved, **not** moved.

"Saved" means present in the **state dict**, the dictionary of names and tensors that `model.state_dict()` returns and that checkpoints store. "Moved" means converted by calls such as `.to(device)` (send to a GPU) or `.double()` (convert to float64). The block shows all three behaviours on a CPU, using `.double()` as the conversion.

<!-- part1:buffer_vs_parameter -->
```python
import math, sys
sys.path.insert(0, "code")                      # run from the repository root
import torch
import torch.nn as nn
from transformer import (TransformerConfig, Transformer, Embeddings,
                         PositionalEncoding, count_parameters)
from transformer_lbl.common import tiny_config, tiny_model, tiny_batch
torch.set_printoptions(precision=4, sci_mode=False)

pos_enc = tiny_model().pos_enc
print("parameters:", [n for n, _ in pos_enc.named_parameters()])
print("buffers   :", [(n, tuple(b.shape)) for n, b in pos_enc.named_buffers()])
print("state_dict:", [(k, tuple(v.shape)) for k, v in pos_enc.state_dict().items()])
print("pe.requires_grad:", pos_enc.pe.requires_grad, "| type:", type(pos_enc.pe).__name__)

model = tiny_model()
src, tgt_in, _ = tiny_batch()
model(src, tgt_in).sum().backward()
print("after backward: pe.grad is", model.pos_enc.pe.grad,
      "| embedding grad is None?", model.src_embed.lut.weight.grad is None)
print("'pos_enc.pe' in the model's state_dict:", "pos_enc.pe" in model.state_dict())

class PlainAttribute(nn.Module):                    # the mistake: no register_buffer
    def __init__(self):
        super().__init__()
        self.pe = torch.zeros(1, 16, 4)

class Registered(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("pe", torch.zeros(1, 16, 4))

for cls in (PlainAttribute, Registered):
    m = cls().double()                              # .double() converts what the module knows about
    print(f"{cls.__name__:<15} state_dict keys {list(m.state_dict())} | after .double(): {m.pe.dtype}")

class AsParameter(nn.Module):                       # the other mistake: a trainable table
    def __init__(self):
        super().__init__()
        self.pe = nn.Parameter(torch.zeros(1, 16, 4))
print("as nn.Parameter: counted as trainable numbers:", count_parameters(AsParameter()))
```

Output **[run here]**:

```text
parameters: []
buffers   : [('pe', (1, 16, 4))]
state_dict: [('pe', (1, 16, 4))]
pe.requires_grad: False | type: Tensor
after backward: pe.grad is None | embedding grad is None? False
'pos_enc.pe' in the model's state_dict: True
PlainAttribute  state_dict keys [] | after .double(): torch.float32
Registered      state_dict keys ['pe'] | after .double(): torch.float64
as nn.Parameter: counted as trainable numbers: 64
```

The positional encoding has no parameters and one buffer. The buffer is in the state dict, and in the whole model's state dict under the name `pos_enc.pe`. It has `requires_grad False`, and after a backward pass its `.grad` is `None` while the embedding matrix has a gradient: the table is saved but receives no gradient. The two small classes show the mistake of line 240's alternative: a plain attribute is missing from the state dict and stays float32 when the module is converted, so on a GPU it would be left behind on the CPU and line 243 would fail with a device mismatch **[expected]** (the GPU case was not run; this laptop has no GPU, and the `.double()` lines above show the same mechanism). The last line shows the other alternative: as an `nn.Parameter` the table would count as 64 trainable numbers. That is the *learned* positional embedding the paper tried in Table 3 row (E) and found "nearly identical" (§3.5).

<!-- lbl:code/transformer.py:241-243 -->
```python

    def forward(self, x):
        return self.dropout(x + self.pe[:, : x.size(1)])
```

**Say it aloud.** A blank line. "Define forward, taking self and x. Return self dot dropout of: x, plus, self dot p e, all of axis zero, and axis one from the start up to x dot size of one."

**What each name holds.** `x` is the output of `Embeddings`: shape (B, S, D), here (1, 4, 4), the scaled token vectors of §L1.7. `x.size(1)` is the length of axis 1, the sequence length S = 4. **[from docs]** `Tensor.size` "Returns the size of the self tensor"; with an axis number it returns that one length ([Tensor.size](https://docs.pytorch.org/docs/stable/generated/torch.Tensor.size.html)). `self.pe[:, : x.size(1)]` is a slice of the buffer: every index of axis 0 (there is one), indices 0 to S − 1 of axis 1, and, because nothing is written for axis 2, all of it. Shape (1, S, D) = (1, 4, 4): the first four rows of the table.

**The mathematics.** For sentence $b$, position $s$, column $j$:

$$\text{out}_{b,s,j} = x_{b,s,j} + PE_{s,j} \qquad (\text{then dropout}).$$

The position vector depends on $s$ only, not on which sentence $b$ or which token. Broadcasting does that: (B, S, D) plus (1, S, D) stretches the 1 to B, so every sentence in the batch receives the same table rows.

<!-- part1:pe_forward -->
```python
import math, sys
sys.path.insert(0, "code")                      # run from the repository root
import torch
import torch.nn as nn
from transformer import (TransformerConfig, Transformer, Embeddings,
                         PositionalEncoding, count_parameters)
from transformer_lbl.common import tiny_config, tiny_model, tiny_batch
torch.set_printoptions(precision=4, sci_mode=False)

model = tiny_model()
src, _, _ = tiny_batch()
x = model.src_embed(src).detach()                   # (B=1, S=4, D=4)
pe = model.pos_enc.pe                               # (1, L=16, D=4)
print("x.shape =", tuple(x.shape), "| x.size(1) =", x.size(1))
piece = pe[:, : x.size(1)]
print("pe[:, : x.size(1)].shape =", tuple(piece.shape))
out = model.pos_enc(x)
print("x:")
print(x[0])
print("pe[:, :4]:")
print(piece[0])
print("pos_enc(x):")
print(out[0])
w = model.src_embed.lut.weight.detach()[5, 0].item()
print(f"token id 5, column 0: {w:.12f}; doubled: {2*w:.12f}; rounded: {2*w:.4f}")
from decimal import Decimal
print("double the rounded display -0.0167:", 2 * Decimal("-0.0167"))
print(f"by hand, entry [0, 1, 0], rounded terms: {x[0, 1, 0]:.4f} + {piece[0, 1, 0]:.4f} ≈ "
      f"{float(x[0, 1, 0]) + float(piece[0, 1, 0]):.4f} | tensor: {out[0, 1, 0]:.4f}")
two = torch.cat([x, x * 0.0])                       # a batch of 2 sentences: (2, 4, 4)
out2 = model.pos_enc(two)
print("batch of 2:", tuple(two.shape), "+", tuple(piece.shape), "->", tuple(out2.shape))
print("second sentence is all zeros, so its output is the encoding itself:", torch.equal(out2[1], piece[0]))
try:
    model.pos_enc(torch.zeros(1, 17, 4))            # 17 positions, table has 16
except RuntimeError as e:
    print("RuntimeError:", e)
try:
    model.pos_enc.pe[: x.size(1)] + x               # forgot the first colon and comma: slices axis 0
except RuntimeError as e:
    print("pe[:4].shape =", tuple(model.pos_enc.pe[:4].shape), "-> RuntimeError:", e)
```

Output **[run here]**:

```text
x.shape = (1, 4, 4) | x.size(1) = 4
pe[:, : x.size(1)].shape = (1, 4, 4)
x:
tensor([[ 0.3810, -0.4551, -2.2455, -1.0412],
        [-0.0335, -1.4268,  0.2320, -1.7318],
        [-1.4583, -0.2817, -1.0300, -0.6884],
        [ 1.0520,  0.1184,  0.9319,  1.2465]])
pe[:, :4]:
tensor([[ 0.0000,  1.0000,  0.0000,  1.0000],
        [ 0.8415,  0.5403,  0.0100,  0.9999],
        [ 0.9093, -0.4161,  0.0200,  0.9998],
        [ 0.1411, -0.9900,  0.0300,  0.9996]])
pos_enc(x):
tensor([[ 0.3810,  0.5449, -2.2455, -0.0412],
        [ 0.8080, -0.8865,  0.2420, -0.7318],
        [-0.5490, -0.6978, -1.0100,  0.3114],
        [ 1.1932, -0.8716,  0.9619,  2.2461]])
token id 5, column 0: -0.016726238653; doubled: -0.033452477306; rounded: -0.0335
double the rounded display -0.0167: -0.0334
by hand, entry [0, 1, 0], rounded terms: -0.0335 + 0.8415 ≈ 0.8080 | tensor: 0.8080
batch of 2: (2, 4, 4) + (1, 4, 4) -> (2, 4, 4)
second sentence is all zeros, so its output is the encoding itself: True
RuntimeError: The size of tensor a (17) must match the size of tensor b (16) at non-singleton dimension 1
pe[:4].shape = (1, 16, 4) -> RuntimeError: The size of tensor a (16) must match the size of tensor b (4) at non-singleton dimension 1
```

By hand, entry [0, 1, 0] (sentence 0, position 1, column 0): token id 5 has stored embedding entry approximately −0.016726238653. Doubling it gives approximately −0.033452477306, which rounds to −0.0335. Doubling the already-rounded display −0.0167 instead gives −0.0334. Keep the stored precision until the end. The position part is $\sin(1)\approx0.8415$; adding the stored token and position values gives an entry that rounds to 0.8080. The rounded check −0.0335 + 0.8415 = 0.8080 agrees here. This (1, 4, 4) tensor is what the encoder of [part 4](00_transformer_line_by_line_4_feed_forward_residual_norm_encoder.md) receives. The batch-of-2 lines show the broadcast: (2, 4, 4) + (1, 4, 4) gives (2, 4, 4), and a sentence of zeros comes out as the table rows themselves.

**Why the slice is there.** The buffer has L = 16 rows and the sentence has S = 4. Without the slice, `x + self.pe` would try (1, 4, 4) + (1, 16, 4), and 4 against 16 on axis 1 cannot broadcast. The slice cuts the table to the sentence.

**Common mistakes on line 243.** Both are in the last two output lines. A sentence longer than the table (17 positions, table of 16) gives `The size of tensor a (17) must match the size of tensor b (16) at non-singleton dimension 1`: raise `max_len`. Writing `self.pe[: x.size(1)]` without the leading `:,` slices axis 0, the batch axis of length 1, and returns the whole (1, 16, 4) table; the addition then fails with 16 against 4.

**Dropout is applied to the sum.** §5.4: "we apply dropout to the sums of the embeddings and the positional encodings in both the encoder and decoder stacks." So `self.dropout(...)` wraps the whole sum: when an entry is dropped, its token part and its position part vanish together. In the tiny model $P_\text{drop} = 0$, so nothing is dropped. The block uses $p = 0.5$ to make the effect visible.

<!-- part1:dropout_demo -->
```python
import math, sys
sys.path.insert(0, "code")                      # run from the repository root
import torch
import torch.nn as nn
from transformer import (TransformerConfig, Transformer, Embeddings,
                         PositionalEncoding, count_parameters)
from transformer_lbl.common import tiny_config, tiny_model, tiny_batch
torch.set_printoptions(precision=4, sci_mode=False)

torch.manual_seed(0)
drop = nn.Dropout(0.5)
ones = torch.ones(8)
drop.train()
print("train, p = 0.5:", drop(ones).tolist())
drop.eval()
print("eval,  p = 0.5:", drop(ones).tolist())
print("tiny model's dropout:", tiny_model().pos_enc.dropout)

torch.manual_seed(0)
pos_enc = PositionalEncoding(4, 0.5, max_len=16)    # same table, but P_drop = 0.5
pos_enc.train()
x = tiny_model().src_embed(tiny_batch()[0]).detach()
full = (x + pos_enc.pe[:, :4])[0]
out = pos_enc(x)[0]
print("x + pe (no dropout):")
print(full)
print("PositionalEncoding(4, 0.5) in training mode:")
print(out)
print("each entry is 0 or 2 * (x + pe):", bool(((out == 0) | torch.isclose(out, 2 * full)).all()))
print("entries set to zero:", int((out == 0).sum()), "of", out.numel())
```

Output **[run here]**:

```text
train, p = 0.5: [0.0, 0.0, 2.0, 0.0, 0.0, 0.0, 2.0, 2.0]
eval,  p = 0.5: [1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0]
tiny model's dropout: Dropout(p=0.0, inplace=False)
x + pe (no dropout):
tensor([[ 0.3810,  0.5449, -2.2455, -0.0412],
        [ 0.8080, -0.8865,  0.2420, -0.7318],
        [-0.5490, -0.6978, -1.0100,  0.3114],
        [ 1.1932, -0.8716,  0.9619,  2.2461]])
PositionalEncoding(4, 0.5) in training mode:
tensor([[ 0.0000,  0.0000, -0.0000, -0.0825],
        [ 0.0000, -0.0000,  0.4841, -0.0000],
        [-0.0000, -1.3956, -0.0000,  0.0000],
        [ 2.3863, -0.0000,  1.9237,  0.0000]])
each entry is 0 or 2 * (x + pe): True
entries set to zero: 11 of 16
```

In training mode with $p = 0.5$, each of eight ones became 0 or 2: dropped, or kept and multiplied by $1/(1 - 0.5) = 2$. In evaluation mode nothing changes. On the real sum, 11 of 16 entries were set to zero and each survivor is twice the entry of `x + pe`. (Eleven of sixteen is one random draw; the expected number is eight.) The rescaling keeps the average size of the output the same in training as in evaluation.

**A common mistake.** Forgetting `model.eval()` before measuring or generating. The model then keeps dropping entries, and its outputs change from call to call. `tiny_model()` calls `.eval()` for you.

<!-- lbl:code/transformer.py:244-245 -->
```python


```

Two blank lines end the class. Lines 246 to 411 belong to parts 2, 5, 6 and 7.

**Check yourself.** The decoder input has T = 3. What is the shape of `self.pe[:, : x.size(1)]` in the decoder, and does the decoder's position 0 get the same vector as the encoder's position 0? *(Shape (1, 3, 4). Yes: line 274 builds one `PositionalEncoding`, and lines 301 and 304 use it for both stacks, so position 0 is `[0, 1, 0, 1]` in both.)*

## L1.12 What the position vectors buy: an ablation and an experiment

An **ablation** removes one part and measures what changes. Here the part is the positional table. The block encodes a four-token sentence and the same sentence shuffled. If the encoder ignores order, encoding the shuffled sentence gives the shuffled encoding of the original, and the difference is zero.

<!-- part1:no_position_ablation -->
```python
import math, sys
sys.path.insert(0, "code")                      # run from the repository root
import torch
import torch.nn as nn
from transformer import (TransformerConfig, Transformer, Embeddings,
                         PositionalEncoding, count_parameters)
from transformer_lbl.common import tiny_config, tiny_model, tiny_batch
torch.set_printoptions(precision=4, sci_mode=False)

model = tiny_model()
src = torch.tensor([[3, 5, 4, 6]])                  # no padding, so only order matters
perm = [2, 0, 3, 1]
mask = torch.ones(1, 1, 1, 4, dtype=torch.bool)
with torch.no_grad():
    with_pe = model.encode(src, mask)
    with_pe_perm = model.encode(src[:, perm], mask)
    saved = model.pos_enc.pe.clone()
    model.pos_enc.pe.zero_()                        # ablation: every position vector is zero
    no_pe = model.encode(src, mask)
    no_pe_perm = model.encode(src[:, perm], mask)
    model.pos_enc.pe.copy_(saved)
print("with positions:    max |encode(shuffled) - shuffled(encode)| =",
      f"{(with_pe_perm - with_pe[:, perm]).abs().max().item():.4f}")
print("without positions: max |encode(shuffled) - shuffled(encode)| =",
      f"{(no_pe_perm - no_pe[:, perm]).abs().max().item():.2e}")
```

Output **[run here]**:

```text
with positions:    max |encode(shuffled) - shuffled(encode)| = 1.7034
without positions: max |encode(shuffled) - shuffled(encode)| = 1.79e-07
```

With the table in place the difference is 1.7034: the encoder's output for a token depends on where the token stands. With the table set to zero the difference is 1.79e-07, which is float32 rounding: the encoder then treats a sentence as a bag of tokens. Lines 225 to 243 are the only place in the file where order enters the encoder. ([Chapter 7](07_transformer_architecture.md) runs the same test at more length in its 🧠 and 🔬 blocks, and Chapter 8 §8.6 proves it.)

### 🔬 Do: an experiment, end to end

**Research move: check a derived value against a measurement, with the sampling error stated in advance.** §L1.7 derived that the scaled embedding has variance exactly 1 *for the distribution*. A matrix is a finite sample, so its measured variance differs from 1 by a random amount. The experiment asks how large that amount is, and whether it shrinks the way theory says.

**Hypothesis.** After multiplication by $\sqrt{D}$, the sample variance of the embedding output is 1 within sampling error, at every size. **Prediction** (write yours in `work/day0/transformer_lbl/part1/log.md` before you run): for the tiny matrix (8 × 4 = 32 numbers), how far from 1 can one seed land? For 37,000 × 512 numbers?

**Design.** Variable: the matrix size, three settings (8 × 4; 1000 × 64; 37,000 × 512). Held fixed: the initialisation `nn.init.normal_(std=D ** -0.5)` and the `Embeddings.forward` of line 222. Control: the variance before scaling, which should be $1/D$. **Metric:** the sample variance of all output numbers. **Error bar and variance source:** five seeds (0 to 4) per size; report the mean, the range and the standard deviation over seeds. Theory for comparison: the sample variance of $n$ independent normal numbers with true variance 1 has standard deviation $\sqrt{2/(n-1)}$, which the last column prints. Say it: "the square root of two over n minus one". This is a standard result of statistics for normal samples (the sample variance, times $n-1$, follows a chi-squared distribution with $n-1$ degrees of freedom, whose variance is $2(n-1)$); it is quoted here, not derived. Read it as a rule of scale: four times as many numbers halve the spread. For $n = 32$ it gives $\sqrt{2/31} \approx 0.2540$.

```bash
mkdir -p work/day0/transformer_lbl/part1
OMP_NUM_THREADS=4 .venv/bin/python code/transformer_lbl/part1.py experiment | tee work/day0/transformer_lbl/part1/variance.txt
```

Reference output **[run here]** (x86 CPU, four threads, about two seconds; author copy in `runs/transformer_lbl_20261208/part1/experiment.txt`):

```text
     V     D seed  var before  var after  theory SD sqrt(2/(n-1))
     8     4    0    0.295508     1.1820                   0.2540
     8     4    1    0.300831     1.2033                   0.2540
     8     4    2    0.240871     0.9635                   0.2540
     8     4    3    0.222110     0.8884                   0.2540
     8     4    4    0.325085     1.3003                   0.2540
     8     4 mean 1.1075  range 0.8884 to 1.3003  SD over seeds 0.1737
  1000    64    0    0.015722     1.0062                   0.0056
  1000    64    1    0.015611     0.9991                   0.0056
  1000    64    2    0.015737     1.0072                   0.0056
  1000    64    3    0.015590     0.9977                   0.0056
  1000    64    4    0.015622     0.9998                   0.0056
  1000    64 mean 1.0020  range 0.9977 to 1.0072  SD over seeds 0.0044
 37000   512    0    0.001954     1.0004                   0.0003
 37000   512    1    0.001952     0.9996                   0.0003
 37000   512    2    0.001953     1.0001                   0.0003
 37000   512    3    0.001953     0.9998                   0.0003
 37000   512    4    0.001954     1.0002                   0.0003
 37000   512 mean 1.0000  range 0.9996 to 1.0004  SD over seeds 0.0003
```

Use a stated comparison rule before judging the output. Let $\sigma_s=\sqrt{2/(n-1)}$ be the theory SD for one seed's sample variance. The mean of five independent seeds has SD $\sigma_s/\sqrt5$: averaging divides the variance by five. Flag its mean if it lies outside $[1-3\sigma_s/\sqrt5,\ 1+3\sigma_s/\sqrt5]$. This is a three-SD diagnostic band for the mean, not a claim that every seed must fall inside it or an exact confidence level. A flag calls for investigation; one random sample cannot disprove the formula.

Fill this table from your own run: `size | mean variance after | range over seeds | SD over seeds | theory SD per seed | mean within its three-SD band?`. Compute the band from $n=VD$, using full precision; the theory column is rounded for display.

**Analysis questions.** Is every "var before" close to $1/D$ (0.25, 0.015625, 0.001953)? By what factor does the spread over seeds shrink from the first size to the third, and by what factor does theory say? Which single seed is furthest from 1, and is it surprising given the theory column?

**What would change your mind.** A mean outside that band, or a spread that does not shrink as the matrix grows, would make us inspect the computation and repeat the measurement with more seeds. Using standard deviation $D^{-1}$ and retaining the $\sqrt D$ multiplier gives variance $D(D^{-1})^2=1/D$. Keeping standard deviation $D^{-1/2}$ but omitting the multiplier also gives $1/D$. A variance of 0.5 or 2 instead follows from multiplying the intended standard deviation by $1/\sqrt2$ or $\sqrt2$, respectively. The block prints the consequences and the band's half-width at each experiment size:

<!-- part1:variance_rules -->
```python
import math, sys
sys.path.insert(0, "code")                      # run from the repository root
import torch
import torch.nn as nn
from transformer import (TransformerConfig, Transformer, Embeddings,
                         PositionalEncoding, count_parameters)
from transformer_lbl.common import tiny_config, tiny_model, tiny_batch
torch.set_printoptions(precision=4, sci_mode=False)

print("D | variance with std=D^-1 and scaling | variance with no scaling | mean band half-width")
for V, D in ((8, 4), (1000, 64), (37000, 512)):
    wrong_std = D * (D ** -1) ** 2
    no_scale = 1 / D
    sd_one = math.sqrt(2 / (V * D - 1))
    band = 3 * sd_one / math.sqrt(5)          # three SDs for the mean of five seeds
    print(f"{D} | {wrong_std:.9f} | {no_scale:.9f} | {band:.9f}")
for factor in (1 / math.sqrt(2), math.sqrt(2)):
    print(f"multiply intended std by {factor:.6f}: output variance ≈ {factor**2:.6f}")
```

Output **[run here]**:

```text
D | variance with std=D^-1 and scaling | variance with no scaling | mean band half-width
4 | 0.250000000 | 0.250000000 | 0.340777101
64 | 0.015625000 | 0.015625000 | 0.007500059
512 | 0.001953125 | 0.001953125 | 0.000435929
multiply intended std by 0.707107: output variance ≈ 0.500000
multiply intended std by 1.414214: output variance ≈ 2.000000
```

**What this does not show:** that unit variance helps training. It checks arithmetic and sampling, not learning.

---

## L1.13 Counting parameters: lines 412 to 414

<!-- lbl:code/transformer.py:412-414 -->
```python
def count_parameters(model):
    # .parameters() de-duplicates tied weights, so shared embeddings count once
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
```

**Say it aloud.** "Define count parameters, taking model. Comment: dot parameters de-duplicates tied weights, so shared embeddings count once. Return the sum of p dot num-el, for each p in model dot parameters, if p dot requires grad."

**What each name holds.** `model` is any `nn.Module`. `p` takes each parameter tensor in turn. `p.numel()` is the number of entries in that tensor: **[from docs]** `numel` "Returns the total number of elements in the input tensor." ([torch.numel](https://docs.pytorch.org/docs/stable/generated/torch.numel.html)). A (2, 3) tensor has 6. `p.requires_grad` is `True` when training will change the tensor. The function returns one Python integer: how many individual numbers the model learns. That count is what "a 65M model" refers to.

**The mechanics.** The expression inside `sum(...)` is a **generator expression**: **[from docs]** its syntax "is the same as for list comprehensions, except that they are enclosed in parentheses instead of brackets" ([Python reference, expressions](https://docs.python.org/3/reference/expressions.html)). It produces values one at a time: "for each `p`, if the condition holds, produce `p.numel()`". **[from docs]** `sum` "Sums start and the items of an iterable from left to right and returns the total." ([built-in functions](https://docs.python.org/3/library/functions.html#sum)). On three elements: `sum(n * n for n in [1, 2, 3] if n != 2)` is $1 + 9 = 10$; the 2 is filtered out.

**The mathematics.** With $\mathcal{P}$ the set of distinct trainable parameter tensors and $|p|$ the number of entries of $p$:

$$\text{count} = \sum_{p \in \mathcal{P}} |p|.$$

### The tiny model, counted by hand

You need four facts about the pieces; parts 3 to 5 teach each piece, and here only its size matters. A **linear layer** from $n$ inputs to $m$ outputs has a weight matrix of $m \times n$ numbers and a bias of $m$ numbers.

1. **The embedding matrix:** V × D = 8 × 4 = 32.
2. **One attention block** has four linear layers from D to D (named `w_q`, `w_k`, `w_v`, `w_o`): each is D × D + D = 16 + 4 = 20, so 4 × 20 = 80.
3. **One feed-forward block** has a layer from D to `d_ff` and one back: (4 × 8 + 8) + (8 × 4 + 4) = 40 + 36 = 76.
4. **One layer normalisation** has a weight and a bias of D numbers each: 2 × 4 = 8.

An encoder layer is one attention block, one feed-forward block and two normalisations: 80 + 76 + 2 × 8 = 172. A decoder layer is two attention blocks, one feed-forward block and three normalisations: 2 × 80 + 76 + 3 × 8 = 260. The tiny model has one of each. Total: 32 + 172 + 260 = 464.

<!-- part1:count_tiny -->
```python
import math, sys
sys.path.insert(0, "code")                      # run from the repository root
import torch
import torch.nn as nn
from transformer import (TransformerConfig, Transformer, Embeddings,
                         PositionalEncoding, count_parameters)
from transformer_lbl.common import tiny_config, tiny_model, tiny_batch
torch.set_printoptions(precision=4, sci_mode=False)

model = tiny_model()
groups = {}
for name, p in model.named_parameters():
    print(f"{name:<40}{str(tuple(p.shape)):<8}{p.numel():>4}")
    key = name.split(".")[0]
    groups[key] = groups.get(key, 0) + p.numel()
print("per top-level module:", groups)
print("sum of the groups:", sum(groups.values()), "| count_parameters(model):", count_parameters(model))
V, D, F_ = 8, 4, 8
emb = V * D
mha = 4 * (D * D + D)
ffn = (D * F_ + F_) + (F_ * D + D)
ln = 2 * D
enc = mha + ffn + 2 * ln
dec = 2 * mha + ffn + 3 * ln
print(f"by hand: embedding {V}*{D} = {emb}")
print(f"         one attention block 4*({D}*{D} + {D}) = {mha}")
print(f"         feed-forward ({D}*{F_} + {F_}) + ({F_}*{D} + {D}) = {ffn}")
print(f"         one LayerNorm 2*{D} = {ln}")
print(f"         encoder layer {mha} + {ffn} + 2*{ln} = {enc}")
print(f"         decoder layer 2*{mha} + {ffn} + 3*{ln} = {dec}")
print(f"         total {emb} + {enc} + {dec} = {emb + enc + dec}")
```

Output **[run here]**:

```text
src_embed.lut.weight                    (8, 4)    32
encoder.layers.0.self_attn.w_q.weight   (4, 4)    16
encoder.layers.0.self_attn.w_q.bias     (4,)       4
encoder.layers.0.self_attn.w_k.weight   (4, 4)    16
encoder.layers.0.self_attn.w_k.bias     (4,)       4
encoder.layers.0.self_attn.w_v.weight   (4, 4)    16
encoder.layers.0.self_attn.w_v.bias     (4,)       4
encoder.layers.0.self_attn.w_o.weight   (4, 4)    16
encoder.layers.0.self_attn.w_o.bias     (4,)       4
encoder.layers.0.ffn.w_1.weight         (8, 4)    32
encoder.layers.0.ffn.w_1.bias           (8,)       8
encoder.layers.0.ffn.w_2.weight         (4, 8)    32
encoder.layers.0.ffn.w_2.bias           (4,)       4
encoder.layers.0.sub1.norm.weight       (4,)       4
encoder.layers.0.sub1.norm.bias         (4,)       4
encoder.layers.0.sub2.norm.weight       (4,)       4
encoder.layers.0.sub2.norm.bias         (4,)       4
decoder.layers.0.self_attn.w_q.weight   (4, 4)    16
decoder.layers.0.self_attn.w_q.bias     (4,)       4
decoder.layers.0.self_attn.w_k.weight   (4, 4)    16
decoder.layers.0.self_attn.w_k.bias     (4,)       4
decoder.layers.0.self_attn.w_v.weight   (4, 4)    16
decoder.layers.0.self_attn.w_v.bias     (4,)       4
decoder.layers.0.self_attn.w_o.weight   (4, 4)    16
decoder.layers.0.self_attn.w_o.bias     (4,)       4
decoder.layers.0.cross_attn.w_q.weight  (4, 4)    16
decoder.layers.0.cross_attn.w_q.bias    (4,)       4
decoder.layers.0.cross_attn.w_k.weight  (4, 4)    16
decoder.layers.0.cross_attn.w_k.bias    (4,)       4
decoder.layers.0.cross_attn.w_v.weight  (4, 4)    16
decoder.layers.0.cross_attn.w_v.bias    (4,)       4
decoder.layers.0.cross_attn.w_o.weight  (4, 4)    16
decoder.layers.0.cross_attn.w_o.bias    (4,)       4
decoder.layers.0.ffn.w_1.weight         (8, 4)    32
decoder.layers.0.ffn.w_1.bias           (8,)       8
decoder.layers.0.ffn.w_2.weight         (4, 8)    32
decoder.layers.0.ffn.w_2.bias           (4,)       4
decoder.layers.0.sub1.norm.weight       (4,)       4
decoder.layers.0.sub1.norm.bias         (4,)       4
decoder.layers.0.sub2.norm.weight       (4,)       4
decoder.layers.0.sub2.norm.bias         (4,)       4
decoder.layers.0.sub3.norm.weight       (4,)       4
decoder.layers.0.sub3.norm.bias         (4,)       4
per top-level module: {'src_embed': 32, 'encoder': 172, 'decoder': 260}
sum of the groups: 464 | count_parameters(model): 464
by hand: embedding 8*4 = 32
         one attention block 4*(4*4 + 4) = 80
         feed-forward (4*8 + 8) + (8*4 + 4) = 76
         one LayerNorm 2*4 = 8
         encoder layer 80 + 76 + 2*8 = 172
         decoder layer 2*80 + 76 + 3*8 = 260
         total 32 + 172 + 260 = 464
```

The listing has 43 tensors. Their sizes add up to 464 per group and in total, `count_parameters` returns 464, and the hand count is 464. Three things are *absent* from the listing, and each teaches something: there is no `tgt_embed.lut.weight`, no `generator.weight`, and no `pos_enc.pe`.

### Tied weights are counted once

<!-- part1:tied_once -->
```python
import math, sys
sys.path.insert(0, "code")                      # run from the repository root
import torch
import torch.nn as nn
from transformer import (TransformerConfig, Transformer, Embeddings,
                         PositionalEncoding, count_parameters)
from transformer_lbl.common import tiny_config, tiny_model, tiny_batch
torch.set_printoptions(precision=4, sci_mode=False)

model = tiny_model()
a, b, c = model.src_embed.lut.weight, model.tgt_embed.lut.weight, model.generator.weight
print("tgt_embed weight is src_embed weight:", b is a, "| generator weight is src_embed weight:", c is a)
naive = sum(p.numel() for m in (model.src_embed, model.tgt_embed, model.generator) for p in m.parameters())
print("adding the three modules separately:", naive, "| each is", a.numel())
print("times the matrix appears in model.parameters():", sum(p is a for p in model.parameters()))
print("names seen by named_parameters():", [n for n, p in model.named_parameters() if p is a])
print("tied  :", count_parameters(model))
from dataclasses import replace
torch.manual_seed(0)
untied = Transformer(replace(tiny_config(), share_embeddings=False))
print("untied:", count_parameters(untied), "= 464 + 2*32")
print("buffer pe has", model.pos_enc.pe.numel(), "numbers; in parameters():",
      any(p is model.pos_enc.pe for p in model.parameters()))
a.requires_grad_(False)                             # freeze the embedding matrix
print("after freezing the embedding matrix:", count_parameters(model), "= 464 - 32")
print("sum(n * n for n in [1, 2, 3] if n != 2) ->", sum(n * n for n in [1, 2, 3] if n != 2))
print("the count is an", type(count_parameters(model)).__name__,
      "| a (2, 3) tensor has numel", torch.zeros(2, 3).numel())
```

Output **[run here]**:

```text
tgt_embed weight is src_embed weight: True | generator weight is src_embed weight: True
adding the three modules separately: 96 | each is 32
times the matrix appears in model.parameters(): 1
names seen by named_parameters(): ['src_embed.lut.weight']
tied  : 464
untied: 528 = 464 + 2*32
buffer pe has 64 numbers; in parameters(): False
after freezing the embedding matrix: 432 = 464 - 32
sum(n * n for n in [1, 2, 3] if n != 2) -> 10
the count is an int | a (2, 3) tensor has numel 6
```

`is` asks whether two names refer to the same object in memory. Lines 286 and 287 of the file made the target embedding and the output layer point at the source embedding's matrix, so all three `is` tests are `True`. Add the three modules one by one and you count 96, the same 32 numbers three times. `model.parameters()` yields each distinct tensor once, under the first name it meets (`src_embed.lut.weight`), so the count is 464. Switch sharing off and the model has three separate matrices: 464 + 2 × 32 = 528.

The buffer `pe` holds 64 numbers and is not in `parameters()`: it is not learned, so it is not counted. And the filter `if p.requires_grad` does real work: after the embedding matrix is frozen with `requires_grad_(False)`, the count drops to 432. The function counts *trainable* numbers.

**Why the function is there.** It is the check that an implementation has the size the paper reports. Lines 420 and 423 use it for that.

**A common mistake.** Summing over `model.modules()` or over the three embedding attributes by hand, which counts shared matrices more than once (96 instead of 32 here; in the base model the error would be 2 × 18,944,000 = 37,888,000). Another: forgetting the brackets in `p.numel()`. `p.numel` without `()` is the method itself, not a number, and `sum` stops with `TypeError: unsupported operand type(s) for +: 'int' and 'builtin_function_or_method'`.

**Check yourself.** A tiny model with `n_layers=2` and everything else unchanged has how many parameters? *(32 + 2 × 172 + 2 × 260 = 32 + 344 + 520 = 896. The embedding does not repeat; the layers do.)*

## L1.14 The base model: 63,082,496, and the paper's "65M"

The same four facts with the base numbers, V = 37,000, D = 512, `d_ff` = 2048, N = 6. The block prints the arithmetic and then builds the real model.

<!-- part1:count_base_formula -->
```python
import math, sys
sys.path.insert(0, "code")                      # run from the repository root
import torch
import torch.nn as nn
from transformer import (TransformerConfig, Transformer, Embeddings,
                         PositionalEncoding, count_parameters)
from transformer_lbl.common import tiny_config, tiny_model, tiny_batch
torch.set_printoptions(precision=4, sci_mode=False)

for label, V, D, F_, N in (("base", 37000, 512, 2048, 6), ("big", 37000, 1024, 4096, 6)):
    emb = V * D
    mha = 4 * (D * D + D)
    ffn = (D * F_ + F_) + (F_ * D + D)
    ln = 2 * D
    enc = mha + ffn + 2 * ln
    dec = 2 * mha + ffn + 3 * ln
    total = emb + N * enc + N * dec
    print(f"{label}: V = {V:,}, D = {D:,}, d_ff = {F_:,}, N = {N}")
    print(f"  embedding (shared three ways)   {V:,} * {D:,} = {emb:,}")
    print(f"  one attention block             4 * ({D:,}*{D:,} + {D:,}) = {mha:,}")
    print(f"  one feed-forward block          ({D:,}*{F_:,} + {F_:,}) + ({F_:,}*{D:,} + {D:,}) = {ffn:,}")
    print(f"  one LayerNorm                   2 * {D:,} = {ln:,}")
    print(f"  one encoder layer               {mha:,} + {ffn:,} + 2*{ln:,} = {enc:,}")
    print(f"  one decoder layer               2*{mha:,} + {ffn:,} + 3*{ln:,} = {dec:,}")
    print(f"  total  {emb:,} + {N}*{enc:,} + {N}*{dec:,} = {total:,}")
model = Transformer(TransformerConfig())
n = count_parameters(model)
print(f"count_parameters(Transformer(TransformerConfig())) = {n:,}")
print(f"n / 1e6 = {n / 1e6} -> formatted with :.1f -> {n / 1e6:.1f}")
print(f"paper's Table 3 says 65 (x10^6): difference 65,000,000 - {n:,} = {65_000_000 - n:,}")
```

Output **[run here]**:

```text
base: V = 37,000, D = 512, d_ff = 2,048, N = 6
  embedding (shared three ways)   37,000 * 512 = 18,944,000
  one attention block             4 * (512*512 + 512) = 1,050,624
  one feed-forward block          (512*2,048 + 2,048) + (2,048*512 + 512) = 2,099,712
  one LayerNorm                   2 * 512 = 1,024
  one encoder layer               1,050,624 + 2,099,712 + 2*1,024 = 3,152,384
  one decoder layer               2*1,050,624 + 2,099,712 + 3*1,024 = 4,204,032
  total  18,944,000 + 6*3,152,384 + 6*4,204,032 = 63,082,496
big: V = 37,000, D = 1,024, d_ff = 4,096, N = 6
  embedding (shared three ways)   37,000 * 1,024 = 37,888,000
  one attention block             4 * (1,024*1,024 + 1,024) = 4,198,400
  one feed-forward block          (1,024*4,096 + 4,096) + (4,096*1,024 + 1,024) = 8,393,728
  one LayerNorm                   2 * 1,024 = 2,048
  one encoder layer               4,198,400 + 8,393,728 + 2*2,048 = 12,596,224
  one decoder layer               2*4,198,400 + 8,393,728 + 3*2,048 = 16,796,672
  total  37,888,000 + 6*12,596,224 + 6*16,796,672 = 214,245,376
count_parameters(Transformer(TransformerConfig())) = 63,082,496
n / 1e6 = 63.082496 -> formatted with :.1f -> 63.1
paper's Table 3 says 65 (x10^6): difference 65,000,000 - 63,082,496 = 1,917,504
```

Follow the base arithmetic once by hand. Embedding: 37,000 × 512 = 18,944,000. Attention block: 512 × 512 = 262,144; plus 512 is 262,656; times 4 is 1,050,624. Feed-forward block: 512 × 2,048 = 1,048,576; the first layer is 1,048,576 + 2,048 = 1,050,624 and the second is 1,048,576 + 512 = 1,049,088; together 2,099,712. Normalisation: 1,024. Encoder layer: 1,050,624 + 2,099,712 + 2,048 = 3,152,384; six of them, 18,914,304. Decoder layer: 2,101,248 + 2,099,712 + 3,072 = 4,204,032; six of them, 25,224,192. Total: 18,944,000 + 18,914,304 + 25,224,192 = **63,082,496**. The built model reports the same number.

**The discrepancy with the paper.** Table 3 gives the base model's size as 65 (×10⁶). This implementation, with the architecture as the paper describes it and a tied vocabulary of exactly 37,000, counts 63,082,496: 1,917,504 fewer. The big model goes the other way: 214,245,376 here against the paper's 213. [Chapter 21](21_the_annotated_paper.md) §21.12 records the state of this question, and this lesson follows it: the gap in the base row is usually attributed to the vocabulary being "about 37000" (§5.1), but a larger vocabulary raises the big model's count too and moves it further from 213, so one vocabulary change does not reconcile both rows. The exact cause is **unresolved** (unverified: no original configuration or parameter inventory is available to check). Treat "65M" and "213M" as rounded reports, and 63,082,496 as the exact count of *this* implementation, which `code/test_transformer.py::test_parameter_counts` asserts.

**How to think.** When your count and a paper's differ, write three things apart: the exact number you computed and its assumptions; the rounded number the paper reports; the explanation, marked as verified or not. Do not tune an assumption until the numbers match and then call it the cause.

## L1.15 The `__main__` block: lines 415 to 427

<!-- lbl:code/transformer.py:415-417 -->
```python


if __name__ == "__main__":
```

**Say it aloud.** Two blank lines. "If dunder name equals the string dunder main." ("Dunder" is short for "double underscore".)

**The mechanics.** Every Python file has a variable `__name__`. **[from docs]** "if the module is executed in the top-level code environment, its `__name__` is set to the string `'__main__'`" ([`__main__`](https://docs.python.org/3/library/__main__.html)). When another file imports it, `__name__` is the module's own name instead. So the indented lines below run when you type `python code/transformer.py` and do not run on `import transformer`.

<!-- part1:main_guard_demo -->
```python
import math, sys
sys.path.insert(0, "code")                      # run from the repository root
import torch
import torch.nn as nn
from transformer import (TransformerConfig, Transformer, Embeddings,
                         PositionalEncoding, count_parameters)
from transformer_lbl.common import tiny_config, tiny_model, tiny_batch
torch.set_printoptions(precision=4, sci_mode=False)

import transformer
print("imported: transformer.__name__ =", repr(transformer.__name__), "(nothing was printed by the import)")
import subprocess
probe = "import transformer, __main__; print(__name__, transformer.__name__)"
r = subprocess.run([sys.executable, "-c", probe], capture_output=True, text=True, cwd="code")
print("in a script: __name__ and transformer.__name__ ->", r.stdout.strip())
```

Output **[run here]**:

```text
imported: transformer.__name__ = 'transformer' (nothing was printed by the import)
in a script: __name__ and transformer.__name__ -> __main__ transformer
```

**Why the line is there.** Every other script in the repository imports this file. Without the guard, each import would build two large models and print three lines. The common mistake is the reverse: putting a demonstration at the top level of a module with no guard, so that importing it starts work nobody asked for.

<!-- lbl:code/transformer.py:418-419 -->
```python
    cfg = TransformerConfig()
    model = Transformer(cfg)
```

**Say it aloud.** "c f g is a TransformerConfig with all defaults. model is a Transformer built from c f g."

**What each name holds.** `cfg` is the base configuration of §L1.2: every field at its default. `model` is the full base model: 63,082,496 random numbers, about 252 MB as float32 (4 bytes each). Building it runs every `__init__` in the file, including the two you studied here: two `Embeddings` (lines 272 and 273) and one `PositionalEncoding` (line 274).

<!-- lbl:code/transformer.py:420-421 -->
```python
    print(f"Transformer (base): {count_parameters(model) / 1e6:.1f}M parameters "
          "(paper, Table 3: 65M)")
```

**Say it aloud.** "Print the f-string: Transformer base, colon, then count parameters of model divided by one e six, formatted with one decimal, then capital M parameters; joined with the plain string: paper, Table 3, 65 M."

**The mechanics.** **[from docs]** "A formatted string literal or f-string is a string literal that is prefixed with 'f' or 'F'." ([lexical analysis](https://docs.python.org/3/reference/lexical_analysis.html)). Inside it, braces hold an expression that Python evaluates and inserts. After a colon comes a format: `.1f` is **[from docs]** "Fixed-point notation" with the precision giving "how many digits should be displayed after the decimal point" ([format specification](https://docs.python.org/3/library/string.html#formatspec)). `1e6` is the float 1,000,000. Two string literals next to each other, as on these two lines, are joined into one string; that is how the statement is split across lines.

**The arithmetic.** 63,082,496 / 1,000,000 = 63.082496; rounded to one decimal, 63.1; the letter M is typed after the closing brace. The "65M" is not computed: it is typed into the string as the paper's figure, for comparison.

<!-- part1:fstring_demo -->
```python
import math, sys
sys.path.insert(0, "code")                      # run from the repository root
import torch
import torch.nn as nn
from transformer import (TransformerConfig, Transformer, Embeddings,
                         PositionalEncoding, count_parameters)
from transformer_lbl.common import tiny_config, tiny_model, tiny_batch
torch.set_printoptions(precision=4, sci_mode=False)

n = 63082496
print(n / 1e6)
print(f"{n / 1e6:.1f}")
print(f"{n / 1e6:.3f}", "|", f"{n:,}", "|", f"{0.05:.1f}")
s = (f"Transformer (base): {n / 1e6:.1f}M parameters "
     "(paper, Table 3: 65M)")
print(s)
print("two adjacent string literals join:", "ab" "cd")
shape = torch.zeros(2, 7, 5).shape
print(shape, "->", tuple(shape))
print("several arguments to print are separated by one space:", 1, "=", 1)
```

Output **[run here]**:

```text
63.082496
63.1
63.082 | 63,082,496 | 0.1
Transformer (base): 63.1M parameters (paper, Table 3: 65M)
two adjacent string literals join: abcd
torch.Size([2, 7, 5]) -> (2, 7, 5)
several arguments to print are separated by one space: 1 = 1
```

**A common mistake.** Leaving out the `f`. Then nothing is evaluated, and the output contains the braces and the code as plain text. Another: reading 63.1 as "the model has 63.1 million and the paper is wrong". The format rounds: 63.1 stands for 63,082,496, which is 17,504 below 63,100,000. The printed digit says nothing about the gap of 1,917,504 to the paper's 65M; §L1.14 says what is known about that difference.

<!-- lbl:code/transformer.py:422-424 -->
```python
    big = Transformer(TransformerConfig.big())
    print(f"Transformer (big):  {count_parameters(big) / 1e6:.1f}M parameters "
          "(paper, Table 3: 213M)")
```

**Say it aloud.** "big is a Transformer built from TransformerConfig dot big. Print the f-string: Transformer big, count parameters of big divided by one e six with one decimal, M parameters; paper, Table 3, 213 M."

**What each name holds.** `TransformerConfig.big()` is the class method of §L1.3. `big` is the big model: 214,245,376 parameters, printed as 214.2. The two spaces after `(big):` line the numbers up under the base line.

<!-- lbl:code/transformer.py:425-426 -->
```python
    src = torch.randint(1, cfg.src_vocab, (2, 10))
    tgt = torch.randint(1, cfg.tgt_vocab, (2, 7))
```

**Say it aloud.** "s r c is torch rand-int from one up to c f g dot source vocab, with shape two by ten. t g t is torch rand-int from one up to c f g dot target vocab, with shape two by seven."

**What each name holds.** **[from docs]** `torch.randint` "Returns a tensor filled with random integers generated uniformly between low (inclusive) and high (exclusive)." ([torch.randint](https://docs.pytorch.org/docs/stable/generated/torch.randint.html)). `src` is a batch of B = 2 made-up source sentences of S = 10 token ids each; `tgt` is B = 2 target sentences of T = 7. The ids run from 1 to 36,999. The lower bound is 1, not 0, on purpose: 0 is `pad_idx`, and the smoke test should not contain padding by accident. The upper bound is exclusive, so the largest id is V − 1, the last valid row. The shape is one argument, the tuple `(2, 10)`.

The block runs the same two lines with the tiny vocabulary, where you can read every id.

<!-- part1:randint_demo -->
```python
import math, sys
sys.path.insert(0, "code")                      # run from the repository root
import torch
import torch.nn as nn
from transformer import (TransformerConfig, Transformer, Embeddings,
                         PositionalEncoding, count_parameters)
from transformer_lbl.common import tiny_config, tiny_model, tiny_batch
torch.set_printoptions(precision=4, sci_mode=False)

torch.manual_seed(0)
cfg = tiny_config()
src = torch.randint(1, cfg.src_vocab, (2, 10))      # line 425 with the tiny vocabulary
tgt = torch.randint(1, cfg.tgt_vocab, (2, 7))
print("src:", tuple(src.shape), src.dtype)
print(src)
print("smallest id", int(src.min()), "| largest id", int(src.max()), "| any pad (0)?", bool((src == 0).any()))
model = tiny_model()
logits = model(src, tgt)
print("logits shape:", tuple(logits.shape), "= (batch, tgt_len, vocab)")
try:
    torch.randint(1, 8, 2, 10)
except TypeError as e:
    print("TypeError:", str(e).splitlines()[0])
```

Output **[run here]**:

```text
src: (2, 10) torch.int64
tensor([[5, 4, 1, 3, 2, 3, 7, 4, 5, 6],
        [3, 1, 2, 6, 3, 5, 5, 3, 5, 3]])
smallest id 1 | largest id 7 | any pad (0)? False
logits shape: (2, 7, 8) = (batch, tgt_len, vocab)
TypeError: randint() received an invalid combination of arguments - got (int, int, int, int), but expected one of:
```

The last line is the common mistake: writing the shape as two separate numbers, `torch.randint(1, 8, 2, 10)`, instead of one tuple.

<!-- lbl:code/transformer.py:427-427 -->
```python
    print("logits shape:", tuple(model(src, tgt).shape), "= (batch, tgt_len, vocab)")
```

**Say it aloud.** "Print the text logits shape, then the tuple of the shape of model called on s r c and t g t, then the text equals batch, target len, vocab."

**What each name holds.** `model(src, tgt)` runs the model's `forward` (line 306) once. The result is the **logits**: one raw score per vocabulary entry, for every target position of every sentence. Its shape is (B, T, V) = (2, 7, 37000). `.shape` is a `torch.Size`; `tuple(...)` turns it into a plain tuple so that it prints as `(2, 7, 37000)`. `print` with several arguments writes them separated by single spaces.

**Why the line is there.** It is a **smoke test**: the cheapest check that the model runs end to end and returns the shape the comment promises. It does not test that the numbers are right.

Now run the block for real. The Python block starts the file as a script, the way `python code/transformer.py` does, and prints what it printed.

<!-- part1:main_block -->
```python
import math, sys
sys.path.insert(0, "code")                      # run from the repository root
import torch
import torch.nn as nn
from transformer import (TransformerConfig, Transformer, Embeddings,
                         PositionalEncoding, count_parameters)
from transformer_lbl.common import tiny_config, tiny_model, tiny_batch
torch.set_printoptions(precision=4, sci_mode=False)

import subprocess
result = subprocess.run([sys.executable, "code/transformer.py"], capture_output=True, text=True)
print(result.stdout, end="")
print("exit status:", result.returncode)
```

Output **[run here]**:

```text
Transformer (base): 63.1M parameters (paper, Table 3: 65M)
Transformer (big):  214.2M parameters (paper, Table 3: 213M)
logits shape: (2, 7, 37000) = (batch, tgt_len, vocab)
exit status: 0
```

Three lines, each now readable: 63.1 is 63,082,496 / 10⁶ rounded to one decimal; 214.2 is 214,245,376 / 10⁶ rounded the same way; (2, 7, 37000) is (B, T, V). The file has no line 428; line 427 is its last.

**Check yourself.** Why does the last line not change from run to run although `torch.randint` is not seeded? *(The token ids differ on each run, and so do the logits, but the line prints only the shape, which depends on B, T and V.)*

---

### 🛠 Build: the artefact

Build your own positional table **without** `torch.sin` on a whole tensor: plain Python loops and `math.sin`, `math.cos`, one entry at a time, straight from the §3.5 formula. Use `d_model = 6` and `max_len = 10`. These are not the tiny model's sizes, so no table in this lesson can be copied; with D = 6 the three divisors are $10000^{0/6}$, $10000^{2/6}$ and $10000^{4/6}$. Save the script as `work/day0/transformer_lbl/part1/my_pe.py` and make it write the table, 10 lines of 6 numbers separated by spaces, to `work/day0/transformer_lbl/part1/my_pe.txt`. Add one line to `work/day0/transformer_lbl/part1/README.md` saying what the file is. It must be your own computation; the author keeps no reference copy of this table under `runs/`.

**Done when** this prints `ok`. It fails on a fresh clone because the file does not exist. The checker accepts only a 10 × 6 table of finite numbers whose largest absolute difference from the reference table, after float32 conversion, is at most 0.0005. `nan` (“not a number”) and infinities fail:

```bash
test -f work/day0/transformer_lbl/part1/my_pe.py && OMP_NUM_THREADS=4 .venv/bin/python code/transformer_lbl/part1.py check-pe work/day0/transformer_lbl/part1/my_pe.txt
```

### 🗣 Speak: explain it out loud

Record a 2-minute explanation with this skeleton. **Claim:** "The model's input is the token's table row times $\sqrt{d_\text{model}}$, plus a fixed row of sines and cosines for its position." **Why:** the lookup carries which token, the sinusoid carries where, and the scaling keeps the first from being small next to the second. **Evidence:** your own numbers: the two length ratios of §L1.7 for D = 512, and the ablation of §L1.12 (difference with and without the table). **Caveat:** the paper states the scaling without a reason, and the "attend by relative positions" property is a hypothesis in the paper.

**Whiteboard, from memory:** write the two lines of the §3.5 formula; derive $1/10000^{2i/D} = \exp(2i \cdot (-\ln 10000)/D)$ in five steps; derive the 2 × 2 rotation matrix from the angle-addition formulas. Repeat tomorrow and in a week.

**Speak the code.** Read lines 232 to 243 aloud from the file with the "Say it aloud" wording, then say the shape after each line: (L, 1); (D/2,); (L, D); (L, D); (1, L, D); (B, S, D).

**Write your own 150-word abstract** in `work/day0/transformer_lbl/part1/abstract.md` about one *measured* result of this lesson, in paper voice with the claim and its hedge. A model for the structure: "We measured the sample variance of token embeddings in a reference Transformer implementation, initialised with standard deviation $d^{-1/2}$ and multiplied by $\sqrt{d}$. Over five seeds at 37,000 × 512, the scaled variance was 1.0000 with a range of 0.9996 to 1.0004 …". Use your own numbers.

**The senior-researcher follow-up question:** "You showed the scaled token vector is about 1.4 times as long as the position vector. Does that prove the scaling matters for translation quality?" *No. It is a measurement of sizes at initialisation. The test of the claim is a training run with and without the scaling, several seeds each, compared on held-out loss; the embedding matrix also changes during training, so the initial ratio need not persist.* A second push-back: "Why sinusoids instead of a learned table?" *The paper's Table 3 row (E) found "nearly identical" results; it chose sinusoids because they "may allow the model to extrapolate to sequence lengths longer than the ones encountered during training" (§3.5), a hope it did not test in that table.*

### 📓 Act: the researcher's log

Use [the research-log template](../code/research/research_log_template.md) in `work/day0/transformer_lbl/part1/log.md`: date; question (how do a symbol and its place become one vector?); your 🧠 prediction, written before §L1.7; the result (your two ratios and your `variance.txt` table); the surprise; the next step.

**Score the prediction.** Write one word after `Prediction score:`. **hit** if you predicted that the unscaled token vector is much shorter than the position vector (within a factor of two of one sixteenth) and that scaling reverses the order; **near** if you had the direction right and no ratio; **miss** if you expected them to be about equal or the token vector to be longer. Add one sentence on what you did not account for: usually that a vector of 512 small entries has length near 1, while 256 sine-cosine pairs have length exactly 16.

Open questions this lesson leaves (real ones):

- Does a trained model use the rotation property to attend by relative position? Later designs build the rotation into attention itself ([Chapter 17](17_linear_algebra_deeper.md) proves it for RoPE; Chapter 12 places it in the modern recipe).
- Why does the paper's Table 3 say 65M? ([Chapter 21](21_the_annotated_paper.md) §21.12; unresolved.)
- What does tying the input and output matrices constrain? ([Press and Wolf explainer](../paper/explainers/press_wolf_weight_tying_1608.05859.md).)
- In this file a padding token embeds to a non-zero vector and its row receives gradient through the tied output layer (§L1.8). Does that change anything measurable in training? Design the two-arm run before you guess.

**Submit for critique.** Paste your log entry, your abstract and `variance.txt` into Claude or Codex with [the fixed prompt](../code/research/critique_prompt.md) and [the rubric](../code/research/rubric.md); keep the critique and a three-line response (agree / disagree with evidence / next step) in `work/day0/transformer_lbl/part1/log.md`.

## ✅ Check yourself

1. Say line 222 aloud and give the shape before and after. *("Return self dot l u t of x, times the square root of self dot d model." Ids of shape (B, S) go in; vectors of shape (B, S, D) come out; the scaling does not change the shape.)*
2. In the tiny model, what does `Embeddings.forward` return for the single id 6, column 3? *(Row 6, column 3 rounds to −0.7009; doubling the stored entry rounds to −1.4018.)*
3. Compute the positional row for $pos = 1$ in the tiny model. *($(\sin 1, \cos 1, \sin 0.01, \cos 0.01) \approx (0.8415, 0.5403, 0.0100, 0.9999)$, row 1 of the table.)*
4. Why does `div` have D/2 entries and not D? *(Each divisor serves a pair of columns: one sine and one cosine of the same angle.)*
5. `pos` has shape (16, 1) and `div` has shape (2,). Give the shape of `pos * div` and the value at row 5, column 1. *((16, 2); $5 \times 0.01 = 0.05$.)*
6. What three properties does a buffer have, and which one separates it from a parameter? *(It is saved in the state dict, it moves with the module, and it is not trained. The last one separates it from a parameter.)*
7. A model has an 8 × 4 embedding shared three ways and nothing else. What does `count_parameters` return, and what would a per-module sum give? *(32; 96.)*
8. The paper says the wavelengths run "to 10000 · 2π". What is the longest wavelength the base model's table actually contains, and why? *(60611.48, because the last pair has exponent 510/512, one step short of 1.)*
9. Which of the eleven configuration fields are not from the paper? *(`max_len`, `pre_norm` and `pad_idx`.)*
10. Changed input: with D = 6, what are the three divisors $10000^{2i/6}$ to two decimals? *($10000^0 = 1$; $10000^{1/3} \approx 21.54$; $10000^{2/3} \approx 464.16$.)*

**Ready to go on when** you can close this file, open `code/transformer.py` at line 225, and explain lines 225 to 243 aloud to someone else, with the shape after every line and one table entry computed on paper.

Next: [The Transformer, line by line 2: attention and masks →](00_transformer_line_by_line_2_attention_and_masks.md)

## Sources

All web pages were opened on 2026-12-08. The PyTorch "stable" addresses forwarded to the 2.15 pages on that day; the repository runs torch 2.15.0 (`torch.__version__` prints `2.15.0+cpu`), the same version. The quoted phrases and the exact addresses read are in `runs/transformer_lbl_20261208/part1/sources_checked.md`.

**Primary sources**

1. Ashish Vaswani, Noam Shazeer, Niki Parmar, Jakob Uszkoreit, Llion Jones, Aidan N. Gomez, Łukasz Kaiser, Illia Polosukhin. "Attention Is All You Need." 2017. arXiv:1706.03762. <https://arxiv.org/abs/1706.03762>; text on disk: `paper/attention_is_all_you_need.txt`. Accessed 2026-12-08. Used in every section: §3.1, §3.2.2, §3.3, §3.4, §3.5, §5.1, §5.4, §6.1, §6.2 and Table 3.
2. Python Software Foundation. "dataclasses — Data Classes." <https://docs.python.org/3/library/dataclasses.html>. Accessed 2026-12-08. §L1.1, §L1.2.
3. Python Software Foundation. "Built-in Functions" (`classmethod`, `sum`). <https://docs.python.org/3/library/functions.html>. Accessed 2026-12-08. §L1.3, §L1.13.
4. Python Software Foundation. "The Python Tutorial: More Control Flow Tools" (`**name` parameters and `**` unpacking). <https://docs.python.org/3/tutorial/controlflow.html>. Accessed 2026-12-08. §L1.3.
5. Python Software Foundation. "math — Mathematical functions" (`sqrt`, `log`, `exp`). <https://docs.python.org/3/library/math.html>. Accessed 2026-12-08. §L1.7, §L1.10.
6. Python Software Foundation. "The Python Language Reference: Expressions" (slicings, generator expressions) and "Lexical analysis" (f-strings); "string — Format Specification Mini-Language"; "`__main__` — Top-level code environment." <https://docs.python.org/3/reference/expressions.html>, <https://docs.python.org/3/reference/lexical_analysis.html>, <https://docs.python.org/3/library/string.html#formatspec>, <https://docs.python.org/3/library/__main__.html>. Accessed 2026-12-08. §L1.10, §L1.13, §L1.15.
7. PyTorch documentation: `torch.nn.Embedding`, `torch.nn.Module`, `torch.nn.parameter.Parameter`, `torch.nn.Dropout`, `torch.nn.init`, `torch.nn.functional.one_hot`. <https://docs.pytorch.org/docs/stable/generated/torch.nn.Embedding.html> and the pages linked in the text. Accessed 2026-12-08. §L1.4 to §L1.11.
8. PyTorch documentation: `torch.arange`, `torch.unsqueeze`, `torch.Tensor.float`, `torch.exp`, `torch.sin`, `torch.cos`, `torch.zeros`, `torch.Tensor.size`, `torch.numel`, `torch.randint`, "Broadcasting semantics". <https://docs.pytorch.org/docs/stable/notes/broadcasting.html> and the pages linked in the text. Accessed 2026-12-08. §L1.10, §L1.11, §L1.13, §L1.15.
9. Ofir Press, Lior Wolf. "Using the Output Embedding to Improve Language Models." EACL 2017. arXiv:1608.05859. <https://arxiv.org/abs/1608.05859>. Accessed 2026-12-08. The paper's reference [30]; §L1.2, §L1.13.
10. Nitish Srivastava, Geoffrey Hinton, Alex Krizhevsky, Ilya Sutskever, Ruslan Salakhutdinov. "Dropout: A Simple Way to Prevent Neural Networks from Overfitting." Journal of Machine Learning Research 15(56):1929–1958, 2014. <https://jmlr.org/papers/v15/srivastava14a.html>. Accessed 2026-12-08. The paper's reference [33]; §L1.9, §L1.11.
11. Jonas Gehring, Michael Auli, David Grangier, Denis Yarats, Yann N. Dauphin. "Convolutional Sequence to Sequence Learning." 2017. arXiv:1705.03122. <https://arxiv.org/abs/1705.03122>. Accessed 2026-12-08. The paper's reference [9], learned positional embeddings; 🧠 block, §L1.11.

**Secondary sources to expand with**

- "The Annotated Transformer", Harvard NLP, <https://nlp.seas.harvard.edu/annotated-transformer/>: the best-known line-by-line PyTorch reading of the paper; compare its `Embeddings` and `PositionalEncoding` classes with lines 214 to 243.
- Aston Zhang, Zachary Lipton, Mu Li, Alexander Smola, *Dive into Deep Learning*, the page "Positional Information" (<https://d2l.ai/chapter_attention-mechanisms-and-transformers/self-attention-and-positional-encoding.html>): sinusoidal, learned and rotary positions side by side, with plots.
- Dan Jurafsky and James H. Martin, *Speech and Language Processing* (3rd ed. draft), the chapter on Transformers, <https://web.stanford.edu/~jurafsky/slp3/>: a textbook treatment of embeddings and positions inside the whole model.
- In this repository: [Chapter 7](07_transformer_architecture.md) (the architecture at normal speed), [Chapter 8](08_math_deep_dive.md) (the proofs) and [Chapter 21](21_the_annotated_paper.md) (the paper, paragraph by paragraph).

**Unverified claims**

- The cause of the paper's "65M" and "213M" against this implementation's 63,082,496 and 214,245,376 (§L1.14). Unresolved, as Chapter 21 §21.12 records.
- The reason for the $\sqrt{d_\text{model}}$ multiplication (§L1.7). The paper gives none; the size comparison is a measurement and the reading of it is a common interpretation.
- The code of "The Annotated Transformer" was not re-read on 2026-12-08 (the page loaded, its body did not); nothing in this lesson depends on it.
- The remark that the exp-log form is "for stability" is the file's own comment; this lesson measured only that both forms give the same numbers at D = 4 and D = 512.
