# The Transformer, line by line 0: The map and how to read

> **Level:** 101. Assumes you can run a Python file from a terminal ([Chapter 4](04_coding_from_zero.md)). Every other term is defined here at first use.
> **Goal:** Say what every part of a Transformer does in one sentence, read a tensor shape aloud, keep a shape ledger while you read code, explain every line of the file's docstring and imports, and find any line of `code/transformer.py` on the section map.
> **Code:** [part0.py](../code/transformer_lbl/part0.py), [tests](../code/transformer_lbl/test_part0.py), the section-wide check [test_section_coverage.py](../code/transformer_lbl/test_section_coverage.py), the shared tiny model [common.py](../code/transformer_lbl/common.py), and the file under study, [transformer.py](../code/transformer.py) · notebook: [notebooks/nb00t_0_map_and_how_to_read.ipynb](../notebooks/nb00t_0_map_and_how_to_read.ipynb).
> **Time:** about 4 hours over three or four sittings (my estimate; the reading plan in T0.11 splits it).

This is the front door of an eleven-lesson section. The section quotes and explains every line of [code/transformer.py](../code/transformer.py), which is this program's reference implementation of the paper "Attention Is All You Need" (Vaswani et al., 2017, [arXiv:1706.03762](https://arxiv.org/abs/1706.03762)). It also explains every line of the training script [code/02_train_reverse_task.py](../code/02_train_reverse_task.py) and the hand-written backward pass in [code/09_transformer_numpy_backprop.py](../code/09_transformer_numpy_backprop.py).

This lesson owns lines 1 to 22 of `code/transformer.py`: the docstring and the six import lines. It also gives you three tools for the other ten lessons. The first tool is a vocabulary: one sentence for each component. The second tool is a reading method: shape letters, spoken code, and a shape ledger. The third tool is a map: which lesson owns which line, and the order in which the lines run.

The faster treatments of the same ground are [Chapter 6](06_attention_intuition.md) (attention by hand), [Chapter 7](07_transformer_architecture.md) (the architecture; §7.8 is one trip with shapes), [Chapter 8](08_math_deep_dive.md) (the proofs), [Chapter 9](09_build_it_yourself.md) (you type a simpler version), [Chapter 10](10_training_and_inference.md) (training and decoding) and [Chapter 15](15_backprop_by_hand.md) (the backward pass). This section is the slow version. It never skips a line.

**How the transcripts work.** Every block of output in this lesson is printed by one named item of `part0.py`. Run an item yourself from the repository root:

**[run here]**

```bash
OMP_NUM_THREADS=4 .venv/bin/python code/transformer_lbl/part0.py letters
```

`OMP_NUM_THREADS=4` limits PyTorch to four processor threads. `.venv/bin/python` is the project's Python. `letters` is the item name. The test file compares every transcript below with what the script prints today, so a transcript cannot drift from the code.

Source code appears only in *listings*. A listing starts with a line number range, and a test proves that the block equals those lines of the file, character for character.

### 🧠 Think: the question behind this chapter

The question is: **when a Transformer turns one input sentence into scores for the next output token, which pieces of code run, and in what order?**

Vaswani et al. (2017) asked a larger question: can a translation model work using attention without the recurrence or convolutions used by dominant earlier models? Their abstract says they "propose a new simple network architecture, the Transformer, based solely on attention mechanisms, dispensing with recurrence and convolutions entirely". The program's explainer is [paper/explainers/attention_is_all_you_need_1706.03762.md](../paper/explainers/attention_is_all_you_need_1706.03762.md). Before 2017 the strongest models were built differently; the abstract's first sentence says "The dominant sequence transduction models are based on complex recurrent or convolutional neural networks that include an encoder and a decoder".

A model that is "simple" on paper is still several hundred lines of code. You cannot read those lines well until you know the order in which they run. So make one prediction now. The tiny model of this section has one encoder layer and one decoder layer. One *forward pass* is one run of the model from token ids to output scores. Count a *call* each time one of the model's building blocks, or one helper function in the file, starts to run.

Prediction: ____ calls happen in one forward pass of the tiny model. Write a number. Then write a second number: how many more calls happen when the model has two encoder layers and two decoder layers. Write both in your log before continuing. T0.8 measures them.

## T0.1 What a Transformer is for

A **token** is one piece of text, such as a word or a part of a word. A **token id** is the whole number that stands for a token. A **sequence** is an ordered list of tokens.

A Transformer of the kind in the paper does one job. It reads a source sequence of token ids, for example an English sentence. It then writes a target sequence of token ids, for example the German translation, one token at a time. The paper says it in §3:

> "Here, the encoder maps an input sequence of symbol representations (x1 , ..., xn ) to a sequence of continuous representations z = (z1 , ..., zn ). Given z, the decoder then generates an output sequence (y1 , ..., ym ) of symbols one element at a time. At each step the model is auto-regressive [10], consuming the previously generated symbols as additional input when generating the next." (§3, first paragraph)

Read that quotation slowly. The **encoder** is the half that reads the source. The **decoder** is the half that writes the target. "Continuous representations" means lists of decimal numbers. "Auto-regressive" means the decoder's own earlier output is part of its next input.

In one sentence: **a Transformer is a function that takes the source token ids and the target token ids written so far, and returns one score for every possible next token at every target position.** Those scores are called **logits**. A training step compares the logits with the true next tokens. A generation step picks a token from the logits and appends it.

Every component has a one-sentence job. Learn this table first. Each row names the lesson that teaches the component line by line.

| Component | Its job in one sentence | Lines | Lesson |
|---|---|---|---|
| Configuration | Holds the model's sizes (how many layers, how wide) in one object. | 23–45 | [1](00_transformer_line_by_line_1_config_embeddings_positions.md) |
| Embedding | Replaces each token id with a list of `D` learned numbers, scaled by √D. | 211–222 | [1](00_transformer_line_by_line_1_config_embeddings_positions.md) |
| Positional encoding | Adds a fixed pattern of sines and cosines so the model can tell position 0 from position 1. | 225–243 | [1](00_transformer_line_by_line_1_config_embeddings_positions.md) |
| Masks | Mark which positions a position is allowed to look at: no padding, and in the decoder no future. | 246–262 | [2](00_transformer_line_by_line_2_attention_and_masks.md) |
| Scaled dot-product attention | Mixes positions' value vectors using dot-product weights; before dropout, this is a weighted average. | 46–69 | [2](00_transformer_line_by_line_2_attention_and_masks.md) |
| Multi-head attention | Runs several attentions side by side on slices of the vector and joins the results. | 72–107 | [3](00_transformer_line_by_line_3_multi_head_attention.md) |
| Feed-forward network | Changes each position's vector on its own with two linear layers and a ReLU. | 110–123 | [4](00_transformer_line_by_line_4_feed_forward_residual_norm_encoder.md) |
| Residual connection and layer normalisation | Add a sub-layer's output to its input, then centre and rescale each vector with a stabilizer and a learned scale and shift. | 126–143 | [4](00_transformer_line_by_line_4_feed_forward_residual_norm_encoder.md) |
| Encoder layer and stack | One self-attention and one feed-forward network per layer; the stack repeats the layer. | 146–173 | [4](00_transformer_line_by_line_4_feed_forward_residual_norm_encoder.md) |
| Decoder layer and stack | Masked self-attention on the target, attention to the encoder's output, then a feed-forward network. | 176–208 | [5](00_transformer_line_by_line_5_decoder_and_full_model.md) |
| The full model | Wires embeddings, positions, encoder, decoder and the output layer together, and sets the starting weights. | 265–312 | [5](00_transformer_line_by_line_5_decoder_and_full_model.md) |
| Learning-rate schedule and optimizer | Decide how large each weight update is at each training step. | 315–330 | [6](00_transformer_line_by_line_6_loss_schedule_training_step.md) |
| Label-smoothed loss | Turns logits and true tokens into one number that says how wrong the model is. | 333–349 | [6](00_transformer_line_by_line_6_loss_schedule_training_step.md) |
| The training script | Makes data, runs training steps, and reports accuracy on a toy task. | `02_train_reverse_task.py` 1–118 | [6](00_transformer_line_by_line_6_loss_schedule_training_step.md) |
| Greedy decoding and beam search | Write the target one token at a time: take the best token, or keep the best few partial outputs. | 352–409 | [7](00_transformer_line_by_line_7_greedy_and_beam_decoding.md) |
| Parameter count and demo | Count the learned numbers and print the paper's two model sizes. | 412–427 | [1](00_transformer_line_by_line_1_config_embeddings_positions.md) |
| The backward pass | Computes, by hand in NumPy, how the loss changes when each weight changes. | `09_…backprop.py` 1–614 | [8](00_transformer_line_by_line_8_backward_pass_part_1.md), [9](00_transformer_line_by_line_9_backward_pass_part_2.md) |
| The whole model by hand | One complete forward and backward trace with every number written out. | `09_…backprop.py` 615–883 | [10](00_transformer_line_by_line_10_whole_model_by_hand.md) |

Three words in the table need a definition now. A **vector** is an ordered list of numbers. A **layer** is one repeated block of the model. A **weight** (also called a **parameter**) is a number inside the model that training changes.

For layer normalisation, the **mean** is the average of a vector's entries. Its **variance** is the average squared distance from that mean. After the residual addition, LayerNorm subtracts the mean, divides by the square root of the variance plus **epsilon** (a small positive stabilizer), then applies a learned scale and shift to each entry. It does not guarantee a final mean of zero or variance of one. **[from docs]** [LayerNorm](https://docs.pytorch.org/docs/2.15/generated/torch.nn.LayerNorm.html); lesson 4 works through the calculation.

The table also uses words that this lesson does not teach: dot product, linear layer, ReLU, sub-layer, padding, learning rate, loss. You do not need them yet. Each has a one-sentence definition in the glossary (T0.10), and the lesson named in its row teaches it from zero. For now, read each row as a label on the map.

✅ **Check yourself.** Cover the middle column. Say each job aloud from the component name. *Worked answer: compare with the table. If you can say twelve of the eighteen, go on; the lessons repeat each one.*

## T0.2 The shared tiny model and the shape letters

The paper's base model holds about 65 million weights (Table 3). You cannot print 65 million numbers and read them. So every lesson in this section uses one **tiny model** with the same code and small sizes. Its weights come from a fixed random seed, so every lesson sees the same numbers. `common.tiny_model()` builds it and `common.tiny_batch()` gives its example input.

A **tensor** is a block of numbers arranged along zero or more axes. The PyTorch documentation says: "A torch.Tensor is a multi-dimensional matrix containing elements of a single data type." **[from docs]** [torch.Tensor](https://docs.pytorch.org/docs/stable/tensors.html). An **axis** (PyTorch also says *dimension*) is one direction along which you can count. The **shape** of a tensor is the list of its axis lengths. A list of 4 numbers has shape `(4,)`. A table with 3 rows and 8 columns has shape `(3, 8)`.

The file's docstring (lines 9 to 11, taught in T0.4) fixes seven letters for axis lengths. Here they are on the tiny model.

**[run here]** `part0.py letters`

<!-- part0:letters -->
```text
tiny_config(): src_vocab=8, tgt_vocab=8, d_model=4, n_layers=1, n_heads=2, d_ff=8, dropout=0.0, max_len=16, share_embeddings=True, pre_norm=False, pad_idx=0

src     = [[3, 5, 4, 0]]   shape (1, 4)   dtype torch.int64
tgt_in  = [[1, 6, 7]]      shape (1, 3)   dtype torch.int64
tgt_out = [[6, 7, 2]]      shape (1, 3)   dtype torch.int64

B  = 1   src.size(0): sentences in the batch
S  = 4   src.size(1): source positions, padding included
T  = 3   tgt_in.size(1): target positions
D  = 4   cfg.d_model: numbers per position
H  = 2   cfg.n_heads: attention heads
Dk = 2   D // H: numbers per position inside one head
V  = 8   cfg.tgt_vocab: different token ids

model.src_embed(src): shape (1, 4, 4) = (B, S, D); 16 numbers = 1 x 4 x 4
[[[  0.3810,  -0.4551,  -2.2455,  -1.0412],
  [ -0.0335,  -1.4268,   0.2320,  -1.7318],
  [ -1.4583,  -0.2817,  -1.0300,  -0.6884],
  [  1.0520,   0.1184,   0.9319,   1.2465]]]

queries split into heads: shape (1, 2, 4, 2) = (B, H, S, Dk); 16 numbers = 1 x 2 x 4 x 2
[[[[ -0.8091,  -0.9681],
   [  0.8042,   0.5712],
   [ -0.7431,   0.1365],
   [  1.0216,   1.0175]],
  [[  0.4253,   0.1722],
   [ -0.2383,  -1.6084],
   [  1.6337,  -0.6145],
   [  0.5146,  -2.4140]]]]

logits = model(src, tgt_in): shape (1, 3, 8) = (B, T, V); 24 numbers = 1 x 3 x 8
[[[  0.6711,   0.9620,  -0.1690,   0.8673,  -0.7397,   0.5883,   0.7742,   1.2039],
  [  0.5458,   1.1006,   0.0683,   1.2019,  -0.6992,   0.5071,   1.2361,   1.2871],
  [  0.5599,   1.0751,   0.0133,   1.0273,  -0.7764,   0.7777,   1.2170,   1.1445]]]

indexing the logits, one axis at a time:
logits[0].shape       = (3, 8)     the first (only) sentence: T rows of V
logits[0, 2].shape    = (8,)       target position 2: V scores
logits[0, 2, 5]       = 0.7777     the score of token id 5 there
logits[0, 2].argmax() = 6          the highest-scoring token id (this model is untrained)
```

Take the letters one at a time. Say each sentence aloud while you point at the number.

**B, the batch size.** A **batch** is a group of sentences that the model processes in one call. `src` is `[[3, 5, 4, 0]]`. Count the outer brackets: there is one inner list, so there is one sentence. B = 1. Say: "B is one. The batch holds one sentence."

**S, the source length.** The inner list `[3, 5, 4, 0]` has four token ids. S = 4. The last id is 0. In this model, id 0 is the **padding** token: a filler that makes short sentences as long as the longest sentence in the batch. Padding counts toward S. Say: "S is four. The source has four positions, and the last one is padding."

**T, the target length.** `tgt_in` is `[[1, 6, 7]]`: three ids. T = 3. Id 1 is `<bos>`, the "beginning of sequence" token. Id 2 is `<eos>`, the "end of sequence" token. `tgt_out = [[6, 7, 2]]` holds the tokens to predict: the input 1 predicts 6, the input 6 predicts 7, and the input 7 predicts 2. For this unpadded target, form the input by prepending `<bos>` and removing the final target token: `[1] + [6, 7, 2][:-1] = [1, 6, 7]`. The slice `[:-1]` means "all entries except the last". This **shift to the right** keeps the input and output lengths equal. Say: "T is three. Each input position predicts the target token at the same position."

The tensor `src` has shape `(1, 4)`. We write that as `(B, S)` and say: "source has shape B by S, one by four." The tensor `tgt_in` has shape `(B, T)`, "one by three."

**D, the model width.** After the embedding step, each position holds `D` numbers. The config says `d_model=4`, so D = 4. The paper's base model uses 512 (§3.1: "produce outputs of dimension dmodel = 512"). Look at `model.src_embed(src)` above. It has one block (B = 1), four rows (S = 4) and four columns (D = 4). Say: "The embedded source has shape B by S by D, one by four by four: one sentence, four positions, four numbers per position."

**H, the number of heads.** Attention runs `H` times in parallel on slices of each vector. Each run is a **head**. Here H = 2. The paper uses 8 (§3.2.2: "we employ h = 8 parallel attention layers, or heads").

**Dk, the width inside one head.** Each head gets D divided by H numbers per position. Here Dk = 4 ÷ 2 = 2. The paper: "dk = dv = dmodel /h = 64" (§3.2.2), which is 512 ÷ 8. Look at the second tensor above, the "queries split into heads". A **query** is the vector that a position uses to ask the other positions a question; lesson 2 defines it in full, and here you need only its shape. Its shape is `(1, 2, 4, 2)`. Say: "B by H by S by D-k, one by two by four by two: one sentence, two heads, four positions, two numbers per position per head."

**V, the vocabulary size.** The **vocabulary** is the set of all token ids. Here there are 8 ids, 0 to 7, so V = 8. The paper's shared vocabulary has about 37,000 tokens (§5.1). The logits have shape `(B, T, V)` = `(1, 3, 8)`. Say: "The logits have shape B by T by V, one by three by eight: one sentence, three target positions, eight scores per position."

**The mathematics: counting numbers.** The number of entries in a tensor is the product of its axis lengths. Work three by hand:

- embedded source, `(B, S, D)`: 1 × 4 × 4 = 16;
- queries split into heads, `(B, H, S, Dk)`: 1 × 2 × 4 × 2 = 16;
- logits, `(B, T, V)`: 1 × 3 × 8 = 24.

The transcript prints the same three counts: 16, 16 and 24. Between the first two tensors, the code adds positional encoding to the embeddings, then applies `w_q`, a learned linear layer that produces the query vectors. Both steps keep shape `(B, S, D)` but change values. Only then does `_split` regroup the D query numbers at each position into H groups of Dk. Because H × Dk = 2 × 2 = 4 = D, splitting preserves those query values and their count. It does not recover the original embedding values. Lesson 1 teaches the position addition; lesson 3 teaches the query projection and regrouping.

**Indexing reads one axis at a time.** The last lines of the transcript index the logits. `logits[0]` drops the first axis and leaves shape `(3, 8)`. `logits[0, 2]` drops two axes and leaves `(8,)`: the eight scores at target position 2. The comma inside `(8,)` is how Python writes a tuple with one item. `logits[0, 2, 5]` is one number. Positions count from 0, so "position 2" is the third position.

You can run the same thing in six lines. This block stands alone; run it from the repository root.

**[run here]**

```python
import sys
sys.path.insert(0, "code/transformer_lbl")
import common

model = common.tiny_model()
src, tgt_in, tgt_out = common.tiny_batch()
logits = model(src, tgt_in)
print(src.shape, tgt_in.shape, logits.shape)
```

<!-- part0:pyout -->
```text
torch.Size([1, 4]) torch.Size([1, 3]) torch.Size([1, 3, 8])
```

`torch.Size([1, 4])` is PyTorch's own type for a shape. It behaves like the tuple `(1, 4)`.

**A common mistake.** People read `(1, 4, 4)` and cannot say which 4 is S and which is D. To distinguish the sequence axes from the feature axis by shape, choose S, T and D with different values. In this lesson S = D = 4 by accident of the shared batch. T0.9 asks you to use your own batch with S, T and D all different, and lesson 2 uses the padding position to tell the axes apart.

✅ **Check yourself.** A batch has 2 sentences of 10 source tokens and 7 target tokens, on the paper's base model (D = 512, H = 8, V = 37000). Give the shapes of the embedded source, the split queries of the encoder, and the logits. *Worked answer: (B, S, D) = (2, 10, 512). Dk = 512 ÷ 8 = 64, so (B, H, S, Dk) = (2, 8, 10, 64). (B, T, V) = (2, 7, 37000). The file's last line prints that logits shape when you run `code/transformer.py` itself (lines 425 to 427, lesson 1).*

## T0.3 How to read tensor code aloud

Reading code silently hides what you do not understand. Reading it aloud does not. Use one fixed English phrase for each piece of notation. The small tensor `x` below has 2 rows and 3 columns.

**[run here]** `part0.py aloud`

<!-- part0:aloud -->
```text
x = torch.tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])

x.shape                    -> (2, 3)
x.size(-1)                 -> 3
x.dim()                    -> 2
x[0]                       -> [1.0, 2.0, 3.0]
x[0, 1]                    -> 2.0
x[:, 1]                    -> [2.0, 5.0]
x[:, :2]                   -> [[1.0, 2.0], [4.0, 5.0]]
x.transpose(0, 1)          -> [[1.0, 4.0], [2.0, 5.0], [3.0, 6.0]]
x.transpose(0, 1).shape    -> (3, 2)
x @ x.transpose(0, 1)      -> [[14.0, 32.0], [32.0, 77.0]]
x.sum(dim=-1)              -> [6.0, 15.0]
x.unsqueeze(0).shape       -> (1, 2, 3)
x.view(3, 2)               -> [[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]]
x.view(-1)                 -> [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]
x * 2                      -> [[2.0, 4.0, 6.0], [8.0, 10.0, 12.0]]
x == 5.0                   -> [[False, False, False], [False, True, False]]
```

| Code | Say it aloud | What happened in the transcript |
|---|---|---|
| `x.shape` | "x dot shape" — "the shape of x" | 2 rows, 3 columns |
| `x.size(-1)` | "x dot size of minus one" — "the length of the last axis of x" | 3. A negative index counts axes from the end. |
| `x.dim()` | "x dot dim" — "the number of axes of x" | 2 |
| `x[0]` | "x at zero" — "row zero of x" | the first row |
| `x[0, 1]` | "x at zero, one" | row 0, column 1: the number 2.0 |
| `x[:, 1]` | "x at all, one" — "column one of every row" | the colon alone means "every index on this axis" |
| `x[:, :2]` | "x at all, up to two" | columns 0 and 1; the end index 2 is not included |
| `x.transpose(0, 1)` | "x transpose zero, one" — "x with axes zero and one swapped" | shape (2, 3) becomes (3, 2) |
| `x @ y` | "x mat-mul y" — "the matrix product of x and y" | entry (i, j) is the dot product of row i of x with column j of y |
| `x.sum(dim=-1)` | "x summed over the last axis" | each row is added up; the last axis disappears |
| `x.unsqueeze(0)` | "x unsqueezed at zero" — "x with a new axis of length one in front" | shape (2, 3) becomes (1, 2, 3) |
| `x.view(3, 2)` | "x viewed as three by two" | the same six numbers in reading order, regrouped; **not** a transpose |
| `x.view(-1)` | "x viewed as minus one" — "x flattened" | −1 means "work this length out for me" |
| `x * 2` | "x times two, element by element" | every entry doubled |
| `x == 5.0` | "x equals five, element by element" | a tensor of `True`/`False` of the same shape |

Check one matrix product by hand. The **dot product** of two lists of the same length is one number: multiply the matching entries and add the products. `x @ x.transpose(0, 1)` has entry (0, 1) equal to the dot product of row 0 of `x`, `[1, 2, 3]`, with row 1 of `x`, `[4, 5, 6]` (row 1 of `x` is column 1 of the transpose). That is 1×4 + 2×5 + 3×6 = 4 + 10 + 18 = 32. The transcript shows 32.0 in that place.

Notice the difference between `transpose` and `view`. `x.transpose(0, 1)` gives `[[1, 4], [2, 5], [3, 6]]`. `x.view(3, 2)` gives `[[1, 2], [3, 4], [5, 6]]`. Both have shape (3, 2). They hold the numbers in different places. A shape that matches does not prove that the values are right. Lesson 3 shows the bug this causes in multi-head attention.

**The shape ledger.** A **shape ledger** is a table you keep on paper while you read a function. It has one row per assignment, with three columns: the name, the shape in letters, and the shape in numbers for one small example. The rule is strict: do not read the next line until the current line has its row. If you cannot fill a row, you have found the exact line that you do not yet understand. T0.9 prints the full ledger for one forward pass, and the 🛠 block asks for yours.

> **How to think.** An expert reading a new line of tensor code asks four questions, in this order. (1) What are the shapes of the inputs? (2) What does the operation do to each axis: keep it, remove it, add one, or change its length? (3) What is the shape of the result? (4) Which single entry can I check by hand? The first three are the ledger. The fourth is how the other lessons confirm each line.

✅ **Check yourself.** `y` has shape (B, T, D) = (1, 3, 4). Say aloud and give the shape of `y[:, -1]`, `y.transpose(1, 2)` and `y.sum(dim=-1)`. *Worked answer: "y at all, minus one" takes the last index of axis 1 for every batch item: shape (1, 4). "y transpose one, two" swaps the last two axes: (1, 4, 3). "y summed over the last axis" removes the last axis: (1, 3). Line 367 of the file uses `out[:, -1]` in exactly this way (lesson 7).*

## T0.4 Lines 1 to 12: the docstring, line by line

The file starts with a **docstring**. A **string** is a piece of text in a program. A docstring is a string that stands as the first statement of a file, a class or a function, and describes it. **[from docs]** PEP 257 defines it: "A docstring is a string literal that occurs as the first statement in a module, function, class, or method definition. Such a docstring becomes the `__doc__` special attribute of that object." ([PEP 257](https://peps.python.org/pep-0257/)) A **module** is one Python file that another file can load.

### Line 1

<!-- lbl:code/transformer.py:1-1 -->
```python
"""
```

**Say it aloud.** "Triple quote." Three double-quote characters open a string that may run over many lines.

**What it holds.** Nothing yet. The string runs until the next `"""`, on line 12. Python stores the whole text in the name `__doc__` (say "dunder doc"; "dunder" is short for "double underscore").

**Mechanics.** A string in one pair of quotes must end on the same line. A string in triple quotes may contain line breaks. The first character of this docstring is the line break at the end of line 1, as the transcript below confirms.

**Why it is there, and a common mistake.** If you delete line 1 but keep line 12, line 2 becomes code, and Python stops at once. Produced for real:

```python
source = 'transformer.py -- The Transformer of "Attention Is All You Need" in PyTorch.\n'
try:
    compile(source, "broken.py", "exec")
except SyntaxError as err:
    print("SyntaxError:", err.msg)
```

<!-- part0:pyout -->
```text
SyntaxError: invalid syntax
```

### Line 2

<!-- lbl:code/transformer.py:2-2 -->
```python
transformer.py -- The Transformer of "Attention Is All You Need" in PyTorch.
```

**Say it aloud.** "transformer dot p-y, dash dash, the Transformer of Attention Is All You Need, in PyTorch."

**What it says.** Three facts: the file's name, the paper it implements, and the library it uses. **PyTorch** is the Python library that supplies tensors, automatic derivatives and neural-network building blocks. The inner double quotes around the paper's title are legal because the string is delimited by *three* quotes, so one quote does not end it.

### Lines 3 and 4

<!-- lbl:code/transformer.py:3-4 -->
```python

Faithful to the paper (arXiv:1706.03762v7) unless a comment says otherwise.
```

**Say it aloud.** "Blank line. Faithful to the paper, arXiv seventeen-oh-six point oh-three-seven-six-two, version seven, unless a comment says otherwise."

**What it says.** `arXiv:1706.03762` is the paper's identifier on the arXiv preprint server: submitted in the year 2017, month 06, paper number 03762 of that month. `v7` is the seventh revision. The paper's text on disk carries the same version on its first page: "arXiv:1706.03762v7 [cs.CL] 2 Aug 2023" ([paper/attention_is_all_you_need.txt](../paper/README.md), line 8). The arXiv listing gives 12 June 2017 for version 1 and 2 August 2023 for version 7.

**Why it matters.** This line is a promise and a rule for reading. Where the code does what the paper says, there is no comment. Where it differs, a comment says so. You will meet those comments in order: line 61 (the mask value), line 66 (attention dropout), line 120 (dropout in the feed-forward network), line 290 (the starting weights). When a line surprises you, look for its comment first.

### Lines 5 to 7

<!-- lbl:code/transformer.py:5-7 -->
```python
Every class cites the section/equation it implements. Read alongside
tutorial/07_transformer_architecture.md (the architecture) and
tutorial/09_build_it_yourself.md (a simpler version you type yourself).
```

**Say it aloud.** "Every class cites the section or equation it implements. Read alongside tutorial zero-seven, transformer architecture, the architecture, and tutorial zero-nine, build it yourself, a simpler version you type yourself."

**What it says.** A **class** is a template for objects; each component in T0.1 is one class or one function. "Cites the section" means each class sits under a comment such as `# Sec 3.2.2 -- Multi-Head Attention` (line 73). The two files named are [Chapter 7](07_transformer_architecture.md) and [Chapter 9](09_build_it_yourself.md). The transcript below checks that both files exist.

### Lines 8 and 9

<!-- lbl:code/transformer.py:8-9 -->
```python

Shapes notation used in comments:
```

**Say it aloud.** "Blank line. Shapes notation used in comments, colon."

**What it says.** A **comment** is text after a `#` that Python ignores. In this file a comment at the end of a line gives the shape of that line's result, for example `# (B, H, Tq, Tk)` on line 57. The next two lines define the letters.

### Lines 10 and 11

<!-- lbl:code/transformer.py:10-11 -->
```python
    B = batch size, S = source length, T = target length,
    D = d_model, H = number of heads, Dk = d_k = D / H, V = vocab size
```

**Say it aloud.** "B equals batch size, S equals source length, T equals target length. D equals d-model, H equals number of heads, D-k equals d-sub-k equals D over H, V equals vocab size."

**What each name holds.** These are the seven letters of T0.2: B = 1, S = 4, T = 3, D = 4, H = 2, Dk = 2, V = 8 on the tiny model. `d_model` and `d_k` are the paper's own symbols, $d_\text{model}$ and $d_k$.

**The mathematics.** The one equation is

$$d_k = \frac{d_\text{model}}{h}$$

with $d_\text{model}$ the model width (D), $h$ the number of heads (H) and $d_k$ the width inside one head (Dk). By hand on the tiny model: 4 ÷ 2 = 2. In the paper: 512 ÷ 8 = 64 (§3.2.2). The transcript below confirms that the model's own stored value is 2.

**A common mistake on this line.** The docstring writes `D / H` as mathematics. In Python, `/` always gives a decimal number: `4 / 2` is `2.0`, not `2`. A shape needs whole numbers. The code therefore uses `//`, whole-number division, on line 87 (`self.d_k = d_model // n_heads`, lesson 3). The real error when you use `/`:

<!-- part0:mistakes -->
```text
the docstring writes Dk = D / H; in Python `/` gives a float:
4 / 2  = 2.0    4 // 2 = 2
torch.zeros(1, 4, 4).view(1, 4, 2, 4 / 2)
    -> TypeError: view(): argument 'size' failed to unpack the object at pos 4 with error "type must be tuple of ints,but got float"
torch.zeros(1, 4, 4).view(1, 4, 2, 4 // 2).shape = (1, 4, 2, 2)
```

**The list is not complete.** Later comments use five more symbols, each defined where it appears: `Tq` and `Tk` (the number of query and key positions, lines 52 to 54, lesson 2), `L` (the longest precomputed position count, line 232, lesson 1), and `k` and `t` (the number of beams and the current length, line 390, lesson 7).

### Line 12

<!-- lbl:code/transformer.py:12-12 -->
```python
"""
```

**Say it aloud.** "Triple quote." The string ends.

**What Python now holds.** Lines 1 to 12 are one statement. After it runs, the module has a `__doc__`.

**[run here]** `part0.py docstring`

<!-- part0:docstring -->
```text
type(transformer.__doc__) = str
number of characters = 523
number of lines in the string = 12
first character is a newline: True
--- transformer.__doc__ ---
transformer.py -- The Transformer of "Attention Is All You Need" in PyTorch.

Faithful to the paper (arXiv:1706.03762v7) unless a comment says otherwise.
Every class cites the section/equation it implements. Read alongside
tutorial/07_transformer_architecture.md (the architecture) and
tutorial/09_build_it_yourself.md (a simpler version you type yourself).

Shapes notation used in comments:
    B = batch size, S = source length, T = target length,
    D = d_model, H = number of heads, Dk = d_k = D / H, V = vocab size
--- facts the docstring states, checked ---
lines in code/transformer.py: 427
exists tutorial/07_transformer_architecture.md: True
exists tutorial/09_build_it_yourself.md: True
exists paper/attention_is_all_you_need.txt: True
version string in the paper text on disk: arXiv:1706.03762v7
tiny model: D = 4, H = 2, D / H = 2.0, D // H = 2
the model's own d_k = 2  (type int)
```

The string has 12 lines because it starts with the line break that ends line 1 and ends with the line break before the closing quotes; split on line breaks, that gives an empty first piece, ten lines of text and blank lines, and an empty last piece.

**Only the first string is the module docstring.** The later standalone string literal below does not become `__doc__`. In this project's CPython, the compiler omits that literal from the instructions it executes:

```python
"""I am the module docstring."""
x = 1
"""I do not become the module docstring."""
print(__doc__)
```

<!-- part0:pyout -->
```text
I am the module docstring.
```

**Why the docstring is there.** Remove lines 1 to 12 and every number the model computes stays the same. `help(transformer)` loses the introductory module description, but still lists the classes, functions and their own docstrings. The module docstring is for the reader. Its shape letters are the contract for every comment in the next 415 lines.

✅ **Check yourself.** (a) What does `transformer.__doc__[0]` equal? (b) The docstring says `Dk = D / H`. Which line of code computes it, and with which operator? *Worked answer: (a) the line-break character `"\n"`, because the text starts right after the opening quotes on line 1. (b) Line 87, with `//`, so the result is the whole number 2 and not the decimal 2.0.*

## T0.5 Lines 13 to 22: the imports, line by line

An **import** statement loads a module and gives it a name in the current file. **[from docs]** The Python reference says the basic import statement "is executed in two steps: find a module, loading and initializing it if necessary", then "define a name or names in the current namespace" ([The import statement](https://docs.python.org/3/reference/simple_stmts.html#the-import-statement)). A **namespace** is the table that maps names to objects. Each file has its own.

> **How to think.** For each import line, an expert asks three questions. (1) Which *name* exists after this line? (2) Is the thing behind the name part of Python itself or an installed library? (3) Where does the file use it? The answers tell you what the file depends on before you read any other line.

### Lines 13 and 14: `import copy`

<!-- lbl:code/transformer.py:13-14 -->
```python

import copy
```

**Say it aloud.** "Blank line. Import copy."

**What each name holds.** Before line 14 the name `copy` does not exist. After it, `copy` holds a module object from Python's standard library (the modules that come with Python; nothing to install).

**Mechanics on a nested-list example.** The file uses one function from it, `copy.deepcopy`. A *shallow copy* makes a new outer object with references to the original contents. A *deep copy* recursively copies the contents according to their copying rules. Functions and classes can remain shared, and classes can customize copying. **[from docs]** [copy](https://docs.python.org/3/library/copy.html). In this example, deep copying creates new outer and inner lists.

<!-- part0:imports -->
```text
== line 14: import copy ==
a       = [[99, 2], [3, 4]]
same    = [[99, 2], [3, 4]]    same is a: True
shallow = [[99, 2], [3, 4]]    shallow is a: False    shallow[0] is a[0]: True
deep    = [[1, 2], [3, 4]]     deep is a: False    deep[0] is a[0]: False
```

Read the four lines. `a` is a list of two lists. `same = a` makes a second name for the same object, so `same is a` is `True`. The shallow copy is a new outer list (`shallow is a` is `False`) that still holds the *same inner lists* (`shallow[0] is a[0]` is `True`). Then `a[0][0] = 99` changes an inner list, and the shallow copy shows 99 too. The deep copy has its own inner lists and still shows 1.

**Where the file uses it.** Lines 166 and 202 (the full list is at the end of this section). Each makes an independent copy of a layer so that the layers of a stack do not share weights. Lessons 4 and 5 teach those lines.

**Why the line is there.** Remove it and the file still loads. It fails later, when the model is built:

<!-- part0:removal -->
```text
line 14 removed: import copy
    fails at stage 2 build the model, on line 166: NameError: name 'copy' is not defined
    line 166: [copy.deepcopy(EncoderLayer(cfg)) for _ in range(cfg.n_layers)])
```

A `NameError` means Python met a name that is not in the namespace.

**A common mistake.** Writing the function name as you say it:

<!-- part0:mistakes -->
```text
import copy; copy.deep_copy([1])
    -> AttributeError: module 'copy' has no attribute 'deep_copy'
```

✅ **Check yourself.** After `b = copy.copy(a)` with `a = [[1, 2], [3, 4]]`, you run `b[1] = [0, 0]`. Does `a` change? *Worked answer: no. `b[1] = ...` replaces an item of the outer list `b`, and `b` is a new outer list. Only a change inside a shared inner list, such as `b[1][0] = 0`, would show in `a`.*

### Line 15: `import math`

<!-- lbl:code/transformer.py:15-15 -->
```python
import math
```

**Say it aloud.** "Import math."

**What the name holds.** The standard-library module `math`. **[from docs]** "This module provides access to common mathematical functions and constants, including those defined by the C standard." ([math](https://docs.python.org/3/library/math.html))

**Mechanics.** The file uses two of its functions. `math.sqrt(x)`: "Return the square root of *x*." `math.log(x)`: "With one argument, return the natural logarithm of *x* (to base *e*)."

The **natural logarithm** of a positive number asks which exponent of the constant **e** produces it. Here e is about 2.71828. `math.exp(y)` computes e raised to the power y, so it reverses `math.log` in exact arithmetic. Say `log(x)` as "the exponent of e that gives x", and `exp(y)` as "e to the power y". For the steps behind these operations, see [Math Foundations 1D: exponents and logarithms](00_math_foundations_1d_exponents_and_logarithms.md). The transcript shows that floating-point arithmetic can leave a small rounding difference.

<!-- part0:imports -->
```text
== line 15: import math ==
math.sqrt(4)       = 2.0    type float
math.sqrt(2)       = 1.4142135623730951
math.log(10000.0)  = 9.210340371976184
math.exp(math.log(10000.0)) = 10000.00000000001
math.sqrt(-1)      -> ValueError: math domain error
math.sqrt(torch.tensor([4.0, 9.0])) -> ValueError: only one element tensors can be converted to Python scalars
torch.sqrt(torch.tensor([4.0, 9.0])) = [2.0, 3.0]
```

Three things to see. First, `math.sqrt(4)` returns `2.0`, a `float` (a decimal number), even though 4 is a whole number. Second, `math.log(10000.0)` is about 9.2103, and `math.exp` undoes it up to rounding in the last digits (10000.00000000001); lesson 1 uses this pair on lines 234 and 235. Third, `math` works on **one number at a time**. Give it a tensor of two numbers and it fails with the message shown; the tensor version is `torch.sqrt`. The file calls `math.sqrt` only on single numbers: `d_k` on line 57 and `self.d_model` on line 222.

**The mathematics.** $\sqrt{4} = 2$ because $2 \times 2 = 4$. T0.6 uses that value to follow one number through line 222.

**Why the line is there.**

<!-- part0:removal -->
```text
line 15 removed: import math
    fails at stage 2 build the model, on line 235: NameError: name 'math' is not defined
    line 235: * (-math.log(10000.0) / d_model))               # (D/2,)
```

**A common mistake.** Importing the module and then calling the function without the module name, or importing the function and then using the module name:

<!-- part0:mistakes -->
```text
import math; sqrt(4)
    -> NameError: name 'sqrt' is not defined
from math import sqrt; math.sqrt(4)
    -> NameError: name 'math' is not defined
```

`import math` creates the name `math` only. `from math import sqrt` creates the name `sqrt` only.

✅ **Check yourself.** What is the type of `math.sqrt(9)`, and what does `math.sqrt(-1)` do? *Worked answer: `float` (the value is 3.0). `math.sqrt(-1)` raises `ValueError: math domain error`, as the transcript shows, because no real number squared gives −1.*

### Line 16: `from dataclasses import dataclass`

<!-- lbl:code/transformer.py:16-16 -->
```python
from dataclasses import dataclass
```

**Say it aloud.** "From dataclasses, import dataclass."

**What the name holds.** This is the second form of import. It loads the standard-library module `dataclasses` (plural) and puts **one thing from inside it**, the function `dataclass` (singular), into the namespace. The name `dataclasses` itself is *not* created. **[from docs]** For the `from` form, the reference says "a reference to that value is stored in the current namespace, using the name in the `as` clause if it is present, otherwise using the attribute name" ([The import statement](https://docs.python.org/3/reference/simple_stmts.html#the-import-statement)).

**Mechanics.** `dataclass` is a **decorator**: a function that takes a class and returns an improved class. You apply it by writing `@dataclass` on the line above the class. **[from docs]** "This module provides a decorator and functions for automatically adding generated special methods such as `__init__()` and `__repr__()` to user-defined classes." ([dataclasses](https://docs.python.org/3/library/dataclasses.html)) The `init`, `repr` and `eq` options are each "true (the default)".

<!-- part0:imports -->
```text
== line 16: from dataclasses import dataclass ==
Point()            = Point(x=0, y=0)
Point(y=3)         = Point(x=0, y=3)
Point(1, 2) == Point(1, 2): True
PlainPoint(y=3)    -> TypeError: PlainPoint() takes no arguments
PlainPoint() == PlainPoint(): False
```

`Point` and `PlainPoint` have the same two lines in their bodies, `x: int = 0` and `y: int = 0`. Only `Point` has `@dataclass` above it. So `Point` can be built with arguments (`Point(y=3)`), prints its fields, and compares by value. `PlainPoint(y=3)` fails with the message shown, and two `PlainPoint()` objects are not equal, because without the decorator Python compares identity.

**Where the file uses it.** Once, on line 26, above `class TransformerConfig`. Lesson 1 teaches that class.

**Why the line is there.** This removal fails earliest of all, while the file is still loading, because a decorator runs at the moment its class is defined:

<!-- part0:removal -->
```text
line 16 removed: from dataclasses import dataclass
    fails at stage 1 run the file, on line 26: NameError: name 'dataclass' is not defined
    line 26: @dataclass
```

**A common mistake.** The module name is plural:

<!-- part0:mistakes -->
```text
from dataclass import dataclass
    -> ModuleNotFoundError: No module named 'dataclass'
```

✅ **Check yourself.** After line 16, which of these names exist: `dataclass`, `dataclasses`? *Worked answer: only `dataclass`. The `from` form stores the imported attribute, not the module.*

### Lines 17 and 18: `import torch`

<!-- lbl:code/transformer.py:17-18 -->
```python

import torch
```

**Say it aloud.** "Blank line. Import torch."

**The blank line has a meaning.** **[from docs]** Python's style guide says imports are grouped in the order "Standard library imports", "Related third party imports", "Local application/library specific imports", and "You should put a blank line between each group of imports" ([PEP 8](https://peps.python.org/pep-0008/#imports)). Lines 14 to 16 need nothing but Python. Lines 18 to 20 need PyTorch, which the project installs in `.venv`.

**What the name holds.** The top-level PyTorch package. A **package** is a module that contains other modules. **[from docs]** "The torch package contains data structures for multi-dimensional tensors and defines mathematical operations over these tensors." ([torch](https://docs.pytorch.org/docs/stable/torch.html))

**Mechanics.**

<!-- part0:imports -->
```text
== line 18: import torch ==
src = torch.tensor([[3, 5, 4, 0]])
type(src).__name__ = Tensor   src.shape = (1, 4)   src.dtype = torch.int64
torch.zeros(2, 3)  = [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]
torch.arange(4)    = [0, 1, 2, 3]
```

`torch.tensor(...)` builds a tensor from nested lists. `src.dtype` is the **data type** of its entries; `torch.int64` means whole numbers stored in 64 bits, which is what token ids are. `torch.zeros(2, 3)` builds a 2 by 3 tensor of 0.0. `torch.arange(4)` counts 0, 1, 2, 3.

**Where the file uses it.** In 28 places, from `torch.finfo` on line 63 to `torch.randint` on line 426. The list is below.

**Why the line is there.** You might expect line 19 (`import torch.nn as nn`) to make `torch` available too. It does not: with `as`, only the name after `as` is created. So removing line 18 breaks the file while it loads, at the first bare use of `torch` that runs at load time:

<!-- part0:removal -->
```text
line 18 removed: import torch
    fails at stage 1 run the file, on line 355: NameError: name 'torch' is not defined
    line 355: @torch.no_grad()
```

Lines 63, 232 and 256 also use `torch`, and come earlier in the file. They are inside functions, and a function's body does not run until the function is called. Line 355 is a decorator, so it runs while the file loads.

✅ **Check yourself.** What shape and dtype does `torch.tensor([[1, 6, 7]])` have? *Worked answer: shape (1, 3), one row of three; dtype `torch.int64`, because the entries are whole numbers. It is the `tgt_in` of the tiny batch.*

### Line 19: `import torch.nn as nn`

<!-- lbl:code/transformer.py:19-19 -->
```python
import torch.nn as nn
```

**Say it aloud.** "Import torch dot n-n as n-n."

**What the name holds.** `torch.nn` is the sub-module of PyTorch that holds the neural-network building blocks ("nn" stands for "neural network"). `as nn` gives it the short name `nn`. **[from docs]** "If the module name is followed by `as`, then the name following `as` is bound directly to the imported module." ([The import statement](https://docs.python.org/3/reference/simple_stmts.html#the-import-statement)) The transcript confirms that `nn` and `torch.nn` are one object.

**Mechanics.** The central class is `nn.Module`. **[from docs]** "Base class for all neural network modules. Your models should also subclass this class." ([nn.Module](https://docs.pytorch.org/docs/stable/generated/torch.nn.Module.html)) Note the two meanings of "module": a Python module is a file; an `nn.Module` is a network building block that holds weights and a `forward` method. This section says **Python module** for the first and **module** for the second.

<!-- part0:imports -->
```text
== line 19: import torch.nn as nn ==
nn is torch.nn: True
lin = nn.Linear(3, 2)   isinstance(lin, nn.Module): True
  parameter weight shape (2, 3)
  parameter bias   shape (2,)
lin.weight = [[ -0.0043,   0.3097,  -0.4752], [ -0.4249,  -0.2224,   0.1548]]
lin.bias   = [ -0.0114,   0.4578]
lin(torch.tensor([1.0, 2.0, 3.0])) = [ -0.8219,   0.0526]
by hand, entry 0: (-0.0043)(1) + (0.3097)(2) + (-0.4752)(3) + (-0.0114) = -0.8219
```

`nn.Linear(3, 2)` is the smallest useful module: it turns 3 numbers into 2. The docs summarise it as "Applies an affine linear transformation to the incoming data" ([torch.nn](https://docs.pytorch.org/docs/stable/nn.html)). It owns two parameters: a weight of shape (2, 3) and a bias of shape (2,). Calling `lin(x)` computes, for each output, a weighted sum of the inputs plus a bias. The transcript does entry 0 by hand. Check it: (−0.0043)(1) = −0.0043; (0.3097)(2) = 0.6194; (−0.4752)(3) = −1.4256; the sum of those three is −0.8105; add the bias −0.0114 to get −0.8219. That agrees with the first entry of `lin(...)` printed to four decimals; the model uses unrounded weights. Lesson 3 teaches `nn.Linear` in full on lines 88 to 91.

**Where the file uses it.** In 31 places. Ten of them are `nn.Module` as the base of ten of the file's eleven classes (the eleventh, `TransformerConfig`, is a dataclass and not a network part). The others are the built-in modules of the table in T0.1: `nn.Linear`, `nn.Dropout`, `nn.LayerNorm`, `nn.Embedding`, `nn.ModuleList`, `nn.Identity`, and two functions under `nn.init` that set starting weights.

**Why the line is there.**

<!-- part0:removal -->
```text
line 19 removed: import torch.nn as nn
    fails at stage 1 run the file, on line 75: NameError: name 'nn' is not defined
    line 75: class MultiHeadAttention(nn.Module):
```

Line 75 is the first `class ...(nn.Module)`. The parentheses of a class statement are evaluated when the class is defined, so this also fails while the file loads.

**A common mistake.** Importing without `as` and then using the short name; or importing with `as` and then using the long name:

<!-- part0:mistakes -->
```text
import torch.nn as nn; torch.zeros(2)
    -> NameError: name 'torch' is not defined
import torch.nn; nn.Linear(3, 2)
    -> NameError: name 'nn' is not defined
import torch.nn; torch.nn.Linear(3, 2)
    -> no error
```

The third case works, and shows the rule: `import torch.nn` (no `as`) creates the name `torch`, the top-level package, and you reach the sub-module as `torch.nn`. Run the rule yourself:

```python
import math
import torch.nn as nn

print("math" in dir(), "nn" in dir(), "torch" in dir())
print(type(math).__name__, math.__name__, nn.__name__)
```

<!-- part0:pyout -->
```text
True True False
module math torch.nn
```

`dir()` lists the names in the current namespace. `torch` is not one of them.

✅ **Check yourself.** How many numbers does `nn.Linear(4, 8)` hold as parameters? *Worked answer: a weight of shape (8, 4), which is 32 numbers, plus a bias of shape (8,), which is 8 numbers: 40. It is the first layer of the tiny model's feed-forward network (line 118, lesson 4).*

### Line 20: `import torch.nn.functional as F`

<!-- lbl:code/transformer.py:20-20 -->
```python
import torch.nn.functional as F
```

**Say it aloud.** "Import torch dot n-n dot functional as capital F."

**What the name holds.** `torch.nn.functional` holds the same operations as `torch.nn`, as plain functions without stored weights. The short name `F` is a PyTorch convention.

**Mechanics.** The file uses one function, `F.relu`. **[from docs]** "Applies the rectified linear unit function element-wise." ([torch.nn.functional](https://docs.pytorch.org/docs/stable/nn.functional.html)) The **rectified linear unit**, ReLU, replaces each negative number with 0 and keeps the others: $\text{ReLU}(x) = \max(0, x)$.

<!-- part0:imports -->
```text
== line 20: import torch.nn.functional as F ==
F is torch.nn.functional: True
F.relu(torch.tensor([-1.0, 0.0, 2.0]))    = [0.0, 0.0, 2.0]
nn.ReLU()(torch.tensor([-1.0, 0.0, 2.0])) = [0.0, 0.0, 2.0]
F.relu is a function; nn.ReLU() is a ReLU with 0 parameters
```

By hand: max(0, −1) = 0; max(0, 0) = 0; max(0, 2) = 2. The transcript shows `[0.0, 0.0, 2.0]`. The module form `nn.ReLU()` gives the same result. ReLU has no weights, so the function form is enough.

**Where the file uses it.** Once, on line 123, inside the feed-forward network (lesson 4).

**Why the line is there.** This removal is the most dangerous of the six, because it fails last. The file loads. The model builds. The error appears only when data reaches line 123:

<!-- part0:removal -->
```text
line 20 removed: import torch.nn.functional as F
    fails at stage 3 forward pass, on line 123: NameError: name 'F' is not defined
    line 123: return self.w_2(self.dropout(F.relu(self.w_1(x))))
```

A missing name inside a function is found only when that function runs. That is one reason why tests must run the code and not only import it.

**A common mistake.** Function names in `F` are lower-case:

<!-- part0:mistakes -->
```text
import torch.nn.functional as F; F.Relu
    -> AttributeError: module 'torch.nn.functional' has no attribute 'Relu'
```

✅ **Check yourself.** What is `F.relu(torch.tensor([-3.0, 0.5]))`? *Worked answer: `[0.0, 0.5]`. The negative entry becomes 0 and the positive entry stays.*

### Lines 21 and 22

<!-- lbl:code/transformer.py:21-22 -->
```python


```

**Say it aloud.** "Two blank lines."

**Why they are there.** Python ignores blank lines between statements. **[from docs]** The style guide says: "Surround top-level function and class definitions with two blank lines." ([PEP 8](https://peps.python.org/pep-0008/#blank-lines)) Here they separate the imports from the first component, whose banner comment starts on line 23 (lesson 1). They are quoted so that the section covers every line of the file, and a test counts them.

### All six removals together

**[run here]** `part0.py removal`

<!-- part0:removal -->
```text
Blank one import line, then: (1) run the file, (2) build the tiny model, (3) one forward pass.

nothing removed                       -> all three stages pass; logits shape (1, 3, 8)
line 14 removed: import copy
    fails at stage 2 build the model, on line 166: NameError: name 'copy' is not defined
    line 166: [copy.deepcopy(EncoderLayer(cfg)) for _ in range(cfg.n_layers)])
line 15 removed: import math
    fails at stage 2 build the model, on line 235: NameError: name 'math' is not defined
    line 235: * (-math.log(10000.0) / d_model))               # (D/2,)
line 16 removed: from dataclasses import dataclass
    fails at stage 1 run the file, on line 26: NameError: name 'dataclass' is not defined
    line 26: @dataclass
line 18 removed: import torch
    fails at stage 1 run the file, on line 355: NameError: name 'torch' is not defined
    line 355: @torch.no_grad()
line 19 removed: import torch.nn as nn
    fails at stage 1 run the file, on line 75: NameError: name 'nn' is not defined
    line 75: class MultiHeadAttention(nn.Module):
line 20 removed: import torch.nn.functional as F
    fails at stage 3 forward pass, on line 123: NameError: name 'F' is not defined
    line 123: return self.w_2(self.dropout(F.relu(self.w_1(x))))
```

One experiment, three kinds of failure. Lines 16, 18 and 19 fail at stage 1, when the file loads, because a decorator or a class statement needs the name at once. Lines 14 and 15 fail at stage 2, when the model is built. Line 20 fails at stage 3, in the forward pass. The control row shows that the same procedure with nothing removed passes all three stages, so the failures come from the removed line and not from the procedure.

### Every use site, found by code

**[run here]** `part0.py uses`

<!-- part0:uses -->
```text
Uses of each imported name in code/transformer.py, found with ast (comments and
docstrings are not code, so they are not counted). [k] = the lesson that owns the line.

copy  (imported on line 14; 2 uses)
  copy.deepcopy                      166 [4]; 202 [5]

math  (imported on line 15; 3 uses)
  math.sqrt                          57 [2]; 222 [1]
  math.log                           235 [1]

dataclass  (imported on line 16; 1 uses)
  dataclass                          26 [1]

torch  (imported on line 18; 28 uses)
  torch.finfo                        63 [2]
  torch.arange                       232, 234 [1]
  torch.exp                          234 [1]
  torch.zeros                        236 [1]; 364 [7]
  torch.sin                          237 [1]
  torch.cos                          238 [1]
  torch.bool                         256 [2]; 364 [7]
  torch.ones                         256 [2]
  torch.tril                         256 [2]
  torch.optim.Adam                   327 [6]
  torch.optim.lr_scheduler.LambdaLR  328 [6]
  torch.no_grad                      344 [6]; 355, 376 [7]
  torch.full_like                    345 [6]
  torch.full                         363 [7]
  torch.long                         363 [7]
  torch.cat                          369, 400 [7]
  torch.tensor                       386, 395, 400 [7]
  torch.stack                        390 [7]
  torch.randint                      425, 426 [1]

nn  (imported on line 19; 31 uses)
  nn.Module                          75 [3]; 113, 129, 149, 162 [4]; 179, 198, 268 [5]; 214, 225 [1]
  nn.Linear                          88, 89, 90, 91 [3]; 118, 119 [4]; 279 [5]
  nn.Dropout                         92 [3]; 120, 137 [4]; 231 [1]
  nn.LayerNorm                       136, 168 [4]; 203 [5]
  nn.ModuleList                      165 [4]; 201 [5]
  nn.Identity                        168 [4]; 203 [5]
  nn.Embedding                       217 [1]
  nn.init.normal_                    296 [5]
  nn.init.xavier_uniform_            298 [5]

F  (imported on line 20; 1 uses)
  F.relu                             123 [4]
```

The script finds these with Python's `ast` module, which reads source code as a tree of statements and expressions. Parsed expression and statement nodes carry `lineno`, the source line where they start, counting from 1. The `ast.Name` nodes selected below are expression nodes; not every node in the tree has a line number. **[from docs]** [AST source locations](https://docs.python.org/3/library/ast.html#ast.AST.lineno). The idea fits in four lines:

```python
import ast

tree = ast.parse(open("code/transformer.py").read())
lines = sorted(n.lineno for n in ast.walk(tree) if isinstance(n, ast.Name) and n.id == "copy")
print(lines)
```

<!-- part0:pyout -->
```text
[166, 202]
```

A text search is not enough for this. A search for the letter `F` also matches `False` on line 37 and `FFN` on line 114. The tree distinguishes names from string literals; the `ast.Name` filter finds the one real use.

## T0.6 Follow one number by hand

The other lessons confirm every line by computing one entry by hand. Here is the method once, on the simplest line that uses an import: line 222, `self.lut(x) * math.sqrt(self.d_model)` (lesson 1 owns and teaches it). In words: look up the token's row in the embedding table, then multiply by √D.

**[run here]** `part0.py follow`

<!-- part0:follow -->
```text
src[0, 0] = 3  (the token id at batch 0, source position 0)
row 3 of the embedding table, model.src_embed.lut.weight[3]:
  [  0.1905,  -0.2276,  -1.1228,  -0.5206]
math.sqrt(D) = math.sqrt(4) = 2.0
by hand, each of the D = 4 numbers times 2.0:
    0.1905 x 2.0 =   0.3810
   -0.2276 x 2.0 =  -0.4552
   -1.1228 x 2.0 =  -2.2456
   -0.5206 x 2.0 =  -1.0412
the model's tensor, model.src_embed(src)[0, 0]:
  [  0.3810,  -0.4551,  -2.2455,  -1.0412]
largest difference between hand and model: 0.000091  (below 0.0002, the rounding of four decimals times 2: True)
```

The source token at position 0 is id 3. Row 3 of the table holds four numbers. √4 = 2. Each number is doubled. Two of the four hand results match the model to four decimals. Two differ in the last printed digit: −0.2276 × 2 = −0.4552, while the model prints −0.4551; and −1.1228 × 2 = −2.2456, while the model prints −2.2455. The reason is rounding, not an error. The table entries shown are rounded to four decimals. The model doubles the unrounded values. A rounding error of at most 0.00005 in an input becomes at most 0.0001 after doubling; the transcript uses the looser check of 0.0002. When you check by hand, always ask how large the rounding error can be before you call a difference a bug.

## T0.7 The map: which lesson owns which line

**[run here]** `part0.py ownership`

<!-- part0:ownership -->
```text
code/transformer.py: who owns which lines
lines     count  lesson  what the range contains
1-22         22    0     module docstring, six import lines
23-45        23    1     class TransformerConfig
46-71        26    2     def scaled_dot_product_attention
72-109       38    3     class MultiHeadAttention
110-175      66    4     class PositionwiseFeedForward, class SublayerConnection,
                         class EncoderLayer, class Encoder
176-210      35    5     class DecoderLayer, class Decoder
211-245      35    1     class Embeddings, class PositionalEncoding
246-264      19    2     def make_pad_mask, def make_causal_mask, def make_tgt_mask
265-314      50    5     class Transformer
315-351      37    6     def noam_lr, def make_optimizer_and_scheduler,
                         def label_smoothed_loss
352-411      60    7     def greedy_decode, def beam_search
412-427      16    1     def count_parameters, the `if __name__ == "__main__":` demo

code/transformer.py: 427 lines; every line owned exactly once: True
    lines per lesson: lesson 0: 22, lesson 1: 74, lesson 2: 45, lesson 3: 38, lesson 4: 66, lesson 5: 85, lesson 6: 37, lesson 7: 60; sum 427
code/02_train_reverse_task.py: 118 lines; every line owned exactly once: True
    lines per lesson: lesson 6: 118; sum 118
code/09_transformer_numpy_backprop.py: 883 lines; every line owned exactly once: True
    lines per lesson: lesson 8: 247, lesson 9: 367, lesson 10: 269; sum 883
```

The table comes from the section's ownership list, and the script proves two things about it for each of the three files: no line is left out, and no line is owned twice. Add the counts for `code/transformer.py` by hand: 22 + 74 + 45 + 38 + 66 + 85 + 37 + 60. Step by step: 22 + 74 = 96; 96 + 45 = 141; 141 + 38 = 179; 179 + 66 = 245; 245 + 85 = 330; 330 + 37 = 367; 367 + 60 = 427. The file has 427 lines.

The file's order is not the reading order. Lesson 1 owns three separate ranges (the configuration, the embeddings and positions, and the last 16 lines). The file defines small parts before the parts that use them. The lessons follow the path that data takes instead.

`test_section_coverage.py` checks the promise of the section: once all eleven lessons exist, the listings together cover every line of `code/transformer.py` and of `code/02_train_reverse_task.py`. Run it to see how much is covered today:

**[run here]**

```bash
OMP_NUM_THREADS=4 .venv/bin/python -m pytest code/transformer_lbl/test_section_coverage.py -q -p no:cacheprovider -rs
```

## T0.8 The call trace: what runs, and in what order

A **forward pass** is one run of the model from inputs to logits. You made a prediction in the 🧠 block. Before you look at the answer, also predict the order. Write down the first five things that run after `model(src, tgt_in)` is called. Use the component names of T0.1.

**How the trace is made.** The script uses two tools.

1. A **hook** is a function that PyTorch calls for you whenever a module runs. **[from docs]** `register_forward_pre_hook(hook)` registers a function with the signature `hook(module, args)` that runs before the module; `register_forward_hook(hook)` registers `hook(module, args, output)` that runs after it; each returns "a handle that can be used to remove the added hook by calling `handle.remove()`" ([nn.Module](https://docs.pytorch.org/docs/stable/generated/torch.nn.Module.html)). The script puts both hooks on all modules of the tiny model.
2. Plain functions such as `make_pad_mask` are not modules, so no hook sees them. For those the script uses Python's profiler switch. **[from docs]** `sys.setprofile` sets a function that Python calls with `'call'` when "a function is called" and `'return'` when "a function … is about to return" ([sys.setprofile](https://docs.python.org/3/library/sys.html#sys.setprofile)). The script keeps only the events whose code lives in `code/transformer.py`.

The line ranges come from `inspect.getsourcelines`, which returns "a list of source lines and starting line number for an object" **[from docs]** ([inspect](https://docs.python.org/3/library/inspect.html#inspect.getsourcelines)). For one of the file's own classes, the range is its `forward` method. For a built-in module such as `nn.Linear`, the range is the line of this file that created it.

A hook on a three-number example, before the real thing:

```python
import torch
import torch.nn as nn

lin = nn.Linear(3, 2)

def report(module, args, output):
    print(type(module).__name__, tuple(args[0].shape), "->", tuple(output.shape))

handle = lin.register_forward_hook(report)
y = lin(torch.zeros(5, 3))
handle.remove()
y = lin(torch.zeros(5, 3))
print("the second call printed nothing: the hook was removed")
```

<!-- part0:pyout -->
```text
Linear (5, 3) -> (5, 2)
the second call printed nothing: the hook was removed
```

Now the full trace. Column `#` is the order in which calls start. `lines` is where the code is. `L` is the lesson that owns those lines. The indent shows which call is inside which. Names in square brackets are module classes; names followed by `()` are plain functions. After `::` come the input shapes, an arrow, and the output shapes.

**[run here]** `part0.py trace`

<!-- part0:trace -->
```text
 #  lines    L  call (indented by depth)  ::  input shapes -> output shapes
 1  306-312  5  model [Transformer]  ::  (1, 4), (1, 3) -> (1, 3, 8)
 2  249-251  2    make_pad_mask()  ::  (1, 4), 0 -> (1, 1, 1, 4)
 3  260-262  2    make_tgt_mask()  ::  (1, 3), 0 -> (1, 1, 3, 3)
 4  249-251  2      make_pad_mask()  ::  (1, 3), 0 -> (1, 1, 1, 3)
 5  254-257  2      make_causal_mask()  ::  3, cpu -> (1, 1, 3, 3)
 6  300-301  5    encode()  ::  (1, 4), (1, 1, 1, 4) -> (1, 4, 4)
 7  220-222  1      src_embed [Embeddings]  ::  (1, 4) -> (1, 4, 4)
 8  217      1        src_embed.lut [Embedding]  ::  (1, 4) -> (1, 4, 4)
 9  242-243  1      pos_enc [PositionalEncoding]  ::  (1, 4, 4) -> (1, 4, 4)
10  231      1        pos_enc.dropout [Dropout]  ::  (1, 4, 4) -> (1, 4, 4)
11  170-173  4      encoder [Encoder]  ::  (1, 4, 4), (1, 1, 1, 4) -> (1, 4, 4)
12  157-159  4        encoder.layers.0 [EncoderLayer]  ::  (1, 4, 4), (1, 1, 1, 4) -> (1, 4, 4)
13  140-143  4          encoder.layers.0.sub1 [SublayerConnection]  ::  (1, 4, 4), fn -> (1, 4, 4)
14  158      4            lambda()  ::  (1, 4, 4) -> (1, 4, 4)
15  100-107  3              encoder.layers.0.self_attn [MultiHeadAttention]  ::  (1, 4, 4), (1, 4, 4), (1, 4, 4), (1, 1, 1, 4) -> (1, 4, 4)
16  88       3                encoder.layers.0.self_attn.w_q [Linear]  ::  (1, 4, 4) -> (1, 4, 4)
17  95-98    3                _split()  ::  (1, 4, 4) -> (1, 2, 4, 2)
18  89       3                encoder.layers.0.self_attn.w_k [Linear]  ::  (1, 4, 4) -> (1, 4, 4)
19  95-98    3                _split()  ::  (1, 4, 4) -> (1, 2, 4, 2)
20  90       3                encoder.layers.0.self_attn.w_v [Linear]  ::  (1, 4, 4) -> (1, 4, 4)
21  95-98    3                _split()  ::  (1, 4, 4) -> (1, 2, 4, 2)
22  49-69    2                scaled_dot_product_attention()  ::  (1, 2, 4, 2), (1, 2, 4, 2), (1, 2, 4, 2), (1, 1, 1, 4), Dropout -> (1, 2, 4, 2), (1, 2, 4, 4)
23  92       3                  encoder.layers.0.self_attn.dropout [Dropout]  ::  (1, 2, 4, 4) -> (1, 2, 4, 4)
24  91       3                encoder.layers.0.self_attn.w_o [Linear]  ::  (1, 4, 4) -> (1, 4, 4)
25  137      4            encoder.layers.0.sub1.dropout [Dropout]  ::  (1, 4, 4) -> (1, 4, 4)
26  136      4            encoder.layers.0.sub1.norm [LayerNorm]  ::  (1, 4, 4) -> (1, 4, 4)
27  140-143  4          encoder.layers.0.sub2 [SublayerConnection]  ::  (1, 4, 4), PositionwiseFeedForward -> (1, 4, 4)
28  122-123  4            encoder.layers.0.ffn [PositionwiseFeedForward]  ::  (1, 4, 4) -> (1, 4, 4)
29  118      4              encoder.layers.0.ffn.w_1 [Linear]  ::  (1, 4, 4) -> (1, 4, 8)
30  120      4              encoder.layers.0.ffn.dropout [Dropout]  ::  (1, 4, 8) -> (1, 4, 8)
31  119      4              encoder.layers.0.ffn.w_2 [Linear]  ::  (1, 4, 8) -> (1, 4, 4)
32  137      4            encoder.layers.0.sub2.dropout [Dropout]  ::  (1, 4, 4) -> (1, 4, 4)
33  136      4            encoder.layers.0.sub2.norm [LayerNorm]  ::  (1, 4, 4) -> (1, 4, 4)
34  168      4        encoder.norm [Identity]  ::  (1, 4, 4) -> (1, 4, 4)
35  303-304  5    decode()  ::  (1, 3), (1, 4, 4), (1, 1, 1, 4), (1, 1, 3, 3) -> (1, 3, 4)
36  220-222  1      tgt_embed [Embeddings]  ::  (1, 3) -> (1, 3, 4)
37  217      1        tgt_embed.lut [Embedding]  ::  (1, 3) -> (1, 3, 4)
38  242-243  1      pos_enc [PositionalEncoding]  ::  (1, 3, 4) -> (1, 3, 4)
39  231      1        pos_enc.dropout [Dropout]  ::  (1, 3, 4) -> (1, 3, 4)
40  205-208  5      decoder [Decoder]  ::  (1, 3, 4), (1, 4, 4), (1, 1, 1, 4), (1, 1, 3, 3) -> (1, 3, 4)
41  189-195  5        decoder.layers.0 [DecoderLayer]  ::  (1, 3, 4), (1, 4, 4), (1, 1, 1, 4), (1, 1, 3, 3) -> (1, 3, 4)
42  140-143  4          decoder.layers.0.sub1 [SublayerConnection]  ::  (1, 3, 4), fn -> (1, 3, 4)
43  191      5            lambda()  ::  (1, 3, 4) -> (1, 3, 4)
44  100-107  3              decoder.layers.0.self_attn [MultiHeadAttention]  ::  (1, 3, 4), (1, 3, 4), (1, 3, 4), (1, 1, 3, 3) -> (1, 3, 4)
45  88       3                decoder.layers.0.self_attn.w_q [Linear]  ::  (1, 3, 4) -> (1, 3, 4)
46  95-98    3                _split()  ::  (1, 3, 4) -> (1, 2, 3, 2)
47  89       3                decoder.layers.0.self_attn.w_k [Linear]  ::  (1, 3, 4) -> (1, 3, 4)
48  95-98    3                _split()  ::  (1, 3, 4) -> (1, 2, 3, 2)
49  90       3                decoder.layers.0.self_attn.w_v [Linear]  ::  (1, 3, 4) -> (1, 3, 4)
50  95-98    3                _split()  ::  (1, 3, 4) -> (1, 2, 3, 2)
51  49-69    2                scaled_dot_product_attention()  ::  (1, 2, 3, 2), (1, 2, 3, 2), (1, 2, 3, 2), (1, 1, 3, 3), Dropout -> (1, 2, 3, 2), (1, 2, 3, 3)
52  92       3                  decoder.layers.0.self_attn.dropout [Dropout]  ::  (1, 2, 3, 3) -> (1, 2, 3, 3)
53  91       3                decoder.layers.0.self_attn.w_o [Linear]  ::  (1, 3, 4) -> (1, 3, 4)
54  137      4            decoder.layers.0.sub1.dropout [Dropout]  ::  (1, 3, 4) -> (1, 3, 4)
55  136      4            decoder.layers.0.sub1.norm [LayerNorm]  ::  (1, 3, 4) -> (1, 3, 4)
56  140-143  4          decoder.layers.0.sub2 [SublayerConnection]  ::  (1, 3, 4), fn -> (1, 3, 4)
57  193      5            lambda()  ::  (1, 3, 4) -> (1, 3, 4)
58  100-107  3              decoder.layers.0.cross_attn [MultiHeadAttention]  ::  (1, 3, 4), (1, 4, 4), (1, 4, 4), (1, 1, 1, 4) -> (1, 3, 4)
59  88       3                decoder.layers.0.cross_attn.w_q [Linear]  ::  (1, 3, 4) -> (1, 3, 4)
60  95-98    3                _split()  ::  (1, 3, 4) -> (1, 2, 3, 2)
61  89       3                decoder.layers.0.cross_attn.w_k [Linear]  ::  (1, 4, 4) -> (1, 4, 4)
62  95-98    3                _split()  ::  (1, 4, 4) -> (1, 2, 4, 2)
63  90       3                decoder.layers.0.cross_attn.w_v [Linear]  ::  (1, 4, 4) -> (1, 4, 4)
64  95-98    3                _split()  ::  (1, 4, 4) -> (1, 2, 4, 2)
65  49-69    2                scaled_dot_product_attention()  ::  (1, 2, 3, 2), (1, 2, 4, 2), (1, 2, 4, 2), (1, 1, 1, 4), Dropout -> (1, 2, 3, 2), (1, 2, 3, 4)
66  92       3                  decoder.layers.0.cross_attn.dropout [Dropout]  ::  (1, 2, 3, 4) -> (1, 2, 3, 4)
67  91       3                decoder.layers.0.cross_attn.w_o [Linear]  ::  (1, 3, 4) -> (1, 3, 4)
68  137      4            decoder.layers.0.sub2.dropout [Dropout]  ::  (1, 3, 4) -> (1, 3, 4)
69  136      4            decoder.layers.0.sub2.norm [LayerNorm]  ::  (1, 3, 4) -> (1, 3, 4)
70  140-143  4          decoder.layers.0.sub3 [SublayerConnection]  ::  (1, 3, 4), PositionwiseFeedForward -> (1, 3, 4)
71  122-123  4            decoder.layers.0.ffn [PositionwiseFeedForward]  ::  (1, 3, 4) -> (1, 3, 4)
72  118      4              decoder.layers.0.ffn.w_1 [Linear]  ::  (1, 3, 4) -> (1, 3, 8)
73  120      4              decoder.layers.0.ffn.dropout [Dropout]  ::  (1, 3, 8) -> (1, 3, 8)
74  119      4              decoder.layers.0.ffn.w_2 [Linear]  ::  (1, 3, 8) -> (1, 3, 4)
75  137      4            decoder.layers.0.sub3.dropout [Dropout]  ::  (1, 3, 4) -> (1, 3, 4)
76  136      4            decoder.layers.0.sub3.norm [LayerNorm]  ::  (1, 3, 4) -> (1, 3, 4)
77  203      5        decoder.norm [Identity]  ::  (1, 3, 4) -> (1, 3, 4)
78  279      5    generator [Linear]  ::  (1, 3, 4) -> (1, 3, 8)
78 calls: 57 module calls (seen by hooks) + 21 plain function calls (seen by the profiler)
```

Read the trace with these seven observations. Each is a row you can point at.

1. **The masks come first** (rows 2 to 5). Before any embedding, lines 309 and 310 build `src_mask`, shape (1, 1, 1, 4), and `tgt_mask`, shape (1, 1, 3, 3). `make_tgt_mask` calls the other two mask functions (rows 4 and 5).
2. **The encoder runs completely before the decoder starts** (rows 6 to 34, then 35 to 77). The encoder's output, shape (1, 4, 4), is the `memory` that row 35 receives as its second input.
3. **`pos_enc` runs twice** (rows 9 and 38). There is one positional-encoding module, and both sides use it. The file creates it once, on line 274.
4. **Inside attention, the order is always the same** (rows 15 to 24): `w_q`, split; `w_k`, split; `w_v`, split; `scaled_dot_product_attention`; `w_o`. The split turns (1, 4, 4) into (1, 2, 4, 2): the (B, S, D) to (B, H, S, Dk) regrouping of T0.2.
5. **One row has two different lengths** (row 65). In the decoder's cross-attention, the queries have shape (1, 2, 3, 2), with T = 3 positions, and the keys and values have shape (1, 2, 4, 2), with S = 4 positions. The weights that come out have shape (1, 2, 3, 4): (B, H, T, S). This is the only place where the target reads the source.
6. **The feed-forward network widens, then narrows** (rows 29 to 31): (1, 4, 4) to (1, 4, 8) to (1, 4, 4). The middle width 8 is `d_ff`.
7. **Some calls change nothing here** (rows 10, 34, 77 and the other Dropout rows). Dropout does nothing in evaluation mode (and the tiny model's dropout rate is 0.0, so it would do nothing in training mode too), and `Identity` returns its input. They still run, so they are in the trace. Lessons 4 and 5 say when they matter.

The `L` column shows why one forward pass needs lessons 1 to 5: the rows jump between lessons, because large parts call small parts.

✅ **Check yourself.** Rows 42 and 56 show `fn` as an input, and rows 27 and 70 show `PositionwiseFeedForward`. What is being passed? *Worked answer: `SublayerConnection.forward(x, sublayer)` takes the sub-layer itself as its second argument and calls it (lines 140 to 143). For attention the sub-layer is a small unnamed function, a lambda (lines 158, 191, 193), printed as `fn`. For the feed-forward network it is the module itself. Lesson 4 teaches both.*

### 🔬 Do: an experiment, end to end

**Question.** How does the number of calls in one forward pass depend on the number of layers, and does it depend on the random seed?

**Hypothesis.** Each added layer adds the same fixed number of calls, and the seed changes nothing, because the seed changes the weights' values and not the code path.

**Prediction.** Write three numbers in your log before you run anything: total calls for `n_layers` = 1, 2 and 3. Use your first 🧠 prediction as the one-layer total. Add your predicted increase to that first prediction to obtain the two-layer total. Then predict the three-layer total.

**Design.** The variable is `n_layers` (1, 2, 3), which sets both the encoder and the decoder depth. Everything else is the tiny configuration and the tiny batch. The control is the seed: each setting runs with seeds 0, 1 and 2. The **metric** is the count of calls recorded by the tracer, split into module calls and plain-function calls. The variance source is the seed; the script reports the range across seeds.

**Command.** Your output goes under `work/`; the script refuses a path under `runs/`.

**[run here]**

```bash
mkdir -p work/day0/transformer_lbl/part0
OMP_NUM_THREADS=4 .venv/bin/python code/transformer_lbl/part0.py experiment --out work/day0/transformer_lbl/part0/trace_counts.txt
```

**run here; the author's reference output, also saved in [runs/transformer_lbl_20261208/part0/ (local/historical artifact omitted)]**

<!-- part0:experiment -->
```text
n_layers seed module calls function calls  total
       1    0           57             21     78
       1    1           57             21     78
       1    2           57             21     78
       2    0          100             36    136
       2    1          100             36    136
       2    2          100             36    136
       3    0          143             51    194
       3    1          143             51    194
       3    2          143             51    194
range across seeds, at every n_layers: 0 calls
one more layer adds 43 module calls and 15 function calls (1 -> 2), 43 and 15 (2 -> 3)
total = 20 + 58 x n_layers gives 78, 136, 194; measured 78, 136, 194
```

**Analysis.** The range across seeds is 0 calls at every depth: the measurement has no spread, so the differences between depths are exact. Each added layer adds 58 calls. Check 58 from the trace in T0.8 by hand. One encoder layer is rows 12 to 33: 33 − 12 + 1 = 22 calls. One decoder layer is rows 41 to 76: 76 − 41 + 1 = 36 calls. 22 + 36 = 58. The part that does not repeat is 78 − 58 = 20 calls: the model itself, the masks, the embeddings and positions on both sides, the two stacks, their two final `Identity` modules, `encode`, `decode` and the generator. So the rule is total = 20 + 58 × `n_layers`, and the last line of the transcript confirms it at all three depths.

**What would change your mind.** The hypothesis is wrong if any seed gives a different count at the same depth, or if the step from 2 to 3 layers differs from the step from 1 to 2. Neither happened.

**What it does not show.** A call count is not a cost. A call on the paper's base model does far more arithmetic than a call here, and the count says nothing about time or memory. The count also depends on what the tracer chooses to count: hooks see modules, the profiler sees this file's plain functions, and operations such as `@` or `softmax` inside a function are not counted at all. Dropout calls are counted although they do nothing in evaluation mode.

## T0.9 The data flow, with a shape on every arrow

The trace is long. The same forward pass as a diagram, with only the main steps:

**[run here]** `part0.py diagram`

<!-- part0:diagram -->
```text
ENCODER SIDE                                        DECODER SIDE
src (B, S) = (1, 4)                                 tgt_in (B, T) = (1, 3)
  |  src_embed, lines 214-222                         |  tgt_embed, lines 214-222
  v                                                   v
(B, S, D) = (1, 4, 4)                               (B, T, D) = (1, 3, 4)
  |  pos_enc, lines 225-243                           |  pos_enc, lines 225-243
  v                                                   v
(B, S, D) = (1, 4, 4)                               (B, T, D) = (1, 3, 4)
  |  encoder, lines 149-173                           |  decoder, lines 179-208
  |    mask: src_mask (B, 1, 1, S) = (1, 1, 1, 4)     |    mask: tgt_mask (B, 1, T, T) = (1, 1, 3, 3)
  v                                                   |    mask: src_mask (B, 1, 1, S) = (1, 1, 1, 4)
memory (B, S, D) = (1, 4, 4)  ------>                 |    reads memory (B, S, D) = (1, 4, 4)
                                                      v
                                                    (B, T, D) = (1, 3, 4)
                                                      |  generator, line 279
                                                      v
                                                    logits (B, T, V) = (1, 3, 8)
```

![One forward pass of the tiny model as boxes and arrows; each arrow is labelled with its shape in letters and in numbers](figures/tlbl0_dataflow.png)

The figure is drawn by `part0.py figure --out tutorial/figures/tlbl0_dataflow.png` from the same tensors. The two pictures run in opposite directions. Read the text diagram from the top of each column down: the token ids are in its first row and the logits in its last. Read the figure from the bottom of each column up: the token ids are in its bottom boxes and the logits in its top box. The source side ends in `memory`. The decoder side reads `memory` and ends in the logits.

Compare with the paper's Figure 1 ("The Transformer - model architecture"). The paper draws the encoder on the left and the decoder on the right, with inputs at the bottom, as the figure here does. The paper's figure adds a softmax after the final linear layer. This code leaves the softmax to the loss function (lines 307 and 308: "Softmax is applied inside the loss").

The same information as a shape ledger. This is the form you keep on paper:

**[run here]** `part0.py flow`

<!-- part0:flow -->
```text
name                letters        numbers       lines    how it is made
src                 (B, S)         (1, 4)        -        the batch of source token ids
tgt_in              (B, T)         (1, 3)        -        the target ids, shifted right
src_mask            (B, 1, 1, S)   (1, 1, 1, 4)  249-251  make_pad_mask(src)
tgt_mask            (B, 1, T, T)   (1, 1, 3, 3)  260-262  make_tgt_mask(tgt_in)
src_embedded        (B, S, D)      (1, 4, 4)     220-222  src_embed(src): look up, times sqrt(D)
src_positioned      (B, S, D)      (1, 4, 4)     242-243  pos_enc(...): add the position pattern
q_split             (B, H, S, Dk)  (1, 2, 4, 2)  95-101   encoder self-attention: w_q, then _split
enc_attn_weights    (B, H, S, S)   (1, 2, 4, 4)  56-69    encoder self-attention weights
memory              (B, S, D)      (1, 4, 4)     300-301  encoder(...): the encoder's output
tgt_embedded        (B, T, D)      (1, 3, 4)     220-222  tgt_embed(tgt_in)
tgt_positioned      (B, T, D)      (1, 3, 4)     242-243  pos_enc(...)
self_attn_weights   (B, H, T, T)   (1, 2, 3, 3)  56-69    decoder masked self-attention weights
cross_attn_weights  (B, H, T, S)   (1, 2, 3, 4)  56-69    decoder cross-attention weights
decoder_out         (B, T, D)      (1, 3, 4)     303-304  decoder(...): the decoder's output
logits              (B, T, V)      (1, 3, 8)     312      generator(...): one score per token id
every row: the letters, with B=1, S=4, T=3, D=4, H=2, Dk=2, V=8, equal the tensor's real shape (asserted).
```

Say three rows aloud. "Source mask: B by one by one by S, one by one by one by four, made by make-pad-mask on lines 249 to 251." "Cross-attention weights: B by H by T by S, one by two by three by four." "Logits: B by T by V, one by three by eight, made by the generator on line 312."

The script does not trust the letters. For every row it replaces each letter by its value and asserts that the result equals the real tensor's shape.

### 🛠 Build: the artefact

The artefact is **your own shape ledger** for a batch that you choose: `work/day0/transformer_lbl/part0/ledger.txt`. It proves that you can predict every shape of a forward pass before the code runs.

Rules. Choose your own source sentence and target input from the token ids 0 to 7. Both sequences must be nonempty and contain at most 16 tokens each: the tiny configuration precomputes only 16 positions. The target input must start with 1 (`<bos>`). Your S must not be 4, your T must not be 3 or 4, and S must differ from T. Thus S, T and D have different lengths. A copy of this lesson's numbers cannot pass; the author's ledger for the lesson's batch at `runs/transformer_lbl_20261208/part0/ledger_lesson_batch.txt` is an example of the format, and the check refuses it. Do not copy shapes from a run: write them from the letters, then check.

Create the file with your editor in this format (the values after `src:` and `tgt_in:` are token ids; the values after every other name are the shape you predict):

Write shapes as bare integers separated by spaces, without parentheses or brackets. For example, for S = 5, shape `(1, 1, 1, 5)` becomes the file row `src_mask: 1 1 1 5`. Replace each `<shape>` below in that form.

```text
src: <your source token ids, separated by spaces>
tgt_in: <your target input ids, starting with 1>
src_mask: <shape>
tgt_mask: <shape>
src_embedded: <shape>
memory: <shape>
q_split: <shape>
self_attn_weights: <shape>
cross_attn_weights: <shape>
decoder_out: <shape>
logits: <shape>
```

`q_split` is the encoder's split queries; `self_attn_weights` and `cross_attn_weights` are the decoder's two attention-weight tensors.

**Done when** this command prints `PASS` and exits with status 0. On a fresh clone the file does not exist and the command fails.

**[run here]**

```bash
OMP_NUM_THREADS=4 .venv/bin/python code/transformer_lbl/part0.py check-ledger work/day0/transformer_lbl/part0/ledger.txt && echo DONE
```

When a row fails, the check tells you how many axes the tensor has and nothing more. Go back to the ledger above, find the letters for that row, and substitute your own S and T.

## T0.10 Glossary of the section

Each term has one sentence and the lesson that teaches it. Numbers 1 to 10 link to the sibling lessons: [1](00_transformer_line_by_line_1_config_embeddings_positions.md), [2](00_transformer_line_by_line_2_attention_and_masks.md), [3](00_transformer_line_by_line_3_multi_head_attention.md), [4](00_transformer_line_by_line_4_feed_forward_residual_norm_encoder.md), [5](00_transformer_line_by_line_5_decoder_and_full_model.md), [6](00_transformer_line_by_line_6_loss_schedule_training_step.md), [7](00_transformer_line_by_line_7_greedy_and_beam_decoding.md), [8](00_transformer_line_by_line_8_backward_pass_part_1.md), [9](00_transformer_line_by_line_9_backward_pass_part_2.md), [10](00_transformer_line_by_line_10_whole_model_by_hand.md). "0" is this lesson.

| Term | One sentence | Lesson |
|---|---|---|
| Adam | An optimizer that scales each weight's update by running averages of its gradient and squared gradient. | 6 |
| Attention | An operation that mixes positions' value vectors using weights from queries and keys; before dropout, the mix is a weighted average. | 2 |
| Attention weights | The non-negative weights on key values, summing to 1 along the key axis before dropout; this code stores them after dropout, which can change that sum during training. | 2 |
| Auto-regressive | Producing one token at a time, with each new token depending on the tokens already produced. | 0, 7 |
| Axis | One direction of a tensor along which positions are counted. | 0 |
| Backward pass | The computation of the loss's derivative with respect to every weight, from the output back to the input. | 8, 9 |
| Batch | A group of sequences processed in one call; its size is B. | 0 |
| Beam search | A decoding method that keeps the `k` best partial outputs at each step. | 7 |
| Bias | The number a linear layer adds after the weighted sum. | 3 |
| `<bos>`, `<eos>` | Special tokens that mark the beginning and the end of a sequence. | 0, 6 |
| Broadcasting | The rule that lets tensors of different shapes combine by repeating axes of length 1. | 2 |
| Buffer | A tensor stored in a module that is saved and moved with it and is not trained. | 1 |
| Causal mask | A mask that stops a target position from looking at later positions. | 2 |
| Class | A template for objects, with data and methods. | 0, 1 |
| Configuration | The object that holds the model's sizes and switches. | 1 |
| Cross-attention | Attention in which the queries come from the decoder and the keys and values from the encoder's output. | 5 |
| Cross-entropy | The loss that is the negative log of the probability the model gives to the true token. | 6 |
| Dataclass | A class whose `__init__`, `__repr__` and `__eq__` Python writes from its field list. | 0, 1 |
| Decoder | The half of the model that produces the target sequence. | 5 |
| Decorator | A function applied to a class or function with `@name` on the line above it. | 0, 1 |
| Deep copy | A recursive copy of contained objects according to their copying rules; our nested-list example gets new outer and inner lists. | 0, 4 |
| `d_ff` | The width of the middle of the feed-forward network. | 4 |
| `d_model` (D) | The number of values that represent one position. | 0, 1 |
| `d_k` (Dk) | The number of values per position inside one attention head; D ÷ H. | 0, 3 |
| Docstring | A string that is the first statement of a module, class or function and describes it. | 0 |
| Dot product | The sum of the products of matching entries of two vectors. | 2 |
| Dropout | Setting random entries to zero and scaling the surviving entries up during training; it does nothing in evaluation mode. | 4 |
| Embedding | A table with one learned vector per token id, and the act of looking a token up in it. | 1 |
| Encoder | The half of the model that reads the source sequence. | 4 |
| Feed-forward network | Two linear layers with a ReLU between them, applied to each position separately. | 4 |
| Forward pass | One run of the model from inputs to outputs. | 0, 5 |
| Generator | The final linear layer that turns each D-vector into V logits. | 5 |
| Gradient | The list of derivatives of the loss with respect to each weight. | 8 |
| Greedy decoding | Decoding that takes the highest-scoring token at each step. | 7 |
| Head | One of the H parallel attentions inside multi-head attention. | 3 |
| Hook | A function that PyTorch calls whenever a chosen module runs. | 0 |
| Import | The statement that loads a Python module and names it. | 0 |
| Key, query, value | The three roles a vector plays in attention: what is asked (query), what is matched against (key), what is returned (value). | 2 |
| Label smoothing | Training against a target that puts a little probability on the wrong tokens. | 6 |
| Layer | One repeated block of the encoder or decoder. | 4, 5 |
| Layer normalisation | Subtracting each vector's mean, dividing by the square root of its variance plus epsilon, then applying a learned scale and shift to each entry. | 4 |
| Learning-rate schedule | The rule that sets the update size at each training step. | 6 |
| Length penalty | A division that stops beam search from preferring short outputs. | 7 |
| Linear layer | A module that multiplies by a weight matrix and adds a bias. | 0, 3 |
| Logits | The model's raw scores, one per vocabulary token, before softmax. | 0, 5 |
| Loss | One number that measures how wrong the model's output is. | 6 |
| Mask | A tensor of `True`/`False` that says which positions may be attended to. | 2 |
| Memory | The encoder's output, which the decoder reads. | 0, 5 |
| Module | A network building block that derives from `nn.Module`; a *Python module* is a file. | 0, 3 |
| Multi-head attention | H attentions run in parallel on slices of the vectors, then joined. | 3 |
| Padding | Filler tokens (id 0) that make the sequences of a batch equally long. | 0, 2 |
| Parameter (weight) | A number in the model that training changes. | 0, 1 |
| Positional encoding | A fixed vector added to each embedding that depends only on the position. | 1 |
| Post-norm, pre-norm | Whether layer normalisation comes after the residual addition (the paper) or before the sub-layer. | 4 |
| ReLU | The function max(0, x). | 0, 4 |
| Residual connection | Adding a sub-layer's input to its output. | 4 |
| Scaled dot-product attention | Attention whose scores are dot products divided by √d_k (the paper's Equation 1). | 2 |
| Self-attention | Attention in which queries, keys and values come from the same sequence. | 2, 4 |
| Shape | The list of a tensor's axis lengths. | 0 |
| Shape ledger | A table of name, shape in letters and shape in numbers, kept while reading code. | 0 |
| Shifted right | For an unpadded target, prepend `<bos>` and remove the final target token to form the decoder input, so input position `t` predicts `tgt_out[t]`. | 6 |
| Softmax | The function that turns a list of scores into positive numbers that sum to 1. | 2 |
| Source, target | The sequence the model reads, and the sequence it writes. | 0 |
| Sub-layer | One attention or one feed-forward network inside a layer. | 4 |
| Tensor | A block of numbers of one data type arranged along axes. | 0 |
| Token, token id | A piece of text, and the whole number that stands for it. | 0, 1 |
| Vocabulary (V) | The set of all token ids. | 0, 1 |
| Warm-up | The first training steps, in which the learning rate rises. | 6 |
| Weight tying | Using one matrix for both embeddings and the generator. | 5 |
| Xavier initialisation | A rule for the size of the random starting weights of a matrix. | 5 |

## T0.11 A reading plan

All times are **estimates (my estimate)**, for a reader who runs every command, says every line aloud and does each hand calculation on paper. Your times will differ; log them.

| Sitting | What | Estimated time |
|---|---|---|
| 1 | Lesson 0, T0.1 to T0.3: jobs, letters, reading aloud | 1 h |
| 2 | Lesson 0, T0.4 to T0.6: docstring, imports, one number by hand | 1.5 h |
| 3 | Lesson 0, T0.7 to T0.11 and the five blocks: map, trace, ledger | 1.5 h |
| 4–5 | [Lesson 1](00_transformer_line_by_line_1_config_embeddings_positions.md): configuration, embeddings, positions (74 lines) | 4 h |
| 6–7 | [Lesson 2](00_transformer_line_by_line_2_attention_and_masks.md): attention and masks (45 lines) | 4 h |
| 8 | [Lesson 3](00_transformer_line_by_line_3_multi_head_attention.md): multi-head attention (38 lines) | 3 h |
| 9–10 | [Lesson 4](00_transformer_line_by_line_4_feed_forward_residual_norm_encoder.md): feed-forward, residual, norm, encoder (66 lines) | 4 h |
| 11–12 | [Lesson 5](00_transformer_line_by_line_5_decoder_and_full_model.md): decoder and full model (85 lines) | 4 h |
| 13–15 | [Lesson 6](00_transformer_line_by_line_6_loss_schedule_training_step.md): loss, schedule, training step (37 + 118 lines) | 5 h |
| 16–17 | [Lesson 7](00_transformer_line_by_line_7_greedy_and_beam_decoding.md): greedy and beam decoding (60 lines) | 4 h |
| 18–21 | [Lessons 8](00_transformer_line_by_line_8_backward_pass_part_1.md) and [9](00_transformer_line_by_line_9_backward_pass_part_2.md): the backward pass (614 lines of NumPy) | 10 h |
| 22–23 | [Lesson 10](00_transformer_line_by_line_10_whole_model_by_hand.md): the whole model by hand | 4 h |

The line counts are from the ownership transcript in T0.7. The order follows the data: lessons 1 to 5 are the forward pass in the order of the trace, 6 is training, 7 is generation, 8 to 10 are the derivatives. Do not skip ahead to 5; rows 13 to 26 of the trace show that the full model is mostly lessons 2, 3 and 4 running inside it.

**Ready to go on when** you can do three things without notes: say the job of every component in T0.1; write the seven shape letters with their tiny-model values; and fill the ledger of T0.9 for a batch of your own and pass the check.

### 🗣 Speak: explain it out loud

**1. The whole Transformer aloud in two minutes.** Record yourself. A 2-minute explanation at a calm pace is about 280 words. Use the skeleton claim → why → evidence → caveat. A model script; replace its sentences with your own and keep its order:

> *Claim.* "A Transformer takes source token ids and the target ids so far, and returns a score for every possible next token at every target position.
> *Why, in the order the code runs.* First it builds two masks: one hides padding, one also hides the future from the decoder. Then the encoder side. Each source id is looked up in a table to get D numbers and multiplied by root D. A fixed sine and cosine pattern is added so that position matters. Each encoder layer does two things. With dropout off, self-attention lets each position take a weighted average of the allowed source positions; it is done in H heads on slices of D-k numbers and joined again. Then a feed-forward network changes each position alone. After each of the two, the input is added back and the result is normalised. The encoder's output is called memory. Then the decoder side. The target ids are embedded and positioned in the same way. Each decoder layer does three things: masked self-attention over the target so far, cross-attention in which target positions query the memory, and a feed-forward network, each with add and normalise. A last linear layer turns each D-vector into V scores, the logits.
> *Evidence.* On our tiny model I traced it: one forward pass is 78 calls, and shapes go from B by S, one by four, to B by T by V, one by three by eight.
> *Caveat.* That trace shows order and shapes on an untrained model. It does not show that the model has learned anything; training is a separate loop that compares the logits with the true next tokens."

**2. Whiteboard task.** From memory, draw the two columns of T0.9 and write a shape in letters on every arrow. Then write the three lines of numbers B, S, T, D, H, Dk, V for the tiny model.

**3. Abstract (at most 150 words, paper voice, about the measured result).** Model: "We instrument a 427-line PyTorch implementation of the Transformer with forward hooks and a profiler and record every call in one forward pass. For a configuration with one encoder layer and one decoder layer (d_model 4, 2 heads), a pass over one source sequence of length 4 and one target of length 3 makes 78 calls: 57 module calls and 21 plain-function calls. The count is linear in depth, 20 + 58 × n_layers, measured at depths 1 to 3, and identical across three seeds (range 0). The count is a property of the code path, and it does not measure arithmetic cost; operations inside functions are not counted." Write your own with your own numbers from `trace_counts.txt`.

**4. Follow-up questions a senior researcher would ask.**

- "Why does the encoder run once but your trace would show the decoder running many times at generation?" *Because generation is auto-regressive: each new token changes the decoder input, and the source does not change, so `memory` is computed once and reused (lines 362 and 366, lesson 7).*
- "Your S and D are both 4. How do you know the code did not swap those axes?" *From this lesson alone I do not. A shape check cannot tell two equal lengths apart. My own ledger uses a batch with different S, T and D-sized axes, and lesson 2 tests the padding position, which only the S axis has.*
- "What breaks if `import torch.nn.functional as F` is missing, and when do you find out?" *Only the forward pass breaks, at line 123, with `NameError: name 'F' is not defined`. Loading the file and building the model both succeed, so only a test that runs data through the model finds it.*

### 📓 Act: the researcher's log

Keep the log at `work/day0/transformer_lbl/part0/log.md`. Use the fields of [code/research/research_log_template.md](../code/research/research_log_template.md):

```text
Date (include timezone):
Question: How many calls does one forward pass of the tiny model make, and how does that grow with depth?
Prediction (written before running): ____ calls at n_layers = 1; ____ at 2; ____ at 3.
Setup: part0.py experiment; tiny_config; tiny_batch; seeds 0, 1, 2.
Result (link work/day0/transformer_lbl/part0/trace_counts.txt):
Interpretation (observation versus explanation):
Surprise:
Prediction score (hit / near / miss, with criterion):
Next:
```

**Score the prediction.** Use this criterion: *hit* if your count for one layer is within 10 of the measured count and your increase per layer is within 10 of the measured increase; *near* if within 30; otherwise *miss*. A miss is useful here. Write which calls you did not expect: most readers forget the masks, the two dropout calls per sub-layer, or the three `_split` calls per attention.

**Open questions this lesson leaves.**

1. Why is the mask built before the embeddings, and what exactly do its four axes line up with? → [lesson 2](00_transformer_line_by_line_2_attention_and_masks.md); faster in Chapter 6.
2. Why does one `pos_enc` module serve both the source and the target? → [lesson 1](00_transformer_line_by_line_1_config_embeddings_positions.md); Chapter 7.
3. What does each of the 78 calls cost in arithmetic, and which dominate at the paper's sizes? → Chapter 8 (the complexity table) and Chapter 22.
4. Which of these calls disappear or change in a modern decoder-only model? → Chapter 12 and Chapter 19.

**Submit for critique.** Paste your log entry, your abstract and your `trace_counts.txt` into Claude or Codex with [code/research/critique_prompt.md](../code/research/critique_prompt.md), which asks for a review against [code/research/rubric.md](../code/research/rubric.md). Record the critique and your three-line response in the same log.

## When it breaks

| What you see | Cause | Fix |
|---|---|---|
| `ModuleNotFoundError: No module named 'torch'` | You ran the system Python, not the project's. | Use `.venv/bin/python`. |
| `ModuleNotFoundError: No module named 'common'` in a Python block | You are not in the repository root. | `cd` to the folder that contains `code/` and `tutorial/`. |
| `refusing to write under runs/` | `runs/` holds the author's evidence. | Give a path under `work/`. |
| `FAIL: S = 4, T = 3. Use your own batch` | Your ledger uses the lesson's batch. | Choose another source and target length. |
| A transcript here differs from your output | The code changed after this lesson was checked. | Run `pytest code/transformer_lbl/test_part0.py`; a failing test names the stale block. |

## ✅ Check yourself

1. In one sentence each: what does the encoder return, and what does the whole model return? *(The encoder returns `memory`, one D-vector per source position, shape (B, S, D). The model returns logits, one score per vocabulary token per target position, shape (B, T, V).)*
2. `import torch.nn as nn` is the only import in a file. Is `torch.zeros(2)` legal there? *(No: `NameError: name 'torch' is not defined`. With `as`, only `nn` is created.)*
3. Which removed import lets the file load and the model build, and still breaks the forward pass? *(Line 20, `F`: its only use is inside `forward` on line 123.)*
4. A tensor has shape (B, H, T, S) = (2, 8, 7, 10). How many numbers does it hold, and what is it? *(2 × 8 = 16; 16 × 7 = 112; 112 × 10 = 1120. It has the shape of cross-attention weights: for each sentence, head and target position, one weight per source position.)*
5. Which lesson owns line 250, and how do you find out without the table? *(Lesson 2. Run `part0.py ownership`: line 250 lies in the range 246–264.)*
6. Transfer: the model gets `n_layers = 6`, as in the paper's base model. How many calls does the tracer record on the tiny batch? *(20 + 58 × 6 = 20 + 348 = 368. The rule was measured only at depths 1 to 3, so check it: `part0.count_calls(6, 0)` returns 272 module calls and 96 function calls, and 272 + 96 = 368.)*

## Sources

Accessed 2026-12-08. The PyTorch "stable" addresses redirected to the version 2.15 pages on that day; the project's `.venv` runs PyTorch 2.15.0 (`torch.__version__` prints `2.15.0+cpu`), the same version as those pages, and every PyTorch behaviour stated above is also shown by a transcript from that installed version.

**Primary sources**

1. Vaswani, A., Shazeer, N., Parmar, N., Uszkoreit, J., Jones, L., Gomez, A. N., Kaiser, Ł., Polosukhin, I. "Attention Is All You Need." arXiv:1706.03762, version 7 (2 August 2023; version 1, 12 June 2017). <https://arxiv.org/abs/1706.03762>. Local text: [paper/attention_is_all_you_need.txt](../paper/README.md). Used in: 🧠 (abstract), T0.1 (§3), T0.2 (§3.1, §3.2.2, §5.1, Table 3), T0.4, T0.9 (Figure 1).
2. Python Software Foundation. "The import statement", *The Python Language Reference*, §7.11. <https://docs.python.org/3/reference/simple_stmts.html#the-import-statement>. Used in: T0.5.
3. Goodger, D., van Rossum, G. "PEP 257 – Docstring Conventions." <https://peps.python.org/pep-0257/>. Used in: T0.4.
4. Python Software Foundation. "copy — Shallow and deep copy operations." <https://docs.python.org/3/library/copy.html>. Used in: T0.5 (line 14).
5. Python Software Foundation. "math — Mathematical functions." <https://docs.python.org/3/library/math.html>. Used in: T0.5 (line 15), T0.6.
6. Python Software Foundation. "dataclasses — Data Classes." <https://docs.python.org/3/library/dataclasses.html>. Used in: T0.5 (line 16).
7. Python Software Foundation. "ast — Abstract syntax trees." <https://docs.python.org/3/library/ast.html>. Used in: T0.5 (use sites).
8. Python Software Foundation. "sys — System-specific parameters and functions", `sys.setprofile`. <https://docs.python.org/3/library/sys.html#sys.setprofile>. Used in: T0.8.
9. Python Software Foundation. "inspect — Inspect live objects", `inspect.getsourcelines`. <https://docs.python.org/3/library/inspect.html#inspect.getsourcelines>. Used in: T0.8.
10. PyTorch documentation. "torch." <https://docs.pytorch.org/docs/stable/torch.html>. Used in: T0.5 (line 18).
11. PyTorch documentation. "torch.Tensor." <https://docs.pytorch.org/docs/stable/tensors.html>. Used in: T0.2.
12. PyTorch documentation. "torch.nn." <https://docs.pytorch.org/docs/stable/nn.html>. Used in: T0.5 (line 19).
13. PyTorch documentation. "Module" (`torch.nn.Module`, forward hooks). <https://docs.pytorch.org/docs/stable/generated/torch.nn.Module.html>. Used in: T0.5 (line 19), T0.8.
14. PyTorch documentation. "torch.nn.functional." <https://docs.pytorch.org/docs/stable/nn.functional.html>. Used in: T0.5 (line 20).
15. van Rossum, G., Warsaw, B., Coghlan, A. "PEP 8 – Style Guide for Python Code." <https://peps.python.org/pep-0008/>. Used in: T0.5 (lines 17 and 21–22).
16. PyTorch documentation. "LayerNorm." <https://docs.pytorch.org/docs/2.15/generated/torch.nn.LayerNorm.html>. Used in: T0.1, T0.10; checked 2026-12-08.

**Secondary sources to expand with**

- *The Annotated Transformer* (Harvard NLP), <https://nlp.seas.harvard.edu/annotated-transformer/>. The paper's text with a PyTorch implementation between its paragraphs; compare its class order with this file's.
- Alammar, J. "The Illustrated Transformer", <https://jalammar.github.io/illustrated-transformer/>. Pictures of self-attention, multi-head attention, positional encoding and the encoder-decoder structure.
- Jurafsky, D., Martin, J. H. *Speech and Language Processing*, 3rd edition draft (online manuscript of 19 August 2026), Chapter 7 "Transformers and Pretraining", <https://web.stanford.edu/~jurafsky/slp3/>. A textbook treatment with exercises.
- *Dive into Deep Learning*, the chapter on attention mechanisms and Transformers, <https://d2l.ai/chapter_attention-mechanisms-and-transformers/transformer.html> (section 11.1 "The Transformer Block" on the access date). Runnable code and the modern variants of the block.
- In this program: [Chapter 7](07_transformer_architecture.md) for the architecture in one sitting, [Chapter 9](09_build_it_yourself.md) to type a simpler version, [Chapter 21](21_the_annotated_paper.md) for the paper paragraph by paragraph.

**Unverified claims**

- The author list and date of *The Annotated Transformer* were not readable from the page on the access date; only its title was confirmed. (unverified)
- The PyTorch documentation quotations were read on the version 2.15 pages only. The pages of other versions were not opened. (unverified that the wording is identical in other versions; the behaviour on the installed version is shown by the transcripts)
- The times in T0.11 and in the header are estimates, not measurements. (my estimate)

Next: [The Transformer, line by line 1: configuration, embeddings and positions →](00_transformer_line_by_line_1_config_embeddings_positions.md)
